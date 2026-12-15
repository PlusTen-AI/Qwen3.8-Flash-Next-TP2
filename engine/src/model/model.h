// model.h — Qwen3.8-Flash-Next on this rank (TP2), the target model on the frame (core/program + core/cache + core/spec)
// and its MTP drafter. Kernels from src/kernels/*; the forward (model.cc) is an op table per layer kind in the
// reference's order, the scheduling (decode graph by parts, prefill lanes) is the frame's (docs/frame.md).
// A step takes M = Σ_b T_b rows: rows of sequence b are consecutive (seq_start), each sequence owns a slot (its caches:
// QSA K‖V and indexer keys per position, the GDN state and conv tail, the PLE window) and advances by its T_b tokens.
// Output: fp32 logits [R, 248320] (lm_head fp32 accumulate) gathered on both ranks.
// MTP drafter (mtp.cc): one extra QSA layer fed with the target's multi-stream hidden (X after the final mixer).
#pragma once
#include <memory>
#include <string>
#include <vector>

#include "core/cache.h"
#include "core/comm.h"
#include "core/common.h"
#include "core/kv_pool.h"
#include "core/lanes.h"
#include "core/program.h"
#include "core/spec.h"
#include "core/step.h"
#include "core/weights.h"
#include "kernels/gdn/gdn.h"
#include "kernels/hc/hc.h"
#include "kernels/linear/linear.h"
#include "kernels/misc/copy.h"
#include "kernels/moe/moe.h"
#include "kernels/qsa/qsa.h"
#include "kernels/lp/lp.h"
#include "kernels/sample/sample.h"

namespace q38 {

struct EngineCfg {
  std::string model_dir, table;
  int rank = 0;
  std::string head_ip;  // the head's CX7 address (NCCL bootstrap; the RDMA all-reduce uses port + 1)
  int port = 29611;
  int slots = 4;         // sequences with resident state
  int ctx = 32768;       // positions a slot holds
  int max_rows = 64;     // M per step (prefill chunks: up to 16,384 — two lanes of ≤ 8,192 rows a kernel call)
  int logit_rows = 128;  // rows that can get logits in one step (decode / verify)
  bool mtp = true;       // load the MTP draft head (≈0.8 GB per rank, its own QSA caches)
  int ndraft = 4;        // drafts a round at most (1 … 15)
  // QSA RoPE (kernels/qsa/qsa.h QsaRope, table rows = ctx ≤ kQsaMaxPos): YaRN factor (≤ 1: plain RoPE) and the length
  // its correction range comes from (262,144: the checkpoint's original_max_position_embeddings, as HF)
  double yarn_factor = 1.5625;
  int yarn_ramp = 262144;
  bool kv_pool = false;  // P125: the caches come from a pool sized by kv_pool_init (else ctx positions a slot)
  // the loop adapter (docs/loop.md; the server's cfg.extra loop_adapter / loop_passes): its .safetensors ("" = off) and
  // the passes over layers 16 … 31 (1 = off: the adapter is not read)
  std::string loop_adapter;
  int loop_passes = 1;
};
struct LoopW;
struct LoopLora;

class Engine {
 public:
  explicit Engine(const EngineCfg& c);
  ~Engine();
  Engine(const Engine&) = delete;
  Engine& operator=(const Engine&) = delete;

  // ids / pos [M] (positions consecutive per sequence, the first at the slot's history), slot [B], seq_start [B + 1]
  // (host). Logits: every row (all_logits, M ≤ logit_rows), else the last row of each sequence. verify (≤ kGdnRecRows
  // rows a sequence): the GDN and PLE states record the rows instead of advancing; commit() keeps a prefix of them.
  // Returns device fp32 [R][kVocab] on both ranks (valid until the next step). prompt: the rows are prompt rows (the
  // binding's iface kind PROMPT / LAST) — with P4300 moe_pf_a4 their routed experts run W4A4.
  const float* step(const std::vector<int>& ids, const std::vector<int>& pos, const std::vector<int>& slot,
                    const std::vector<int>& seq_start, bool all_logits, bool verify = false, bool prompt = false);
  int logit_rows_last() const { return R_; }
  const float* step_logits() const { return lg_; }
  // the last verify step: keep[b] of its rows of sequence b — GDN records (replayed by the next verify: P2504, or now),
  // the PLE window, the token history
  void commit(const std::vector<int>& slots, const std::vector<int>& keep);
  void reset(int slot);  // a new sequence in the slot
  long history(int slot) const { return long(hist_.at(slot).size()); }
  void set_history(int slot, long n);  // tests: back to n positions (positional caches are rewritten; states are not)
  // the round loop's target (core/spec.h): reserve / verify / commit / draft (the MTP drafter) and P019's hooks
  SpecTarget target();
  Spec* spec = nullptr;  // the round loop (the binding's): its q rows, penalties and P019 switch
  // P684 / P809: this model's stopping rule into the round loop's SpecRule (fixed, solo, th = thg; then the XX_SPEC_TH /
  // XX_SPEC_THG overrides) — the binding calls it when it makes the loop (mtp.cc)
  static void spec_rule_init(Spec& sp);
  // P684 by round size (serve.model.toml [decode] spec_th_seqs → draft_init th_seqs; empty = off, as before): a round of
  // B sequences runs the rule with th_seqs[min(B, size) − 1] for every draft in place of rule.th (a value ≤ 0: rule.th)
  // — with rule.solo ≥ the slots, every round size by its own threshold (the cost of a row and of a chain step against
  // the round's tokens a ms, mtp.cc chain)
  std::vector<float> th_seqs;
  // after a prompt's last step (spec_begin): the drafter over that step's rows of q's slot — rows row0 … row0 + n − 1
  // at positions q.pos − n …, the token after each next[0 … n − 2] then q.last — and its first drafts
  void draft_first(SpecSeq& q, int row0, const std::vector<int>& next);
  // after a prompt chunk (fill): the drafter's caches for the chunk's rows of its one sequence (row j: the token after
  // it, next[j]; n = next.size() rows from the step's first row)
  void feed(int slot, int pos0, const std::vector<int>& next);
  // server.prefill_pack (docs/iface.md §1.3; the binding's packed fill / LAST step): feed() of several sequences in one
  // head pass — sequence b's rows row0[b] … of the last step at positions pos0[b] …, row j's token next[b][j]; ≤ 8,192
  // rows in all. Row-wise kernels: each row the caches feed() gives it alone.
  void feed_seqs(const std::vector<int>& slot, const std::vector<int>& pos0, const std::vector<int>& row0,
                 const std::vector<std::vector<int>>& next);
  // draft_first of several sequences (a packed LAST step's, after each one's first token): one head pass over their rows
  // and one chain — each one's drafts as draft_first gives them alone (row-wise kernels); next[b] as draft_first's
  void draft_first_seqs(const std::vector<SpecSeq*>& q, const std::vector<int>& row0,
                        const std::vector<std::vector<int>>& next);
  // a packed LAST step the binding runs as several steps (more than 8,192 rows): the drafter's hidden rows `rows` of the
  // last step kept as held rows k0 … (hold_rows), then put back as the step's rows 0 … n − 1 (rows_back) before drafting
  void hold_rows(const std::vector<int>& rows, int k0);
  void rows_back(int n);
  // tests (the packed-read bit check): slot s's cache bytes up to position n — each QSA layer's K‖V, raw indexer keys
  // and complete compressed keys (the MTP head's layer too), the GDN states (S + conv tail), the PLE window — as
  // (device address, bytes) pieces, in that order
  std::vector<std::pair<const void*, size_t>> slot_bytes(int s, long n) const;

  // P146 prefix checkpoints (core/cache.h; the drafter's caches are kinds of the same Caches)
  bool ckpt_on() const { return cache_->ckpt_on(); }
  void ckpt_init(int n) { cache_->ckpt_init(n, s_); }
  bool ckpt_save(int slot, int id);
  long ckpt_restore(int slot, int id);
  long ckpt_share(int dst, int id);
  void ckpt_drop(int id) { cache_->ckpt_drop(id); }
  long ckpt_pos(int id) const { return cache_->ckpt_pos(id); }
  int ckpt_slot(int id) const { return cache_->ckpt_slot(id); }
  size_t ckpt_need(long q) const { return cache_->ckpt_need(q); }
  size_t ckpt_chunks(int id) const { return cache_->ckpt_chunks(id); }
  // server.checkpoint_inside (the binding's fill_ckpt): the next step — a prompt piece of slot's sequence alone — also
  // saves the slot's state at d = `at` rounded down to kIdxRatio (no open compressed indexer row, the MTP head's layer
  // too) into buffer id, when d lies in its rows' positions [max(1, p0), end); ckpt_inside_done() after it: d, or −1
  // (buffer id empty). ckpt_save at d before the step's kernels; then the step writes the state at d into the buffer
  // itself: the GDN core and PLE apply calls holding row d − p0 split there (their rows give the same bits however a
  // sequence's rows are split over calls), the GDN states (S + conv tail) and the PLE window copied between the two
  // pieces (ci_begin, ci_at, ci_copy); the positional rows below d stay where they are — the bytes a fill ending at d
  // leaves, so a restore there reads on as the cold read (the drafter's rows below d were fed with the same tokens).
  void ckpt_inside(int slot, long at, int id) { ci_req_ = CiReq{slot, at, id}, ci_done_ = -1; }
  long ckpt_inside_done() const { return ci_done_; }
  // P125: the pool after the warm-up — min over both ranks of (MemAvailable + the pool it holds) − reserve (rank 0 also
  // − rank0_gib), at most max_gib (0: no cap) → chunks
  size_t kv_pool_init(double reserve_gib, double rank0_gib, double max_gib);
  bool kv_on() const { return cache_->pooled(); }
  size_t kv_free() const { return cache_->free_chunks(); }
  size_t kv_total() const { return cache_->total_chunks(); }
  size_t kv_held(int slot) const { return cache_->held(slot); }
  size_t kv_need(long tokens) const { return cache_->need(tokens); }
  size_t kv_sole(int slot) const { return cache_->sole(slot); }
  size_t kv_shared(long q) const { return cache_->share_maps(q); }
  size_t kv_copies(long q) const { return cache_->share_copies(q); }
  // the optional iface call prompt_lp (docs/iface.md §1.2; model/lp.cc on kernels/lp): the log-probabilities of the
  // last step's rows row0 … under the head, as the step's head op runs it
  LpOut prompt_lp(int row0, const std::vector<int>& targets, int top);
  std::vector<double> mem_free();  // MemAvailable GiB of both ranks (a collective: both ranks call it)

  // Images / videos. set_mrope: the slot's RoPE positions (mRoPE) — pos3 [n, 3] = (t, h, w) of positions 0 … n − 1 —
  // and delta: a position p ≥ n rotates by p + delta in all three (QSA layers, indexer keys, MTP head); without a call
  // (or after reset) the rotation is the position. set_media (both ranks): the positions of the slot's media tokens
  // (ascending; {} clears) — a step row there takes a media embedding instead of its token's (rank 0 writes it into its
  // partial embedding row, rank 1 zeros it: the all-reduce gives it exactly; the PLE n-gram branch still reads the
  // token ids, as vLLM; the drafter embeds the placeholder tokens as tokens). media_src (rank 0): the embeddings, device
  // bf16 [K, 2560], kept alive by the caller until the slot's prompt has run or set_media(slot, {}).
  void set_mrope(int slot, const std::vector<int>& pos3, int delta);
  void set_media(int slot, const std::vector<int>& rows);
  void media_src(int slot, const bf16* emb, int rows);

  cudaStream_t stream() const { return s_; }
  const EngineCfg& cfg() const { return c_; }
  std::string table() const { return prog_.table(); }

  // the loop adapter's facts (init facts loop_*; docs/loop.md §memory): passes (1 = off), the extra positional bytes a
  // token and fixed bytes a slot on this rank, what it holds besides (adapter, shared-expert copies, rows, workspaces)
  struct LoopFacts {
    int passes = 1;
    long long token_bytes = 0, slot_bytes = 0, ckpt_bytes = 0;
    double gib = 0;
  };
  LoopFacts loop_facts() const;
  // Gate taps (docs/loop.md §taps; loop-ref's gate): step-local rows whose stages are kept after each step — device
  // copies [instances][n][bytes a row] (uint8) per stage of tap_list() (name, instances, bytes a row); {} = off. Taps
  // run the eager plan (no graphs, no lanes) and need M ≤ 8192; nothing is read or copied while off.
  void set_taps(const std::vector<int>& rows);
  int ntaps() const { return int(taps_.size()); }
  struct TapStage {
    std::string name;
    int inst, width;
  };
  const std::vector<TapStage>& tap_list() const { return tapst_; }
  const void* tap(int i) const { return tapbuf_.at(i); }

  struct Layer;
  struct Mtp;

 private:
  // layer instances in execution order (core/program's layers): without the loop the 48 layers; with it L0 … L31 (pass
  // 0), L16 … L31 of each extra pass, L32 … L47 — base layer, pass, GDN / QSA cache index, LoRA set (null: none)
  struct VL {
    int base, pass, gi, qi;
    const LoopLora* lw;
  };
  std::vector<VL> vl_;
  int nG_ = 0, nQ_ = 0;   // GDN state / QSA cache layers of the kinds (the extra passes' after the base ones)
  LoopW* lw_ = nullptr;   // the loop adapter (null: off)
  // loop rows: anchor, the previous pass's exit S [max_rows][10240] bf16, their mean squares [max_rows][8] (A | S);
  // per-call workspaces (≤ kCall rows): entry / mixer split partials and ranks, LoRA ranks (≤ 64 / 16), router deltas,
  // shared expert g ‖ u, h, down
  bf16 *lA_ = nullptr, *lS_ = nullptr;
  float *lms_ = nullptr, *lpart_ = nullptr, *lmid_ = nullptr, *lrd_ = nullptr;
  bf16 *lrm_ = nullptr, *lrm2_ = nullptr, *lgu_ = nullptr, *lh_ = nullptr, *ldn_ = nullptr;
  size_t loop_bytes_ = 0;  // device bytes the loop holds besides its caches
  // taps
  std::vector<int> taps_;
  int* d_taps_ = nullptr;
  std::vector<TapStage> tapst_;
  std::vector<void*> tapbuf_;
  // tap scratch: the tap rows' pending output and injections, LoRA ranks; a full call's MoE output and logits (×2)
  bf16 *tmp_bo_ = nullptr, *tmp_inj_ = nullptr, *tmp_mid_ = nullptr, *tmp_out_ = nullptr, *tmp_lg_ = nullptr;
  int tap_idx(const char* name) const;
  void keep(int stage, int inst, const void* src, long ld_bytes, cudaStream_t s, long col_bytes = 0);
  void tap_prev_out(int inst, cudaStream_t s);
  void lora_taps(const char* site, int j, const bf16* y0, long ldy, int w, const bf16* mid, int R, int moff,
                 const bf16* B, bool before, cudaStream_t s);
  EngineCfg c_;
  std::unique_ptr<Weights> w_;
  std::unique_ptr<Comm> comm_;
  std::unique_ptr<PComm> pc_;
  cudaStream_t s_ = nullptr;
  std::unique_ptr<Lp> lp_;       // prompt_lp's pass (made at its first call)
  std::unique_ptr<KvPool> pool_;
  std::unique_ptr<Caches> cache_;
  int k_kv_ = -1, k_ikr_ = -1, k_ikc_ = -1, k_gdn_ = -1, k_ple_ = -1;  // cache kinds (QSA rows: layer 12 = the MTP's)
  Program prog_;
  GraphCache graphs_;
  StepInputs si_;
  Lanes lanes_;
  std::vector<std::unique_ptr<Layer>> L_;
  std::unique_ptr<Mtp> mtp_;
  HcW final_;
  PleW* ple_ = nullptr;
  Lin lm_;
  bf16* embed_ = nullptr;
  QsaCache* d_qc_ = nullptr;   // [13][slots] (layer 12: the MTP's)
  GdnState* d_gst_ = nullptr;  // [36][slots]
  GdnRec* d_rec_ = nullptr;    // [36][slots][2] verify records, two parities (P2504 reads one while writing the other)
  std::vector<int> par_;       // per slot: the parity holding its pending records
  // activations [max_rows, …]
  bf16 *X_, *bo_, *inj_a_, *inj_m_, *u_, *v_, *t0_, *t1_, *t2_, *part_, *E_, *y_, *ylast_;
  float *lg_half_, *lg_;
  SparseCand *cand_send_ = nullptr, *cand_recv_ = nullptr;  // P019 records [LR] / [2][LR]
  // the step's device inputs (StepInputs: decode-size arrays first, then prefill-size)
  int *d_ids_, *d_pos_, *d_prev_, *d_seq_, *d_rp_, *d_lseq_, *d_npend_, *d_mrow_;
  const bf16** d_msrc_ = nullptr;
  bf16** d_pc_ = nullptr;      // [B] PLE window of each sequence
  void** d_ptr_ = nullptr;     // per layer [B]: its QSA cache or GDN state pointers, records, pending records
  // the step (host)
  int M_ = 0, B_ = 0, R_ = 0, maxp_ = 0, n_media_ = 0;
  bool all_ = false, verify_ = false, p20_ = false, vp20_ = false, sparse_ = false, pen_ = false;
  bool a4_ = false;            // P4300: this step's routed experts W4A4 (its rows are prompt rows)
  bool lanes_on_ = false;      // this step runs the lanes plan (P260)
  std::vector<char> moe_def_;  // P4502: per layer instance, its moe op left the combine to moe.comb (host, this step)
  const int* rp_ = nullptr;    // d_rp_ when a sequence has RoPE positions, else null
  std::vector<int> ids_, pos_, slot_, ss_, lmax_;
  std::vector<std::vector<int>> hist_;  // token history per slot (PLE n-gram predecessors)
  std::vector<int> vslots_, vp0_, vn_;  // the last verify step's sequences (commit)
  std::vector<std::vector<int>> mr_, mrows_;  // per slot: mRoPE positions [n, 3], media token positions
  std::vector<int> mdelta_;
  std::vector<const bf16*> memb_;
  struct Kept { int slot, pos0, n, row; };   // the last commit's kept rows (the next draft's first pass)
  std::vector<Kept> kept_;
  bf16* xh_ = nullptr;  // hold_rows: [slots][10240] (made at the first use)

  struct View;  // one kernel call's rows and sequence views (model.cc)
  template <class F>
  void calls(const PCtx& c, F f);
  // server.checkpoint_inside (ckpt_inside): the request for the next step; this step's save — buffer ci_id_ (−1: none)
  // of slot ci_slot_ at step row ci_row_ (> 0), inside the call of rows [ci_lo_, ci_hi_); the two pieces' seq_start
  // {0, ci_row_ − ci_lo_}, {0, ci_hi_ − ci_row_} at d_lseq_ + 4 / + 6
  struct CiReq {
    int slot = -1;
    long at = 0;
    int id = -1;
  };
  CiReq ci_req_;
  long ci_done_ = -1;
  int ci_id_ = -1, ci_slot_ = -1, ci_row_ = 0, ci_lo_ = 0, ci_hi_ = 0;
  void ci_begin(const CiReq& q, const std::vector<int>& pos, const std::vector<int>& slot, bool prompt, bool verify);
  bool ci_at(const View& v) const;               // this call of a causal state op holds the saved row
  void ci_copy(int kind, int layer, cudaStream_t s);  // the slot's live state page → the buffer's
  void build_program();
  GdnState** d_fst_ = nullptr;  // a replay's pointers [36 · B] and row counts [B]
  GdnRec** d_frec_ = nullptr;
  int* d_fn_ = nullptr;
  void replay_gdn(const std::vector<int>& slots, const std::vector<int>& n, const std::vector<int>& par);
  void flush_gdn(const std::vector<int>& slots);  // pending verify records into the states (P2504)
  std::vector<int> rope_host(const std::vector<int>& pos, const std::vector<int>& slot,
                             const std::vector<int>& seq_start) const;  // [M][6] mRoPE rows ({} : none)
  // the head: lm_head of the logit rows into this rank's vocab half (+ the round's penalties, P019 candidates), then the
  // gather (after a step's graph)
  void head_compute(const Lin& lm, const bf16* y, int M, int B, const std::vector<int>& seq_start, bool all_logits,
                    bool sparse, bool pen, cudaStream_t s);
  void head_gather(int R, bool sparse);
  void gather_full(int R);
  void halves(float* rows, int n);
  void dcopy(const std::vector<CopyJob>& jobs, bool batch);
  // the drafter (mtp.cc)
  void mtp_upload();
  void mtp_pass(const std::vector<int>& pos, const std::vector<int>& slot, const std::vector<int>& seq,
                const std::vector<int>& src, const std::vector<int>* ids, int src_kind, bool sparse);
  void draft(const std::vector<SpecSeq*>& q, const std::vector<int>& row0, const std::vector<std::vector<int>>& next,
             bool first = false);
  bool chain(const std::vector<SpecSeq*>& q, const std::vector<int>& nd, const std::vector<char>& rule, int k, bool sp);
};

}  // namespace q38
