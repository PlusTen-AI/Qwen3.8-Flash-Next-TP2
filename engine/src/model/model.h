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
};

class Engine {
 public:
  explicit Engine(const EngineCfg& c);
  ~Engine();
  Engine(const Engine&) = delete;
  Engine& operator=(const Engine&) = delete;

  // ids / pos [M] (positions consecutive per sequence, the first at the slot's history), slot [B], seq_start [B + 1]
  // (host). Logits: every row (all_logits, M ≤ logit_rows), else the last row of each sequence. verify (≤ kGdnRecRows
  // rows a sequence): the GDN and PLE states record the rows instead of advancing; commit() keeps a prefix of them.
  // Returns device fp32 [R][kVocab] on both ranks (valid until the next step).
  const float* step(const std::vector<int>& ids, const std::vector<int>& pos, const std::vector<int>& slot,
                    const std::vector<int>& seq_start, bool all_logits, bool verify = false);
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
  // after a prompt's last step (spec_begin): the drafter over that step's rows of q's slot — rows row0 … row0 + n − 1
  // at positions q.pos − n …, the token after each next[0 … n − 2] then q.last — and its first drafts
  void draft_first(SpecSeq& q, int row0, const std::vector<int>& next);
  // after a prompt chunk (fill): the drafter's caches for the chunk's rows of its one sequence (row j: the token after
  // it, next[j]; n = next.size() rows from the step's first row)
  void feed(int slot, int pos0, const std::vector<int>& next);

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

  struct Layer;
  struct Mtp;

 private:
  EngineCfg c_;
  std::unique_ptr<Weights> w_;
  std::unique_ptr<Comm> comm_;
  std::unique_ptr<PComm> pc_;
  cudaStream_t s_ = nullptr;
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
  const int* rp_ = nullptr;    // d_rp_ when a sequence has RoPE positions, else null
  std::vector<int> ids_, pos_, slot_, ss_, lmax_;
  std::vector<std::vector<int>> hist_;  // token history per slot (PLE n-gram predecessors)
  std::vector<int> vslots_, vp0_, vn_;  // the last verify step's sequences (commit)
  std::vector<std::vector<int>> mr_, mrows_;  // per slot: mRoPE positions [n, 3], media token positions
  std::vector<int> mdelta_;
  std::vector<const bf16*> memb_;
  struct Kept { int slot, pos0, n, row; };   // the last commit's kept rows (the next draft's first pass)
  std::vector<Kept> kept_;

  struct View;  // one kernel call's rows and sequence views (model.cc)
  template <class F>
  void calls(const PCtx& c, F f);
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
  void draft(const std::vector<SpecSeq*>& q, const std::vector<int>& row0, const std::vector<std::vector<int>>& next);
  bool chain(const std::vector<SpecSeq*>& q, const std::vector<int>& nd, int k, bool sp);
};

}  // namespace q38
