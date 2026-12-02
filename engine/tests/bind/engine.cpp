// Test binding for the whole engine (engine/src/model.cc): one TP2 rank per process (run through tools/tp2.sh).
// Two call sets: this engine's own (0.1.7: init(model_dir, …), step(ids, …, snap_row, snaps), mtp_step, spec_first /
// spec_rest, ckpt_load, raw checkpoint buffer ids — its server, tests and tools) and iface 1 (docs/iface.md: the common
// server's), chosen by init: init(cfg dict) turns on iface 1 for the calls both sets name (reset, ckpt_save,
// ckpt_share, ckpt_drop, kv_pool_init); the others differ by their arguments.
// iface 1 kind table (docs/iface.md §1.3): every kind runs Engine::step (VERIFY: Engine::verify) — its kernels pick by
// rows and give a row the same bits however a sequence's rows are split over steps (model.h, linear.h, gdn.h, qsa.h,
// hc.h: the rule this engine's prefix reuse already relies on). fill(PROMPT) with the next token also runs the MTP head
// over the chunk's rows (as this engine's prefill), step keeps each sequence's rows for spec_begin's head pass.
#include <torch/extension.h>

#include <map>
#include <memory>

#include "core/log.h"
#include "model/model.h"
#include "model/patches.h"
#include "iface_bind.h"

namespace {
std::unique_ptr<q38::Engine> E;

void init(const std::string& model_dir, const std::string& table, int rank, const std::string& head_ip, int slots,
          int ctx, int max_rows, bool mtp, int port, double yarn_factor, int yarn_ramp, int checkpoints, bool kv_pool) {
  q38::EngineCfg c;
  c.model_dir = model_dir, c.table = table, c.rank = rank, c.head_ip = head_ip, c.port = port, c.slots = slots, c.ctx = ctx,
  // logit rows: a round's verify step, slots × (draft_depth + 1) (server/settings.py LOGIT_ROWS checks it at start)
  c.max_rows = max_rows, c.logit_rows = std::min(max_rows, 128), c.mtp = mtp;
  c.yarn_factor = yarn_factor, c.yarn_ramp = yarn_ramp, c.checkpoints = checkpoints, c.kv_pool = kv_pool;
  E = std::make_unique<q38::Engine>(c);
}

// returns fp32 logits [R, 248320] (device tensor copy): R = M, or B (last row per sequence) when all_logits = false
torch::Tensor step(const std::vector<int>& ids, const std::vector<int>& pos, const std::vector<int>& slot,
                   const std::vector<int>& seq_start, bool all_logits, int snap_row,
                   const std::vector<std::pair<int, int>>& snaps) {
  const float* lg = E->step(ids, pos, slot, seq_start, all_logits, snap_row, snaps);
  auto out = torch::empty({int64_t(E->logit_rows_last()), q38::kVocab}, torch::dtype(torch::kFloat32).device(torch::kCUDA));
  CUDA_CHECK(cudaMemcpy(out.data_ptr(), lg, out.numel() * 4, cudaMemcpyDeviceToDevice));
  return out;
}

// MTP draft head pass (Engine::mtp_step); logits as step()
torch::Tensor mtp_step(const std::vector<int>& ids, const std::vector<int>& pos, const std::vector<int>& slot,
                       const std::vector<int>& seq_start, const std::vector<int>& src, bool from_target, bool all_logits) {
  const float* lg = E->mtp_step(ids, pos, slot, seq_start, src, from_target, all_logits);
  auto out = torch::empty({int64_t(E->logit_rows_last()), q38::kVocab}, torch::dtype(torch::kFloat32).device(torch::kCUDA));
  CUDA_CHECK(cudaMemcpy(out.data_ptr(), lg, out.numel() * 4, cudaMemcpyDeviceToDevice));
  return out;
}

torch::Tensor verify(const std::vector<int>& ids, const std::vector<int>& pos, const std::vector<int>& slot,
                     const std::vector<int>& seq_start) {
  const float* lg = E->verify(ids, pos, slot, seq_start);
  auto out = torch::empty({int64_t(E->logit_rows_last()), q38::kVocab}, torch::dtype(torch::kFloat32).device(torch::kCUDA));
  CUDA_CHECK(cudaMemcpy(out.data_ptr(), lg, out.numel() * 4, cudaMemcpyDeviceToDevice));
  return out;
}

std::map<int, torch::Tensor> MEDIA;  // rank 0: media embeddings per slot (Engine::media_src)

// speculative generation through Engine::spec_begin / spec_round; sequences kept here by slot
std::map<int, q38::SpecSeq> SQ;
// min_p and the penalties (rep / freq / pres) apply to the target rows; the penalties need pen_begin first
static void sampling(q38::SpecSeq& q, int top_k, double top_p, double min_p, double rep, double freq, double pres) {
  q.top_k = top_k, q.top_p = float(top_p), q.min_p = float(min_p);
  q.rep = float(rep), q.freq = float(freq), q.pres = float(pres);
}
int spec_begin(int slot, int pos, int depth, double temp, int64_t seed, int row0, int lrow, const std::vector<int>& next_ids,
               int top_k, double top_p, double min_p, double rep, double freq, double pres) {
  auto& q = SQ[slot];
  q = q38::SpecSeq{};
  q.slot = slot, q.pos = pos, q.depth = depth, q.temp = float(temp), q.seed = uint64_t(seed);
  sampling(q, top_k, top_p, min_p, rep, freq, pres);
  return E->spec_begin(q, row0, lrow, next_ids);
}
int spec_first(int slot, int pos, int depth, double temp, int64_t seed, int lrow, int top_k, double top_p, double min_p,
               double rep, double freq, double pres) {
  auto& q = SQ[slot];
  q = q38::SpecSeq{};
  q.slot = slot, q.pos = pos, q.depth = depth, q.temp = float(temp), q.seed = uint64_t(seed);
  sampling(q, top_k, top_p, min_p, rep, freq, pres);
  return E->spec_first(q, lrow);
}
std::vector<std::vector<int>> spec_round(const std::vector<int>& slots) {
  std::vector<q38::SpecSeq*> v;
  for (int s : slots) v.push_back(&SQ.at(s));
  return E->spec_round(v);
}

torch::Tensor tap(const std::string& name, int64_t rows, int64_t cols) {
  const q38::bf16* p = E->tap(name);
  if (!p) return torch::Tensor();
  auto out = torch::empty({rows, cols}, torch::dtype(torch::kBFloat16).device(torch::kCUDA));
  CUDA_CHECK(cudaMemcpy(out.data_ptr(), p, out.numel() * 2, cudaMemcpyDeviceToDevice));
  return out;
}
// Shutdown: wait for the GPU, then destroy the engine — RDMA all-reduce (proxy thread, QPs, MRs, pinned staging) and
// the NCCL communicator. Device memory goes with the process. Both ranks call it after their last engine call.
void close_engine() {
  if (!E) return;
  CUDA_CHECK(cudaDeviceSynchronize());
  E.reset();
}

// ---- iface 1 (docs/iface.md) ------------------------------------------------------------------------------------------
struct If {
  bool on = false;      // init(cfg) was called: the shared call names speak iface 1
  bool mtp = false, pool = false;
  int slots = 0, ctx = 0, depth = 4;  // depth: draft_init's (drafts a round)
  int ck = 0, nck = 0;  // checkpoint buffers made at init (cfg.extra checkpoints) · ckpt_init(n): shared id k = buffer slots + k
  double rank0_gib = 0; // kv_pool_init: rank 0 keeps this much more (cfg.extra rank0_gib: the vision tower's)
  struct Rows { int row0 = 0; std::vector<int> ids; };
  std::map<int, Rows> last;   // slot → its rows of the last step (spec_begin: the head over them)
  std::vector<int> verified;  // spec_verified
  long rounds = 0, seqs = 0, rows = 0, ver = 0, acc = 0, emitted = 0;
} IFS;
using q38::KvFull;

int buf_of(int k) {
  if (k < 0 || k >= IFS.nck) qlog::fail("ckpt", "shared checkpoint %d of %d (ckpt_init)", k, IFS.nck);
  return IFS.slots + k;
}

torch::Tensor logits_out(const float* lg, int R) {
  auto out = torch::empty({int64_t(R), q38::kVocab}, torch::dtype(torch::kFloat32).device(torch::kCUDA));
  CUDA_CHECK(cudaMemcpyAsync(out.data_ptr(), lg, out.numel() * 4, cudaMemcpyDeviceToDevice, E->stream()));
  CUDA_CHECK(cudaStreamSynchronize(E->stream()));
  return out;
}

py::dict init_if(const py::dict& cfg) {
  const q38::ifb::Cfg k = q38::ifb::read_cfg(cfg);
  if (k.world != 2) qlog::fail("init", "world %d: Qwen3.8-Flash-Next's engine runs on 2 ranks (server/model.py WORLDS)", k.world);
  if (k.draft && k.draft_kind != "mtp") qlog::fail("init", "drafter %s (this engine: mtp)", k.draft_kind.c_str());
  q38::EngineCfg c;
  c.model_dir = k.model, c.table = k.table, c.rank = k.rank, c.head_ip = k.head_ip, c.port = k.port, c.slots = k.slots;
  c.ctx = int(k.ctx), c.max_rows = k.max_rows, c.logit_rows = k.logit_rows, c.mtp = k.draft;
  c.yarn_factor = std::stod(k.get("yarn_factor", "1.5625")), c.yarn_ramp = std::stoi(k.get("yarn_ramp", "262144"));
  c.checkpoints = std::stoi(k.get("checkpoints", "0")), c.kv_pool = k.pool;
  IFS = If{};
  IFS.on = true, IFS.mtp = c.mtp, IFS.pool = c.kv_pool, IFS.slots = c.slots, IFS.ctx = c.ctx, IFS.ck = c.checkpoints;
  IFS.depth = k.draft ? k.draft_n : 4, IFS.rank0_gib = std::stod(k.get("rank0_gib", "0"));
  {
    py::gil_scoped_release nogil;
    E = std::make_unique<q38::Engine>(c);
  }
  return q38::ifb::facts(k.world, q38::kVocab, q38::kGdnRecRows, c.mtp ? q38::kGdnRecRows - 1 : 0);
}

void keep_rows(const std::vector<int>& ids, const std::vector<int>& slot, const std::vector<int>& ss) {
  for (size_t b = 0; b < slot.size(); b++)
    IFS.last[slot[b]] = If::Rows{ss[b], std::vector<int>(ids.begin() + ss[b], ids.begin() + ss[b + 1])};
}

void fill_if(int kind, const std::vector<int>& ids, const std::vector<int>& pos, const std::vector<int>& slot,
             const std::vector<int>& ss, const std::vector<int>& nxt) {
  q38::ifb::check_kind(kind, q38::ifb::kFillKinds, "fill");
  E->step(ids, pos, slot, ss, false);
  if (IFS.mtp && kind == q38::kPrompt && slot.size() == 1) {  // the head over the chunk's rows: row j gets token j + 1
    std::vector<int> h(ids.begin() + 1, ids.end());
    h.insert(h.end(), nxt.begin(), nxt.end());
    const int m = int(h.size());  // n (the next token given), else n − 1 (the last row's head waits for none: drafts only)
    std::vector<int> p(pos.begin(), pos.begin() + m), src(m);
    for (int j = 0; j < m; j++) src[j] = j;
    if (m > 0) E->mtp_step(h, p, slot, {0, m}, src, true, false);
  }
  IFS.last.erase(slot[0]);
}

torch::Tensor step_if(int kind, const std::vector<int>& ids, const std::vector<int>& pos, const std::vector<int>& slot,
                      const std::vector<int>& ss, bool all_logits, const std::vector<int>& rows) {
  q38::ifb::check_kind(kind, q38::ifb::kStepKinds, "step");
  torch::Tensor out;
  {
    py::gil_scoped_release nogil;
    const float* lg = kind == q38::kVerify ? E->verify(ids, pos, slot, ss) : E->step(ids, pos, slot, ss, all_logits || !rows.empty());
    keep_rows(ids, slot, ss);
    out = logits_out(lg, E->logit_rows_last());
  }
  if (!rows.empty() && !all_logits)
    out = out.index_select(0, torch::tensor(std::vector<int64_t>(rows.begin(), rows.end()), torch::kLong).to(out.device()));
  return out;
}

// a step + the draw of each sequence's last row (plain decoding; this engine's server always drafts): the draw is
// spec_first's (penalties, temperature, min_p, top-k, top-p; key (seed, ctr)); DECODE rows count as generated tokens
std::vector<int> run_if(int kind, const std::vector<int>& ids, const std::vector<int>& pos, const std::vector<int>& slot,
                        const std::vector<int>& ss, const std::vector<double>& temp, const std::vector<int>& top_k,
                        const std::vector<double>& top_p, const std::vector<double>& min_p,
                        const std::vector<int64_t>& seed, const std::vector<int64_t>& ctr, const std::vector<double>& rep,
                        const std::vector<double>& freq, const std::vector<double>& pres) {
  q38::ifb::check_kind(kind, q38::ifb::kRunKinds, "run");
  const int B = int(slot.size());
  std::vector<int> out(B);
  py::gil_scoped_release nogil;
  if (kind == q38::kDecode)
    for (int b = 0; b < B; b++)
      if (rep[b] != 1.0 || freq[b] != 0.0 || pres[b] != 0.0) E->pen_add(slot[b], {ids[ss[b + 1] - 1]});
  E->step(ids, pos, slot, ss, false);
  keep_rows(ids, slot, ss);
  for (int b = 0; b < B; b++) {
    q38::SpecSeq q;
    q.slot = slot[b], q.pos = int(ctr[b]), q.depth = 1, q.temp = float(temp[b]), q.seed = uint64_t(seed[b]);
    sampling(q, top_k[b], top_p[b], min_p[b], rep[b], freq[b], pres[b]);
    out[b] = E->spec_first(q, b);
  }
  return out;
}

py::dict draft_init_if(const std::string& kind, const py::dict& args) {
  if (!IFS.mtp) qlog::fail("spec", "draft_init: the MTP head was not made (init cfg.draft)");
  if (kind != "mtp") qlog::fail("spec", "draft_init %s (this engine: mtp)", kind.c_str());
  if (args.contains("depth")) IFS.depth = args["depth"].cast<int>();
  if (IFS.depth < 1 || IFS.depth + 1 > q38::kGdnRecRows) qlog::fail("spec", "draft depth %d (1 … %d)", IFS.depth, q38::kGdnRecRows - 1);
  py::dict f;
  f["drafts"] = IFS.depth;
  return f;
}

int depth_at(int pos, int want) {  // drafts whose head positions (≤ pos + 2·depth) stay inside the context
  return std::max(1, std::min(want, (IFS.ctx - 1 - pos) / 2));
}

int spec_begin_if(int slot, double temp, int64_t seed, int lrow, int top_k, double top_p, double min_p, double rep,
                  double freq, double pres, bool draft) {
  (void)draft;  // the drafts are made at once (spec_first + spec_rest == spec_begin bit for bit; model.h)
  auto it = IFS.last.find(slot);
  if (it == IFS.last.end()) qlog::fail("spec", "spec_begin: slot %d ran no step", slot);
  auto& q = SQ[slot];
  q = q38::SpecSeq{};
  q.slot = slot, q.pos = E->history(slot), q.temp = float(temp), q.seed = uint64_t(seed);
  q.depth = depth_at(q.pos, IFS.depth);
  sampling(q, top_k, top_p, min_p, rep, freq, pres);
  const If::Rows r = it->second;
  py::gil_scoped_release nogil;
  return E->spec_begin(q, r.row0, lrow, std::vector<int>(r.ids.begin() + 1, r.ids.end()));
}

// a round that emits one token (a cap of 1; this engine's rounds verify ≥ 1 draft): the target over `last` alone, its
// draw as plain decoding draws it, the head over that row and new drafts (this engine's forced-token path with none)
std::vector<int> one_token(q38::SpecSeq& q) {
  if (q.pen()) E->pen_add(q.slot, {q.last});
  E->step({q.last}, {q.pos}, {q.slot}, {0, 1}, false);
  q.pos += 1;
  q.depth = depth_at(q.pos, IFS.depth);
  const int t = E->spec_first(q, 0);
  E->spec_rest(q, 0);
  return {t};
}

std::vector<std::vector<int>> spec_round_if(const std::vector<int>& slots, bool draft_next, const std::vector<int>& caps) {
  (void)draft_next;  // the next drafts are made in every round (a copy round after it verifies its own)
  const size_t B = slots.size();
  std::vector<std::vector<int>> out(B);
  IFS.verified.assign(B, 0);
  std::vector<q38::SpecSeq*> v;
  std::vector<size_t> vi;
  for (size_t i = 0; i < B; i++) {
    auto& q = SQ.at(slots[i]);
    const int cap = caps.empty() ? 0 : caps.at(i);
    int d = depth_at(q.pos, cap > 1 ? std::min(IFS.depth, cap - 1) : IFS.depth);
    if (cap == 1 || q.drafts.empty()) continue;  // below
    q.depth = d;  // verifies min(depth, pending) and leaves `depth` new drafts (model.h SpecSeq)
    IFS.verified[i] = std::min(d, int(q.drafts.size()));
    v.push_back(&q), vi.push_back(i);
  }
  py::gil_scoped_release nogil;
  for (size_t i = 0; i < B; i++) {
    auto& q = SQ.at(slots[i]);
    if ((caps.empty() ? 0 : caps.at(i)) == 1 || q.drafts.empty()) out[i] = one_token(q);
  }
  if (!v.empty()) {
    auto r = E->spec_round(v);
    for (size_t j = 0; j < vi.size(); j++) out[vi[j]] = r[j];
  }
  IFS.rounds++;
  for (size_t i = 0; i < B; i++) {
    IFS.seqs++, IFS.rows += IFS.verified[i] + 1, IFS.ver += IFS.verified[i], IFS.acc += long(out[i].size()) - 1;
    IFS.emitted += long(out[i].size());
  }
  return out;
}

std::vector<int> spec_copy_if(int slot, const std::vector<int>& copy, int cap, int follow, bool draft_next) {
  (void)follow, (void)draft_next;  // the next drafts are made at once (as spec_round)
  auto& q = SQ.at(slot);
  int k = int(copy.size());
  if (cap > 0) k = std::min(k, cap - 1);
  k = std::min(k, q38::kGdnRecRows - 1);
  q.depth = std::max(1, std::min(IFS.depth, IFS.ctx - q.pos - k));
  k = std::min(k, IFS.ctx - q.pos - q.depth);  // Engine::spec_copy: q.pos + k + depth − 1 < ctx
  if (k < 1) {
    IFS.verified.assign(1, 0);
    py::gil_scoped_release nogil;
    return one_token(q);
  }
  IFS.verified.assign(1, k);
  std::vector<int> t;
  {
    py::gil_scoped_release nogil;
    t = E->spec_copy(q, std::vector<int>(copy.begin(), copy.begin() + k));
  }
  IFS.rounds++, IFS.seqs++, IFS.rows += k + 1, IFS.ver += k, IFS.acc += long(t.size()) - 1, IFS.emitted += long(t.size());
  return t;
}

py::dict spec_stats_if(bool reset) {
  py::dict d;
  d["rounds"] = IFS.rounds, d["seqs"] = IFS.seqs, d["rows"] = IFS.rows, d["verified"] = IFS.ver, d["accepted"] = IFS.acc;
  d["emitted"] = IFS.emitted;
  d["ms_verify"] = 0.0, d["ms_accept"] = 0.0, d["ms_commit"] = 0.0, d["ms_draft"] = 0.0;  // (set_prof: spec_report)
  if (reset) IFS.rounds = IFS.seqs = IFS.rows = IFS.ver = IFS.acc = IFS.emitted = 0;
  return d;
}

// checkpoints: shared id k (ckpt_init) = engine buffer slots + k (0 … slots − 1 are the slots' own: this engine's server)
bool ckpt_save_if(int slot, int k) {
  const int id = buf_of(k);
  if (E->ckpt_at(id).first >= 0) E->ckpt_drop(id, true);  // over another checkpoint: its chunks stay mapped for this one
  try {
    E->ckpt_save(slot, id);
    return true;
  } catch (const KvFull&) {
    E->ckpt_drop(id, false);
    return false;
  }
}

int ckpt_restore_if(int slot, int k) {
  const int id = buf_of(k);
  const auto [s, len] = E->ckpt_at(id);
  if (s != slot || len < 0) qlog::fail("ckpt", "ckpt_restore: buffer %d holds slot %d's (not slot %d's)", k, s, slot);
  int q;
  try {
    q = E->ckpt_load(slot, id);
  } catch (const KvFull&) {
    return -1;
  }
  for (int b = 0; b < E->ckpt_buffers(); b++) {  // the slot's buffers above q are void now: emptied
    const auto [s2, l2] = E->ckpt_at(b);
    if (s2 == slot && l2 > q) E->ckpt_drop(b, false);
  }
  SQ.erase(slot), IFS.last.erase(slot);
  return q;
}

int ckpt_share_if(int dst, int k) {
  try {
    const int q = E->ckpt_share(dst, buf_of(k));
    SQ.erase(dst), IFS.last.erase(dst);
    return q;
  } catch (const KvFull&) {
    return -1;
  }
}
}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  // Engine calls release the GIL (the server's HTTP thread keeps serving while a step runs — and answers 503 while
  // init loads the weights); arguments are converted before and the result after, with the GIL held. Only one thread
  // may drive the engine.
  using nogil = py::call_guard<py::gil_scoped_release>;
  m.def("init", &init, py::arg("model_dir"), py::arg("table"), py::arg("rank"), py::arg("head_ip"), py::arg("slots"),
        py::arg("ctx"), py::arg("max_rows"), py::arg("mtp") = false, py::arg("port") = 29611,
        py::arg("yarn_factor") = 1.5625, py::arg("yarn_ramp") = 262144, py::arg("checkpoints") = 0,
        py::arg("kv_pool") = false, nogil());
  m.def("step", &step, py::arg("ids"), py::arg("pos"), py::arg("slot"), py::arg("seq_start"), py::arg("all_logits") = true,
        py::arg("snap_row") = -1, py::arg("snaps") = std::vector<std::pair<int, int>>{}, nogil());
  m.def("mtp_step", &mtp_step, py::arg("ids"), py::arg("pos"), py::arg("slot"), py::arg("seq_start"), py::arg("src"),
        py::arg("from_target"), py::arg("all_logits") = false, nogil());
  m.def("verify", &verify, nogil());
  m.def("close", &close_engine, nogil());
  m.def("spec_begin", &spec_begin, py::arg("slot"), py::arg("pos"), py::arg("depth"), py::arg("temp"), py::arg("seed"),
        py::arg("row0"), py::arg("lrow"), py::arg("next_ids"), py::arg("top_k") = 0, py::arg("top_p") = 1.0,
        py::arg("min_p") = 0.0, py::arg("rep") = 1.0, py::arg("freq") = 0.0, py::arg("pres") = 0.0, nogil());
  m.def("spec_round", &spec_round, nogil());
  m.def("spec_first", &spec_first, py::arg("slot"), py::arg("pos"), py::arg("depth"), py::arg("temp"), py::arg("seed"),
        py::arg("lrow"), py::arg("top_k") = 0, py::arg("top_p") = 1.0, py::arg("min_p") = 0.0, py::arg("rep") = 1.0,
        py::arg("freq") = 0.0, py::arg("pres") = 0.0, nogil());
  m.def("pen_begin", [](int s, const std::vector<int>& prompt) { E->pen_begin(s, prompt); }, nogil());
  m.def("pen_add", [](int s, const std::vector<int>& toks) { E->pen_add(s, toks); }, nogil());
  m.def("spec_rest", [](int s, int src_row) { E->spec_rest(SQ.at(s), src_row); }, py::arg("slot"), py::arg("src_row") = 0,
        nogil());
  m.def("hold_hidden", [](int n) { E->hold_hidden(n); }, nogil());
  m.def("mtp_step_held", [](const std::vector<int>& ids, const std::vector<int>& pos, const std::vector<int>& slot,
                            const std::vector<int>& seq_start, const std::vector<int>& src) {
    const float* lg = E->mtp_step_held(ids, pos, slot, seq_start, src);
    auto out = torch::empty({int64_t(E->logit_rows_last()), q38::kVocab}, torch::dtype(torch::kFloat32).device(torch::kCUDA));
    CUDA_CHECK(cudaMemcpy(out.data_ptr(), lg, out.numel() * 4, cudaMemcpyDeviceToDevice));
    return out;
  }, nogil());
  // P168 copy round (Engine::spec_copy): the slot's next round verifies these tokens instead of its drafts
  m.def("spec_copy", [](int s, const std::vector<int>& copy) { return E->spec_copy(SQ.at(s), copy); }, py::arg("slot"),
        py::arg("copy"), nogil());
  m.def("spec_drafts", [](int s) { return SQ.at(s).drafts; });
  // depth of the slot's next round (verifies min(depth, pending drafts), leaves `depth` new drafts; SpecSeq in model.h)
  m.def("spec_depth", [](int s, int depth) { SQ.at(s).depth = depth; }, py::arg("slot"), py::arg("depth"));
  // replace the slot's next input token (the last emitted one, not yet through the target) — the server's thinking
  // budget / loop guard put </think> there; the pending drafts stay (valid proposals for the exact accept test)
  m.def("spec_last", [](int s, int tok) { SQ.at(s).last = tok; }, py::arg("slot"), py::arg("token"));
  m.def("commit", [](const std::vector<int>& n) { E->commit(n); }, nogil());
  // dropping a slot's media embeddings: the engine stream first finishes every call that may read them
  auto drop_media = [](int s) {
    if (MEDIA.count(s)) {
      CUDA_CHECK(cudaStreamSynchronize(E->stream()));
      MEDIA.erase(s);
    }
  };
  m.def("reset", [drop_media](int s) {
    drop_media(s);
    E->reset(s);
    if (IFS.on) SQ.erase(s), IFS.last.erase(s);  // iface 1: the speculative sequence goes too
  }, nogil());
  // images / videos (model.h): mRoPE positions [n·3] + delta; media positions (both ranks); embeddings (rank 0, kept
  // alive here until the slot's next set_media or reset)
  m.def("set_mrope", [](int s, const std::vector<int>& pos3, int delta) { E->set_mrope(s, pos3, delta); }, nogil());
  m.def("set_media", [drop_media](int s, const std::vector<int>& rows) { drop_media(s); E->set_media(s, rows); },
        nogil());
  m.def("media_src", [](int s, torch::Tensor emb) {
    TORCH_CHECK(emb.is_cuda() && emb.scalar_type() == torch::kBFloat16 && emb.dim() == 2 && emb.size(1) == q38::kHidden &&
                emb.is_contiguous(), "media embeddings: contiguous CUDA bf16 [K, 2560]");
    MEDIA[s] = emb;
    E->media_src(s, reinterpret_cast<const q38::bf16*>(emb.data_ptr()), int(emb.size(0)));
  });
  m.def("snapshot", [](int s) { E->snapshot(s); }, nogil());
  m.def("restore", [](int s) { return E->restore(s); }, nogil());
  // prefix checkpoints (model.h): buffers 0 … slots−1 the slots' own, then the pool (init's `checkpoints`)
  // (iface 1, after init(cfg): ckpt_save → bool, shared ids, ckpt_drop(id) — the others below)
  m.def("ckpt_save", [](int s, int id) -> py::object {
    if (IFS.on) {
      bool ok;
      {
        py::gil_scoped_release nogil;
        ok = ckpt_save_if(s, id);
      }
      return py::bool_(ok);
    }
    {
      py::gil_scoped_release nogil;
      E->ckpt_save(s, id);
    }
    return py::none();
  }, py::arg("slot"), py::arg("id"));
  m.def("ckpt_load", [](int s, int id) { return E->ckpt_load(s, id); }, py::arg("slot"), py::arg("id"), nogil());
  m.def("ckpt_share", [](int s, int id) { return IFS.on ? ckpt_share_if(s, id) : E->ckpt_share(s, id); }, py::arg("slot"),
        py::arg("id"), nogil());
  // keep: its pool chunks stay mapped for a checkpoint saved over them next (no stream sync / unmap / map)
  m.def("ckpt_drop", [](int id, bool keep) { IFS.on ? E->ckpt_drop(buf_of(id), false) : E->ckpt_drop(id, keep); },
        py::arg("id"), py::arg("keep") = false, nogil());
  m.def("ckpt_buffers", [] { return E->ckpt_buffers(); });
  m.def("ckpt_chunks", [] { return E->ckpt_chunks(); });
  // shared KV pool (init's kv_pool = true): take it (both ranks), then chunk accounting for admission.
  // iface 1: kv_pool_init(reserve_gib, max_gib, warm) — rank 0 also keeps cfg.extra rank0_gib; warm: nothing lazy here
  m.def("kv_pool_init", [](double reserve_gib, double b, py::object c) -> size_t {
    const double cc = IFS.on ? 0.0 : c.cast<double>();
    py::gil_scoped_release nogil;
    return IFS.on ? E->kv_pool_init(reserve_gib, IFS.rank0_gib, b) : E->kv_pool_init(reserve_gib, b, cc);
  });
  m.def("kv_free", [] { return E->kv_free(); });
  m.def("kv_total", [] { return E->kv_total(); });
  m.def("kv_held", [](int s) { return E->kv_held(s); });
  m.def("kv_need", [](int tokens) { return E->kv_need(tokens); });
  m.def("kv_sole", [](int s) { return E->kv_sole(s); });
  m.def("kv_full", [](int tokens) { return E->kv_full(tokens); });
  m.def("history", [](int s) { return E->history(s); });
  m.def("set_taps", [](bool on) { E->set_taps(on); });
  m.def("tap", &tap);
  m.def("set_prof", [](bool on) { E->set_prof(on); });
  m.def("patch", [](const std::string& name, bool on) { q38::patch::set(name, on); });
  m.def("patch_on", [](const std::string& name) { return q38::patch::on(name); });
  m.def("prof_report", [](bool reset) { return E->prof_report(reset); }, py::arg("reset") = true);
  m.def("spec_report", [](bool reset) { return E->spec_report(reset); }, py::arg("reset") = true);

  // ---- iface 1 (docs/iface.md): the calls whose arguments differ from the ones above, and the new ones ----------
  m.def("init", &init_if, py::arg("cfg"));
  m.def("fill", &fill_if, nogil());
  m.def("step", &step_if);
  m.def("run", &run_if);
  m.def("draft_init", &draft_init_if);
  m.def("spec_begin", &spec_begin_if);
  m.def("spec_round", &spec_round_if);
  m.def("spec_copy", &spec_copy_if);
  m.def("spec_draft", [](const std::vector<int>&) {});  // (every round and copy round leaves its drafts)
  m.def("spec_conf", [](int) { return std::vector<float>{}; });
  m.def("spec_verified", [] { return IFS.verified; });
  m.def("spec_stats", &spec_stats_if, py::arg("reset") = false);
  m.def("ckpt_on", [] { return IFS.ck > 0; });
  m.def("ckpt_init", [](int n) {
    if (n > IFS.ck) qlog::fail("ckpt", "ckpt_init(%d): %d buffers made at init (cfg.extra checkpoints)", n, IFS.ck);
    IFS.nck = n;
  });
  m.def("ckpt_restore", &ckpt_restore_if, nogil());
  m.def("ckpt_need", [](int) { return E->ckpt_chunks(); });
  m.def("ckpt_chunks", [](int k) { return E->ckpt_at(buf_of(k)).first >= 0 ? E->ckpt_chunks() : size_t(0); });
  m.def("ckpt_pos", [](int k) { return E->ckpt_at(buf_of(k)).second; });
  m.def("ckpt_slot", [](int k) { return E->ckpt_at(buf_of(k)).first; });
  m.def("kv_on", [] { return IFS.pool; });
  m.def("kv_shared", [](int q) { return E->kv_full(q); });
  m.def("kv_copies", [](int q) { return E->kv_copies(q); });
  m.def("mem_free", [] { return E->mem_free(); }, nogil());
  m.def("sync", [] { CUDA_CHECK(cudaStreamSynchronize(E->stream())); }, nogil());
  m.def("sync_mode", [](int) {});
  m.def("prof", [] { return E->prof_report(true); });
}
