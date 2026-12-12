// engine.cpp — the binding of the whole engine (model/model.h), iface 1 (docs/iface.md): one TP2 rank per process.
// Kind table (iface §1.3): every kind runs Engine::step (VERIFY: its verify) — its kernels pick by rows and give a row
// the same bits however a sequence's rows are split over steps. fill(PROMPT) also runs the MTP head over the chunk's
// rows (its caches; the last row's next token when given); step keeps each sequence's rows for spec_begin's head pass.
// The rounds: core/spec (Spec) with the engine's target (Engine::target: verify, commit, the MTP drafter, P019).
#include <torch/extension.h>

#include <map>
#include <memory>
#include <tuple>

#include "core/log.h"
#include "core/stage.h"
#include "model/model.h"
#include "model/patches.h"
#include "iface_bind.h"
#include "lp_bind.h"

using namespace q38;

namespace {
std::unique_ptr<Engine> E;
std::unique_ptr<Spec> g_spec;
SpecTarget g_tg;
std::map<int, SpecSeq> g_sq;      // per slot
std::vector<PenSeen> g_pen;       // per slot; cnt == nullptr until pen_begin
std::map<int, torch::Tensor> g_media;  // rank 0: media embeddings per slot (Engine::media_src keeps no reference)
struct Rows {
  int row0 = 0;
  std::vector<int> ids;
};
std::map<int, Rows> g_last;  // slot → its rows of the last step (spec_begin: the head over them)
double g_rank0_gib = 0;      // kv_pool_init: rank 0 keeps this much more (cfg.extra rank0_gib: the vision tower's)
int* g_ptok = nullptr;       // pen_begin / pen_add tokens
size_t g_ptok_cap = 0;
// the first draw's and the accept's keys (0.1.7's streams: a sequence's first token and copy rows (seed ^ first),
// the accept test (seed ^ acc), the drafts (seed))
constexpr uint64_t kSeedAcc = 0x9E3779B97F4A7C15ull, kSeedFirst = 0xD1B54A32D192ED03ull;

torch::Tensor rows_out(const float* lg, int R) {
  auto out = torch::empty({int64_t(R), kVocab}, torch::dtype(torch::kFloat32).device(torch::kCUDA));
  CUDA_CHECK(cudaMemcpyAsync(out.data_ptr(), lg, out.numel() * 4, cudaMemcpyDeviceToDevice, E->stream()));
  CUDA_CHECK(cudaStreamSynchronize(E->stream()));
  return out;
}
void spec_make() {
  g_spec = std::make_unique<Spec>(E->cfg().slots, E->cfg().logit_rows, E->cfg().ndraft, kVocab, E->stream());
  g_spec->xr_first = kSeedFirst, g_spec->xr_acc = kSeedAcc;
  E->spec = g_spec.get();
  g_tg = E->target();
  g_sq.clear();
}
Spec& spec() {
  if (!g_spec) spec_make();
  return *g_spec;
}
SpecSeq seq_of(int slot, double temp, int64_t seed, int top_k, double top_p, double min_p, double rep, double freq,
               double pres) {
  SpecSeq q;
  q.slot = slot, q.temp = float(temp), q.seed = uint64_t(seed), q.top_k = top_k, q.top_p = float(top_p);
  q.min_p = float(min_p), q.rep = float(rep), q.freq = float(freq), q.pres = float(pres);
  if (rep != 1.0 || freq != 0.0 || pres != 0.0) {
    if (!g_pen.at(slot).cnt) qlog::fail("spec", "slot %d: penalties without pen_begin", slot);
    q.pen = g_pen[slot];
  }
  return q;
}
std::vector<SpecSeq*> seqs_of(const std::vector<int>& slots) {
  std::vector<SpecSeq*> v;
  for (int s : slots) {
    auto it = g_sq.find(s);
    if (it == g_sq.end()) qlog::fail("spec", "slot %d has no speculative sequence (spec_begin)", s);
    v.push_back(&it->second);
  }
  return v;
}
void put_tokens(const std::vector<int>& t) {
  if (t.size() > g_ptok_cap) {
    if (g_ptok) CUDA_CHECK(cudaFree(g_ptok));
    g_ptok_cap = std::max<size_t>(t.size(), 4096);
    CUDA_CHECK(cudaMalloc(&g_ptok, g_ptok_cap * sizeof(int)));
  }
  if (!t.empty()) CUDA_CHECK(cudaMemcpyAsync(g_ptok, t.data(), t.size() * 4, cudaMemcpyHostToDevice, E->stream()));
}

py::dict init(const py::dict& cfg) {
  const ifb::Cfg k = ifb::read_cfg(cfg);
  if (k.world != 2) qlog::fail("init", "world %d: Qwen3.8-Flash-Next's engine runs on 2 ranks (server/model.py WORLDS)", k.world);
  if (k.draft && k.draft_kind != "mtp") qlog::fail("init", "drafter %s (this engine: mtp)", k.draft_kind.c_str());
  EngineCfg c;
  c.model_dir = k.model, c.table = k.table, c.rank = k.rank, c.head_ip = k.head_ip, c.port = k.port, c.slots = k.slots;
  c.ctx = int(k.ctx), c.max_rows = k.max_rows, c.logit_rows = k.logit_rows, c.mtp = k.draft;
  c.ndraft = k.draft ? k.draft_n : 4;
  c.yarn_factor = std::stod(k.get("yarn_factor", "1.5625")), c.yarn_ramp = std::stoi(k.get("yarn_ramp", "262144"));
  c.kv_pool = k.pool;
  // the loop adapter (server/model.py init_extra; docs/loop.md): its file in the container ("" = off), the passes
  c.loop_adapter = k.get("loop_adapter", "");
  c.loop_passes = std::stoi(k.get("loop_passes", "1"));
  g_rank0_gib = std::stod(k.get("rank0_gib", "0"));
  {
    py::gil_scoped_release nogil;
    E = std::make_unique<Engine>(c);
    g_pen.assign(k.slots, PenSeen{nullptr, nullptr, nullptr});
  }
  py::dict f = ifb::facts(k.world, kVocab, kGdnRecRows, c.mtp ? c.ndraft : 0);
  // docs/loop.md §memory: what the loop adds on this rank (passes 1 and zeros when off)
  const Engine::LoopFacts lf = E->loop_facts();
  f["loop_passes"] = lf.passes;
  f["loop_token_bytes"] = lf.token_bytes;
  f["loop_slot_bytes"] = lf.slot_bytes;
  f["loop_ckpt_bytes"] = lf.ckpt_bytes;
  f["loop_gib"] = lf.gib;
  return f;
}

// gate taps (docs/loop.md §taps): {stage: CUDA uint8 [instances][n][bytes a row]} of the last step
py::dict taps() {
  py::dict d;
  if (!E->ntaps()) return d;
  CUDA_CHECK(cudaStreamSynchronize(E->stream()));
  const int n = E->ntaps();
  const auto& st = E->tap_list();
  for (size_t i = 0; i < st.size(); i++) {
    auto t = torch::empty({st[i].inst, n, st[i].width}, torch::dtype(torch::kUInt8).device(torch::kCUDA));
    CUDA_CHECK(cudaMemcpy(t.data_ptr(), E->tap(int(i)), t.numel(), cudaMemcpyDeviceToDevice));
    d[py::str(st[i].name)] = t;
  }
  return d;
}

void close_engine() {
  if (!E) return;
  CUDA_CHECK(cudaDeviceSynchronize());
  g_sq.clear(), g_last.clear(), g_media.clear();
  g_spec.reset();
  for (auto& p : g_pen)
    if (p.cnt) cudaFree(p.cnt), cudaFree(p.ids), cudaFree(p.n);
  g_pen.clear();
  if (g_ptok) cudaFree(g_ptok), g_ptok = nullptr, g_ptok_cap = 0;
  E.reset();
}

void keep_rows(const std::vector<int>& ids, const std::vector<int>& slot, const std::vector<int>& ss) {
  for (size_t b = 0; b < slot.size(); b++)
    g_last[slot[b]] = Rows{ss[b], std::vector<int>(ids.begin() + ss[b], ids.begin() + ss[b + 1])};
}

void fill(int kind, const std::vector<int>& ids, const std::vector<int>& pos, const std::vector<int>& slot,
          const std::vector<int>& ss, const std::vector<int>& nxt) {
  ifb::check_kind(kind, ifb::kFillKinds, "fill");
  E->step(ids, pos, slot, ss, false);
  if (E->cfg().mtp && kind == kPrompt && slot.size() == 1) {  // the head over the chunk's rows: row j gets token j + 1
    std::vector<int> h(ids.begin() + 1, ids.end());           // (the last row's only with the next token given)
    h.insert(h.end(), nxt.begin(), nxt.end());
    if (!h.empty()) E->feed(slot[0], pos[0], h);
  }
  g_last.erase(slot[0]);
}

torch::Tensor step(int kind, const std::vector<int>& ids, const std::vector<int>& pos, const std::vector<int>& slot,
                   const std::vector<int>& ss, bool all_logits, const std::vector<int>& rows) {
  ifb::check_kind(kind, ifb::kStepKinds, "step");
  torch::Tensor out;
  {
    py::gil_scoped_release nogil;
    const float* lg = E->step(ids, pos, slot, ss, all_logits || !rows.empty(), kind == kVerify);
    keep_rows(ids, slot, ss);
    out = rows_out(lg, E->logit_rows_last());
  }
  if (!rows.empty() && !all_logits)
    out = out.index_select(0, torch::tensor(std::vector<int64_t>(rows.begin(), rows.end()), torch::kLong).to(out.device()));
  return out;
}

// a step + the draw of each sequence's last row (plain decoding): the first draw of core/spec (penalties, temperature,
// min_p, top-k, top-p; key (seed ^ first, ctr)); DECODE rows count as generated tokens
std::vector<int> run(int kind, const std::vector<int>& ids, const std::vector<int>& pos, const std::vector<int>& slot,
                     const std::vector<int>& ss, const std::vector<double>& temp, const std::vector<int>& top_k,
                     const std::vector<double>& top_p, const std::vector<double>& min_p, const std::vector<int64_t>& seed,
                     const std::vector<int64_t>& ctr, const std::vector<double>& rep, const std::vector<double>& freq,
                     const std::vector<double>& pres) {
  ifb::check_kind(kind, ifb::kRunKinds, "run");
  const int B = int(slot.size());
  std::vector<SpecSeq> q;
  for (int b = 0; b < B; b++) {
    q.push_back(seq_of(slot[b], temp[b], seed[b], top_k[b], top_p[b], min_p[b], rep[b], freq[b], pres[b]));
    q.back().pos = int(ctr[b]);
  }
  py::gil_scoped_release nogil;
  for (int b = 0; b < B; b++)
    if (kind == kDecode && q[b].penal()) {
      put_tokens({ids[ss[b + 1] - 1]});
      const PenSeq one{q[b].pen, 1.f, 0.f, 0.f};
      const int ts[2] = {0, 1};
      PenSeq* dq = nullptr;
      int* dt = nullptr;
      CUDA_CHECK(cudaMalloc(&dq, sizeof one));
      CUDA_CHECK(cudaMalloc(&dt, sizeof ts));
      CUDA_CHECK(cudaMemcpyAsync(dq, &one, sizeof one, cudaMemcpyHostToDevice, E->stream()));
      CUDA_CHECK(cudaMemcpyAsync(dt, ts, sizeof ts, cudaMemcpyHostToDevice, E->stream()));
      penalty_add(dq, 1, g_ptok, dt, nullptr, nullptr, kVocab, E->stream());
      CUDA_CHECK(cudaStreamSynchronize(E->stream()));
      cudaFree(dq), cudaFree(dt);
    }
  float* lg = const_cast<float*>(E->step(ids, pos, slot, ss, false));
  keep_rows(ids, slot, ss);
  std::vector<int> out(B);
  for (int b = 0; b < B; b++) out[b] = spec().first(q[b], lg + size_t(b) * kVocab);
  return out;
}

void pen_begin(int slot, const std::vector<int>& prompt) {
  auto& p = g_pen.at(slot);
  cudaStream_t s = E->stream();
  if (!p.cnt) {
    CUDA_CHECK(cudaMalloc(&p.cnt, kVocab * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&p.ids, kVocab * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&p.n, sizeof(int)));
  }
  penalty_reset(p, kVocab, s);
  put_tokens(prompt);
  if (!prompt.empty()) penalty_prompt(p, g_ptok, int(prompt.size()), kVocab, s);
  CUDA_CHECK(cudaStreamSynchronize(s));
}
void pen_add(int slot, const std::vector<int>& toks) {
  auto& p = g_pen.at(slot);
  if (!p.cnt || toks.empty()) return;
  cudaStream_t s = E->stream();
  put_tokens(toks);
  const PenSeq one{p, 1.f, 0.f, 0.f};
  const int ts[2] = {0, int(toks.size())};
  PenSeq* dq = nullptr;
  int* dt = nullptr;
  CUDA_CHECK(cudaMalloc(&dq, sizeof one));
  CUDA_CHECK(cudaMalloc(&dt, sizeof ts));
  CUDA_CHECK(cudaMemcpyAsync(dq, &one, sizeof one, cudaMemcpyHostToDevice, s));
  CUDA_CHECK(cudaMemcpyAsync(dt, ts, sizeof ts, cudaMemcpyHostToDevice, s));
  penalty_add(dq, 1, g_ptok, dt, nullptr, nullptr, kVocab, s);
  CUDA_CHECK(cudaStreamSynchronize(s));
  cudaFree(dq), cudaFree(dt);
}

py::dict draft_init(const std::string& kind, const py::dict& args) {
  if (!E->cfg().mtp) qlog::fail("spec", "draft_init: the MTP head was not made (init cfg.draft)");
  if (kind != "mtp") qlog::fail("spec", "draft_init %s (this engine: mtp)", kind.c_str());
  if (args.contains("depth") && args["depth"].cast<int>() != E->cfg().ndraft)
    qlog::fail("spec", "draft_init: %d drafts, init's cfg.draft %d", args["depth"].cast<int>(), E->cfg().ndraft);
  {
    py::gil_scoped_release nogil;
    spec_make();
  }
  py::dict f;
  f["drafts"] = E->cfg().ndraft;
  return f;
}

int spec_begin(int slot, double temp, int64_t seed, int lrow, int top_k, double top_p, double min_p, double rep,
               double freq, double pres, bool draft) {
  auto it = g_last.find(slot);
  if (it == g_last.end()) qlog::fail("spec", "spec_begin: slot %d ran no step", slot);
  if (lrow < 0 || lrow >= E->logit_rows_last()) qlog::fail("spec", "logit row %d of %d", lrow, E->logit_rows_last());
  Spec& sp = spec();
  SpecSeq& q = g_sq[slot] = seq_of(slot, temp, seed, top_k, top_p, min_p, rep, freq, pres);
  q.pos = int(E->history(slot));
  const Rows r = it->second;
  py::gil_scoped_release nogil;
  const int tok = sp.first(q, const_cast<float*>(E->step_logits()) + size_t(lrow) * kVocab);
  q.src_ok = true;
  if (draft && E->cfg().mtp) E->draft_first(q, r.row0, std::vector<int>(r.ids.begin() + 1, r.ids.end()));
  return tok;
}

std::vector<std::vector<int>> spec_round(const std::vector<int>& slots, bool draft_next, const std::vector<int>& caps) {
  auto v = seqs_of(slots);
  for (size_t i = 0; i < v.size(); i++) v[i]->cap = caps.empty() ? 0 : caps.at(i);
  Spec& sp = spec();
  py::gil_scoped_release nogil;
  return sp.round(g_tg, v, draft_next, false, 0.f);
}

std::vector<int> spec_copy(int slot, const std::vector<int>& copy, int cap, int follow, bool draft_next) {
  auto v = seqs_of({slot});
  v[0]->cap = cap;
  // ≤ kGdnRecRows − 1 copied rows, below the cap, the verify rows inside the window
  int k = std::min<int>(int(copy.size()), kGdnRecRows - 1);
  if (cap > 0) k = std::min(k, cap - 1);
  k = std::max(0, std::min(k, E->cfg().ctx - 2 - v[0]->pos));
  const std::vector<int> c(copy.begin(), copy.begin() + k);
  Spec& sp = spec();
  py::gil_scoped_release nogil;
  if (c.empty()) return sp.round(g_tg, v, draft_next, false, 0.f)[0];
  return sp.copy(g_tg, *v[0], c, follow, draft_next);
}

std::map<std::string, double> spec_stats(bool reset) {
  if (!g_spec) return {};
  const SpecStats s = g_spec->stats;
  if (reset) g_spec->stats = SpecStats{};
  return {{"ms_verify", s.ms_verify}, {"ms_accept", s.ms_accept}, {"ms_commit", s.ms_commit}, {"ms_draft", s.ms_draft},
          {"rounds", double(s.rounds)}, {"seqs", double(s.seqs)}, {"rows", double(s.rows)},
          {"verified", double(s.verified)}, {"accepted", double(s.accepted)}, {"emitted", double(s.emitted)}};
}

std::vector<std::tuple<std::string, int, double, long>> prof() {
  std::vector<std::tuple<std::string, int, double, long>> out;
  for (auto& p : prof_take()) out.emplace_back(p.what, p.line, p.ms, p.n);
  return out;
}

void drop_media(int s) {  // the engine stream first finishes every call that may read them
  if (!g_media.count(s)) return;
  CUDA_CHECK(cudaStreamSynchronize(E->stream()));
  g_media.erase(s);
}
}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  // Engine calls release the GIL (the server's HTTP thread keeps serving while a step runs); arguments are converted
  // before and the result after, with the GIL held. One thread drives the engine.
  using nogil = py::call_guard<py::gil_scoped_release>;
  m.def("init", &init, py::arg("cfg"));
  m.def("close", &close_engine, nogil());
  m.def("fill", &fill, py::arg("kind"), py::arg("ids"), py::arg("pos"), py::arg("slot"), py::arg("seq_start"),
        py::arg("next") = std::vector<int>{}, nogil());
  m.def("step", &step, py::arg("kind"), py::arg("ids"), py::arg("pos"), py::arg("slot"), py::arg("seq_start"),
        py::arg("all_logits"), py::arg("rows") = std::vector<int>{});
  m.def("run", &run);
  m.def("verify", [](const std::vector<int>& ids, const std::vector<int>& pos, const std::vector<int>& slot,
                     const std::vector<int>& ss) { return rows_out(E->step(ids, pos, slot, ss, true, true), E->logit_rows_last()); },
        nogil());
  m.def("commit", [](const std::vector<int>& slots, const std::vector<int>& keep) { E->commit(slots, keep); }, nogil());
  m.def("reset", [](int s) {
    drop_media(s);
    E->reset(s);
    g_sq.erase(s), g_last.erase(s);
  }, nogil());
  m.def("pen_begin", &pen_begin, nogil());
  m.def("pen_add", &pen_add, nogil());
  // *opt* prompt_lp(row0, targets, top) → (lp, rank, ids, lps): prompt log-probabilities (model/lp.cc)
  PLUS_NS::lpb::def(m, [](int row0, const std::vector<int>& t, int top) { return E->prompt_lp(row0, t, top); });
  m.def("draft_init", &draft_init);
  m.def("spec_begin", &spec_begin, py::arg("slot"), py::arg("temp"), py::arg("seed"), py::arg("lrow") = 0,
        py::arg("top_k") = 0, py::arg("top_p") = 1.0, py::arg("min_p") = 0.0, py::arg("rep") = 1.0,
        py::arg("freq") = 0.0, py::arg("pres") = 0.0, py::arg("draft") = true);
  m.def("spec_round", &spec_round, py::arg("slots"), py::arg("draft_next") = true, py::arg("caps") = std::vector<int>{});
  m.def("spec_copy", &spec_copy, py::arg("slot"), py::arg("copy"), py::arg("cap") = 0, py::arg("follow") = -1,
        py::arg("draft_next") = true);
  m.def("spec_draft", [](const std::vector<int>& slots) {
    auto v = seqs_of(slots);
    py::gil_scoped_release nogil;
    g_tg.draft(v);
  });
  // the server put `tok` in place of the slot's last token (a thinking budget, a loop guard): the pending drafts stay
  // (proposals for the exact accept test, verified with the q they were drawn from)
  m.def("spec_last", [](int s, int tok) { g_sq.at(s).last = tok; }, py::arg("slot"), py::arg("token"));
  m.def("spec_drafts", [](int s) { return g_sq.at(s).drafts; });
  m.def("spec_conf", [](int s) { return g_sq.at(s).conf; });  // (the MTP has no confidence head: empty)
  m.def("spec_verified", [] { return g_spec ? g_spec->verified : std::vector<int>{}; });
  m.def("spec_stats", &spec_stats, py::arg("reset") = false);
  m.def("spec_pos", [](int s) { return g_sq.at(s).pos; });
  m.def("ckpt_on", [] { return E->ckpt_on(); });
  m.def("ckpt_init", [](int n) { E->ckpt_init(n); }, nogil());
  m.def("ckpt_save", [](int s, int id) { return E->ckpt_save(s, id); }, nogil());
  m.def("ckpt_restore", [](int s, int id) {
    const long q = E->ckpt_restore(s, id);
    if (q >= 0) g_sq.erase(s), g_last.erase(s);
    return q;
  }, nogil());
  m.def("ckpt_share", [](int d, int id) {
    g_sq.erase(d), g_last.erase(d);
    return E->ckpt_share(d, id);
  }, nogil());
  m.def("ckpt_drop", [](int id) { E->ckpt_drop(id); }, nogil());
  m.def("ckpt_need", [](long q) { return E->ckpt_need(q); });
  m.def("ckpt_chunks", [](int id) { return E->ckpt_chunks(id); });
  m.def("ckpt_pos", [](int id) { return E->ckpt_pos(id); });
  m.def("ckpt_slot", [](int id) { return E->ckpt_slot(id); });
  // the server's call: kv_pool_init(memory_free_gib, kv_pool_gib, warm) — rank 0 also keeps cfg.extra rank0_gib (the
  // vision tower's); warm: nothing lazy here
  m.def("kv_pool_init", [](double reserve, double max_gib, bool) {
    return E->kv_pool_init(reserve, g_rank0_gib, max_gib);
  }, py::arg("reserve_gib"), py::arg("max_gib") = 0.0, py::arg("warm") = false, nogil());
  m.def("kv_on", [] { return E->kv_on(); });
  m.def("kv_free", [] { return E->kv_free(); });
  m.def("kv_total", [] { return E->kv_total(); });
  m.def("kv_need", [](long t) { return E->kv_need(t); });
  m.def("kv_held", [](int s) { return E->kv_held(s); });
  m.def("kv_sole", [](int s) { return E->kv_sole(s); });
  m.def("kv_shared", [](long q) { return E->kv_shared(q); });
  m.def("kv_copies", [](long q) { return E->kv_copies(q); });
  m.def("mem_free", [] { return E->mem_free(); }, nogil());
  m.def("history", [](int s) { return E->history(s); });
  m.def("set_history", [](int s, long n) { E->set_history(s, n); }, nogil());
  m.def("table", [] { return E->table(); });
  m.def("set_taps", [](const std::vector<int>& rows) { E->set_taps(rows); }, py::call_guard<py::gil_scoped_release>());
  m.def("taps", &taps);
  m.def("patch", [](const std::string& name, bool on) { patch::set(name, on); });
  m.def("patch_on", [](const std::string& name) { return patch::on(name); });
  m.def("sync", [] { CUDA_CHECK(cudaStreamSynchronize(E->stream())); }, nogil());
  m.def("sync_mode", [](int x) { set_sync_mode(x); });
  m.def("prof", &prof);
  // images / videos (model.h): mRoPE positions [n·3] + delta; media positions (both ranks); embeddings (rank 0, kept
  // alive here until the slot's next set_media or reset)
  m.def("set_mrope", [](int s, const std::vector<int>& pos3, int delta) { E->set_mrope(s, pos3, delta); }, nogil());
  m.def("set_media", [](int s, const std::vector<int>& rows) {
    drop_media(s);
    E->set_media(s, rows);
  }, nogil());
  m.def("media_src", [](int s, torch::Tensor emb) {
    TORCH_CHECK(emb.is_cuda() && emb.scalar_type() == torch::kBFloat16 && emb.dim() == 2 && emb.size(1) == kHidden &&
                emb.is_contiguous(), "media embeddings: contiguous CUDA bf16 [K, 2560]");
    g_media[s] = emb;
    E->media_src(s, reinterpret_cast<const bf16*>(emb.data_ptr()), int(emb.size(0)));
  });
}
