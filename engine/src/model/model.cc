// model.cc — the Qwen3.8-Flash-Next engine on this rank (contract: model.h): weights, caches (core/cache), the op
// table (core/program: the eager plan is the forward), the step's inputs and scheduling, the speculative target.
//
// The op table, per layer in the reference's order (vllm/models/qwen4_exp; every kernel row-wise and deterministic):
//   pre     embed (vocab half + media rows; all-reduce) → hc.expand (4 streams)
//   layer   [layer 1: ple.hc (X ← combine(X, bo)), ple.lookup (all-reduce), ple.apply (dilated conv window)]
//           attn.hc (pending block output into X, mix → u) → GDN: proj (qkvz, ba) · core (recurrent state; verify:
//           records) · out | QSA: proj (qkv ‖ indexer) · core (K‖V and indexer keys, top-512 selection, attention) · o
//           → all-reduce → mlp.hc (X ← combine, mix → v) → moe (routed + shared experts) → all-reduce
//   post    final.hc (X materialised: the drafter's hidden, y) → head (lm_head of the logit rows, fp32; the round's
//           penalties; P019 candidates) — the logits gather follows outside the step graph (any transport)
// Scheduling (each a patch over the eager plan, the same bits): P201 step_graph (decode path ≤ 128 rows, all logits or
// one row a sequence, no media rows: a CUDA graph per shape, P383 graph_split parts cut before Q38_GRAPH_SPLIT layers,
// default 2); P260 pf_lanes (one sequence, ≥ 2048 rows: two lanes, each lane's collectives under the other's compute —
// P075 ar_lanes tickets; the MoE one call over the chunk up to 8192 rows, lane by lane above). Chunks over 8192 rows
// without lanes run every call in two halves (a sequence's rows give the same bits however they are split over calls).
#include "model/model_impl.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "core/stage.h"
#include "kernels/misc/p380_pdl.cuh"
#include "model/patches.h"

namespace q38 {

namespace {
double mem_available_gib() {
  FILE* f = std::fopen("/proc/meminfo", "r");
  if (!f) qlog::fail("kv pool", "cannot read /proc/meminfo");
  char k[64], u[8];
  long v = -1, x;
  while (std::fscanf(f, "%63s %ld %7s", k, &x, u) == 3)
    if (!std::strcmp(k, "MemAvailable:")) v = x;
  std::fclose(f);
  if (v < 0) qlog::fail("kv pool", "no MemAvailable in /proc/meminfo");
  return v / 1048576.0;
}
// [rank 0's v, rank 1's v]: a 4-byte all-gather on s (both ranks call it)
std::vector<double> both_ranks(Comm& c, float v, cudaStream_t s) {
  float* d = nullptr;  // (no legacy-stream memset: every byte is written on s before it is read)
  CUDA_CHECK(cudaMalloc(&d, 3 * sizeof(float)));
  CUDA_CHECK(cudaMemcpyAsync(d + 2, &v, 4, cudaMemcpyHostToDevice, s));
  c.all_gather_f32(d + 2, d, 1, s);
  float h[2];
  CUDA_CHECK(cudaMemcpyAsync(h, d, 8, cudaMemcpyDeviceToHost, s));
  CUDA_CHECK(cudaStreamSynchronize(s));
  CUDA_CHECK(cudaFree(d));
  return {double(h[0]), double(h[1])};
}
constexpr long kSlack = 64;  // positions mapped past a reservation (kernels read a tile past a row's own position)
POp op(std::string n, std::vector<int> rd, std::vector<int> wr, Rows rows) {
  POp o;
  o.name = std::move(n), o.reads = std::move(rd), o.writes = std::move(wr), o.rows = rows;
  return o;
}
}  // namespace

Engine::Engine(const EngineCfg& c) : c_(c) {
  const auto t0 = std::chrono::steady_clock::now();
  if (c_.ctx > kQsaMaxPos)
    qlog::fail("engine", "ctx %d > %d: the QSA layers serve positions below %d (kernels/qsa/qsa.h kQsaMaxPos)", c_.ctx,
               kQsaMaxPos, kQsaMaxPos);
  if (c_.ndraft < 1 || c_.ndraft + 1 > kGdnRecRows) qlog::fail("engine", "drafts %d (1 … %d)", c_.ndraft, kGdnRecRows - 1);
  c_.logit_rows = std::max(c_.logit_rows, c_.slots);
  {  // compute one priority step below the highest (the comm stream's) and above the default (the vision tower's)
    int lo = 0, hi = 0;
    CUDA_CHECK(cudaDeviceGetStreamPriorityRange(&lo, &hi));
    CUDA_CHECK(cudaStreamCreateWithPriority(&s_, cudaStreamNonBlocking, hi < lo ? hi + 1 : lo));
  }
  w_ = std::make_unique<Weights>(c_.model_dir, c_.table, c_.rank);
  // NCCL, and P001's RDMA transport (one call takes an 8192-row all-reduce: P079's staging)
  comm_ = std::make_unique<Comm>(c_.rank, c_.head_ip, c_.port, size_t(kCall) * kHidden);
  pc_ = std::make_unique<CommP>(*comm_);
  const Weights& W = *w_;
  qsa_rope_set(QsaRope{c_.yarn_factor, kQsaOrigPos, c_.yarn_ramp, c_.ctx});  // RoPE table of every QSA layer + MTP head
  {  // embedding half (vocab rows of this rank)
    auto b = W.slice(kP + "embed_tokens.weight");
    embed_ = dalloc<bf16>(b.size() / 2);
    CUDA_CHECK(cudaMemcpy(embed_, b.data(), b.size(), cudaMemcpyHostToDevice));
  }
  for (int i = 0; i < kLayers; i++) {
    auto l = std::make_unique<Layer>();
    const std::string lp = kP + "layers." + std::to_string(i) + ".";
    l->qsa = is_qsa_layer(i);
    l->ahc = hc_upload(W, lp + "attn_hyper_connection", true);
    l->mhc = hc_upload(W, lp + "mlp_hyper_connection", true);
    if (l->qsa) {
      l->qi = i / 4;
      l->q = qsa_upload(W, i);
      const std::string a = lp + "self_attn.";
      l->q.qkv = lin_upload(W, {a + "q_proj.weight", a + "k_proj.weight", a + "v_proj.weight", a + "indexer.index_qk_proj.weight"});
      l->q.o = lin_upload(W, {a + "o_proj.weight"});
    } else {
      l->gi = i - (i + 1) / 4;
      l->gdn = gdn_upload(W, i);
      const std::string a = lp + "linear_attn.";
      l->gdn.qkvz = lin_upload(W, {a + "in_proj_qkv.weight", a + "in_proj_z.weight"});
      l->gdn.ba = lin_upload(W, {a + "in_proj_b.weight", a + "in_proj_a.weight"});
      l->gdn.out = lin_upload(W, {a + "out_proj.weight"});
    }
    l->moe = moe_upload(W, i);
    L_.push_back(std::move(l));
  }
  qsa_reserve(std::min(c_.max_rows, kCall));  // QSA workspace (one per process) before any graph capture
  final_ = hc_upload(W, kP + "hyper_connection_mixer", false);
  ple_ = ple_upload(W, c_.rank);
  lm_ = lin_upload(W, {"lm_head.weight"}, kPack12Both);  // + P013 12-bit copy (decode passes, patch lin_pack12; same bits)

  // ---- caches: QSA rows per position (layer 12: the drafter's), the GDN state + verify records, the PLE window
  if (c_.kv_pool && patch::on(patch::kv_pool)) pool_ = std::make_unique<KvPool>(1);
  cache_ = std::make_unique<Caches>(c_.slots, c_.ctx, kSlack, pool_.get(), c_.rank);
  const int nq = kQsaLayers + (c_.mtp ? 1 : 0);
  k_kv_ = cache_->pos_kind("qsa.kv", 1024, nq);         // K(256) ‖ V(256) of this rank's kv head
  k_ikr_ = cache_->pos_kind("qsa.ik", 256, nq);         // raw indexer keys
  k_ikc_ = cache_->pos_kind("qsa.ikc", 256, nq, 4);     // compressed indexer keys, one per 4 positions
  // GDN records: two parities of kGdnRecRows rows (gdn_rec_at carves one parity's arrays from its first row)
  k_gdn_ = cache_->state_kind("gdn", kGdnSB + kGdnConvB, kGdnLayers, 0, gdn_rec_bytes() / kGdnRecRows, 2 * kGdnRecRows);
  // PLE window; records: the window before a verify (rows 0 … 8) and the verify's conv inputs (rows 9 …)
  k_ple_ = cache_->state_kind("ple", kPleWin * kPleRow, 1, 0, kPleRow, kPleWin + kGdnRecRows);
  if (pool_) {  // the slots' whole contexts when they fit (tests), else a warm-up's room — the same on both ranks
    const auto f = both_ranks(*comm_, float(mem_available_gib()), s_);
    size_t want = cache_->need(c_.ctx) * c_.slots + 64;
    if (double(want) * 2 / 1024 > std::min(f[0], f[1]) - 20.0)
      want = cache_->need(std::min<long>(c_.ctx, c_.max_rows + 2L * c_.logit_rows + 128)) * c_.slots + 64;
    if (!pool_->resize(want)) qlog::fail("kv pool", "%zu chunks", want);
  }
  cache_->ready(s_);
  cache_->flush = [this](const std::vector<int>& sl, cudaStream_t) { flush_gdn(sl); };
  {  // the kernels' cache structs [layer][slot] (fixed addresses: the VMM ranges never move)
    const int S = c_.slots;
    std::vector<QsaCache> qc(size_t(nq) * S);
    for (int l = 0; l < nq; l++)
      for (int s = 0; s < S; s++) {
        QsaCache& q = qc[size_t(l) * S + s];
        q.kv = reinterpret_cast<bf16*>(cache_->pos(k_kv_, l).at(s, 0));
        q.ik_raw = reinterpret_cast<bf16*>(cache_->pos(k_ikr_, l).at(s, 0));
        q.ik_comp = reinterpret_cast<bf16*>(cache_->pos(k_ikc_, l).at(s, 0));
        q.cap = c_.ctx;
      }
    std::vector<GdnState> st(size_t(kGdnLayers) * S);
    std::vector<GdnRec> rc(size_t(kGdnLayers) * S * 2);
    for (int l = 0; l < kGdnLayers; l++) {
      const StateView v = cache_->state(k_gdn_, l);
      const RecView r = cache_->rec(k_gdn_, l);
      for (int s = 0; s < S; s++) {
        uint8_t* p = v.page(s, 0);
        st[size_t(l) * S + s] = GdnState{reinterpret_cast<float*>(p), reinterpret_cast<bf16*>(p + kGdnSB)};
        for (int q = 0; q < 2; q++) rc[(size_t(l) * S + s) * 2 + q] = gdn_rec_at(r.at(s, q * kGdnRecRows));
      }
    }
    d_qc_ = dalloc<QsaCache>(qc.size()), d_gst_ = dalloc<GdnState>(st.size()), d_rec_ = dalloc<GdnRec>(rc.size());
    CUDA_CHECK(cudaMemcpy(d_qc_, qc.data(), qc.size() * sizeof(QsaCache), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_gst_, st.data(), st.size() * sizeof(GdnState), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_rec_, rc.data(), rc.size() * sizeof(GdnRec), cudaMemcpyHostToDevice));
    par_.assign(S, 0);
  }
  hist_.resize(c_.slots);
  mr_.resize(c_.slots), mrows_.resize(c_.slots), mdelta_.assign(c_.slots, 0), memb_.assign(c_.slots, nullptr);

  // ---- activations [max_rows, …] and the step's inputs
  const size_t R = c_.max_rows, LR = c_.logit_rows, S = c_.slots, D = std::min<size_t>(kGraphRows, R);
  X_ = dalloc<bf16>(R * kX), bo_ = dalloc<bf16>(R * kHidden), inj_a_ = dalloc<bf16>(R * 4), inj_m_ = dalloc<bf16>(R * 4);
  u_ = dalloc<bf16>(R * kHidden), v_ = dalloc<bf16>(R * kHidden);
  t0_ = dalloc<bf16>(R * 8192), t1_ = dalloc<bf16>(R * 64), t2_ = dalloc<bf16>(R * 3072);  // qkvz / qkv · ba · core
  part_ = dalloc<bf16>(R * kHidden), E_ = dalloc<bf16>(R * kHidden), y_ = dalloc<bf16>(R * kHidden);
  ylast_ = dalloc<bf16>(LR * kHidden);
  lg_half_ = dalloc<float>(LR * kVocabHalf * 2);  // [2][R][124160] after the gather
  lg_ = dalloc<float>(LR * kVocab);
  cand_send_ = dalloc<SparseCand>(LR * kSparseRec), cand_recv_ = dalloc<SparseCand>(2 * LR * kSparseRec);
  si_.init({D * 4, D * 4, D * 8, (S + 1) * 4, D * 24, S * 4, S * sizeof(void*), size_t(kLayers) * 3 * S * sizeof(void*),
            R * 4, R * 4, R * 8, R * 24, R * 4, R * sizeof(void*), 16 * 4});
  d_npend_ = reinterpret_cast<int*>(si_.at(5));
  d_pc_ = reinterpret_cast<bf16**>(si_.at(6));
  d_ptr_ = reinterpret_cast<void**>(si_.at(7));
  d_seq_ = reinterpret_cast<int*>(si_.at(3));
  d_mrow_ = reinterpret_cast<int*>(si_.at(12));
  d_msrc_ = reinterpret_cast<const bf16**>(si_.at(13));
  d_lseq_ = reinterpret_cast<int*>(si_.at(14));
  d_fst_ = dalloc<GdnState*>(size_t(kGdnLayers) * S), d_frec_ = dalloc<GdnRec*>(size_t(kGdnLayers) * S);
  d_fn_ = dalloc<int>(S);
  if (c_.mtp) mtp_upload();
  build_program();
  prog_.init(pc_.get(), s_, {});
  cache_->streams({s_});
  CUDA_CHECK(cudaDeviceSynchronize());
  w_->drop_cache();  // readahead left shard pages behind
  size_t fr, tot;
  CUDA_CHECK(cudaMemGetInfo(&fr, &tot));
  const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  qlog::ok("engine", "rank%d · weights and state loaded%s · %d slots × %dK · %.0f s · GPU free %.1f GiB · patches %s",
           c_.rank, c_.mtp ? " (with MTP head)" : "", c_.slots, c_.ctx / 1024, sec, fr / 1073741824.0,
           patch::active().c_str());
}

Engine::~Engine() {
  cudaDeviceSynchronize();
  graphs_.clear();
  if (mtp_) mtp_->graphs.clear(), mtp_->si.destroy();
  prog_.destroy();
  si_.destroy();
  cache_.reset();
  pool_.reset();
  pc_.reset();
  comm_.reset();  // (device memory goes with the process)
  if (s_) cudaStreamDestroy(s_);
}

// ---- the op table -------------------------------------------------------------------------------------------------
// A call covers rows [r0, r0 + n) of the step: the step's sequence views, a lane's (one sequence, lane k's rows), or —
// an eager step over more than kCall rows (one sequence) — each half's in turn.
struct Engine::View {
  int r0, n;
  const int* seq;
  int B, maxp;
};
template <class F>
void Engine::calls(const PCtx& c, F f) {
  if (c.lane >= 0) return f(View{c.r0, c.n, d_lseq_ + 2 * c.lane, 1, lmax_.at(c.lane)});
  if (c.n <= kCall) return f(View{c.r0, c.n, d_seq_, B_, maxp_});
  for (int k = 0; k < 2; k++) f(View{lanes_.off(k), lanes_.rows(k), d_lseq_ + 2 * k, 1, lmax_.at(k)});
}

void Engine::build_program() {
  Program& p = prog_;
  const long H2 = kHidden * 2;
  const int bX = p.buf("X", X_, kX * 2), bBO = p.buf("bo", bo_, H2), bIA = p.buf("inj_a", inj_a_, 8);
  const int bIM = p.buf("inj_m", inj_m_, 8), bU = p.buf("u", u_, H2), bV = p.buf("v", v_, H2);
  const int bT0 = p.buf("t0", t0_, 8192 * 2), bT1 = p.buf("t1", t1_, 48 * 2), bT2 = p.buf("t2", t2_, 3072 * 2);
  const int bP = p.buf("part", part_, H2), bE = p.buf("E", E_, H2), bY = p.buf("y", y_, H2);
  const int bHEAD = p.buf("head", lg_half_, 0), bPLE = p.buf("ple", nullptr, 0, true);
  const int bQSA = p.buf("qsa", nullptr, 0, true, true), bGDN = p.buf("gdn", nullptr, 0, true, true);
  auto at = [](bf16* b, int r, int w) { return b + size_t(r) * w; };
  auto ptr = [this](int L, int j) { return d_ptr_ + (size_t(L) * 3 + j) * c_.slots; };
  auto ar = [](POp& o, int b) { o.coll.kind = PColl::kAllReduce, o.coll.buf = b; };

  // pre: the embedding (vocab half: a partial; media rows on rank 0) → all-reduce → the 4 streams
  POp embed = op("embed", {}, {bP}, Rows::kWhole);
  embed.run = [=](const PCtx& c) {
    embed_lookup(embed_, c_.rank, d_ids_ + c.r0, at(part_, c.r0, kHidden), c.n, c.s);
    embed_media(part_, d_mrow_, d_msrc_, n_media_, c.s);
  };
  ar(embed, bP);
  POp expand = op("hc.expand", {bP}, {bX}, Rows::kRep);
  expand.run = [=](const PCtx& c) {
    calls(c, [&](const View& v) { hc_expand(at(part_, v.r0, kHidden), at(X_, v.r0, kX), v.n, c.s); });
  };
  p.pre({embed, expand});

  // layer 1's PLE (on the materialised state)
  POp ple_hc = op("ple.hc", {bX, bBO, bIM}, {bX}, Rows::kRep);
  ple_hc.run = [=](const PCtx& c) {
    calls(c, [&](const View& v) { hc_combine(at(X_, v.r0, kX), at(bo_, v.r0, kHidden), at(inj_m_, v.r0, 4), v.n, c.s); });
  };
  POp ple_lookup_op = op("ple.lookup", {}, {bE}, Rows::kCols);
  ple_lookup_op.run = [=](const PCtx& c) {
    calls(c, [&](const View& v) {
      ple_lookup(ple_, d_ids_ + v.r0, d_prev_ + 2 * v.r0, at(E_, v.r0, kHidden), v.n, c.s);
    });
  };
  ar(ple_lookup_op, bE);
  POp ple_apply_op = op("ple.apply", {bX, bE, bPLE}, {bX, bPLE}, Rows::kRep);
  ple_apply_op.causal = true;
  ple_apply_op.run = [=](const PCtx& c) {
    calls(c, [&](const View& v) {
      ple_apply(ple_, at(X_, v.r0, kX), at(E_, v.r0, kHidden), d_pc_, v.seq, v.B, v.n, c.s);
    });
  };
  // the attention side's mixer: the pending block output (none before layer 0, folded by ple.hc at layer 1)
  auto attn_hc = [&](bool pend) {
    POp o = op("attn.hc", pend ? std::vector<int>{bX, bBO, bIM} : std::vector<int>{bX},
               pend ? std::vector<int>{bX, bU, bIA} : std::vector<int>{bU, bIA}, Rows::kRep);
    o.run = [=](const PCtx& c) {
      const Layer& l = *L_[c.layer];
      calls(c, [&](const View& v) {
        hc_combine_mix(l.ahc, at(X_, v.r0, kX), pend ? at(bo_, v.r0, kHidden) : nullptr,
                       pend ? at(inj_m_, v.r0, 4) : nullptr, at(u_, v.r0, kHidden), at(inj_a_, v.r0, 4), v.n, c.s);
      });
    };
    return o;
  };
  POp gdn_proj = op("gdn.proj", {bU}, {bT0, bT1}, Rows::kHeads);
  gdn_proj.run = [=](const PCtx& c) {
    const Layer& l = *L_[c.layer];
    calls(c, [&](const View& v) {
      lin_forward(l.gdn.qkvz, at(u_, v.r0, kHidden), at(t0_, v.r0, 8192), v.n, c.s);
      lin_forward(l.gdn.ba, at(u_, v.r0, kHidden), at(t1_, v.r0, 48), v.n, c.s);
    });
  };
  POp gdn_core_op = op("gdn.core", {bT0, bT1, bGDN}, {bT2, bGDN}, Rows::kHeads);
  gdn_core_op.causal = true;
  gdn_core_op.run = [=](const PCtx& c) {
    const Layer& l = *L_[c.layer];
    auto st = reinterpret_cast<GdnState* const*>(ptr(c.layer, 0));
    auto rc = reinterpret_cast<GdnRec* const*>(ptr(c.layer, 1));
    auto pd = reinterpret_cast<GdnRec* const*>(ptr(c.layer, 2));
    calls(c, [&](const View& v) {
      const bf16 *q = at(t0_, v.r0, 8192), *ba = at(t1_, v.r0, 48);
      bf16* core = at(t2_, v.r0, 3072);
      if (verify_ && p20_) gdn_core_spec_pending(l.gdn, q, ba, core, st, rc, pd, d_npend_, v.seq, v.B, v.n, c.s);
      else if (verify_) gdn_core_spec(l.gdn, q, ba, core, st, rc, v.seq, v.B, v.n, c.s);
      else gdn_core(l.gdn, q, ba, core, st, v.seq, v.B, v.n, c.s);
    });
  };
  POp gdn_out = op("gdn.out", {bT2}, {bP}, Rows::kCols);
  gdn_out.run = [=](const PCtx& c) {
    const Layer& l = *L_[c.layer];
    calls(c, [&](const View& v) { lin_forward(l.gdn.out, at(t2_, v.r0, 3072), at(part_, v.r0, kHidden), v.n, c.s); });
  };
  ar(gdn_out, bP);
  POp qsa_proj = op("qsa.proj", {bU}, {bT0}, Rows::kHeads);
  qsa_proj.run = [=](const PCtx& c) {
    const Layer& l = *L_[c.layer];
    calls(c, [&](const View& v) { lin_forward(l.q.qkv, at(u_, v.r0, kHidden), at(t0_, v.r0, l.q.qkv.n), v.n, c.s); });
  };
  // P2120: prefill calls of ≥ 1,024 rows reaching position 65,536 split the selection between the ranks (its exchange
  // a collective inside the call: both ranks run the same plan)
  POp qsa_core_op = op("qsa.core", {bT0, bQSA}, {bT2, bQSA}, Rows::kHeads);
  qsa_core_op.causal = true;
  qsa_core_op.run = [=](const PCtx& c) {
    const Layer& l = *L_[c.layer];
    auto qp = reinterpret_cast<QsaCache* const*>(ptr(c.layer, 0));
    const bool p24 = patch::on(patch::qsa_split_select) && comm_->rdma() && patch::on(patch::rdma_ar);
    calls(c, [&](const View& v) {
      const bf16* qkv = at(t0_, v.r0, l.q.qkv.n);
      const int* rpo = rp_ ? rp_ + size_t(v.r0) * 6 : nullptr;
      if (p24 && v.n >= 1024 && v.maxp >= 65536) {
        const QsaX x = qsa_split_select(l.q, qkv, d_pos_ + v.r0, qp, v.seq, v.B, v.n, c_.rank, nullptr, c.s, v.maxp, rpo);
        if (x.wide) comm_->all_gather_f32(static_cast<const float*>(x.mine), static_cast<float*>(x.all), x.bytes / 4, c.s);
        else comm_->all_gather_bf16(static_cast<const bf16*>(x.mine), static_cast<bf16*>(x.all), x.bytes / 2, c.s);
        qsa_split_attn(qkv, d_pos_ + v.r0, at(t2_, v.r0, 3072), qp, v.seq, v.B, v.n, c_.rank, x, nullptr, c.s);
      } else {
        qsa_core(l.q, qkv, d_pos_ + v.r0, at(t2_, v.r0, 3072), qp, v.seq, v.B, v.n, nullptr, c.s, v.maxp, rpo);
      }
    });
  };
  POp qsa_o = op("qsa.o", {bT2}, {bP}, Rows::kCols);
  qsa_o.run = [=](const PCtx& c) {
    const Layer& l = *L_[c.layer];
    calls(c, [&](const View& v) { lin_forward(l.q.o, at(t2_, v.r0, 3072), at(part_, v.r0, kHidden), v.n, c.s); });
  };
  ar(qsa_o, bP);
  POp mlp_hc = op("mlp.hc", {bX, bP, bIA}, {bX, bV, bIM}, Rows::kRep);
  mlp_hc.run = [=](const PCtx& c) {
    const Layer& l = *L_[c.layer];
    calls(c, [&](const View& v) {
      hc_combine_mix(l.mhc, at(X_, v.r0, kX), at(part_, v.r0, kHidden), at(inj_a_, v.r0, 4), at(v_, v.r0, kHidden),
                     at(inj_m_, v.r0, 4), v.n, c.s);
    });
  };
  // the experts read their weights once a chunk: one call over the step's rows up to kCall, lane by lane above
  POp moe = op("moe", {bV}, {bBO}, Rows::kWhole);
  moe.whole_rows = kCall;
  moe.run = [=](const PCtx& c) {
    const Layer& l = *L_[c.layer];
    calls(c, [&](const View& v) {
      moe_forward(l.moe, at(v_, v.r0, kHidden), at(bo_, v.r0, kHidden), v.n, nullptr, nullptr, c.s);
    });
  };
  ar(moe, bBO);

  const int k0 = p.kind("gdn0", {attn_hc(false), gdn_proj, gdn_core_op, gdn_out, mlp_hc, moe});
  const int k1 = p.kind("gdn_ple", {ple_hc, ple_lookup_op, ple_apply_op, attn_hc(false), gdn_proj, gdn_core_op, gdn_out,
                                    mlp_hc, moe});
  const int kg = p.kind("gdn", {attn_hc(true), gdn_proj, gdn_core_op, gdn_out, mlp_hc, moe});
  const int kq = p.kind("qsa", {attn_hc(true), qsa_proj, qsa_core_op, qsa_o, mlp_hc, moe});
  std::vector<int> kinds(kLayers);
  for (int i = 0; i < kLayers; i++) kinds[i] = is_qsa_layer(i) ? kq : i == 0 ? k0 : i == 1 ? k1 : kg;
  p.layers(kinds);

  // post: the final mixer (X materialised) and the head of the logit rows
  POp fin = op("final.hc", {bX, bBO, bIM}, {bX, bY}, Rows::kRep);
  fin.run = [=](const PCtx& c) {
    calls(c, [&](const View& v) {
      hc_combine_mix(final_, at(X_, v.r0, kX), at(bo_, v.r0, kHidden), at(inj_m_, v.r0, 4), at(y_, v.r0, kHidden),
                     nullptr, v.n, c.s);
    });
  };
  POp head = op("head", {bY}, {bHEAD}, Rows::kWhole);
  head.run = [=](const PCtx& c) { head_compute(lm_, y_, M_, B_, ss_, all_, sparse_, pen_, c.s); };
  p.post({fin, head});
}

// ---- the step -------------------------------------------------------------------------------------------------------
std::vector<int> Engine::rope_host(const std::vector<int>& pos, const std::vector<int>& slot,
                                   const std::vector<int>& seq_start) const {
  bool any = false;
  for (int sl : slot) any = any || !mr_[sl].empty() || mdelta_[sl] != 0;
  if (!any) return {};
  std::vector<int> h(pos.size() * 6);
  for (size_t b = 0; b < slot.size(); b++) {
    const auto& t = mr_[slot[b]];
    const int n = int(t.size() / 3), d = mdelta_[slot[b]];
    auto put = [&](int p, int* o) {
      if (p >= 0 && p < n) o[0] = t[3 * p], o[1] = t[3 * p + 1], o[2] = t[3 * p + 2];
      else o[0] = o[1] = o[2] = p + d;
      if (o[0] < 0 || o[1] < 0 || o[2] < 0 || std::max({o[0], o[1], o[2]}) >= c_.ctx)
        qlog::fail("mrope", "slot %d position %d: RoPE position outside the table", slot[b], p);
    };
    for (int j = seq_start[b]; j < seq_start[b + 1]; j++) {
      put(pos[j], &h[6 * j]);
      if ((pos[j] & 3) == 3) put(pos[j] - 3, &h[6 * j + 3]);
    }
  }
  return h;
}

const float* Engine::step(const std::vector<int>& ids, const std::vector<int>& pos, const std::vector<int>& slot,
                          const std::vector<int>& ss, bool all_logits, bool verify) {
  const int M = int(ids.size()), B = int(slot.size()), S = c_.slots;
  if (M == 0 || M > c_.max_rows || int(pos.size()) != M || int(ss.size()) != B + 1 || ss[0] != 0 || ss[B] != M ||
      B > S)
    qlog::fail("step", "bad input · M %d · B %d", M, B);
  const int R = all_logits ? M : B;
  if (R > c_.logit_rows) qlog::fail("step", "logits rows %d > %d (prefill chunks: the last rows)", R, c_.logit_rows);
  if (M > kCall && B != 1) qlog::fail("step", "%d rows of %d sequences (> %d rows: one sequence)", M, B, kCall);
  // verify: every row's PLE conv input is kept from one call (ple_last_cin) and ≤ kGdnRecRows rows a sequence recorded
  if (verify && (M > kPleCinRows || !mtp_)) qlog::fail("verify", "%d rows (≤ %d) · drafter %d", M, kPleCinRows, bool(mtp_));
  std::vector<long> end(B);
  std::vector<char> seen(S, 0);
  int mp = 0;
  for (int b = 0; b < B; b++) {
    const int sl = slot[b], n = ss[b + 1] - ss[b];
    if (sl < 0 || sl >= S || seen[sl] || n < 1 || (verify && n > kGdnRecRows))
      qlog::fail("step", "sequence %d: slot %d, %d rows", b, sl, n);
    seen[sl] = 1;
    for (int j = 0; j < n; j++)
      if (pos[ss[b] + j] != int(hist_[sl].size()) + j)
        qlog::fail("step", "slot %d position %d ≠ history %zu + %d", sl, pos[ss[b] + j], hist_[sl].size(), j);
    end[b] = pos[ss[b + 1] - 1] + 1;
    if (end[b] > c_.ctx) qlog::fail("step", "slot %d position %ld ≥ window %d", sl, end[b] - 1, c_.ctx);
    mp = std::max(mp, int(end[b]) - 1);
  }
  cache_->reserve(slot, end, s_);  // KvFull before anything changed
  // P2504: a verify applies its slots' pending GDN records in its GDN kernels; any other step replays them first
  const bool p20 = verify && patch::on(patch::gdn_fused_commit);
  if (!p20) flush_gdn(slot);
  // the step's host arrays: n-gram predecessors (tokens at p − 2, p − 1; EOS before the sequence), the per-layer
  // pointers of its sequences, pending GDN rows, the PLE windows, mRoPE and media rows
  std::vector<int> prev(2 * M), npend(B);
  for (int b = 0; b < B; b++) {
    auto& h = hist_[slot[b]];
    for (int j = ss[b]; j < ss[b + 1]; j++) {
      const int p = pos[j];
      prev[2 * j] = p >= 2 ? h[p - 2] : kEos;
      prev[2 * j + 1] = p >= 1 ? h[p - 1] : kEos;
      h.push_back(ids[j]);
    }
  }
  std::vector<void*> ptrs(size_t(kLayers) * 3 * S, nullptr), pcs(B);
  for (int i = 0; i < kLayers; i++) {
    const Layer& l = *L_[i];
    for (int b = 0; b < B; b++) {
      void** q = ptrs.data() + size_t(i) * 3 * S;
      if (l.qsa) {
        q[b] = d_qc_ + size_t(l.qi) * S + slot[b];
      } else {
        const size_t g = size_t(l.gi) * S + slot[b];
        const int par = p20 ? par_[slot[b]] : 1;  // without P2504 the records go to parity 0
        q[b] = d_gst_ + g, q[S + b] = d_rec_ + g * 2 + (par ^ 1), q[2 * S + b] = d_rec_ + g * 2 + par;
      }
    }
  }
  for (int b = 0; b < B; b++) {
    pcs[b] = cache_->state(k_ple_, 0).page(slot[b], 0);
    npend[b] = p20 ? cache_->rec_pending(k_gdn_, slot[b]) : 0;
  }
  const std::vector<int> rp = rope_host(pos, slot, ss);
  std::vector<int> mrow;
  std::vector<const bf16*> msrc;
  for (int b = 0; b < B; b++) {  // media rows: a sequence's positions are consecutive
    const auto& mr = mrows_[slot[b]];
    const int j0 = ss[b], p0 = pos[j0], p1 = pos[ss[b + 1] - 1];
    auto it = std::lower_bound(mr.begin(), mr.end(), p0);
    if (c_.rank == 0 && !memb_[slot[b]] && it != mr.end() && *it <= p1)
      qlog::fail("media", "slot %d: media rows in this call but no embeddings (media_src)", slot[b]);
    for (; it != mr.end() && *it <= p1; ++it)
      mrow.push_back(j0 + *it - p0), msrc.push_back(c_.rank == 0 ? memb_[slot[b]] + size_t(it - mr.begin()) * kHidden : nullptr);
  }
  M_ = M, B_ = B, R_ = R, maxp_ = mp, n_media_ = int(mrow.size()), all_ = all_logits, verify_ = verify, p20_ = p20;
  ids_ = ids, pos_ = pos, slot_ = slot, ss_ = ss;
  sparse_ = verify && spec && spec->sparse && patch::on(patch::sparse_logits);
  pen_ = verify && spec && spec->pen_on;
  // the scheduling: lanes (one sequence, P260), the decode path's graph (P201), else eager — chunks over kCall rows of
  // one sequence take the lanes' halves as their calls' pieces in any plan
  const bool sync = sync_mode() != 0;
  const bool lanes = B == 1 && M >= 2048 && !sync && patch::on(patch::pf_lanes);
  const bool graph = !sync && M <= kGraphRows && n_media_ == 0 && (all_logits || M == B) && patch::on(patch::step_graph);
  std::vector<int> lss;
  lmax_.clear();
  if (lanes || M > kCall) {
    lanes_.b = {0, M / 2, M};
    for (int k = 0; k < 2; k++) {
      lss.push_back(0), lss.push_back(lanes_.rows(k));
      lmax_.push_back(*std::max_element(pos.begin() + lanes_.off(k), pos.begin() + lanes_.off(k) + lanes_.rows(k)));
    }
  } else {
    lanes_.clear();
  }
  // inputs: the decode-size arrays (one pinned copy for a graph), else the prefill-size ones
  const bool small = M <= kGraphRows;
  d_ids_ = reinterpret_cast<int*>(si_.at(small ? 0 : 8));
  d_pos_ = reinterpret_cast<int*>(si_.at(small ? 1 : 9));
  d_prev_ = reinterpret_cast<int*>(si_.at(small ? 2 : 10));
  d_rp_ = reinterpret_cast<int*>(si_.at(small ? 4 : 11));
  rp_ = rp.empty() ? nullptr : d_rp_;
  const StepInputs::Up up[] = {
      {d_ids_, ids.data(), size_t(M) * 4},          {d_pos_, pos.data(), size_t(M) * 4},
      {d_prev_, prev.data(), size_t(M) * 8},        {d_seq_, ss.data(), size_t(B + 1) * 4},
      {d_rp_, rp.data(), rp.size() * 4},            {d_npend_, npend.data(), size_t(B) * 4},
      {d_pc_, pcs.data(), size_t(B) * sizeof(void*)}, {d_ptr_, ptrs.data(), ptrs.size() * sizeof(void*)},
      {d_mrow_, mrow.data(), mrow.size() * 4},      {d_msrc_, msrc.data(), msrc.size() * sizeof(void*)},
      {d_lseq_, lss.data(), lss.size() * 4}};
  if (graph) si_.send_pinned(up, 8, size_t(si_.at(8) - si_.base()), s_);
  else si_.send(up, int(sizeof up / sizeof up[0]), s_);
  std::vector<CopyJob> cp;  // verify: the PLE window before the step → its records' rows 0 … 8
  if (verify) {
    const StateView w = cache_->state(k_ple_, 0);
    const RecView r = cache_->rec(k_ple_, 0);
    for (int b = 0; b < B; b++) cp.push_back({r.at(slot[b], 0), w.page(slot[b], 0), kPleWin * kPleRow});
    dcopy(cp, small && patch::on(patch::step_graph));
  }
  chk_begin(s_);
  PMode pm;
  if (lanes) pm.lanes = &lanes_;
  if (graph && patch::on(patch::graph_split)) {  // P383: parts cut before Q38_GRAPH_SPLIT's layers (default 2)
    const char* e = std::getenv("Q38_GRAPH_SPLIT");
    pm.cuts = parse_cuts(e && *e ? e : "2", kLayers);
  }
  const auto& P = prog_.plan(M, pm);
  if (graph)
    prog_.run(P, &graphs_, {M, B, all_logits, verify, p20, sparse_, pen_, rp_ != nullptr, qsa_core_cluster(M, B, mp)}, 256);
  else prog_.exec(P);
  head_gather(R, sparse_);
  if (verify) {  // the conv inputs of the verify's rows → the PLE records' rows 9 …; the pending GDN rows were replayed
    const bf16* cin = ple_last_cin(ple_);
    const RecView r = cache_->rec(k_ple_, 0);
    cp.clear();
    for (int b = 0; b < B; b++)
      cp.push_back({r.at(slot[b], kPleWin), cin + size_t(ss[b]) * kX, size_t(ss[b + 1] - ss[b]) * kPleRow});
    dcopy(cp, small && patch::on(patch::step_graph));
    if (p20) {
      cache_->rec_applied(k_gdn_, slot);
      for (int sl : slot) par_[sl] ^= 1;
    }
    vslots_ = slot, vp0_.assign(B, 0), vn_.assign(B, 0), vp20_ = p20;
    for (int b = 0; b < B; b++) vp0_[b] = pos[ss[b]], vn_[b] = ss[b + 1] - ss[b];
  }
  return lg_;
}

// lm_head over y (all M rows, or the last row of each sequence) → fp32 into this rank's vocab half; the round's
// penalties (verify in a round with them: core/spec pen_rows); P019 candidates. head_gather gathers after the graph.
void Engine::head_compute(const Lin& lm, const bf16* y, int M, int B, const std::vector<int>& seq_start, bool all_logits,
                          bool sparse, bool pen, cudaStream_t s) {
  const int R = all_logits ? M : B;
  const bf16* yl = y;
  if (!all_logits) {  // the last row of each sequence
    std::vector<CopyJob> rows(B);
    for (int b = 0; b < B; b++)
      rows[b] = {ylast_ + size_t(b) * kHidden, y + size_t(seq_start[b + 1] - 1) * kHidden, kHidden * sizeof(bf16)};
    dcopy(rows, M <= kGraphRows && patch::on(patch::step_graph));
    yl = ylast_;
  }
  float* mine = lg_half_ + size_t(c_.rank) * R * kVocabHalf;
  lin_forward_f32(lm, yl, mine, R, s);
  if (pen) spec->pen_rows(mine, kVocabHalf, c_.rank * kVocabHalf, kVocabHalf, R, s);
  if (sparse) sample_cands(mine, R, kVocabHalf, c_.rank * kVocabHalf, cand_send_, s);
}

void Engine::head_gather(int R, bool sparse) {
  if (sparse) {  // P019: the candidate records exchanged (R × 520 B a rank); this rank's half stays in lg_half_
    comm_->all_gather_f32(reinterpret_cast<const float*>(cand_send_), reinterpret_cast<float*>(cand_recv_),
                          size_t(R) * kSparseRec * 2, s_);
    return;
  }
  gather_full(R);
}

void Engine::gather_full(int R) {
  float* mine = lg_half_ + size_t(c_.rank) * R * kVocabHalf;
  comm_->all_gather_f32(mine, lg_half_, size_t(R) * kVocabHalf, s_);
  for (int r = 0; r < 2; r++)
    CUDA_CHECK(cudaMemcpy2DAsync(lg_ + size_t(r) * kVocabHalf, kVocab * 4, lg_half_ + size_t(r) * R * kVocabHalf,
                                 kVocabHalf * 4, kVocabHalf * 4, R, cudaMemcpyDeviceToDevice, s_));
}

// rows [n][kVocab] holding this rank's half in their first kVocabHalf floats → full rows (all-gathered through lg_half_,
// free when the round needs this: after its accept's full rows are assembled)
void Engine::halves(float* rows, int n) {
  float* mine = lg_half_ + size_t(c_.rank) * n * kVocabHalf;
  CUDA_CHECK(cudaMemcpy2DAsync(mine, kVocabHalf * 4, rows, kVocab * 4, kVocabHalf * 4, n, cudaMemcpyDeviceToDevice, s_));
  comm_->all_gather_f32(mine, lg_half_, size_t(n) * kVocabHalf, s_);
  for (int r = 0; r < 2; r++)
    CUDA_CHECK(cudaMemcpy2DAsync(rows + size_t(r) * kVocabHalf, kVocab * 4, lg_half_ + size_t(r) * n * kVocabHalf,
                                 kVocabHalf * 4, kVocabHalf * 4, n, cudaMemcpyDeviceToDevice, s_));
}

// device-to-device copies (per sequence): batch (decode path) one copy_jobs launch, else one cudaMemcpyAsync each
void Engine::dcopy(const std::vector<CopyJob>& jobs, bool batch) {
  if (batch && !jobs.empty()) return copy_jobs(jobs, s_, p380::on(1));
  for (const auto& j : jobs) CUDA_CHECK(cudaMemcpyAsync(j.dst, j.src, j.bytes, cudaMemcpyDeviceToDevice, s_));
}

// ---- speculative rows ---------------------------------------------------------------------------------------------
// GDN records replayed into the states: pair (layer l, sequence b) = l · B + b, n[b] rows of parity par[b] (one launch;
// gdn_commit = gdn_flush). P2504's pending rows before any use of a state but a verify; without it, a commit's rows.
void Engine::replay_gdn(const std::vector<int>& slots, const std::vector<int>& n, const std::vector<int>& par) {
  const int B = int(slots.size()), S = c_.slots;
  std::vector<const void*> st(size_t(kGdnLayers) * B), rc(st.size());
  for (int l = 0; l < kGdnLayers; l++)
    for (int b = 0; b < B; b++) {
      const size_t g = size_t(l) * S + slots[b];
      st[size_t(l) * B + b] = d_gst_ + g, rc[size_t(l) * B + b] = d_rec_ + g * 2 + par[b];
    }
  CUDA_CHECK(cudaMemcpyAsync(d_fst_, st.data(), st.size() * sizeof(void*), cudaMemcpyHostToDevice, s_));
  CUDA_CHECK(cudaMemcpyAsync(d_frec_, rc.data(), rc.size() * sizeof(void*), cudaMemcpyHostToDevice, s_));
  CUDA_CHECK(cudaMemcpyAsync(d_fn_, n.data(), B * sizeof(int), cudaMemcpyHostToDevice, s_));
  gdn_commit(d_fst_, d_frec_, d_fn_, kGdnLayers, B, s_);
  cache_->rec_applied(k_gdn_, slots);
}

void Engine::flush_gdn(const std::vector<int>& slots) {
  std::vector<int> fs, n, par;
  for (int s : slots)
    if (cache_->rec_pending(k_gdn_, s) > 0 && std::find(fs.begin(), fs.end(), s) == fs.end())
      fs.push_back(s), n.push_back(cache_->rec_pending(k_gdn_, s)), par.push_back(par_[s]);
  if (!fs.empty()) replay_gdn(fs, n, par);
}

void Engine::commit(const std::vector<int>& slots, const std::vector<int>& keep) {
  if (slots.size() != keep.size()) qlog::fail("commit", "%zu slots, %zu counts", slots.size(), keep.size());
  std::vector<CopyJob> cp;
  const StateView w = cache_->state(k_ple_, 0);
  const RecView r = cache_->rec(k_ple_, 0);
  for (size_t i = 0; i < slots.size(); i++) {
    const auto it = std::find(vslots_.begin(), vslots_.end(), slots[i]);
    if (it == vslots_.end()) qlog::fail("commit", "slot %d was not in the last verify", slots[i]);
    const size_t b = size_t(it - vslots_.begin());
    const int s = slots[i], k = keep[i];
    if (k < 0 || k > vn_[b]) qlog::fail("commit", "slot %d keeps %d of %d rows", s, k, vn_[b]);
    hist_[s].resize(vp0_[b] + k);
    // PLE: the window = the last 9 rows of (the window before the step ‖ the kept rows' conv inputs) = record rows
    // k … k + 8 (rows 0 … 8 the window, 9 … the conv inputs); a copy: exact
    cp.push_back({w.page(s, 0), r.at(s, k), kPleWin * kPleRow});
  }
  cache_->commit(slots, keep, s_);  // the kept GDN rows pending (P2504: the slot's next verify replays them)
  if (!vp20_) replay_gdn(slots, keep, std::vector<int>(slots.size(), 0));  // without P2504: now (parity 0)
  dcopy(cp, patch::on(patch::step_graph));
  cache_->rec_applied(k_ple_, slots);
  vslots_.clear();
}

void Engine::reset(int s) {
  if (s < 0 || s >= c_.slots) qlog::fail("reset", "slot %d", s);
  cache_->reset(s, s_);
  hist_[s].clear();
  mr_[s].clear(), mdelta_[s] = 0, mrows_[s].clear(), memb_[s] = nullptr;
  vslots_.clear();  // a pending verify of any slot is void after a reset
  CUDA_CHECK(cudaStreamSynchronize(s_));
}

void Engine::set_history(int s, long n) {
  if (s < 0 || s >= c_.slots || n < 0 || n > history(s)) qlog::fail("history", "slot %d to %ld of %ld", s, n, history(s));
  flush_gdn({s});
  hist_[s].resize(n);
  vslots_.clear();
}

SpecTarget Engine::target() {
  SpecTarget t;
  t.reserve = [this](const std::vector<int>& sl, const std::vector<long>& end) { cache_->reserve(sl, end, s_); };
  t.verify = [this](const std::vector<int>& ids, const std::vector<int>& pos, const std::vector<int>& sl,
                    const std::vector<int>& ss, bool) { return step(ids, pos, sl, ss, true, true); };
  t.commit = [this](const std::vector<SpecSeq*>& q, const std::vector<int>& p0, const std::vector<int>&,
                    const std::vector<int>& keep) {
    std::vector<int> sl(q.size());
    kept_.clear();
    for (size_t b = 0; b < q.size(); b++) {
      sl[b] = q[b]->slot;
      kept_.push_back(Kept{sl[b], p0[b], keep[b], ss_.at(b)});  // the verify's rows of sequence b start at ss_[b]
    }
    commit(sl, keep);
  };
  t.draft = [this](const std::vector<SpecSeq*>& q) {  // the head over each sequence's kept rows, then the drafts
    std::vector<int> row0(q.size());
    std::vector<std::vector<int>> next(q.size());
    for (size_t b = 0; b < q.size(); b++) {
      const Kept& k = kept_.at(b);
      if (k.slot != q[b]->slot) qlog::fail("spec", "draft: slot %d, kept rows of slot %d", q[b]->slot, k.slot);
      row0[b] = k.row;
      next[b].assign(ids_.begin() + k.row + 1, ids_.begin() + k.row + k.n);
      next[b].push_back(q[b]->last);
    }
    draft(q, row0, next);
  };
  t.cands = [this]() -> const SparseCand* { return sparse_ ? cand_recv_ : nullptr; };
  t.full = [this]() -> const float* {
    gather_full(R_);
    return lg_;
  };
  t.halves = [this](float* rows, int n) { halves(rows, n); };
  return t;
}

void Engine::draft_first(SpecSeq& q, int row0, const std::vector<int>& next) {
  std::vector<int> nx(next);
  nx.push_back(q.last);
  const int n = int(nx.size()), lead = std::max(0, n - kCall);  // (a call takes ≤ kCall rows: the rows before, caches only)
  if (lead > 0) {
    if (row0 != 0) qlog::fail("spec", "draft_first: %d rows from row %d", n, row0);
    feed(q.slot, q.pos - n, std::vector<int>(nx.begin(), nx.begin() + lead));
  }
  draft({&q}, {row0 + lead}, {std::vector<int>(nx.begin() + lead, nx.end())});
}

// ---- prefix checkpoints, the KV pool ------------------------------------------------------------------------------
bool Engine::ckpt_save(int s, int id) { return cache_->ckpt_save(s, id, history(s), s_); }

long Engine::ckpt_restore(int s, int id) {
  const long q = cache_->ckpt_restore(s, id, history(s), s_);
  if (q < 0) return q;
  hist_[s].resize(q);
  vslots_.clear();
  return q;
}

long Engine::ckpt_share(int dst, int id) {
  const int src = cache_->ckpt_slot(id);
  if (src < 0 || src >= c_.slots || src == dst) qlog::fail("ckpt", "share to slot %d from buffer %d (slot %d)", dst, id, src);
  if (history(dst)) qlog::fail("ckpt", "share: slot %d holds %ld positions (reset it first)", dst, history(dst));
  const long q = cache_->ckpt_share(dst, id, history(src), s_);
  if (q < 0) return q;
  hist_[dst].assign(hist_[src].begin(), hist_[src].begin() + q);
  return q;
}

std::vector<double> Engine::mem_free() { return both_ranks(*comm_, float(mem_available_gib()), s_); }

size_t Engine::kv_pool_init(double reserve_gib, double rank0_gib, double max_gib) {
  if (!pool_) return 0;
  // each rank's room for the caches: its MemAvailable + the pool it holds now less what it keeps; the smaller one
  // decides on both ranks, so both take the same chunk count
  const double held = double(cache_->total_chunks()) * KvPool::kChunk / 1073741824.0;
  const auto f = both_ranks(*comm_, float(mem_available_gib() + held - reserve_gib - (c_.rank == 0 ? rank0_gib : 0.0)), s_);
  double gib = std::min(f[0], f[1]);
  if (max_gib > 0) gib = std::min(gib, max_gib);
  const size_t want = gib > 0 ? size_t(gib * 1073741824.0 / KvPool::kChunk) : 0;
  if (want < cache_->need(16384))
    qlog::fail("kv pool", "room for %.1f GiB of caches (rank0 %.1f, rank1 %.1f GiB after keeping %.1f GiB free) — not "
               "even one 16K-token sequence", gib, f[0], f[1], reserve_gib);
  if (!pool_->resize(std::max(want, cache_->total_chunks() - cache_->free_chunks())))
    qlog::warn("kv pool", "resize to %zu chunks refused", want);
  const size_t n = cache_->total_chunks();
  qlog::ok("kv pool", "rank%d · %zu chunks · %.1f GiB · ≈ %.2fM tokens · MemAvailable now %.1f GiB (rank0 room %.1f, "
           "rank1 room %.1f, %.1f GiB kept free)", c_.rank, n, n * double(KvPool::kChunk) / 1073741824.0,
           double(n) / double(cache_->need(c_.ctx)) * c_.ctx / 1e6, mem_available_gib(), f[0], f[1], reserve_gib);
  return n;
}

// ---- images / videos ----------------------------------------------------------------------------------------------
void Engine::set_mrope(int s, const std::vector<int>& pos3, int delta) {
  if (s < 0 || s >= c_.slots || pos3.size() % 3) qlog::fail("mrope", "slot %d · %zu values (n × 3)", s, pos3.size());
  for (int v : pos3)
    if (v < 0 || v >= c_.ctx) qlog::fail("mrope", "slot %d: RoPE position %d outside 0 … %d", s, v, c_.ctx - 1);
  mr_[s] = pos3, mdelta_[s] = delta;
}

void Engine::set_media(int s, const std::vector<int>& rows) {
  if (s < 0 || s >= c_.slots) qlog::fail("media", "slot %d", s);
  for (size_t k = 1; k < rows.size(); k++)
    if (rows[k] <= rows[k - 1]) qlog::fail("media", "slot %d: positions not ascending at %zu", s, k);
  mrows_[s] = rows, memb_[s] = nullptr;
}

void Engine::media_src(int s, const bf16* emb, int rows) {
  if (s < 0 || s >= c_.slots || (emb && reinterpret_cast<uintptr_t>(emb) % 16))
    qlog::fail("media", "slot %d: embeddings must be 16-byte aligned", s);
  if (rows != int(mrows_[s].size()))
    qlog::fail("media", "slot %d: %d embedding rows for %zu media positions", s, rows, mrows_[s].size());
  memb_[s] = emb;
}

}  // namespace q38
