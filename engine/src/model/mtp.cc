// mtp.cc — the MTP draft head (Engine::Mtp): upload, one head pass over M rows, and the drafter's hook of core/spec
// (draft: the head over each sequence's new rows, then the chain of drafts).
// Reference code: vllm/models/qwen4_exp/nvidia/mtp.py. Per row (hidden of position p, token at p + 1):
//   bo = fc_embedding(GemmaRMSNorm_2560(embed(token)))                  pending block output, unit injection
//   X  = fc_hidden applied per stream to GemmaRMSNorm_10240(hidden)     multi-stream input [4 × 2560]
//   attn HC(X, bo) → QSA (own cache, position p) → o_proj → AR → mlp HC → MoE (own experts) + bf16 shared expert → AR
//   → final HC mixer: X materialised (the hidden of the next draft step) and y → lm_head (P801: a quantized copy).
// The hidden is the target's X after its final mixer for a sequence's new rows (a prompt chunk, a round's kept rows),
// then the head's own output. The drafts only propose — the target verifies (core/spec) — so the head has to be good,
// not bitwise the reference; it follows the same operations.
// Drafts (prob drafts, core/spec): draft i of a sequence is drawn from the head's row with the sequence's own temp /
// top_k / top_p / min_p (key: seed, position of the draft); for temp > 0 its row is kept as q (Spec::qs; P019: drawn
// from candidate records — Spec::qc — with this rank's vocab half in the row).
#include "model/model_impl.h"

#include <cuda_fp8.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <string>
#include <thread>

#include "core/stage.h"
#include "kernels/misc/p380_pdl.cuh"
#include "kernels/mtp/mtp.h"
#include "model/patches.h"

namespace q38 {

void Engine::mtp_upload() {
  const Weights& W = *w_;
  auto m = std::make_unique<Mtp>();
  const std::string p = "mtp.", lp = p + "layers.0.", a = lp + "self_attn.";
  auto rep = [&](const std::string& n) {  // replicated bf16 [2560, 2560] from the whole tensor
    const auto& ti = W.info(n);
    if (ti.dtype != "BF16" || ti.shape != std::vector<int64_t>{kHidden, kHidden}) qlog::fail("mtp", "%s: shape/format", n.c_str());
    auto b = W.raw(n);
    return lin_make(WMat::BF16, kHidden, kHidden, b.data(), nullptr, 0, kPack12Both);  // + P013 copy (decode passes)
  };
  auto vec = [&](const std::string& n, size_t len) {
    auto b = W.raw(n);
    if (W.info(n).dtype != "BF16" || b.size() != len * 2) qlog::fail("mtp", "%s: %zu B (expected bf16 %zu)", n.c_str(), b.size(), len);
    bf16* d = dalloc<bf16>(len);
    CUDA_CHECK(cudaMemcpy(d, b.data(), b.size(), cudaMemcpyHostToDevice));
    return static_cast<const bf16*>(d);
  };
  m->fc_e = rep(p + "fc_embedding.weight");
  m->fc_h = rep(p + "fc_hidden.weight");
  m->nw_e = vec(p + "pre_fc_norm_embedding.weight", kHidden);
  m->nw_h = vec(p + "pre_fc_norm_hidden.weight", size_t(kStreams) * kHidden);
  m->ahc = hc_upload(W, lp + "attn_hyper_connection", true);
  m->mhc = hc_upload(W, lp + "mlp_hyper_connection", true);
  m->mixer = hc_upload(W, p + "hyper_connection_mixer", false);
  m->q = qsa_upload(W, a);
  // the head's bf16 projections also get the P013 12-bit copy (decode-sized passes read it; same bits)
  m->q.qkv = lin_upload(W, {a + "q_proj.weight", a + "k_proj.weight", a + "v_proj.weight", a + "indexer.index_qk_proj.weight"},
                        kPack12Both);
  m->q.o = lin_upload(W, {a + "o_proj.weight"}, kPack12Both);
  m->moe = moe_upload(W, lp + "mlp.", true);
  m->sh_gu = lin_upload(W, {lp + "mlp.shared_expert.gate_proj.weight", lp + "mlp.shared_expert.up_proj.weight"}, kPack12Both);
  m->sh_dn = lin_upload(W, {lp + "mlp.shared_expert.down_proj.weight"}, kPack12Both);
  m->sh_g = vec(lp + "mlp.shared_expert_gate.weight", kHidden);
  // per rank: qkv 6144 + 256 + 256 + 640 · o K 3072 · shared gate ‖ up 320 + 320 · down K 320
  if (m->q.qkv.n != 7296 || m->q.o.k != 3072 || m->sh_gu.n != kSharedInter || m->sh_dn.k != kSharedInter / 2)
    qlog::fail("mtp", "projection shapes qkv %d · o.k %d · shared %d/%d", m->q.qkv.n, m->q.o.k, m->sh_gu.n, m->sh_dn.k);
  {  // P801: a quantized copy of this rank's lm_head half for the draft passes — NVFP4 (default, 179 MB) or, with
     // Q38_DRAFT_LM=mxfp8, MXFP8 (328 MB; OCP MX: per row and 32-column block, scale 2^(⌊log2 amax⌋ − 8) as ue8m0,
     // values e4m3 round-to-nearest, saturating). Only the draft distribution changes: the accept test uses exactly the
     // logits drafts came from.
    std::vector<int64_t> sh;
    const auto w = W.slice("lm_head.weight", &sh);  // this rank's [124160, 2560] bf16, the bytes lm_ came from
    if (sh != std::vector<int64_t>{kVocabHalf, kHidden} || w.size() != size_t(kVocabHalf) * kHidden * 2)
      qlog::fail("mtp", "lm_head slice %zu B", w.size());
    const bf16* x = reinterpret_cast<const bf16*>(w.data());
    const char* f = std::getenv("Q38_DRAFT_LM");
    if (!f || std::string(f) != "mxfp8") {
      if (f && std::string(f) != "nvfp4") qlog::fail("mtp", "Q38_DRAFT_LM=%s (nvfp4 | mxfp8)", f);
      m->lm_q = lin_make_nvfp4(kVocabHalf, kHidden, x);
    } else {
      constexpr int KB = kHidden / 32;
      std::vector<uint8_t> q(size_t(kVocabHalf) * kHidden), sc(size_t(kVocabHalf) * KB);
      const int nt = std::max(1, std::min<int>(16, int(std::thread::hardware_concurrency())));
      std::vector<std::thread> th;
      for (int i = 0; i < nt; i++)
        th.emplace_back([&, i] {
          for (int r = i; r < kVocabHalf; r += nt)
            for (int kb = 0; kb < KB; kb++) {
              const size_t o = size_t(r) * kHidden + kb * 32;
              float amax = 0.f;
              for (int j = 0; j < 32; j++) amax = std::max(amax, std::fabs(__bfloat162float(x[o + j])));
              if (amax == 0.f) {
                sc[size_t(r) * KB + kb] = 0;  // 2^-127 · 0 = 0
                for (int j = 0; j < 32; j++) q[o + j] = 0;
                continue;
              }
              const int e = std::min(127, std::max(-126, int(std::floor(std::log2(amax))) - 8));
              sc[size_t(r) * KB + kb] = uint8_t(e + 127);
              const float inv = std::ldexp(1.f, -e);
              for (int j = 0; j < 32; j++)
                q[o + j] = __nv_cvt_float_to_fp8(__bfloat162float(x[o + j]) * inv, __NV_SATFINITE, __NV_E4M3);
            }
        });
      for (auto& t : th) t.join();
      m->lm_q = lin_make(WMat::MXFP8, kVocabHalf, kHidden, q.data(), sc.data(), 0);
    }
  }
  const size_t R = c_.max_rows, S = c_.slots, D = std::min<size_t>(kGraphRows, R), K = kGdnRecRows;
  m->Xa = dalloc<bf16>(R * kX), m->Xb = dalloc<bf16>(R * kX);
  m->si.init({D * 4, D * 4, D * 24, (S + 1) * 4, S * sizeof(void*), S * 4, S * 4, (S + 1) * 4, S * 24, S * 4, S * 4,
              S * 4, S * 4, S * 8, K * S * 8, R * 4, S * K * 4, R * 4, R * 4, R * 24});
  m->pos = reinterpret_cast<int*>(m->si.at(0)), m->src = reinterpret_cast<int*>(m->si.at(1));
  m->rp = reinterpret_cast<int*>(m->si.at(2)), m->seq = reinterpret_cast<int*>(m->si.at(3));
  m->qp = reinterpret_cast<QsaCache**>(m->si.at(4));
  m->src2 = reinterpret_cast<int*>(m->si.at(5)), m->pos2 = reinterpret_cast<int*>(m->si.at(6));
  m->seq3 = reinterpret_cast<int*>(m->si.at(7)), m->rp2 = reinterpret_cast<int*>(m->si.at(8));
  m->temp = reinterpret_cast<float*>(m->si.at(9)), m->topp = reinterpret_cast<float*>(m->si.at(10));
  m->minp = reinterpret_cast<float*>(m->si.at(11)), m->topk = reinterpret_cast<int*>(m->si.at(12));
  m->seed = reinterpret_cast<uint64_t*>(m->si.at(13)), m->ctr = reinterpret_cast<uint64_t*>(m->si.at(14));
  m->ids = reinterpret_cast<int*>(m->si.at(15)), m->drafts = reinterpret_cast<int*>(m->si.at(16));
  m->posL = reinterpret_cast<int*>(m->si.at(17)), m->srcL = reinterpret_cast<int*>(m->si.at(18));
  m->rpL = reinterpret_cast<int*>(m->si.at(19));
  mtp_ = std::move(m);
}

// One head pass over M rows of B sequences (rows of one sequence consecutive: seq): positions pos, hidden rows src of
// the target's X (src_kind 1) or of the head's own last output (0), tokens ids (host; null: already in Mtp::ids — the
// chain's draws). P3002 mtp_last_rows: a sequence's rows all write the head's caches (K‖V, indexer keys); only its last
// row — the only one whose output is read — runs attention, MoE, mixer and lm_head (row-wise kernels: the same bits).
// Leaves the logits of each sequence's last row (B rows: lg_, or P019 records) and Mtp::last.
void Engine::mtp_pass(const std::vector<int>& pos, const std::vector<int>& slot, const std::vector<int>& seq,
                      const std::vector<int>& src, const std::vector<int>* ids, int src_kind, bool sparse) {
  Mtp& m = *mtp_;
  const int M = int(pos.size()), B = int(slot.size()), S = c_.slots;
  const bool last_only = M > B && patch::on(patch::mtp_last_rows);
  const int Mb = last_only ? B : M;
  std::vector<int> lrow(B), lpos(B), lseq(B + 1);
  std::vector<void*> qp(B);
  for (int b = 0; b < B; b++) lrow[b] = seq[b + 1] - 1, lpos[b] = pos[lrow[b]], lseq[b] = b, qp[b] = d_qc_ + size_t(kQsaLayers) * S + slot[b];
  lseq[B] = B;
  const int maxp = *std::max_element(pos.begin(), pos.end());
  const std::vector<int> rp = rope_host(pos, slot, seq);
  const std::vector<int> rp2 = last_only && !rp.empty() ? rope_host(lpos, slot, lseq) : std::vector<int>{};
  const bool small = M <= kGraphRows;
  const bool graph = small && (M == B || last_only) && !sync_mode() && patch::on(patch::step_graph);
  int* P = small ? m.pos : m.posL;
  int* SRC = small ? m.src : m.srcL;
  int* RP = small ? m.rp : m.rpL;
  const size_t K = m.h_ctr.size();
  const StepInputs::Up up[] = {
      {P, pos.data(), size_t(M) * 4},          {SRC, src.data(), size_t(M) * 4},          {RP, rp.data(), rp.size() * 4},
      {m.seq, seq.data(), size_t(B + 1) * 4},  {m.qp, qp.data(), size_t(B) * sizeof(void*)},
      {m.src2, lrow.data(), size_t(B) * 4},    {m.pos2, lpos.data(), size_t(B) * 4},      {m.seq3, lseq.data(), size_t(B + 1) * 4},
      {m.rp2, rp2.data(), rp2.size() * 4},     {m.temp, m.h_temp.data(), m.h_temp.size() * 4},
      {m.topp, m.h_topp.data(), m.h_topp.size() * 4}, {m.minp, m.h_minp.data(), m.h_minp.size() * 4},
      {m.topk, m.h_topk.data(), m.h_topk.size() * 4}, {m.seed, m.h_seed.data(), m.h_seed.size() * 8},
      {m.ctr, m.h_ctr.data(), K * 8}};
  if (small) m.si.send_pinned(up, int(sizeof up / sizeof up[0]), size_t(m.si.at(15) - m.si.base()), s_);
  else m.si.send(up, int(sizeof up / sizeof up[0]), s_);
  if (ids) CUDA_CHECK(cudaMemcpyAsync(m.ids, ids->data(), size_t(M) * 4, cudaMemcpyHostToDevice, s_));
  const bf16* hs = src_kind == 1 ? X_ : m.Xb;
  bf16* const Xc = last_only ? m.Xa : m.Xb;  // the state, qkv and injection rows the rest of the pass runs on
  bf16* const t0c = last_only ? m.Xa + size_t(B) * kX : t0_;
  bf16* const iac = last_only ? t0c + size_t(B) * m.q.qkv.n : inj_a_;
  const int* srcL = last_only ? m.src2 : SRC;
  const int* posL = last_only ? m.pos2 : P;
  const int* seqL = last_only ? m.seq3 : m.seq;
  const int* rpA = rp.empty() ? nullptr : RP;
  const int* rpL = last_only ? (rp2.empty() ? nullptr : m.rp2) : rpA;
  const Lin& lm = patch::on(patch::draft_lm_q) ? m.lm_q : lm_;  // P801
  const std::vector<int>& hseq = last_only ? lseq : seq;
  auto enqueue = [&] {
    chk_layer(kLayers);  // the MTP layer
    // token branch → pending block output bo_
    embed_lookup(embed_, c_.rank, m.ids, part_, M, s_);
    comm_->all_reduce_bf16(part_, size_t(M) * kHidden, s_);
    gemma_norm(part_, m.nw_e, E_, M, kHidden, s_);
    lin_forward(m.fc_e, E_, bo_, M, s_);
    // hidden branch → multi-stream state Xb (fc_hidden shared by the 4 streams: rows of the [4M, 2560] view)
    gather_rows(hs, SRC, m.Xa, M, kX, s_);
    gemma_norm(m.Xa, m.nw_h, m.Xa, M, kX, s_);
    for (int r = 0; r < 4 * M; r += kMaxRows)
      lin_forward(m.fc_h, m.Xa + size_t(r) * kHidden, m.Xb + size_t(r) * kHidden, std::min(kMaxRows, 4 * M - r), s_);
    chk_stage(s_, "mtp.in", 8192 + __LINE__);
    // the decoder layer (QSA), as the target's with the injection of the token branch = unit weights
    hc_combine_mix(m.ahc, m.Xb, bo_, nullptr, u_, inj_a_, M, s_);
    lin_forward(m.q.qkv, u_, t0_, M, s_);
    if (last_only) {  // P3002: every row's cache writes, then the last rows alone
      qsa_prepare(m.q, t0_, P, m.qp, m.seq, B, M, s_, rpA);
      gather_rows(m.Xb, srcL, Xc, B, kX, s_);
      gather_rows(t0_, srcL, t0c, B, m.q.qkv.n, s_);
      gather_rows4(inj_a_, srcL, iac, B, 4, s_);
    }
    qsa_core(m.q, t0c, posL, t2_, m.qp, seqL, B, Mb, nullptr, s_, maxp, rpL);
    lin_forward(m.q.o, t2_, part_, Mb, s_);
    comm_->all_reduce_bf16(part_, size_t(Mb) * kHidden, s_);
    chk_stage(s_, "mtp.attn", 8192 + __LINE__);
    hc_combine_mix(m.mhc, Xc, part_, iac, v_, inj_m_, Mb, s_);
    moe_forward(m.moe, v_, bo_, Mb, nullptr, nullptr, s_);  // routed partial (the kernel's shared term is zero)
    lin_forward(m.sh_gu, v_, t0_, Mb, s_);                  // [M, 320 gate ‖ 320 up] of this rank
    moe_silu_mul(t0_, t2_, Mb, kSharedInter / 2, s_);
    lin_forward(m.sh_dn, t2_, part_, Mb, s_);               // shared down, partial over the TP-split intermediate
    mtp_shared_add(v_, m.sh_g, part_, bo_, Mb, s_);
    comm_->all_reduce_bf16(bo_, size_t(Mb) * kHidden, s_);
    chk_stage(s_, "mtp.moe", 8192 + __LINE__);
    hc_combine_mix(m.mixer, Xc, bo_, inj_m_, y_, nullptr, Mb, s_);  // Xc materialised: the next draft step's hidden
    if (last_only) CUDA_CHECK(cudaMemcpyAsync(m.Xb, Xc, size_t(B) * kX * sizeof(bf16), cudaMemcpyDeviceToDevice, s_));
    head_compute(lm, y_, Mb, B, hseq, false, sparse, false, s_);
    chk_stage(s_, "mtp.head", 8192 + __LINE__);
  };
  if (graph)
    m.graphs.run({M, B, last_only, src_kind, sparse, rp.empty() ? 0 : 1, qsa_core_cluster(Mb, B, maxp), patch::hash()},
                 1, 256, s_, enqueue, [&](int) { enqueue(); });
  else
    enqueue();
  head_gather(B, sparse);
  m.last.resize(B);
  for (int b = 0; b < B; b++) m.last[b] = last_only ? b : lrow[b];  // the row of Xb holding sequence b's next hidden
}

// a prompt chunk's rows of one sequence (rows 0 … n − 1 of the last step): the head's caches (passes of ≤ kCall rows)
void Engine::feed(int slot, int pos0, const std::vector<int>& next) {
  if (!mtp_) qlog::fail("mtp", "MTP head not loaded (EngineCfg.mtp)");
  Mtp& m = *mtp_;
  m.h_temp.clear(), m.h_topp.clear(), m.h_minp.clear(), m.h_topk.clear(), m.h_seed.clear(), m.h_ctr.clear();
  const int n = int(next.size());
  for (int o = 0; o < n; o += kCall) {
    const int k = std::min(kCall, n - o);
    std::vector<int> pos(k), src(k), ids(next.begin() + o, next.begin() + o + k);
    for (int j = 0; j < k; j++) pos[j] = pos0 + o + j, src[j] = o + j;
    mtp_pass(pos, {slot}, {0, k}, src, &ids, 1, false);
  }
}

// core/spec's drafter: the head over each sequence's new rows (rows row0[b] … of the target's X, positions q.pos − n …,
// the token after each next[b]: its last q.last), then the chain — draft i at position q.pos + 1 + i drawn from the
// previous pass's row, fed back as the next pass's token (no host round trip). Each sequence drafts ndraft (fewer below
// its cap or near the context's end: positions pos + 2·drafts stay in the window); the chain runs to the most.
// P019 (sparse_logits, every sequence's sampling inside the records' reach): the passes leave candidate records and the
// draws read them — a row the records cannot decide (NaN / inf) makes the call again with full rows (positional
// caches: the same values).
void Engine::draft(const std::vector<SpecSeq*>& q, const std::vector<int>& row0, const std::vector<std::vector<int>>& next) {
  if (!mtp_ || !spec) qlog::fail("mtp", "draft: no MTP head (EngineCfg.mtp) or no round loop (Engine::spec)");
  Mtp& m = *mtp_;
  const int B = int(q.size());
  spec->qs_alloc();
  std::vector<int> nd(B), slot(B), hpos, hsrc, hids, fss{0};
  int k = 0;
  bool sp = patch::on(patch::sparse_logits);
  m.h_temp.resize(B), m.h_topp.resize(B), m.h_minp.resize(B), m.h_topk.resize(B), m.h_seed.resize(B);
  for (int b = 0; b < B; b++) {
    const SpecSeq& x = *q[b];
    const int want = x.cap > 1 ? std::min(c_.ndraft, x.cap - 1) : c_.ndraft;
    nd[b] = std::max(1, std::min(want, (c_.ctx - 1 - x.pos) / 2)), k = std::max(k, nd[b]);
    slot[b] = x.slot;
    m.h_temp[b] = x.temp, m.h_topp[b] = x.top_p, m.h_minp[b] = x.min_p, m.h_topk[b] = x.top_k, m.h_seed[b] = x.seed;
    sp = sp && sparse_ok(x.temp, x.top_k, x.top_p, kVocab);
    const int n = int(next[b].size());
    for (int j = 0; j < n; j++) hpos.push_back(x.pos - n + j), hsrc.push_back(row0[b] + j), hids.push_back(next[b][j]);
    fss.push_back(int(hids.size()));
  }
  m.h_ctr.resize(size_t(k) * B);
  for (int i = 0; i < k; i++)
    for (int b = 0; b < B; b++) m.h_ctr[size_t(i) * B + b] = uint64_t(q[b]->pos + i + 1);
  for (;;) {
    mtp_pass(hpos, slot, fss, hsrc, &hids, 1, sp);
    if (chain(q, nd, k, sp)) return;
    sp = false;  // P019: a head row held a NaN / inf — the same passes again with full rows
  }
}

bool Engine::chain(const std::vector<SpecSeq*>& q, const std::vector<int>& nd, int k, bool sp) {
  Mtp& m = *mtp_;
  const int B = int(q.size()), ND = c_.ndraft;
  const bool batch = B <= kGraphRows && patch::on(patch::step_graph);
  bool any_t = false;
  for (auto* x : q) any_t |= x->temp > 0.f;
  std::vector<int> slot(B), seq(B + 1), pos(B), src(B);
  for (int b = 0; b <= B; b++) seq[b] = b;
  for (int b = 0; b < B; b++) slot[b] = q[b]->slot;
  for (int i = 0; i < k; i++) {
    const uint64_t* ctr = m.ctr + size_t(i) * B;
    if (sp) sample_rows_sparse(cand_recv_, B, B, kVocab, m.temp, m.topk, m.topp, m.minp, m.seed, ctr, m.ids, nullptr, s_);
    else sample_rows(lg_, B, kVocab, m.temp, m.topk, m.topp, m.minp, m.seed, ctr, m.ids, nullptr, s_);
    CUDA_CHECK(cudaMemcpy2DAsync(m.drafts + i, size_t(k) * 4, m.ids, 4, 4, B, cudaMemcpyDeviceToDevice, s_));
    if (any_t) {  // q of the accept test (its drafts outlive this call): records + this rank's half, or the full row
      std::vector<CopyJob> cp;
      for (int b = 0; b < B; b++) {
        if (!(q[b]->temp > 0.f && i < nd[b])) continue;
        const size_t r = size_t(q[b]->slot) * ND + i;
        if (sp) {
          for (int h = 0; h < 2; h++)
            cp.push_back({spec->qc + (r * 2 + h) * kSparseRec, cand_recv_ + (size_t(h) * B + b) * kSparseRec,
                          kSparseRec * sizeof(SparseCand)});
          cp.push_back({spec->qs + r * kVocab, lg_half_ + (size_t(c_.rank) * B + b) * kVocabHalf, size_t(kVocabHalf) * 4});
        } else {
          cp.push_back({spec->qs + r * kVocab, lg_ + size_t(b) * kVocab, size_t(kVocab) * 4});
        }
      }
      dcopy(cp, batch);
    }
    if (i + 1 == k) break;
    for (int b = 0; b < B; b++) pos[b] = q[b]->pos + i, src[b] = i == 0 ? m.last[b] : b;
    mtp_pass(pos, slot, seq, src, nullptr, 0, sp);
  }
  std::vector<int> d(size_t(B) * k);
  CUDA_CHECK(cudaMemcpyAsync(d.data(), m.drafts, d.size() * 4, cudaMemcpyDeviceToHost, s_));
  CUDA_CHECK(cudaStreamSynchronize(s_));
  if (sp && std::find(d.begin(), d.end(), kSparseDense) != d.end()) return false;  // the full rows again
  for (int b = 0; b < B; b++) {
    SpecSeq& x = *q[b];
    x.drafts.assign(d.begin() + size_t(b) * k, d.begin() + size_t(b) * k + nd[b]);
    x.conf.clear(), x.qp.clear();
    Spec::QDraw& w = spec->qd[x.slot];
    w.prob = x.temp > 0.f, w.sparse = sp, w.t = x.temp, w.tp = x.top_p, w.mp = x.min_p, w.tk = x.top_k;
  }
  return true;
}

}  // namespace q38
