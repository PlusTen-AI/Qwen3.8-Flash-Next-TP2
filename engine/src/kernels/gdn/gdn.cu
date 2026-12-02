// gdn.cu — Gated DeltaNet core (arch spec §2.4): Qwen's policy of the common delta-rule library
// (kernels/delta/delta.cuh: decode / verify / commit, one fused launch a call) and the P2503 prefill kernel.
//
// Library policy (GdnPolicy below): 8 k-heads × 3 v-heads (cluster 3 · NC = the v-heads of one k-head × 2 V-halves),
// chunks of 16 rows on chip, e^g one per v-head = exp(A·softplus(a + dt_bias)) with IEEE expf / logf, β and the output
// gate by IEEE sigmoid, conv products rounded to bf16 and summed in fp32 (vLLM's causal_conv1d_update), l2norm
// x / sqrt(Σx² + 1e-6), PDL entry only when P380 asks; records field after field (eg [16][24] | dl [16][24][128] |
// k [16][8][128] | x [16][5120]).
// Numerics follow vLLM's decode path (causal_conv1d_update + fused_recurrent packed decode + layernorm_guard):
// conv products rounded to bf16, summed in fp32, conv output bf16; fp32 recurrence; o rounded to bf16 before the norm.
// Alignment: qkvz/ba/core rows, S and conv state 16-B aligned (cudaMalloc'd arrays; row sizes are multiples of 16 B).
// Speculative rows (gdn.h): gdn_core_spec = the library's verify (S / conv only read, a per-row record);
// gdn_commit = its commit; P2504 gdn_fused_commit: gdn_core_spec_pending = its verify with the pending rows applied
// first.
#include "kernels/gdn/gdn.h"

#include <cooperative_groups.h>

#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

#include "core/log.h"
#include "kernels/delta/delta.cuh"
#include "kernels/misc/p380_pdl.cuh"
#include "model/patches.h"

namespace cg = cooperative_groups;

namespace q38 {
namespace {

constexpr int kNC = delta::kNC;        // CTAs per v-head
constexpr int kThreads = delta::kThreads, kWarps = delta::kWarps;
constexpr int kTC = 16;                // tokens per on-chip chunk
constexpr int kQKVZ = 8192, kQKV = 5120, kZ0 = 5120, kV0 = 2048, kCore = 3072;
constexpr float kQScale = 0.08838834764831845f;  // 128^-0.5
using delta::bf;
using delta::cl_arrive;
using delta::cl_wait;
using delta::cp16;
using delta::cp_commit;
using delta::cp_wait;
using delta::dot4;
using delta::row_sum8;
using delta::warp_sum;

// The library policy (kernels/delta/delta.cuh) — the bits of this engine's gdn_core_kernel / gdn_commit_kernel before
// the library.
struct GdnPolicy {
  static constexpr int kH = 24, kHK = 8, kTC = q38::kTC, kMinBlocks = 1, kRecRows = kGdnRecRows;
  static constexpr long kRecEg = 24, kRecDl = 24 * 128, kRecK = 8 * 128, kRecX = kQKV;
  using ConvW = bf16;
  static constexpr delta::Conv kConv = delta::Conv::bfp;
  static constexpr bool kGateCh = false;
  static constexpr delta::Gate kGate = delta::Gate::softplus;
  static constexpr float kGateLB = 0.f;
  static constexpr delta::L2 kL2 = delta::L2::div;
  static constexpr float kL2Eps = 1e-6f;
  static constexpr delta::Sig kSig = delta::Sig::ieee;
  static constexpr float kNormEps = kEps;
  static constexpr bool kPdlAlways = false;
};
static_assert(delta::Shape<GdnPolicy>::QKV == kQKV && 24 * 128 == kCore && 2 * 8 * 128 == kV0, "GDN shape");

delta::Consts<GdnPolicy> gdn_consts(const GdnW& w) { return {w.conv_w, w.A, w.dt_bias, w.norm_w}; }
delta::In gdn_in(const bf16* qkvz, const bf16* ba) {  // q|k|v and z of qkvz, b | a of ba
  delta::In in;
  in.qkv = qkvz, in.ld_qkv = kQKVZ;
  in.beta = ba, in.ld_beta = 48;
  in.g = ba + 24, in.ld_g = 48;
  in.z = qkvz + kZ0, in.ld_z = kQKVZ;
  return in;
}

#include "kernels/gdn/p005_gdn_fast_prefill.cuh"  // P2503 gdn_fast_prefill: warp-specialised long-T variant

// P2503: rows per sequence (M / B) from which the patch kernel is used (crossover on GB10: B=1 ~10 rows, B=2…8 ~32)
int fast_min_rows = 32;

float bf16_host(const uint8_t* p) {
  uint16_t u;
  std::memcpy(&u, p, 2);
  uint32_t x = uint32_t(u) << 16;
  float f;
  std::memcpy(&f, &x, 4);
  return f;
}

std::vector<float> to_f32(const Weights& W, const std::string& name, const std::vector<uint8_t>& b) {
  const std::string& dt = W.info(name).dtype;
  std::vector<float> f;
  if (dt == "BF16") {
    for (size_t i = 0; i < b.size(); i += 2) f.push_back(bf16_host(b.data() + i));
  } else if (dt == "F32") {
    f.resize(b.size() / 4);
    std::memcpy(f.data(), b.data(), b.size());
  } else {
    qlog::fail("gdn", "%s dtype %s", name.c_str(), dt.c_str());
  }
  return f;
}

}  // namespace

GdnW gdn_upload(const Weights& W, int layer) {
  gdn_p005_prepare();
  const std::string p = "model.language_model.layers." + std::to_string(layer) + ".linear_attn.";
  auto get = [&](const std::string& n, size_t numel, bool bf16_only) {
    std::vector<int64_t> sh;
    auto b = W.slice(p + n, &sh);
    size_t e = 1;
    for (auto d : sh) e *= size_t(d);
    if (e != numel || (bf16_only && W.info(p + n).dtype != "BF16"))
      qlog::fail("gdn", "%s%s: %zu elements, dtype %s", p.c_str(), n.c_str(), e, W.info(p + n).dtype.c_str());
    return b;
  };
  const auto cw = get("conv1d.weight", 5120 * 4, true), nw = get("norm.weight", 128, true);
  const auto al = to_f32(W, p + "A_log", get("A_log", 24, false));
  const auto dt = to_f32(W, p + "dt_bias", get("dt_bias", 24, false));
  std::vector<float> A(24);
  for (int h = 0; h < 24; h++) A[h] = -std::exp(al[h]);
  // one block: conv_w [5120,4] bf16 | norm_w [128] bf16 | A [24] f32 | dt_bias [24] f32
  const size_t oc = 0, on = cw.size(), oa = on + nw.size(), od = oa + 96, tot = od + 96;
  uint8_t* d = nullptr;
  CUDA_CHECK(cudaMalloc(&d, tot));
  std::vector<uint8_t> h(tot);
  std::memcpy(h.data() + oc, cw.data(), cw.size());
  std::memcpy(h.data() + on, nw.data(), nw.size());
  std::memcpy(h.data() + oa, A.data(), 96);
  std::memcpy(h.data() + od, dt.data(), 96);
  CUDA_CHECK(cudaMemcpy(d, h.data(), tot, cudaMemcpyHostToDevice));
  GdnW g;
  g.conv_w = reinterpret_cast<const bf16*>(d + oc);
  g.norm_w = reinterpret_cast<const bf16*>(d + on);
  g.A = reinterpret_cast<const float*>(d + oa);
  g.dt_bias = reinterpret_cast<const float*>(d + od);
  return g;
}

void gdn_core_tap(const GdnW& w, const bf16* qkvz, const bf16* ba, bf16* core, bf16* o, GdnState* const* states,
                  const int* seq_start, int B, int M, cudaStream_t s) {
  if (B <= 0) return;
  if (M >= B * fast_min_rows && patch::on(patch::gdn_fast_prefill)) {
    gdn_core_p005(w, qkvz, ba, core, o, states, seq_start, B, s);
    return;
  }
  delta::launch_dec<GdnPolicy, false, false>(gdn_consts(w), gdn_in(qkvz, ba), core, o, states, nullptr, nullptr,
                                             nullptr, seq_start, B, p380::on(M), s);
}

size_t gdn_rec_bytes() {
  return size_t(kGdnRecRows) * ((24 + 24 * 128 + 8 * 128) * sizeof(float) + kQKV * sizeof(bf16));
}

GdnRec gdn_rec_at(void* base) {  // eg | dl | k | x; every offset a multiple of 16 B
  GdnRec r;
  r.eg = static_cast<float*>(base);
  r.dl = r.eg + kGdnRecRows * 24;
  r.k = r.dl + kGdnRecRows * 24 * 128;
  r.x = reinterpret_cast<bf16*>(r.k + kGdnRecRows * 8 * 128);
  return r;
}

void gdn_core_spec(const GdnW& w, const bf16* qkvz, const bf16* ba, bf16* core, GdnState* const* states,
                   GdnRec* const* recs, const int* seq_start, int B, int M, cudaStream_t s) {
  if (B <= 0) return;
  if (M > B * kGdnRecRows) qlog::fail("gdn", "gdn_core_spec: %d rows > %d sequences × %d", M, B, kGdnRecRows);
  delta::launch_dec<GdnPolicy, true, false>(gdn_consts(w), gdn_in(qkvz, ba), core, nullptr, states, recs, nullptr,
                                            nullptr, seq_start, B, p380::on(M), s);
}

void gdn_core_spec_pending(const GdnW& w, const bf16* qkvz, const bf16* ba, bf16* core, GdnState* const* states,
                           GdnRec* const* recs, GdnRec* const* pend, const int* npend, const int* seq_start, int B,
                           int M, cudaStream_t s) {
  if (B <= 0) return;
  if (M > B * kGdnRecRows) qlog::fail("gdn", "gdn_core_spec_pending: %d rows > %d sequences × %d", M, B, kGdnRecRows);
  delta::launch_dec<GdnPolicy, true, true>(gdn_consts(w), gdn_in(qkvz, ba), core, nullptr, states, recs, pend,
                                           npend, seq_start, B, p380::on(M), s);
}

void gdn_commit(GdnState* const* states, GdnRec* const* recs, const int* n, int L, int B, cudaStream_t s) {
  delta::launch_commit<GdnPolicy>(states, recs, n, L, B, s);
}

int gdn_set_fast_min_rows(int rows) {
  const int old = fast_min_rows;
  fast_min_rows = rows;
  return old;
}

void gdn_core(const GdnW& w, const bf16* qkvz, const bf16* ba, bf16* core, GdnState* const* states,
              const int* seq_start, int B, int M, cudaStream_t s) {
  gdn_core_tap(w, qkvz, ba, core, nullptr, states, seq_start, B, M, s);
}

}  // namespace q38
