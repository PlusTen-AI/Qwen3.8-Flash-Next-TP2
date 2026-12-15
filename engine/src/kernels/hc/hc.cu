// hc.cu — hyper-connections, token embedding and PLE (see hc.h; arch spec §2.1–2.3, §2.7). HC = the hyper-connection
// library's HC skeleton (common kernels/mhc/hc_lib.cuh) with this model's policy and tensors:
// HC module = 4 kernels chained by programmatic dependent launch (each prefetches its weights before the wait):
//   K1 combine   grid (4 streams, M)      X ← bf16(X + bo·w_s) in place, rrms[m,s] = rsqrt(mean(X_s²) + eps)
//   K2 down      40 CTAs × 7 warps        partial[kc] = xn[:, 256-col chunk kc] · Wdᵀ   (324 rows: 320 lora + 4 inject)
//   K2b reduce   one thread per output    z = Σ_kc partial (kc ascending) → lora = bf16(silu(bf16(z)/4)), inj = bf16(z)
//   K3 up+mix    640 warps (160 CTAs)     G = bf16(lora · Wupᵀ) for a 16-row tile (4 hidden × 4 streams),
//                                         u = bf16(¼ Σ_s σ(G_s)·xn_s)
// xn = bf16(y + y·g), y = X'·rrms (grouped Gemma RMSNorm) is rebuilt identically in K2 and K3 (never stored).
// GEMMs: mma.sync m16n8k16 bf16 → fp32, weight rows on the MMA M side (pre-packed fragments, one 16 B load per lane),
// activation rows on the N side. A value's arithmetic is fixed by the shapes (k-steps ascending, 40 fixed K-chunks
// summed in order) and MMA columns are independent → deterministic and batch-invariant (never depends on M).
// PLE: n-gram hash → NVFP4 row lookup of this rank's table half (exact dequant) → caller all-reduces E →
// kv GEMV (same MMA scheme) → gate (bf16 materialisation points of the reference) → dilated conv + residual,
// state = last 9 inputs.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <functional>
#include <vector>

#include "kernels/hc/hc.h"
#include "core/log.h"
#include "model/patches.h"
#include "kernels/mhc/hc_lib.cuh"

namespace q38 {

namespace {

// the HC library's helpers and constants (kernels/mhc/hc_lib.cuh) that PLE and the embedding share
using hclib::b2f;
using hclib::bfr;
using hclib::block_sum;
using hclib::D;
using hclib::H;
using hclib::kChunkM;
using hclib::kXsW;
using hclib::launch;
using hclib::load8f;
using hclib::mma;
using hclib::pack2;
using hclib::pack8;
using hclib::pack_tiles;
using hclib::pdl_launch;
using hclib::pdl_wait;
using hclib::sigm;
using hclib::to_dev;
using hclib::unpack8;

constexpr int kPleHeads = 16, kPleDim = 160, kPleRowB = 80, kPleSclB = 10, kKvN = D + H;  // kv rows 12800
constexpr int kPleChunk = kPleCinRows;               // PLE rows per pass above kChunkM (workspace rows)

// ---- generic bf16 GEMV (PLE kv projection): y[M, N] = x[M, K] · Wᵀ, one warp per 16-row tile, full K ------------
template <int NT>
__global__ void __launch_bounds__(128) k_gemv(const uint4* __restrict__ W, const bf16* x, bf16* y, int M, int N,
                                               int KS) {
  extern __shared__ __align__(16) uint32_t xs[];  // x chunk [NT·8][256 (+8)] bf16
  constexpr int PF = 8;
  const int w = threadIdx.x >> 5, lane = threadIdx.x & 31, gq = lane >> 2, tq = lane & 3;
  const int tile = blockIdx.x * 4 + w, K = KS * 16;
  const uint4* wp = W + size_t(tile) * KS * 32 + lane;
  uint4 a[PF];
#pragma unroll
  for (int p = 0; p < PF; p++) a[p] = __ldcs(wp + p * 32);
  float c[NT][4] = {};
  for (int c0 = 0; c0 < KS; c0 += 16) {
    __syncthreads();
    for (int i = threadIdx.x; i < NT * 8 * 32; i += 128) {
      const int m = i >> 5, v = i & 31;
      uint4 o = make_uint4(0u, 0u, 0u, 0u);
      if (m < M) o = *reinterpret_cast<const uint4*>(x + size_t(m) * K + c0 * 16 + 8 * v);
      *reinterpret_cast<uint4*>(xs + m * kXsW + 4 * v) = o;
    }
    __syncthreads();
#pragma unroll
    for (int jj = 0; jj < 16; jj++) {
      const uint4 cur = a[jj % PF];
      if (c0 + jj + PF < KS) a[jj % PF] = __ldcs(wp + (c0 + jj + PF) * 32);
#pragma unroll
      for (int nt = 0; nt < NT; nt++)
        mma(c[nt], cur, xs[(nt * 8 + gq) * kXsW + jj * 8 + tq], xs[(nt * 8 + gq) * kXsW + jj * 8 + tq + 4]);
    }
  }
#pragma unroll
  for (int nt = 0; nt < NT; nt++)
#pragma unroll
    for (int h = 0; h < 2; h++)
#pragma unroll
      for (int e = 0; e < 2; e++) {
        const int m = nt * 8 + 2 * tq + e, n = tile * 16 + gq + 8 * h;
        if (m < M) y[size_t(m) * N + n] = __float2bfloat16_rn(c[nt][2 * h + e]);
      }
}

__global__ void __launch_bounds__(320) k_embed(const bf16* table, int lo, const int* ids, bf16* out) {
  const int m = blockIdx.x, t = threadIdx.x, r = ids[m] - lo;
  uint4 v = make_uint4(0u, 0u, 0u, 0u);
  if (r >= 0 && r < kVocabHalf) v = reinterpret_cast<const uint4*>(table + size_t(r) * H)[t];
  reinterpret_cast<uint4*>(out + size_t(m) * H)[t] = v;
}

// ---- PLE ------------------------------------------------------------------------------------------------------
struct NgCfg {
  unsigned long long mul[3], size[kPleHeads], off[kPleHeads];
  long long lo, hi;  // table rows of this rank [lo, hi)
  float gs;          // NVFP4 global scale (weight_scale_2)
  int eos;
};

// heads 0..7 bigram, 8..15 trigram; predecessors behind the first EOS are EOS (ids ≥ 0, products < 2^63)
__device__ __forceinline__ long long ng_id(const NgCfg& c, int g, int t0, int p1, int p2) {
  if (p1 == c.eos) p2 = c.eos;
  unsigned long long mx = (unsigned long long)t0 * c.mul[0] ^ (unsigned long long)p1 * c.mul[1];
  if (g >= 8) mx ^= (unsigned long long)p2 * c.mul[2];
  return (long long)(mx % c.size[g] + c.off[g]);
}

__global__ void __launch_bounds__(320) k_ple_lookup(NgCfg c, const uint8_t* __restrict__ packed,
                                                    const uint8_t* __restrict__ scales, const int* ids, const int* prev,
                                                    bf16* E, long long* ids_out) {
  __shared__ long long sid[kPleHeads];
  const int m = blockIdx.x, t = threadIdx.x;
  if (t < kPleHeads) {
    const long long id = ng_id(c, t, ids[m], prev[2 * m + 1], prev[2 * m]);
    sid[t] = id;
    if (ids_out) ids_out[m * kPleHeads + t] = id;
  }
  __syncthreads();
  if (!E) return;
  const int g = t / 20, v = t - g * 20;  // head, 8-value group
  const long long id = sid[g];
  uint4 o = make_uint4(0u, 0u, 0u, 0u);
  if (id >= c.lo && id < c.hi) {
    const size_t row = size_t(id - c.lo);
    const uint32_t pk = *reinterpret_cast<const uint32_t*>(packed + row * kPleRowB + 4 * v);
    const float sc = e4m3_to_float(scales[row * kPleSclB + (v >> 1)]) * c.gs;  // reference: (fp32(scale)·global)·LUT
    float f[8];
#pragma unroll
    for (int e = 0; e < 8; e++) f[e] = e2m1_to_float((pk >> (4 * e)) & 15u) * sc;
    o = pack8(f);
  }
  reinterpret_cast<uint4*>(E + size_t(m) * H + g * kPleDim)[v] = o;
}

// gate per (stream, row): the reference's ple_gate materialisation points (kn, qn, prod, dot, d, √|d|, g, gated → bf16)
__global__ void __launch_bounds__(320) k_ple_gate(const bf16* kv, const bf16* X, const float* nk, const float* nq,
                                                  const float* nc, bf16* gated, bf16* cin) {
  __shared__ float red[10];
  const int s = blockIdx.x, m = blockIdx.y, t = threadIdx.x, o = s * H + 8 * t;
  float k[8], q[8], v[8], wk[8], wq[8], wc[8];
  unpack8(*reinterpret_cast<const uint4*>(kv + size_t(m) * kKvN + o), k);
  unpack8(*reinterpret_cast<const uint4*>(kv + size_t(m) * kKvN + D + 8 * t), v);
  unpack8(*reinterpret_cast<const uint4*>(X + size_t(m) * D + o), q);
  load8f(nk + o, wk), load8f(nq + o, wq), load8f(nc + o, wc);
  float sk = 0.f, sq = 0.f;
#pragma unroll
  for (int e = 0; e < 8; e++) sk = __fmaf_rn(k[e], k[e], sk), sq = __fmaf_rn(q[e], q[e], sq);
  sk = block_sum<10>(sk, red);
  sq = block_sum<10>(sq, red);
  const float rk = rsqrtf(sk / float(H) + kEps), rq = rsqrtf(sq / float(H) + kEps);
  float dp = 0.f;
#pragma unroll
  for (int e = 0; e < 8; e++) {
    const float kn = bfr(__fmul_rn(__fmul_rn(k[e], rk), 1.f + wk[e]));
    const float qn = bfr(__fmul_rn(__fmul_rn(q[e], rq), 1.f + wq[e]));
    dp += bfr(__fmul_rn(kn, qn));
  }
  dp = block_sum<10>(dp, red);
  const float d = bfr(__fdiv_rn(bfr(dp), sqrtf(float(H))));
  const float sg = d > 0.f ? 1.f : (d < 0.f ? -1.f : 0.f);
  const float gg = bfr(sigm(sg * bfr(sqrtf(fmaxf(fabsf(d), 1e-6f)))));
  float ss = 0.f;
#pragma unroll
  for (int e = 0; e < 8; e++) v[e] = bfr(__fmul_rn(gg, v[e])), ss = __fmaf_rn(v[e], v[e], ss);
  ss = block_sum<10>(ss, red);
  const float rg = rsqrtf(ss / float(H) + kEps);
  float cv[8];
#pragma unroll
  for (int e = 0; e < 8; e++) cv[e] = __fmul_rn(__fmul_rn(v[e], rg), 1.f + wc[e]);
  *reinterpret_cast<uint4*>(gated + size_t(m) * D + o) = pack8(v);
  *reinterpret_cast<uint4*>(cin + size_t(m) * D + o) = pack8(cv);
}

// dilated short conv (k=4, dilation 3) per (sequence, 256 channels): taps c[t-9], c[t-6], c[t-3], c[t]; then
// X ← bf16(X + bf16(gated + bf16(silu(bf16(conv))))); state ← last 9 conv inputs (oldest first).
__global__ void __launch_bounds__(256) k_ple_conv(bf16* X, const bf16* gated, const bf16* cin, const bf16* cw,
                                                  bf16* const* state, const int* seq_start) {
  constexpr int SL = 9;
  const int b = blockIdx.x, c = blockIdx.y * 256 + threadIdx.x;
  const int j0 = seq_start[b], T = seq_start[b + 1] - j0;
  bf16* st = state[b];
  float w[4];
#pragma unroll
  for (int k = 0; k < 4; k++) w[k] = b2f(cw[c * 4 + k]);
  bf16 old[SL];
#pragma unroll
  for (int i = 0; i < SL; i++) old[i] = st[size_t(i) * D + c];
  auto tap = [&](int h) -> bf16 {  // window position h: state for h < 9, else in-step conv input j0 + h - 9
    if (h < SL) {
      bf16 r = old[0];
#pragma unroll
      for (int i = 1; i < SL; i++) if (h == i) r = old[i];
      return r;
    }
    return cin[size_t(j0 + h - SL) * D + c];
  };
  for (int j = 0; j < T; j++) {
    float acc = 0.f;
#pragma unroll
    for (int k = 0; k < 4; k++) acc = __fmaf_rn(w[k], b2f(tap(j + 3 * k)), acc);
    const float cv = bfr(acc), y = bfr(cv * sigm(cv));
    const size_t o = size_t(j0 + j) * D + c;
    const float p = bfr(b2f(gated[o]) + y);
    X[o] = __float2bfloat16_rn(b2f(X[o]) + p);
  }
  bf16 nw[SL];
#pragma unroll
  for (int i = 0; i < SL; i++) nw[i] = tap(T + i);
#pragma unroll
  for (int i = 0; i < SL; i++) st[size_t(i) * D + c] = nw[i];
}

#include "kernels/hc/ple_prefill.cuh"  // large-M PLE kernels (namespace pre)

std::vector<float> to_f32(const Weights& W, const std::string& name, size_t n) {
  const auto& ti = W.info(name);
  auto b = W.slice(name);
  std::vector<float> f(n);
  if (ti.dtype == "F32" && b.size() == n * 4) {
    std::memcpy(f.data(), b.data(), n * 4);
  } else if (ti.dtype == "BF16" && b.size() == n * 2) {
    for (size_t i = 0; i < n; i++) {
      uint32_t u = uint32_t(reinterpret_cast<const uint16_t*>(b.data())[i]) << 16;
      std::memcpy(&f[i], &u, 4);
    }
  } else {
    qlog::fail("hc", "%s: dtype %s · %zu B (expected %zu elements)", name.c_str(), ti.dtype.c_str(), b.size(), n);
  }
  return f;
}

std::vector<uint8_t> bf16_rows(const Weights& W, const std::string& name, int64_t n, int64_t k) {
  const auto& ti = W.info(name);
  if (ti.dtype != "BF16" || ti.shape.size() < 2 || ti.shape[0] != n || ti.shape[1] != k)
    qlog::fail("hc", "%s: %s, expected BF16 [%lld,%lld]", name.c_str(), ti.dtype.c_str(), (long long)n, (long long)k);
  return W.slice(name);
}

}  // namespace

// ---- HC ---------------------------------------------------------------------------------------------------------
HcW hc_upload(const Weights& W, const std::string& prefix, bool inject) {
  static bool once = false;  // PLE's large-M GEMM smem (set with the HC kernels' at the first upload, as before)
  if (!once) {
    CUDA_CHECK(cudaFuncSetAttribute(pre::k_gemm, cudaFuncAttributeMaxDynamicSharedMemorySize, pre::kGbSmem));
    once = true;
  }
  const auto norm = to_f32(W, prefix + ".hc_norm.weight", D);
  const auto dn = bf16_rows(W, prefix + ".input_mix_weight_down.weight", kHcRank, D);
  const auto up = bf16_rows(W, prefix + ".input_mix_weight_up.weight", D, kHcRank);
  std::vector<uint8_t> ib;
  if (inject) ib = bf16_rows(W, prefix + ".block_inject_weight.weight", kStreams, D);
  return hclib::upload(norm.data(), reinterpret_cast<const uint16_t*>(dn.data()),
                       inject ? reinterpret_cast<const uint16_t*>(ib.data()) : nullptr,
                       reinterpret_cast<const uint16_t*>(up.data()), inject, patch::on(patch::hc_pack12));
}

size_t hc_pack_bytes(const HcW& w) { return hclib::pack_bytes(w); }
std::string hc_pack_stats() { return hclib::pack_stats(); }

void hc_combine_mix(const HcW& w, bf16* X, const bf16* bo, const bf16* inj_prev, bf16* u, bf16* inj_out, int M,
                    cudaStream_t s) {
  hclib::combine_mix(w, X, bo, inj_prev, u, inj_out, M, s, patch::on(patch::hc_fused_prefill), patch::on(patch::hc_pack12),
                     patch::on(patch::hc_after_ar_pdl));
}

void hc_combine(bf16* X, const bf16* bo, const bf16* inj, int M, cudaStream_t s) { hclib::combine(X, bo, inj, M, s); }

void hc_expand(const bf16* x0, bf16* X, int M, cudaStream_t s) { hclib::expand(x0, X, M, s); }

void embed_lookup(const bf16* table_half, int rank, const int* ids, bf16* out, int M, cudaStream_t s) {
  if (M > 0) k_embed<<<M, 320, 0, s>>>(table_half, rank * kVocabHalf, ids, out);
}

// media rows: out[rows[k]] = src[k] (a full embedding row), or 0 where src[k] is null (the other rank)
__global__ void k_embed_media(bf16* out, const int* rows, const bf16* const* src) {
  const int k = blockIdx.x;
  uint4* o = reinterpret_cast<uint4*>(out + size_t(rows[k]) * kHidden);
  const uint4* sp = reinterpret_cast<const uint4*>(src[k]);
  for (int i = threadIdx.x; i < kHidden / 8; i += blockDim.x) o[i] = sp ? sp[i] : make_uint4(0, 0, 0, 0);
}

void embed_media(bf16* out, const int* rows, const bf16* const* src, int K, cudaStream_t s) {
  if (K > 0) k_embed_media<<<K, 320, 0, s>>>(out, rows, src);
}

const bf16* hc_last_lora() { return hclib::g_ws.lora; }

// ---- PLE ----------------------------------------------------------------------------------------------------------
struct PleW {
  NgCfg cfg;
  uint8_t* packed = nullptr;  // [rows, 80] e2m1 pairs (low nibble = even value)
  uint8_t* scales = nullptr;  // [rows, 10] e4m3 per 16 values
  uint4* kv = nullptr;        // key_proj ‖ value_proj [12800, 2560], packed fragments
  float *nk = nullptr, *nq = nullptr, *nc = nullptr;  // norm_key/query/conv [10240] fp32
  bf16* conv_w = nullptr;     // [10240, 4]
  int cap = 0;                // rows of the workspaces (kPleChunk)
  bf16 *kvb = nullptr, *gated = nullptr, *cin = nullptr;
};

static void ple_alloc(PleW* w) {  // workspaces once (upload / clone), never inside ple_apply
  w->cap = std::max(kChunkM, kPleChunk);
  CUDA_CHECK(cudaMalloc(&w->kvb, sizeof(bf16) * w->cap * kKvN));
  CUDA_CHECK(cudaMalloc(&w->gated, sizeof(bf16) * w->cap * D));
  CUDA_CHECK(cudaMalloc(&w->cin, sizeof(bf16) * w->cap * D));
}

PleW* ple_upload(const Weights& W, int rank) {
  const std::string p = "model.language_model.layers.1.ple.", e = p + "ple_embedding.";
  auto* w = new PleW();
  NgCfg& c = w->cfg;
  {
    auto i64 = [&](const std::string& n, int cnt) {
      auto b = W.slice(e + n);
      if (W.info(e + n).dtype != "I64" || b.size() != size_t(cnt) * 8) qlog::fail("ple", "%s: expected I64 [%d]", n.c_str(), cnt);
      std::vector<long long> v(cnt);
      std::memcpy(v.data(), b.data(), b.size());
      return v;
    };
    auto mu = i64("layer_multipliers", 3), sz = i64("ngram_heads_vocab_sizes", kPleHeads),
         of = i64("ngram_heads_offsets", kPleHeads);
    // spec §2.3 defaults (seed 1234, dense layer 0) — the checkpoint buffers win, a difference is reported
    const long long mu0[3] = {23703573157769LL, 20109073645365LL, 8052911324071LL};
    if (mu[0] != mu0[0] || mu[1] != mu0[1] || mu[2] != mu0[2]) qlog::warn("ple", "layer_multipliers ≠ default");
    long long tot = 0;
    for (int g = 0; g < kPleHeads; g++) {
      if (of[g] != tot) qlog::warn("ple", "ngram_heads_offsets[%d] %lld ≠ cumulative %lld", g, of[g], tot);
      tot += sz[g];
    }
    const long long padded = (tot + 127) / 128 * 128, half = padded / 2;
    for (int i = 0; i < 3; i++) c.mul[i] = (unsigned long long)mu[i];
    for (int g = 0; g < kPleHeads; g++) c.size[g] = (unsigned long long)sz[g], c.off[g] = (unsigned long long)of[g];
    c.lo = half * rank, c.hi = half * (rank + 1);
    c.eos = kEos;  // (model/consts.h: the step fills the predecessors before the sequence with it)
    float gs;
    auto b = W.slice(e + "ngram_embedding.weight_scale_2");
    std::memcpy(&gs, b.data(), 4);
    c.gs = gs;
    // table half: shards 64r .. 64r+63 (own:r), 2,500,012 rows each
    const long long rows = c.hi - c.lo;
    CUDA_CHECK(cudaMalloc(&w->packed, size_t(rows) * kPleRowB));
    CUDA_CHECK(cudaMalloc(&w->scales, size_t(rows) * kPleSclB));
    long long r0 = 0;
    for (int k = 64 * rank; k < 64 * (rank + 1); k++) {
      const std::string sh = e + "ngram_embedding.shard_" + std::to_string(k);
      std::vector<int64_t> s1, s2;
      auto pk = W.slice(sh + ".weight", &s1);
      auto sc = W.slice(sh + ".weight_scale", &s2);
      if (s1.size() != 2 || s1[1] != kPleRowB || s2.size() != 2 || s2[1] != kPleSclB || s1[0] != s2[0] ||
          r0 + s1[0] > rows)
        qlog::fail("ple", "shard_%d has a wrong shape (rank %d)", k, rank);
      CUDA_CHECK(cudaMemcpy(w->packed + size_t(r0) * kPleRowB, pk.data(), pk.size(), cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMemcpy(w->scales + size_t(r0) * kPleSclB, sc.data(), sc.size(), cudaMemcpyHostToDevice));
      r0 += s1[0];
    }
    if (r0 != rows) qlog::fail("ple", "table rows %lld ≠ %lld (rank %d)", r0, rows, rank);
  }
  {
    auto kb = bf16_rows(W, p + "key_proj.weight", D, H), vb = bf16_rows(W, p + "value_proj.weight", H, H);
    const uint16_t *kp = reinterpret_cast<const uint16_t*>(kb.data()), *vp = reinterpret_cast<const uint16_t*>(vb.data());
    auto t = pack_tiles(kKvN / 16, H, [&](int tl, int r) {
      const int n = tl * 16 + r;
      return n < D ? kp + size_t(n) * H : vp + size_t(n - D) * H;
    });
    w->kv = to_dev<uint4>(t.data(), t.size() * 2);
  }
  w->nk = to_dev<float>(to_f32(W, p + "norm_key.weight", D).data(), sizeof(float) * D);
  w->nq = to_dev<float>(to_f32(W, p + "norm_query.weight", D).data(), sizeof(float) * D);
  w->nc = to_dev<float>(to_f32(W, p + "norm_conv.weight", D).data(), sizeof(float) * D);
  {
    auto cb = bf16_rows(W, p + "conv1d.weight", D, 1);
    if (cb.size() != size_t(D) * 4 * 2) qlog::fail("ple", "expected conv1d.weight [10240,1,4]");
    w->conv_w = to_dev<bf16>(cb.data(), cb.size());
  }
  ple_alloc(w);
  return w;
}

void ple_lookup(const PleW* w, const int* ids, const int* prev, bf16* E, int M, cudaStream_t s) {
  if (M > 0) k_ple_lookup<<<M, 320, 0, s>>>(w->cfg, w->packed, w->scales, ids, prev, E, nullptr);
}

void ple_ngram_ids(const PleW* w, const int* ids, const int* prev, long long* out, int M, cudaStream_t s) {
  if (M > 0) k_ple_lookup<<<M, 320, 0, s>>>(w->cfg, w->packed, w->scales, ids, prev, (bf16*)nullptr, out);
}

void ple_apply(const PleW* w, bf16* X, const bf16* E, bf16* const* conv_state, const int* seq_start, int B, int M,
               cudaStream_t s) {
  if (M <= 0) return;
  if (M > kChunkM) {  // prefill: passes of ≤ kPleChunk rows (kv GEMM, gate, row-parallel conv, state advance)
    if (M > kHcMaxRows) qlog::fail("ple", "M %d > %d", M, kHcMaxRows);
    for (int r0 = 0; r0 < M; r0 += kPleChunk) {
      const int rows = std::min(kPleChunk, M - r0), mt = cdiv(rows, 128), ntl = cdiv(kKvN, 128);
      pre::k_gemm<<<mt * ntl, 256, pre::kGbSmem, s>>>(w->kv, E + size_t(r0) * H, w->kvb, rows, kKvN, H, mt, ntl);
      k_ple_gate<<<dim3(kStreams, rows), 320, 0, s>>>(w->kvb, X + size_t(r0) * D, w->nk, w->nq, w->nc, w->gated, w->cin);
      pre::k_ple_conv_rows<<<dim3(rows, D / 256), 256, 0, s>>>(X, w->gated, w->cin, w->conv_w, conv_state, seq_start, B, r0);
      pre::k_ple_state<<<dim3(B, D / 256), 256, 0, s>>>(w->cin, conv_state, seq_start, r0, r0 + rows);
    }
    CUDA_CHECK(cudaGetLastError());
    return;
  }
  for (int m0 = 0; m0 < M; m0 += kChunkM) {
    const int mc = std::min(kChunkM, M - m0), nt = cdiv(mc, 8);
#define Q38_KV(NT)                                                                                              \
  k_gemv<NT><<<kKvN / 64, 128, size_t(NT) * 8 * kXsW * 4, s>>>(w->kv, E + size_t(m0) * H,                     \
                                                               w->kvb + size_t(m0) * kKvN, mc, kKvN, H / 16);
    HC_NT_SWITCH(nt, Q38_KV)
#undef Q38_KV
  }
  k_ple_gate<<<dim3(kStreams, M), 320, 0, s>>>(w->kvb, X, w->nk, w->nq, w->nc, w->gated, w->cin);
  k_ple_conv<<<dim3(B, D / 256), 256, 0, s>>>(X, w->gated, w->cin, w->conv_w, conv_state, seq_start);
}

const bf16* ple_last_kv(const PleW* w) { return w->kvb; }
const bf16* ple_last_cin(const PleW* w) { return w->cin; }

PleW* ple_debug_clone(const PleW* w, bool round_norms) {
  auto* c = new PleW(*w);
  ple_alloc(c);
  if (round_norms)
    for (float** p : {&c->nk, &c->nq, &c->nc}) {
      std::vector<float> h(D);
      CUDA_CHECK(cudaMemcpy(h.data(), *p, D * 4, cudaMemcpyDeviceToHost));
      for (auto& v : h) v = __bfloat162float(__float2bfloat16_rn(v));
      *p = to_dev<float>(h.data(), D * 4);
    }
  return c;
}

}  // namespace q38
