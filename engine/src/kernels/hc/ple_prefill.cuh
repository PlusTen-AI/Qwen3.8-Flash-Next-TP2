// ple_prefill.cuh — large-M (prefill) kernels of PLE (included by hc.cu inside its anonymous namespace): the kv GEMM
// and the conv rows / state. Bitwise contract: as the decode kernels (k_gemv, k_ple_conv) for the same row.
#pragma once

namespace pre {

using hclib::pre::cp_commit;
using hclib::pre::cp_wait;
using hclib::pre::cpz;
using hclib::pre::ldsm4;

// ---- natural-layout bf16 GEMM (PLE kv, large M): y[M, N] = x[M, K] · Wᵀ -----------------------------------------
// As k_gemv per output: one MMA chain over all K/16 steps from 0 (pack_tiles fragments, weights on the M side).
// CTA = 128 weight rows (8 tiles) × 128 rows, warp = 32 weight rows × 64 rows; BK = 32 per stage, 4 stages.
constexpr int kGbK = 32, kGbSt = 4, kGbXp = kGbK * 2 + 16;  // x row pitch 80 B: 8 rows hit 8 distinct 16-B bank groups
constexpr int kGbW = 8 * 2 * 512, kGbX = 128 * kGbXp, kGbStage = kGbW + kGbX, kGbPitch = 128 + 8;
constexpr int kGbSmem = std::max(kGbSt * kGbStage, 128 * kGbPitch * 2);

__global__ void __launch_bounds__(256, 1) k_gemm(const uint4* __restrict__ W, const bf16* x, bf16* y, int M, int N,
                                                 int K, int MT, int NTl) {
  extern __shared__ __align__(128) uint8_t sm[];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int wn = warp & 3, wm = warp >> 2;
  constexpr int GM = 8;  // grouped raster as the linear prefill kernel
  const int per = GM * NTl, grp = blockIdx.x / per, fm = grp * GM, gm = min(MT - fm, GM);
  const int rem = blockIdx.x - grp * per, mt = fm + rem % gm, nt = rem / gm;
  const int KS = K / 16, T0 = nt * 8, m0 = mt * 128, nchk = K / kGbK, tiles = N / 16;

  auto load = [&](int c, int buf) {
    uint8_t* st = sm + buf * kGbStage;
    const int ks = c * 2;
    for (int p = tid; p < kGbW / 16; p += 256) {  // tile p/64: 2 k16 blocks = 1024 contiguous bytes
      const int T = T0 + p / 64;
      const bool ok = T < tiles;
      cpz(st + p * 16, reinterpret_cast<const uint8_t*>(W) + (size_t(ok ? T : 0) * KS + ks) * 512 + (p % 64) * 16, ok);
    }
    for (int p = tid; p < 128 * 4; p += 256) {
      const int r = p >> 2, q = p & 3, m = m0 + r;
      cpz(st + kGbW + r * kGbXp + q * 16, x + size_t(min(m, M - 1)) * K + c * kGbK + q * 8, m < M);
    }
  };
  float acc[2][8][4] = {};
#pragma unroll
  for (int i = 0; i < kGbSt - 1; i++) {
    if (i < nchk) load(i, i);
    cp_commit();
  }
  for (int c = 0; c < nchk; c++) {
    cp_wait<kGbSt - 2>();
    __syncthreads();
    if (c + kGbSt - 1 < nchk) load(c + kGbSt - 1, (c + kGbSt - 1) % kGbSt);
    cp_commit();
    const uint8_t* st = sm + (c % kGbSt) * kGbStage;
    uint4 A[2][2];
#pragma unroll
    for (int i = 0; i < 2; i++)
#pragma unroll
      for (int s = 0; s < 2; s++) A[i][s] = *reinterpret_cast<const uint4*>(st + ((wn * 2 + i) * 2 + s) * 512 + lane * 16);
#pragma unroll
    for (int j = 0; j < 8; j++) {
      uint32_t b[4];  // steps 0, 1 of rows wm·64 + 8j + g
      ldsm4(b, st + kGbW + (wm * 64 + j * 8 + (lane & 7)) * kGbXp + (lane >> 3) * 16);
#pragma unroll
      for (int i = 0; i < 2; i++) mma(acc[i][j], A[i][0], b[0], b[1]);
#pragma unroll
      for (int i = 0; i < 2; i++) mma(acc[i][j], A[i][1], b[2], b[3]);
    }
  }
  cp_wait<0>();
  __syncthreads();
  bf16* Ps = reinterpret_cast<bf16*>(sm);
#pragma unroll
  for (int i = 0; i < 2; i++)
#pragma unroll
    for (int j = 0; j < 8; j++) {
      const int wr = wn * 32 + i * 16 + g, ar = wm * 64 + j * 8 + 2 * t;
      Ps[ar * kGbPitch + wr] = __float2bfloat16_rn(acc[i][j][0]);
      Ps[(ar + 1) * kGbPitch + wr] = __float2bfloat16_rn(acc[i][j][1]);
      Ps[ar * kGbPitch + wr + 8] = __float2bfloat16_rn(acc[i][j][2]);
      Ps[(ar + 1) * kGbPitch + wr + 8] = __float2bfloat16_rn(acc[i][j][3]);
    }
  __syncthreads();
  for (int p = tid; p < 128 * 16; p += 256) {
    const int r = p >> 4, q = p & 15, m = m0 + r, n = nt * 128 + q * 8;
    if (m < M && n < N)
      *reinterpret_cast<uint4*>(y + size_t(m) * N + n) = *reinterpret_cast<const uint4*>(Ps + r * kGbPitch + q * 8);
  }
}

// ---- PLE dilated conv, row-parallel (rows [r0, r1) of this call) -------------------------------------------------
// Thread = (row j, channel c), same arithmetic as k_ple_conv for row j: window start j0 = max(seq_start[b], r0) (the
// state holds the 9 conv inputs before j0), taps c[t-9], c[t-6], c[t-3], c[t]. cin/gated are chunk-local (row - r0).
__device__ __forceinline__ int seq_of(const int* seq_start, int B, int j) {  // largest b with seq_start[b] ≤ j
  int lo = 0, hi = B - 1;
  while (lo < hi) {
    const int mid = (lo + hi + 1) >> 1;
    if (seq_start[mid] <= j) lo = mid;
    else hi = mid - 1;
  }
  return lo;
}

__global__ void __launch_bounds__(256) k_ple_conv_rows(bf16* X, const bf16* gated, const bf16* cin, const bf16* cw,
                                                       bf16* const* state, const int* seq_start, int B, int r0) {
  constexpr int SL = 9;
  const int j = r0 + blockIdx.x, c = blockIdx.y * 256 + threadIdx.x;
  const int b = seq_of(seq_start, B, j), j0 = max(seq_start[b], r0), jj = j - j0;
  const bf16* st = state[b];
  float acc = 0.f;
#pragma unroll
  for (int k = 0; k < 4; k++) {
    const int hh = jj + 3 * k;
    const bf16 v = hh < SL ? st[size_t(hh) * D + c] : cin[size_t(j0 + hh - SL - r0) * D + c];
    acc = __fmaf_rn(b2f(cw[c * 4 + k]), b2f(v), acc);
  }
  const float cv = bfr(acc), yv = bfr(cv * sigm(cv));
  const size_t o = size_t(j - r0) * D + c;
  const float p = bfr(b2f(gated[o]) + yv);
  X[size_t(j) * D + c] = __float2bfloat16_rn(b2f(X[size_t(j) * D + c]) + p);
}

// state ← last 9 conv inputs of each sequence after rows [r0, r1) (unchanged if it has no row there)
__global__ void __launch_bounds__(256) k_ple_state(const bf16* cin, bf16* const* state, const int* seq_start, int r0,
                                                   int r1) {
  constexpr int SL = 9;
  const int b = blockIdx.x, c = blockIdx.y * 256 + threadIdx.x;
  const int j0 = max(seq_start[b], r0), T = min(seq_start[b + 1], r1) - j0;
  if (T <= 0) return;
  bf16* st = state[b];
  bf16 nw[SL];
#pragma unroll
  for (int i = 0; i < SL; i++) {
    const int hh = T + i;
    nw[i] = hh < SL ? st[size_t(hh) * D + c] : cin[size_t(j0 + hh - SL - r0) * D + c];
  }
#pragma unroll
  for (int i = 0; i < SL; i++) st[size_t(i) * D + c] = nw[i];
}

}  // namespace pre
