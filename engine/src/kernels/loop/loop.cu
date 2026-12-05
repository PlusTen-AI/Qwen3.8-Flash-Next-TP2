// loop.cu — the loop adapter's kernels (loop.h, docs/loop.md). Rounding as the reference's torch ops where it is cheap
// (separate fp32 products and sums in the elementwise parts, no contraction); the GEMMs fp32 FMA chains in k order
// within fixed splits. Every row is computed the same way for every M.
#include "kernels/loop/loop.h"

#include "core/log.h"

namespace q38 {

namespace {
constexpr int H = kHidden;           // 2560
constexpr int X4 = kStreams * kHidden;  // 10240

__device__ __forceinline__ float bf16r(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }
__device__ __forceinline__ uint32_t ld32(const bf16* p) { return *reinterpret_cast<const uint32_t*>(p); }
__device__ __forceinline__ void mma(float c[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0,
                                    uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void bf4(uint2 r, float v[4]) {
  const float2 a = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&r.x));
  const float2 b = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&r.y));
  v[0] = a.x, v[1] = a.y, v[2] = b.x, v[3] = b.y;
}
__device__ __forceinline__ uint2 pack4(const float v[4]) {
  __nv_bfloat162 a = __floats2bfloat162_rn(v[0], v[1]), b = __floats2bfloat162_rn(v[2], v[3]);
  return make_uint2(*reinterpret_cast<uint32_t*>(&a), *reinterpret_cast<uint32_t*>(&b));
}

// ---- mean squares: block = row, warp = stream ------------------------------------------------------------------------
__global__ void __launch_bounds__(128) k_ms(const bf16* x, float* ms, int ldms) {
  const int row = blockIdx.x, s = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const uint4* p = reinterpret_cast<const uint4*>(x + size_t(row) * X4 + s * H);
  float acc = 0.f;
#pragma unroll
  for (int i = 0; i < H / 256; i++) {
    const uint4 q = p[lane + 32 * i];
    float v[8];
    bf4(make_uint2(q.x, q.y), v), bf4(make_uint2(q.z, q.w), v + 4);
#pragma unroll
    for (int j = 0; j < 8; j++) acc = __fadd_rn(acc, __fmul_rn(v[j], v[j]));
  }
#pragma unroll
  for (int o = 16; o; o >>= 1) acc = __fadd_rn(acc, __shfl_xor_sync(~0u, acc, o));
  if (lane == 0) ms[size_t(row) * ldms + s] = __fdiv_rn(acc, float(H));
}

// ---- fp32 down GEMM: part[c][r][j] = Σ_{k in split c} u[r][k] · W[j][k] -----------------------------------------------
// u[r][k] = (src[r][k] · rsqrt(ms[r][stream] + ε)) · w[k]; k < 10240 from source 0, above from source 1 (the entry's
// [ns ‖ na]). Block: 64 rows × 64 ranks × one split (whole in one stream of one source); thread 4 × 4 outputs, each an
// FMA chain in k order over its split.
struct DownArgs {
  const bf16* src[2];
  const float* ms[2];
  const float* w[2];
  int ldms;
  const float* W;
  int K, kc, M;
  float* part;
};
__global__ void __launch_bounds__(256) k_down(DownArgs a) {
  __shared__ __align__(16) float As[16][68];
  __shared__ __align__(16) float Bs[16][68];
  __shared__ float rr[64];
  const int tid = threadIdx.x, tx = tid & 15, ty = tid >> 4;
  const int r0 = blockIdx.x * 64, j0 = blockIdx.y * 64, c = blockIdx.z;
  const int k0 = c * a.kc, src = k0 >= X4 ? 1 : 0, kl0 = k0 - src * X4, stream = kl0 / H;
  const bf16* X = a.src[src];
  const float* w = a.w[src];
  if (tid < 64) {
    const int r = r0 + tid;
    rr[tid] = r < a.M ? rsqrtf(__fadd_rn(a.ms[src][size_t(r) * a.ldms + stream], kLoopEps)) : 0.f;
  }
  __syncthreads();
  float acc[4][4];
#pragma unroll
  for (int i = 0; i < 4; i++)
#pragma unroll
    for (int j = 0; j < 4; j++) acc[i][j] = 0.f;
  const int lr = tid >> 2, lq = (tid & 3) * 4;
  for (int kb = 0; kb < a.kc; kb += 16) {
    {
      const int r = r0 + lr, k = kl0 + kb + lq;
      float v[4] = {0.f, 0.f, 0.f, 0.f};
      if (r < a.M) {
        bf4(*reinterpret_cast<const uint2*>(X + size_t(r) * X4 + k), v);
#pragma unroll
        for (int i = 0; i < 4; i++) v[i] = __fmul_rn(__fmul_rn(v[i], rr[lr]), w[k + i]);
      }
#pragma unroll
      for (int i = 0; i < 4; i++) As[lq + i][lr] = v[i];
      const float4 b = *reinterpret_cast<const float4*>(a.W + size_t(j0 + lr) * a.K + k0 + kb + lq);
      Bs[lq][lr] = b.x, Bs[lq + 1][lr] = b.y, Bs[lq + 2][lr] = b.z, Bs[lq + 3][lr] = b.w;
    }
    __syncthreads();
#pragma unroll
    for (int kk = 0; kk < 16; kk++) {
      const float4 av = *reinterpret_cast<const float4*>(&As[kk][ty * 4]);
      const float4 bv = *reinterpret_cast<const float4*>(&Bs[kk][tx * 4]);
      const float ar[4] = {av.x, av.y, av.z, av.w}, br[4] = {bv.x, bv.y, bv.z, bv.w};
#pragma unroll
      for (int i = 0; i < 4; i++)
#pragma unroll
        for (int j = 0; j < 4; j++) acc[i][j] = fmaf(ar[i], br[j], acc[i][j]);
    }
    __syncthreads();
  }
#pragma unroll
  for (int i = 0; i < 4; i++) {
    const int r = r0 + ty * 4 + i;
    if (r < a.M)
      *reinterpret_cast<float4*>(a.part + (size_t(c) * kLoopMaxRows + r) * kLoopR + j0 + tx * 4) =
          make_float4(acc[i][0], acc[i][1], acc[i][2], acc[i][3]);
  }
}

// mid[r][j] = Σ_c part[c][r][j], c ascending
__global__ void k_reduce(const float* part, float* mid, int M) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= M * kLoopR) return;
  float s = 0.f;
#pragma unroll
  for (int c = 0; c < kLoopChunks; c++) s = __fadd_rn(s, part[size_t(c) * kLoopMaxRows * kLoopR + i]);
  mid[i] = s;
}

// ---- fp32 up GEMM + epilogue: δ[r][o] = Σ_{j<128} mid[r][j] · Wb[o][j] (FMA chain in j order) -------------------------
struct UpArgs {
  const float* mid;
  const float* W;
  int M;
  bf16* X;
  // mixer: X ← bf16((X + dk·X) + g·δ)
  const float *g, *dk;
  // entry: X ← bf16((A + gs·(ŝ − A)) + gm·δ), ŝ = ((S·rsqrt(msS + ε))·norm_s)·sqrt(msA + ε)
  const bf16 *A, *S;
  const float *msA, *msS, *norm_s, *gs, *gm;
  int ldms;
};
template <bool ENTRY>
__global__ void __launch_bounds__(256) k_up(UpArgs a) {
  __shared__ __align__(16) float As[16][68];
  __shared__ __align__(16) float Bs[16][68];
  const int tid = threadIdx.x, tx = tid & 15, ty = tid >> 4;
  const int o0 = blockIdx.x * 64, r0 = blockIdx.y * 64;
  float acc[4][4];
#pragma unroll
  for (int i = 0; i < 4; i++)
#pragma unroll
    for (int j = 0; j < 4; j++) acc[i][j] = 0.f;
  const int lr = tid >> 2, lq = (tid & 3) * 4;
  for (int jb = 0; jb < kLoopR; jb += 16) {
    {
      const int r = r0 + lr;
      const float4 m = r < a.M ? *reinterpret_cast<const float4*>(a.mid + size_t(r) * kLoopR + jb + lq)
                               : make_float4(0.f, 0.f, 0.f, 0.f);
      As[lq][lr] = m.x, As[lq + 1][lr] = m.y, As[lq + 2][lr] = m.z, As[lq + 3][lr] = m.w;
      const float4 b = *reinterpret_cast<const float4*>(a.W + size_t(o0 + lr) * kLoopR + jb + lq);
      Bs[lq][lr] = b.x, Bs[lq + 1][lr] = b.y, Bs[lq + 2][lr] = b.z, Bs[lq + 3][lr] = b.w;
    }
    __syncthreads();
#pragma unroll
    for (int kk = 0; kk < 16; kk++) {
      const float4 av = *reinterpret_cast<const float4*>(&As[kk][ty * 4]);
      const float4 bv = *reinterpret_cast<const float4*>(&Bs[kk][tx * 4]);
      const float ar[4] = {av.x, av.y, av.z, av.w}, br[4] = {bv.x, bv.y, bv.z, bv.w};
#pragma unroll
      for (int i = 0; i < 4; i++)
#pragma unroll
        for (int j = 0; j < 4; j++) acc[i][j] = fmaf(ar[i], br[j], acc[i][j]);
    }
    __syncthreads();
  }
  const int o = o0 + tx * 4, stream = o0 / H;
#pragma unroll
  for (int i = 0; i < 4; i++) {
    const int r = r0 + ty * 4 + i;
    if (r >= a.M) continue;
    const size_t at = size_t(r) * X4 + o;
    float out[4];
    if constexpr (ENTRY) {
      float av[4], sv[4];
      bf4(*reinterpret_cast<const uint2*>(a.A + at), av);
      bf4(*reinterpret_cast<const uint2*>(a.S + at), sv);
      const float rs = rsqrtf(__fadd_rn(a.msS[size_t(r) * a.ldms + stream], kLoopEps));
      const float ra = sqrtf(__fadd_rn(a.msA[size_t(r) * a.ldms + stream], kLoopEps));
#pragma unroll
      for (int j = 0; j < 4; j++) {
        const float ns = __fmul_rn(__fmul_rn(sv[j], rs), a.norm_s[o + j]);
        const float sh = __fmul_rn(ns, ra);
        const float t = __fadd_rn(av[j], __fmul_rn(a.gs[o + j], __fsub_rn(sh, av[j])));
        out[j] = __fadd_rn(t, __fmul_rn(a.gm[o + j], acc[i][j]));
      }
    } else {
      float xv[4];
      bf4(*reinterpret_cast<const uint2*>(a.X + at), xv);
#pragma unroll
      for (int j = 0; j < 4; j++)
        out[j] = __fadd_rn(__fadd_rn(xv[j], __fmul_rn(a.dk[o + j], xv[j])), __fmul_rn(a.g[o + j], acc[i][j]));
    }
    *reinterpret_cast<uint2*>(a.X + at) = pack4(out);
  }
}

void down_up(const DownArgs& d, const UpArgs& u, bool entry, float* mid, cudaStream_t s) {
  const int M = d.M, rt = (M + 63) / 64;
  k_down<<<dim3(rt, kLoopR / 64, kLoopChunks), 256, 0, s>>>(d);
  k_reduce<<<(M * kLoopR + 255) / 256, 256, 0, s>>>(d.part, mid, M);
  if (entry) k_up<true><<<dim3(X4 / 64, rt), 256, 0, s>>>(u);
  else k_up<false><<<dim3(X4 / 64, rt), 256, 0, s>>>(u);
  CUDA_CHECK(cudaGetLastError());
}

// ---- LoRA down: bf16 MMA m16n8k16, x rows as A, LoRA A rows as B ----------------------------------------------------
// Block: 16 rows × NT n-tiles (8 ranks each), nw warps — warp w takes the K steps [w·KS/nw, (w+1)·KS/nw) (nw from K
// alone), the warps' fp32 partials added in warp order. NT only groups outputs (same bits for any NT).
template <int NT>
__global__ void __launch_bounds__(256) k_lora_down(const bf16* x, int ldx, int K, const bf16* A, int R, bf16* mid,
                                                    int M, int nw) {
  extern __shared__ float red[];  // [nw][16][NT·8]
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const int r0 = blockIdx.x * 16, n0 = blockIdx.y * NT;
  const int per = K / 16 / nw, ks0 = warp * per;
  const int ra = r0 + g, rb = r0 + g + 8;
  const bf16* xa = x + size_t(ra < M ? ra : 0) * ldx;
  const bf16* xb = x + size_t(rb < M ? rb : 0) * ldx;
  float acc[NT][4];
#pragma unroll
  for (int n = 0; n < NT; n++) acc[n][0] = acc[n][1] = acc[n][2] = acc[n][3] = 0.f;
  for (int ks = ks0; ks < ks0 + per; ks++) {
    const int k = ks * 16 + 2 * t;
    const uint32_t a0 = ra < M ? ld32(xa + k) : 0u, a1 = rb < M ? ld32(xb + k) : 0u;
    const uint32_t a2 = ra < M ? ld32(xa + k + 8) : 0u, a3 = rb < M ? ld32(xb + k + 8) : 0u;
#pragma unroll
    for (int n = 0; n < NT; n++) {
      const bf16* w = A + size_t((n0 + n) * 8 + g) * K + k;
      mma(acc[n], a0, a1, a2, a3, ld32(w), ld32(w + 8));
    }
  }
  constexpr int W = NT * 8;
#pragma unroll
  for (int n = 0; n < NT; n++) {
    float* p = red + (size_t(warp) * 16 + g) * W + n * 8 + 2 * t;
    p[0] = acc[n][0], p[1] = acc[n][1], p[8 * W] = acc[n][2], p[8 * W + 1] = acc[n][3];
  }
  __syncthreads();
  for (int i = threadIdx.x; i < 16 * W; i += blockDim.x) {
    const int row = i / W, col = i % W;
    float s = 0.f;
    for (int v = 0; v < nw; v++) s = __fadd_rn(s, red[(size_t(v) * 16 + row) * W + col]);
    if (r0 + row < M) mid[size_t(r0 + row) * R + n0 * 8 + col] = __float2bfloat16_rn(s);
  }
}

// ---- LoRA up: one output a thread, 8 rows a block ---------------------------------------------------------------------
struct UpSegs {
  LoraUp s[kLoraUpSegs];
  int nb[kLoraUpSegs + 1];  // blocks before segment i
  int n;
};
__global__ void __launch_bounds__(128) k_lora_up(const bf16* mid, int R, UpSegs u, int M) {
  __shared__ float m[8][kLoraR];
  int si = 0;
  while (si + 1 < u.n && int(blockIdx.x) >= u.nb[si + 1]) si++;
  const LoraUp S = u.s[si];
  const int o = (int(blockIdx.x) - u.nb[si]) * 128 + threadIdx.x, r0 = blockIdx.y * 8;
  {
    const int rr = threadIdx.x >> 4, j = threadIdx.x & 15;
    m[rr][j] = r0 + rr < M ? __bfloat162float(mid[size_t(r0 + rr) * R + S.moff + j]) : 0.f;
  }
  __syncthreads();
  if (o >= S.N) return;
  float b[kLoraR];
  {
    const uint4* bp = reinterpret_cast<const uint4*>(S.B + size_t(o) * kLoraR);
    const uint4 q0 = bp[0], q1 = bp[1];
    bf4(make_uint2(q0.x, q0.y), b), bf4(make_uint2(q0.z, q0.w), b + 4);
    bf4(make_uint2(q1.x, q1.y), b + 8), bf4(make_uint2(q1.z, q1.w), b + 12);
  }
  for (int rr = 0; rr < 8; rr++) {
    const int r = r0 + rr;
    if (r >= M) break;
    float acc = 0.f;
#pragma unroll
    for (int j = 0; j < kLoraR; j++) acc = fmaf(m[rr][j], b[j], acc);
    if (S.y) {
      bf16* p = S.y + size_t(r) * S.ldy + o;
      *p = __float2bfloat16_rn(__fadd_rn(__bfloat162float(*p), acc));
    } else {
      S.yf[size_t(r) * S.N + o] = acc;
    }
  }
}

// ---- shared expert combine: block = row -----------------------------------------------------------------------------
__global__ void __launch_bounds__(256) k_shared_combine(const bf16* v, const bf16* sg, const bf16* dn, bf16* bo) {
  __shared__ float sig;
  const int tok = blockIdx.x, lane = threadIdx.x & 31;
  if (threadIdx.x < 32) {  // k_route's shared gate: lane L adds chunks L, L + 32, … (8 values each, FMA in order), xor tree
    float d = 0.f;
    const uint4* xv = reinterpret_cast<const uint4*>(v + size_t(tok) * H);
    const uint4* gv = reinterpret_cast<const uint4*>(sg);
#pragma unroll
    for (int i = 0; i < H / 256; i++) {
      const uint4 x = xv[lane + 32 * i], gq = gv[lane + 32 * i];
      const uint32_t xs[4] = {x.x, x.y, x.z, x.w}, gw[4] = {gq.x, gq.y, gq.z, gq.w};
#pragma unroll
      for (int j = 0; j < 4; j++) {
        const float2 xf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xs[j]));
        const float2 gf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&gw[j]));
        d = fmaf(xf.x, gf.x, d);
        d = fmaf(xf.y, gf.y, d);
      }
    }
#pragma unroll
    for (int o = 16; o; o >>= 1) d += __shfl_xor_sync(~0u, d, o);
    if (lane == 0) sig = bf16r(1.0f / (1.0f + expf(-bf16r(d))));
  }
  __syncthreads();
  const float sg_ = sig;
  for (int i = threadIdx.x; i < H / 4; i += blockDim.x) {
    const size_t at = size_t(tok) * H + 4 * i;
    float b[4], d[4], out[4];
    bf4(*reinterpret_cast<const uint2*>(bo + at), b);
    bf4(*reinterpret_cast<const uint2*>(dn + at), d);
#pragma unroll
    for (int j = 0; j < 4; j++) out[j] = __fadd_rn(b[j], bf16r(__fmul_rn(sg_, d[j])));
    *reinterpret_cast<uint2*>(bo + at) = pack4(out);
  }
}
}  // namespace

void loop_ms(const bf16* x, float* ms, int ldms, int M, cudaStream_t s) {
  if (M <= 0) return;
  k_ms<<<M, 128, 0, s>>>(x, ms, ldms);
  CUDA_CHECK(cudaGetLastError());
}

void loop_mixer(const LoopMixW& w, bf16* X, const bf16* S, const float* msS, int ldms, float* part, float* mid, int M,
                cudaStream_t s) {
  if (M <= 0) return;
  if (M > kLoopMaxRows) qlog::fail("loop", "mixer: %d rows > %d", M, kLoopMaxRows);
  DownArgs d{{S, S}, {msS, msS}, {w.norm, w.norm}, ldms, w.a, X4, X4 / kLoopChunks, M, part};
  UpArgs u{};
  u.mid = mid, u.W = w.b, u.M = M, u.X = X, u.g = w.g, u.dk = w.dk;
  down_up(d, u, false, mid, s);
}

void loop_entry(const LoopEntryW& w, bf16* X, const bf16* A, const bf16* S, const float* msA, const float* msS,
                int ldms, float* part, float* mid, int M, cudaStream_t s) {
  if (M <= 0) return;
  if (M > kLoopMaxRows) qlog::fail("loop", "entry: %d rows > %d", M, kLoopMaxRows);
  DownArgs d{{S, A}, {msS, msA}, {w.norm_s, w.norm_a}, ldms, w.a, 2 * X4, 2 * X4 / kLoopChunks, M, part};
  UpArgs u{};
  u.mid = mid, u.W = w.b, u.M = M, u.X = X, u.A = A, u.S = S, u.msA = msA, u.msS = msS, u.norm_s = w.norm_s;
  u.gs = w.gs, u.gm = w.gm, u.ldms = ldms;
  down_up(d, u, true, mid, s);
}

void lora_down(const bf16* x, int ldx, int K, const bf16* A, int R, bf16* mid, int M, cudaStream_t s) {
  if (M <= 0) return;
  if (R % 8 || K % 16 || ldx % 2 || R > 64) qlog::fail("loop", "lora_down: R %d, K %d, ldx %d", R, K, ldx);
  const int KS = K / 16, nw = KS % 8 == 0 ? 8 : KS % 4 == 0 ? 4 : KS % 2 == 0 ? 2 : 1;  // from K alone
  const int rt = (M + 15) / 16, nt = R / 8;
  auto go = [&](auto k, int NT) {
    const size_t sm = size_t(nw) * 16 * NT * 8 * sizeof(float);
    k<<<dim3(rt, nt / NT), nw * 32, sm, s>>>(x, ldx, K, A, R, mid, M, nw);
  };
  if (M <= 64) go(k_lora_down<1>, 1);  // more blocks for a few rows; the same chains and sums
  else if (nt == 8) go(k_lora_down<8>, 8);
  else if (nt == 6) go(k_lora_down<6>, 6);
  else if (nt == 2) go(k_lora_down<2>, 2);
  else go(k_lora_down<1>, 1);
  CUDA_CHECK(cudaGetLastError());
}

void lora_up(const bf16* mid, int R, const LoraUp* seg, int nseg, int M, cudaStream_t s) {
  if (M <= 0 || nseg <= 0) return;
  if (nseg > kLoraUpSegs) qlog::fail("loop", "lora_up: %d slices > %d", nseg, kLoraUpSegs);
  UpSegs u{};
  u.n = nseg;
  for (int i = 0; i < nseg; i++) {
    if (seg[i].moff + kLoraR > R || (!seg[i].y && !seg[i].yf)) qlog::fail("loop", "lora_up: slice %d", i);
    u.s[i] = seg[i];
    u.nb[i + 1] = u.nb[i] + (seg[i].N + 127) / 128;
  }
  k_lora_up<<<dim3(u.nb[nseg], (M + 7) / 8), 128, 0, s>>>(mid, R, u, M);
  CUDA_CHECK(cudaGetLastError());
}

void loop_shared_combine(const bf16* v, const bf16* sg, const bf16* dn, bf16* bo, int M, cudaStream_t s) {
  if (M <= 0) return;
  k_shared_combine<<<M, 256, 0, s>>>(v, sg, dn, bo);
  CUDA_CHECK(cudaGetLastError());
}

}  // namespace q38
