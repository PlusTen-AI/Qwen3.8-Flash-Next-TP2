// p4300_moe_pf_a4.cuh — P4300 moe_pf_a4 (patches.def): the routed experts of prompt rows W4A4, the checkpoint's label
// (modelopt NVFP4: e2m1 weights × e2m1 activations, ue4m3 scales per 16 k, input scales stored) as NVIDIA's serving
// recipe for this checkpoint runs prefill (eugr/spark-vllm-b12x: B12X_W4A16_A4_PREFILL=1 with VLLM_B12X_MOE_FP4_FORCE_A16
// — A4 prefill, A16 decode / verify). Included by moe_large.cuh inside its anonymous namespace (LArgs, LWs, lup_item, cp16,
// p010's y stage, …); moe_large runs a4::qx → a4::up → a4::down_sup for an A4 call, then the shared down + combine as for
// any call. Router, top-k, plan, shared expert and combine are the W4A16 call's own kernels.
//
// The activation rule (b12x @ 9873d7a3 = local-inference-lab/flashinfer, flashinfer/experimental/b12x/; vLLM fork @
// 8244d1c4 = local-inference-lab/vllm):
//   FC1 input global scale, one a layer: gs1 = min_e 1 / max(gate.input_scale_e, up.input_scale_e)
//     (fork model_executor/layers/quantization/utils/nvfp4_csf_utils.py:167, 176: input_scale = 1 / amax(gate, up);
//      b12x moe/fused_moe/planning.py:489-494 + README.md:14-19: "the shared input global scale is the minimum across
//      experts")
//   FC2 input (h) global scale, per expert: gs2_e = 1 / down.input_scale_e (nvfp4_csf_utils.py:177; README: "intermediate
//     scales remain per expert")
//   a 16-group of values v (bf16, exact in fp32) → (b12x _lib/intrinsics.py:6285-6304 quantize_block_fp4, :6219-6250
//     quantize_and_pack_16; the prefill kernels call the non-fast form, moe/_shared/kernels/w4a16/prefill_a4.py:151-208):
//     amax = max |v|;  sf = e4m3_rn_satfinite(min((amax · gs) / 6, 448));  q = fp32(sf)
//     q = 0 (or gs = 0): every code 0; else vs = q / gs and code(v) by |v| against vs · {0.25, 0.75, 1.25, 1.75, 2.5,
//     3.5, 5}: (0.25, 0.75) → 1, [0.75, 1.25] → 2, (1.25, 1.75) → 3, [1.75, 2.5] → 4, (2.5, 3.5) → 5, [3.5, 5] → 6,
//     > 5 → 7 (round to nearest, ties to the even code), the sign bit for v < 0 with a code ≠ 0
//   FC1: g = bf16(acc_g · α_g), u = bf16(acc_u · α_u), α = weight_scale_2 / gs1 (b12x prefill_a4.py:1040-1049, :811-841);
//     h = silu_and_mul as the W4A16 path (bf16(bf16(silu(g)) · u)), quantized with gs2_e (prefill_a4.py:874-946)
//   FC2: y = bf16(acc · (w · α_down)), α_down = weight_scale_2 / gs2_e (the W4A16 path's fold of the route weight)
//
// The weights stay as stored for W4A16 (no second copy; b12x does the same, prefill_a4.py:1-22): a lane (r, q) word of
// a 16-row tile holds rows r / r + 8 at k 2q, 2q+1, 2q+8, 2q+9 of a 16-group (fmt_nvfp4.cuh pack_word). The A4 MMA's A
// register of lane (g, t) needs 8 k of one row and one 16-group: a0 = ((X >> 4) & 0x0F…) | (Y & 0xF0…) of the words X,
// Y of lanes (g, 2(t & 1)) and (g, 2(t & 1) + 1) (a1 = row g + 8: the other nibbles) — so its positions hold the
// group's k in the order pi(p), p = 0 … 15:  8 10 0 2 9 11 1 3 | 12 14 4 6 13 15 5 7  (a0's nibble n = position
// 8·(t & 1) + n), the same for both rows. The activations are stored in that order (both GEMMs), so the MMA multiplies
// the same pairs as a natural-order layout would; each 16-group keeps its own k, so the block scales are unchanged.
// Gate/up: the lanes' words from the shared-memory stage (two 16-B reads); down: from registers (four shuffles).
// Activation rows: per 64-k segment 8 words in the order w0 w4 w1 w5 w2 w6 w3 w7 (word w = group w / 2, positions
// 8·(w & 1) …) — B lane (g, t) reads its b0 = w_t, b1 = w_{4+t} as one 8-byte load — and a scale word (byte b = group b).
//
// Deterministic, batch-invariant: a row's codes depend on its own values and the layer's fixed scales; every product
// sum runs in a fixed k order (one chain over K per output); no atomics.
#pragma once

namespace a4 {

using expert::nvfp4a4::mma;  // mma.sync m16n8k64 kind::mxf4nvf4 scale_vec::4X (sfa: row g + 8·(lane & 1), sfb: column g)

constexpr int NK1 = H / 64;  // 40 64-k steps over the hidden size (FC1)
constexpr int NK2 = I / 64;  // 5 over this rank's intermediate (FC2)
static_assert(H % 64 == 0 && I % 64 == 0, "64-k segments");

// position p of a 16-group → its k: 8 10 0 2 9 11 1 3 12 14 4 6 13 15 5 7
__host__ __device__ constexpr int pi(int p) {
  return 4 * (p >> 3) + 8 * (1 - ((p >> 1) & 1)) + 2 * (p & 1) + ((p >> 2) & 1);
}

// ---- b12x quantize_block_fp4 ----------------------------------------------------------------------------------------
// the scale byte of a group with absolute maximum amax and its seven code thresholds (all +inf when the scale is 0)
__device__ __forceinline__ uint32_t group_scale(float amax, float gs, float th[7]) {
  const float sf = fminf(__fdiv_rn(__fmul_rn(amax, gs), 6.0f), 448.0f);
  const uint32_t b = __nv_cvt_float_to_fp8(sf, __NV_SATFINITE, __NV_E4M3) & 0xFFu;
  __nv_fp8_e4m3 f;
  f.__x = uint8_t(b);
  const float q = float(f);
  const bool z = q == 0.f || gs == 0.f;
  const float vs = z ? 0.f : __fdiv_rn(q, gs);
  th[0] = z ? INFINITY : __fmul_rn(vs, 0.25f);
  th[1] = z ? INFINITY : __fmul_rn(vs, 0.75f);
  th[2] = z ? INFINITY : __fmul_rn(vs, 1.25f);
  th[3] = z ? INFINITY : __fmul_rn(vs, 1.75f);
  th[4] = z ? INFINITY : __fmul_rn(vs, 2.5f);
  th[5] = z ? INFINITY : __fmul_rn(vs, 3.5f);
  th[6] = z ? INFINITY : __fmul_rn(vs, 5.0f);
  return b;
}
// the e2m1 code of v (the thresholds rise strictly: the count of the ones passed = quantize_and_pack_16's chain)
__device__ __forceinline__ uint32_t code(float v, const float th[7]) {
  const float m = fabsf(v);
  const uint32_t c = uint32_t(m > th[0]) + uint32_t(m >= th[1]) + uint32_t(m > th[2]) + uint32_t(m >= th[3]) +
                     uint32_t(m > th[4]) + uint32_t(m >= th[5]) + uint32_t(m > th[6]);
  return (c != 0u && v < 0.f) ? (c | 8u) : c;
}
// one 16-group of values v[k] (k order) → its words (positions 0–7, 8–15; position p holds v[pi(p)]) and scale byte
__device__ __forceinline__ uint32_t group(const float (&v)[16], float gs, uint32_t& w0, uint32_t& w1) {
  float amax = 0.f;
#pragma unroll
  for (int k = 0; k < 16; k++) amax = fmaxf(amax, fabsf(v[k]));
  float th[7];
  const uint32_t sb = group_scale(amax, gs, th);
  w0 = w1 = 0u;
#pragma unroll
  for (int n = 0; n < 8; n++) {
    w0 |= code(v[pi(n)], th) << (4 * n);
    w1 |= code(v[pi(8 + n)], th) << (4 * n);
  }
  return sb;
}
// 16 bf16 (32-byte aligned) → fp32
__device__ __forceinline__ void ld16(const bf16* p, float (&v)[16]) {
  const uint4 u[2] = {*reinterpret_cast<const uint4*>(p), *reinterpret_cast<const uint4*>(p + 8)};
#pragma unroll
  for (int i = 0; i < 2; i++) {
    const uint32_t w[4] = {u[i].x, u[i].y, u[i].z, u[i].w};
#pragma unroll
    for (int j = 0; j < 4; j++) {
      const float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w[j]));
      v[8 * i + 2 * j] = f.x;
      v[8 * i + 2 * j + 1] = f.y;
    }
  }
}
// a thread's half of a row's 64-k segment: groups hf and hf + 2 → the 16 bytes at 16·hf (slots w(2hf) w(2hf+4) w(2hf+1)
// w(2hf+5) of the order w0 w4 w1 w5 w2 w6 w3 w7) and its two scale bytes in a scale word
template <class F>
__device__ __forceinline__ uint4 half_segment(int hf, float gs, uint32_t& sb, F&& load16) {
  uint32_t o[4];
#pragma unroll
  for (int bb = 0; bb < 2; bb++) {
    const int blk = hf + 2 * bb;
    float v[16];
    load16(blk, v);
    uint32_t w0, w1;
    sb |= group(v, gs, w0, w1) << (8 * blk);
    o[bb] = w0;
    o[2 + bb] = w1;
  }
  return make_uint4(o[0], o[1], o[2], o[3]);
}

// the A4 A register set of a 16-row W4A16 tile at one 64-k step from the words of lanes (g, 2·(t & 1)), (g, 2·(t & 1) + 1):
// X / Y = their words of group t >> 1 (lo) and 2 + (t >> 1) (hi)
__device__ __forceinline__ uint4 frag(uint32_t xl, uint32_t yl, uint32_t xh, uint32_t yh) {
  return make_uint4(((xl >> 4) & 0x0F0F0F0Fu) | (yl & 0xF0F0F0F0u), (xl & 0x0F0F0F0Fu) | ((yl << 4) & 0xF0F0F0F0u),
                    ((xh >> 4) & 0x0F0F0F0Fu) | (yh & 0xF0F0F0F0u), (xh & 0x0F0F0F0Fu) | ((yh << 4) & 0xF0F0F0F0u));
}
// sfa of lane (g, t): the 4 group scales of row g (t even) or g + 8 (t odd) from a row-g scale record (k-steps × the
// two rows: bytes lo0 hi0 lo1 hi1 …)
__device__ __forceinline__ uint32_t sfa_of(uint2 rec, int t) { return __byte_perm(rec.x, rec.y, (t & 1) ? 0x7531 : 0x6420); }

__device__ __forceinline__ void cp4z(void* s, const void* g, bool pred) {  // !pred → 4 zero bytes
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;" ::"r"(smem_u32(s)), "l"(g), "r"(pred ? 4 : 0) : "memory");
}

// ---- k_qx: x rows → NVFP4 (gs1), one thread a (row, 64-k segment, half) ---------------------------------------------
__global__ void __launch_bounds__(256) k_qx(const bf16* __restrict__ v, int M, float gs, uint8_t* __restrict__ xq,
                                            uint32_t* __restrict__ xs) {
  const int id = blockIdx.x * 256 + threadIdx.x, hf = id & 1, s = (id >> 1) % NK1, row = (id >> 1) / NK1;
  const bool ok = row < M;
  uint32_t sb = 0;
  uint4 o = make_uint4(0, 0, 0, 0);
  if (ok) o = half_segment(hf, gs, sb, [&](int blk, float (&x)[16]) { ld16(v + size_t(row) * H + 64 * s + 16 * blk, x); });
  sb |= __shfl_xor_sync(~0u, sb, 1);
  if (ok) {
    *reinterpret_cast<uint4*>(xq + size_t(row) * (H / 2) + 32 * s + 16 * hf) = o;
    if (!hf) xs[size_t(row) * NK1 + s] = sb;
  }
}

// ---- k_up: routed gate/up, item = (token tile T, feature block fb of 8 tiles = 64 gate + 64 up rows) -----------------
// 4 warps × (2 tiles × 64 tokens); a cp.async ring of ST 64-k stages: A (the tiles' W4A16 lane words, as k_up reads them),
// the weight scale records, the tile's x rows (32 B) and their scale words. One fp32 chain over K per output. Epilogue:
// h tile [64 tokens][64 features] bf16 in shared memory → quantized (gs2_e) into the pairs' h rows (segment fb).
constexpr int ST = 4;
constexpr int OA = 0, OS = 8 * 512, OB = OS + 64 * 8, OBS = OB + LBT * 32, STAGE = OBS + LBT * 4;
constexpr int UP_SMEM = ST * STAGE;  // 27,648 B
constexpr int SHW = 72;              // h tile row (bf16): 64 features + 8 (16-byte rows, banks spread)
static_assert(LBT * SHW * 2 <= UP_SMEM, "h tile in the ring");

__global__ void __launch_bounds__(128, 3) k_up(LArgs a) {
  extern __shared__ __align__(128) uint8_t sm[];
  __shared__ int stok[LBT];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int T = blockIdx.x / 5, fb = blockIdx.x % 5;
  if (T >= __ldg(a.w.meta)) return;
  const int code_ = __ldg(a.w.tt + T), e = code_ >> 8;
  const int cnt = min(LBT, __ldg(a.w.ecnt + e) - LBT * (code_ & 255)), p0 = __ldg(a.w.eoff + e) + LBT * (code_ & 255);
  if (tid < LBT) stok[tid] = tid < cnt ? __ldg(a.w.utok + p0 + tid) : -1;
  __syncthreads();
  const int nj = (cnt + 7) >> 3;
  const uint8_t* wA = a.ex + size_t(e) * kEB;
  const uint8_t* wS = wA + kW13;
  auto load = [&](int s) {
    uint8_t* st = sm + (s % ST) * STAGE;
#pragma unroll
    for (int c = tid; c < 256; c += 128) {  // 8 tiles × 32 lanes × 16 B
      const int i = 8 * fb + (c >> 5), o = c & 31;
      cp16(st + OA + c * 16, wA + (size_t(i) * (KS1 / 4) + s) * 512 + o * 16);
    }
    if (tid < 64) {  // tile i, row rr: 4 k-steps × (gate row, up row)
      const int i = 8 * fb + (tid >> 3), rr = tid & 7;
      cp8(st + OS + tid * 8, wS + ((size_t(i) * 8 + rr) * KS1 + 4 * s) * 2);
    }
    {
      const int tt = tid >> 1, h = tid & 1, tok = stok[tt];
      cp16(st + OB + tt * 32 + h * 16, a.w.xq + size_t(tok < 0 ? 0 : tok) * (H / 2) + 32 * s + 16 * h, tok >= 0);
    }
    if (tid < LBT) {
      const int tok = stok[tid];
      cp4z(st + OBS + tid * 4, a.w.xs + size_t(tok < 0 ? 0 : tok) * NK1 + s, tok >= 0);
    }
  };
  float acc[2][8][4];
#pragma unroll
  for (int m = 0; m < 2; m++)
#pragma unroll
    for (int j = 0; j < 8; j++)
#pragma unroll
      for (int x = 0; x < 4; x++) acc[m][j][x] = 0.f;
#pragma unroll
  for (int s = 0; s < ST - 1; s++) {
    load(s);
    cp_commit();
  }
  const int bq = t >> 1, ws = (4 * g + 2 * (t & 1)) * 16;
#pragma unroll 1
  for (int s = 0; s < NK1; s++) {
    cp_wait<ST - 2>();
    __syncthreads();
    if (s + ST - 1 < NK1) load(s + ST - 1);
    cp_commit();
    const uint8_t* st = sm + (s % ST) * STAGE;
    uint4 A[2];
    uint32_t sfa[2];
#pragma unroll
    for (int m = 0; m < 2; m++) {
      const int t8 = 2 * warp + m;
      const uint4 u0 = *reinterpret_cast<const uint4*>(st + OA + t8 * 512 + ws);
      const uint4 u1 = *reinterpret_cast<const uint4*>(st + OA + t8 * 512 + ws + 16);
      A[m] = frag(bq ? u0.y : u0.x, bq ? u1.y : u1.x, bq ? u0.w : u0.z, bq ? u1.w : u1.z);
      sfa[m] = sfa_of(*reinterpret_cast<const uint2*>(st + OS + (t8 * 8 + g) * 8), t);
    }
#pragma unroll
    for (int j = 0; j < 8; j++)
      if (j < nj) {
        const uint2 b = *reinterpret_cast<const uint2*>(st + OB + (8 * j + g) * 32 + 8 * t);
        const uint32_t sfb = *reinterpret_cast<const uint32_t*>(st + OBS + (8 * j + g) * 4);
#pragma unroll
        for (int m = 0; m < 2; m++) mma(acc[m][j], A[m], b.x, b.y, sfa[m], sfb);
      }
  }
  cp_wait<0>();
  __syncthreads();
  // acc[m][j]: d0, d1 = gate feature 8·(2warp + m) + g × tokens 8j + 2t, +1; d2, d3 = the up feature
  bf16* sh = reinterpret_cast<bf16*>(sm);
  const float4 sc = __ldg(a.a4s + e);
#pragma unroll
  for (int m = 0; m < 2; m++)
#pragma unroll
    for (int j = 0; j < 8; j++)
      if (j < nj)
#pragma unroll
        for (int x = 0; x < 2; x++)
          sh[(8 * j + 2 * t + x) * SHW + 8 * (2 * warp + m) + g] =
              silu_mul(bf16r(acc[m][j][x] * sc.x), bf16r(acc[m][j][2 + x] * sc.y));
  __syncthreads();
  {  // thread (token tt, half): groups half, half + 2 of segment fb
    const int tt = tid >> 1, hf = tid & 1;
    uint32_t sb = 0;
    uint4 o = make_uint4(0, 0, 0, 0);
    if (tt < cnt) o = half_segment(hf, sc.z, sb, [&](int blk, float (&x)[16]) { ld16(sh + tt * SHW + 16 * blk, x); });
    sb |= __shfl_xor_sync(~0u, sb, 1);
    if (tt < cnt) {
      *reinterpret_cast<uint4*>(a.w.hq + size_t(p0 + tt) * (I / 2) + 32 * fb + 16 * hf) = o;
      if (!hf) a.w.hs4[size_t(p0 + tt) * 8 + fb] = sb;
    }
  }
}

// ---- routed down, item = (token tile T, 640 outputs): p010's item with A4 MMAs ---------------------------------------
// h tile: the pairs' codes [64][160 B] + scale words [64][32 B]; the weights' lane words straight from global into
// registers (as p010), each 64-k step's A registers by four shuffles; the y stage and stores are p010's.
constexpr int DH_OS = LBT * (I / 2);  // 10,240
constexpr int DH_STG = DH_OS + LBT * 32;
static_assert(DH_STG + 4 * 1024 <= DS_SMEM, "y stage after the h tile");

__device__ __forceinline__ void ldown(const LArgs& a, int T, int part, uint8_t* sm) {
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, r = lane >> 2, q = lane & 3;
  if (T >= __ldg(a.w.meta)) return;
  const int code_ = __ldg(a.w.tt + T), e = code_ >> 8;
  const int cnt = min(LBT, __ldg(a.w.ecnt + e) - LBT * (code_ & 255)), p0 = __ldg(a.w.eoff + e) + LBT * (code_ & 255);
  const int nj = (cnt + 7) >> 3;
  for (int c = tid; c < LBT * 10; c += 128) {
    const int tt = c / 10, ch = c % 10;
    const bool ok = tt < cnt;
    cp16(sm + tt * (I / 2) + ch * 16, a.w.hq + size_t(p0 + (ok ? tt : 0)) * (I / 2) + ch * 16, ok);
  }
  {
    const int tt = tid >> 1, h = tid & 1;
    const bool ok = tt < cnt;
    cp16(sm + DH_OS + tt * 32 + h * 16, reinterpret_cast<const uint8_t*>(a.w.hs4) + size_t(p0 + (ok ? tt : 0)) * 32 + h * 16, ok);
  }
  cp_commit();
  const uint8_t* eb = a.ex + size_t(e) * kEB + kW13 + kS13;
  const float ad = __ldg(&a.a4s[e].w);
  float wsc[8][2];
#pragma unroll
  for (int j = 0; j < 8; j++)
#pragma unroll
    for (int x = 0; x < 2; x++) {
      const int tt = 8 * j + 2 * q + x;
      wsc[j][x] = tt < cnt ? __ldg(a.w.uw + p0 + tt) * ad : 0.f;
    }
  constexpr int NB = H / 128 / DN_NS;  // 5 output blocks
  const int nb0 = part * NB;
  uint4 wa[2][NK2];
  uint2 sa[2][NK2];
  auto ldA = [&](int nb, int m, int c) {
    const int n = 8 * nb + 2 * warp + m;
    wa[m][c] = ld_stream(reinterpret_cast<const uint4*>(eb) + (size_t(n) * (KS2 / 4) + c) * 32 + lane);
    sa[m][c] = ld_stream2(reinterpret_cast<const uint2*>(eb + kW2 + (size_t(n) * 8 + r) * KS2 * 2) + c);
  };
#pragma unroll
  for (int m = 0; m < 2; m++)
#pragma unroll
    for (int c = 0; c < NK2; c++) ldA(nb0, m, c);
  // shuffles: round 1 reads lane (r, 2(q&1) + (q>>1)), which sends its word q&1 (round 3: 2 + q&1); round 2 reads
  // (r, 2(q&1) + 1 − (q>>1)), which sends word 1 − q&1 (round 4: 3 − q&1) → X / Y of groups q>>1 and 2 + (q>>1)
  const int hb = q & 1, bq = q >> 1;
  const int src1 = (lane & ~3) | (2 * hb + bq), src2 = (lane & ~3) | (2 * hb + 1 - bq);
  uint8_t* stg = sm + DH_STG + warp * 1024;
  const int wk = lane & 7, wg = lane >> 3, rk = lane >> 2, rg = lane & 3;
  const uint32_t woff = smem_u32(stg) + wk * 64 + ((wg ^ ((wk >> 1) & 3)) << 4);
  const uint32_t roff = rk * 64 + ((rg ^ ((rk >> 1) & 3)) << 4);
  const bool cs = p0 + LBT <= kTopK * a.M - p010::kKeepPairs;  // whole tile before the kept tail: evict-first
  cp_wait<0>();
  __syncthreads();
  for (int nb = nb0; nb < nb0 + NB; nb++) {
    float acc[2][8][4];
#pragma unroll
    for (int m = 0; m < 2; m++)
#pragma unroll
      for (int j = 0; j < 8; j++)
#pragma unroll
        for (int x = 0; x < 4; x++) acc[m][j][x] = 0.f;
#pragma unroll
    for (int c = 0; c < NK2; c++) {
      uint4 A[2];
      uint32_t sfa[2];
#pragma unroll
      for (int m = 0; m < 2; m++) {
        const uint4 W = wa[m][c];
        const uint32_t r1 = __shfl_sync(~0u, hb ? W.y : W.x, src1), r2 = __shfl_sync(~0u, hb ? W.x : W.y, src2);
        const uint32_t r3 = __shfl_sync(~0u, hb ? W.w : W.z, src1), r4 = __shfl_sync(~0u, hb ? W.z : W.w, src2);
        A[m] = frag(bq ? r2 : r1, bq ? r1 : r2, bq ? r4 : r3, bq ? r3 : r4);
        sfa[m] = sfa_of(sa[m][c], q);
      }
      if (nb + 1 < nb0 + NB)
#pragma unroll
        for (int m = 0; m < 2; m++) ldA(nb + 1, m, c);
#pragma unroll
      for (int j = 0; j < 8; j++)
        if (j < nj) {
          const uint2 b = *reinterpret_cast<const uint2*>(sm + (8 * j + r) * (I / 2) + 32 * c + 8 * q);
          const uint32_t sfb = *reinterpret_cast<const uint32_t*>(sm + DH_OS + (8 * j + r) * 32 + 4 * c);
#pragma unroll
          for (int m = 0; m < 2; m++) mma(acc[m][j], A[m], b.x, b.y, sfa[m], sfb);
        }
    }
    bf16* yb = a.w.y + size_t(p0 + rk) * H + 16 * (8 * nb + 2 * warp) + 8 * rg;
    __syncwarp();  // previous block's stage reads done
#pragma unroll
    for (int j = 0; j < 8; j++)
      if (j < nj) {
        const uint32_t buf = (j & 1) * 512;
        p010::stsm4t(woff + buf, p010::pk(acc[0][j][0] * wsc[j][0], acc[0][j][1] * wsc[j][1]),
                     p010::pk(acc[0][j][2] * wsc[j][0], acc[0][j][3] * wsc[j][1]),
                     p010::pk(acc[1][j][0] * wsc[j][0], acc[1][j][1] * wsc[j][1]),
                     p010::pk(acc[1][j][2] * wsc[j][0], acc[1][j][3] * wsc[j][1]));
        __syncwarp();
        const uint4 v = *reinterpret_cast<const uint4*>(stg + buf + roff);
        if (8 * j + rk < cnt) {
          if (cs) p010::st_cs(yb + size_t(8 * j) * H, v);
          else *reinterpret_cast<uint4*>(yb + size_t(8 * j) * H) = v;
        }
      }
  }
}

// routed down + the shared gate/up items, spread as p010::k_down_sup spreads them
__global__ void __launch_bounds__(128, 2) k_down_sup(LArgs a, int ns) {
  extern __shared__ __align__(128) uint8_t sm[];
  __shared__ int stok[LBT];
  const long long n = (long long)__ldg(a.w.meta) * DN_NS + ns, b = blockIdx.x;
  if (b >= n) return;
  const int c0 = int(b * ns / n), c1 = int((b + 1) * ns / n);
  if (c1 > c0) lup_item<false>(a, c0 / 5, c0 % 5, sm, stok);
  else a4::ldown(a, int(b - c0) / DN_NS, int(b - c0) % DN_NS, sm);
}

// ---- host ---------------------------------------------------------------------------------------------------------------
void setup() {
  CUDA_CHECK(cudaFuncSetAttribute(a4::k_up, cudaFuncAttributeMaxDynamicSharedMemorySize, UP_SMEM));
  CUDA_CHECK(cudaFuncSetAttribute(a4::k_down_sup, cudaFuncAttributeMaxDynamicSharedMemorySize, DS_SMEM));
}
void qx(const LArgs& a, cudaStream_t s) {
  a4::k_qx<<<cdiv(a.M * NK1 * 2, 256), 256, 0, s>>>(a.v, a.M, a.a4g1, a.w.xq, a.w.xs);
}
void up(const LArgs& a, int mt, cudaStream_t s) { a4::k_up<<<mt * 5, 128, UP_SMEM, s>>>(a); }
void down_sup(const LArgs& a, int nd, int ns, cudaStream_t s) { a4::k_down_sup<<<nd + ns, 128, DS_SMEM, s>>>(a, ns); }

}  // namespace a4
