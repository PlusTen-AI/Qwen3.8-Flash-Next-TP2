// route_row.cuh — the router's row arithmetic, one code for every path that computes it, so their bits agree by
// construction (C8, 12-14; before: hand copies kept equal):
//   · shared_gate — the shared expert's gate of a row: moe.cu k_route (decode), p022_route_fast.cuh shared_gate
//     (P2606), loop/loop.cu k_shared_combine (the loop layers); its last step gate_sig also moe_large.cuh (prefill);
//   · softmax / lane_best / top10 — a row's routing softmax over the 512 experts and its top-10: moe.cu route_tail
//     (decode), moe_large.cuh k_topk (prefill), p022_route_fast.cuh tail (P2606: softmax and lane_best from here, its
//     top-10 rounds its own form that picks exactly top10's ids — its header).
// The bodies are the former copies' operations in their order (moved, not rewritten): fp32, explicit FMA chain, the
// same lane ↔ entry map (lane L: entries L + 32·i) and xor trees.
#pragma once
#include <cuda_bf16.h>

#include "core/common.h"

namespace q38 {
namespace route {

// the shared expert gate from the row's dot d = x·wg (fp32): bf16(sigmoid(bf16(d))) as fp32 — shared_gate below and
// the prefill path, whose dot comes out of its shared up item in k_route's lane order (moe_large.cuh lup_item's tree)
__device__ __forceinline__ float gate_sig(float d) {
  const float gl = __bfloat162float(__float2bfloat16_rn(d));
  return __bfloat162float(__float2bfloat16_rn(1.0f / (1.0f + expf(-gl))));
}

// shared expert gate of one row, one warp: lane L adds chunks L, L + 32, … of x·wg (8 values each, FMA in order), xor
// tree → gate_sig (every lane the same bits: the xor tree is symmetric). LDG: the loads through the read-only path
// (the router kernels) or plain ones (loop's combine) — the same values either way.
template <bool LDG>
__device__ __forceinline__ float shared_gate(const bf16* x, const bf16* wg, int lane) {
  float d = 0.f;
  const uint4* xv = reinterpret_cast<const uint4*>(x);
  const uint4* gv = reinterpret_cast<const uint4*>(wg);
#pragma unroll
  for (int i = 0; i < kHidden / 256; i++) {
    uint4 xq, gq;
    if constexpr (LDG) xq = __ldg(xv + lane + 32 * i), gq = __ldg(gv + lane + 32 * i);
    else xq = xv[lane + 32 * i], gq = gv[lane + 32 * i];
    const uint32_t xs[4] = {xq.x, xq.y, xq.z, xq.w}, gw[4] = {gq.x, gq.y, gq.z, gq.w};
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
  return gate_sig(d);
}

// softmax of a row's router logits in place (fp32): lane L holds entries L + 32·i, i < 16; mx = the lane's max of its
// 16 (the caller's, formed as it reads them) → the warp max and the sum by xor trees, p = exp(p − max) · (1 / sum)
__device__ __forceinline__ void softmax(float (&p)[16], float mx) {
#pragma unroll
  for (int o = 16; o; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(~0u, mx, o));
  float s = 0.f;
#pragma unroll
  for (int i = 0; i < 16; i++) {
    p[i] = expf(p[i] - mx);
    s += p[i];
  }
#pragma unroll
  for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(~0u, s, o);
  const float rs = 1.0f / s;
#pragma unroll
  for (int i = 0; i < 16; i++) p[i] *= rs;
}

// the lane's best untaken entry: largest p bits, lowest index on equal bits (bi 16: none left)
__device__ __forceinline__ void lane_best(const float (&p)[16], unsigned taken, unsigned& bp, int& bi) {
  bp = 0;
  bi = 16;
#pragma unroll
  for (int i = 0; i < 16; i++) {
    const unsigned u = __float_as_uint(p[i]);
    if (!((taken >> i) & 1) && (bi == 16 || u > bp)) { bp = u; bi = i; }
  }
}

// top-10 of a row after softmax (ties → lower id): kTopK rounds of the warp's largest lane best, the lowest id among
// equal bits; tot = the picked p summed in pick order (every lane). Lane k < kTopK gets pick k: ik its expert id, wk
// its p (the weight is wk / tot).
__device__ __forceinline__ void top10(const float (&p)[16], int lane, int& ik, float& wk, float& tot) {
  unsigned taken = 0, bp = 0;
  int bi = 0;
  lane_best(p, taken, bp, bi);
  tot = 0.f, wk = 0.f, ik = 0;
#pragma unroll
  for (int k = 0; k < kTopK; k++) {
    const unsigned best = __reduce_max_sync(~0u, bp);
    const unsigned id = __reduce_min_sync(~0u, (bp == best && bi < 16) ? unsigned(lane + 32 * bi) : 0xffffffffu);
    if (lane == int(id & 31)) {
      taken |= 1u << (id >> 5);
      lane_best(p, taken, bp, bi);
    }
    if (lane == k) { ik = int(id); wk = __uint_as_float(best); }
    tot += __uint_as_float(best);
  }
}

}  // namespace route
}  // namespace q38
