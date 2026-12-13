// moe.h — MoE block for one layer on this rank: spec §2.6. Router bf16 [512,2560] replicated → softmax fp32 →
// top-10 → renormalise; routed experts NVFP4 W4A16 (bf16 activations; w = e2m1·e4m3·g), TP-split intermediate
// (gate/up rows [320r,+320), down cols [320r,+320)): h = silu(g)·u, y_e = topk_w_e·(h·w2ᵀ), routed = Σ_e y_e;
// shared expert MXFP8 (TP-split, implemented here, fused — no dependency on linear.h) · sigmoid(x·shared_expert_gate). out = routed + shared = this rank's partial
// (caller all-reduces).
#pragma once
#include <string>

#include "core/common.h"
#include "kernels/linear/linear.h"
#include "core/weights.h"

namespace q38 {

struct MoeW;  // opaque, defined in moe.cu
MoeW* moe_upload(const Weights& W, int layer);
// Same by tensor prefix (".../mlp."). mtp = the MTP layer ("mtp.layers.0.mlp."): routed experts with plain E4M3 scales
// (no CSF); its bf16 shared expert is NOT included (uploaded as zeros → out = routed partial exactly), the caller adds it.
MoeW* moe_upload(const Weights& W, const std::string& mlp_prefix, bool mtp);
// With P1200 moe_scale4 on at upload, also a 4-bit copy of the routed scales (+45 MB per layer) for the decode path;
// with P2605 router_pack12 on at upload, a 12-bit copy of the router (+2.0 MB per layer) for the decode path.
// v [M,2560] → out [M,2560] partial. topk_out (optional): [M,10] int32 expert ids, topw_out [M,10] fp32 (tests).
// M ≤ 64: decode path, two launches (PDL); calls on one MoeW must be stream-ordered (per-layer scratch).
// 64 < M ≤ moe_rows(): large-M path (moe_large.cuh), 8 launches; its workspace (allocated by the first moe_upload: 8192
// rows ~0.5 GB, 16,384 rows ~1.0 GB) is shared by all MoeW, so large-M calls must be stream-ordered with each other.
// Both paths graph-capturable, no allocation per call, and bitwise equal row by row (a row's result does not depend on
// M or on the other rows).
// a4 (P4300 moe_pf_a4; the caller decides: prompt rows only): the routed experts W4A4 on the large-M path whatever M
// (k_qx → k_up_a4 → k_down_sup_a4, kernels/moe/p4300_moe_pf_a4.cuh); router, top-k, shared expert and combine as before.
// A row's result still depends only on its own data (any M, any position in the call).
// defer (P4502 moe_comb_lanes; a large-M call only — moe_large_call): the call stops after the routed down; out is
// written by moe_combine over row ranges of it afterwards (before the next large-M call on any MoeW).
void moe_forward(const MoeW* w, const bf16* v, bf16* out, int M, int* topk_out, float* topw_out, cudaStream_t s,
                 bool a4 = false, bool defer = false);
// P4502: the deferred call's shared down + combine for its rows [r0, r0 + n): out = the call's out (rows r0 … written),
// the same kernel as the whole call's last launch — every output bit the same for any split into ranges.
void moe_combine(const MoeW* w, bf16* out, int r0, int n, cudaStream_t s);
bool moe_large_call(int M, bool a4);  // the call takes the large-M path (deferrable)
// P4301 moe_pf16: the large-M workspace's rows — 8192 by default, up to 16,384 (one call over a 16K prompt chunk: the
// experts' weights read once a chunk). Before the first moe_upload; rows rounded up to 64, clamped to [8192, 16384].
void moe_reserve_rows(int rows);
int moe_rows();
size_t moe_ws_bytes();  // the workspace's bytes (0 before the first moe_upload)
void moe_free(MoeW* w);
// The loop adapter's layers (docs/loop.md): the same call with rdelta (fp32 [M][512], or null) added to the router's
// bf16 logits before softmax / top-10 — logit = bf16(bf16(Σ) + rdelta), every path (k_route, P2606's k_route22, the
// large path's k_router) — and, zero_shared, the shared term off (its down block read from zeros: out = bf16(Σ_e y_e),
// this rank's routed partial; the caller adds its own shared expert). logits (optional): a copy of the logits used,
// bf16 [M][512] (gate taps). moe_loop_ready() first (once, at load: the zero block, 0.8 MB).
void moe_loop_ready();
void moe_forward_loop(const MoeW* w, const bf16* v, bf16* out, int M, const float* rdelta, bool zero_shared,
                      bf16* logits, cudaStream_t s, bool a4 = false);

// Tests only. Optional device outputs of the same call: router logits [M,512], routed sum / shared expert part
// [M,2560] (out = bf16(routed + shared)), shared-expert h [M,320] in B-fragment order (moe_frag_off), distinct experts.
struct MoeDbg {
  bf16 *logits = nullptr, *routed = nullptr, *shared = nullptr, *h_shared = nullptr;
  int* n_experts = nullptr;
};
void moe_forward_dbg(const MoeW* w, const bf16* v, bf16* out, int M, int* topk_out, float* topw_out, const MoeDbg& dbg,
                     cudaStream_t s, bool a4 = false);
// Tests only, P4300: the layer's A4 scales — g1 (the shared FC1 input global scale) and per expert {α_gate, α_up, g2,
// α_down} (host [512][4]) — and the last a4 call's quantized activations (device): x codes [M][1280] + block scales
// [M][40] u32, h codes [pairs][160] + scales [pairs][8] u32 (5 used), pairs in the call's order (expert, row), and
// the row of each pair [pairs] (int32). Layout: per row and 64-k segment 8 words in the order w0 w4 w1 w5 w2 w6 w3 w7,
// word w = 16-group w / 2, positions 8·(w & 1) … +7 of the group (moe_a4_perm: position → k inside the group), a
// scale word's byte b = 16-group b's ue4m3 scale.
void moe_a4_scales(const MoeW* w, float* g1, float* a4s);
void moe_a4_last(const uint8_t** xq, const uint32_t** xs, const uint8_t** hq, const uint32_t** hs, const int** utok,
                 const int** meta);
int moe_a4_perm(int p);
void moe_silu_mul(const bf16* gu, bf16* h, int M, int n, cudaStream_t s);  // h = bf16(bf16(silu(g))·u), gu = [M, g‖u]
int moe_frag_off(int k);  // element offset of k in a B-fragment-ordered row
// Tests only: one large-M call (64 < M ≤ moe_rows()) timed per launch with events: ms[7] = router GEMM, top-k, scan, place,
// routed gate/up, routed down (+ shared gate/up in its shadow), shared down + combine. a4 (P4300): the A4 call (any M ≥
// 1; the x quantization counted in the routed gate/up stage).
void moe_forward_prof(const MoeW* w, const bf16* v, bf16* out, int M, float* ms, cudaStream_t s, bool a4 = false);
// Tests only, P1200 moe_scale4 (4-bit copy of the routed scales, decode path): built at upload when the patch is on;
// info v[5] = scales, exceptions, items, items over 8 exceptions, escaped rows; unpack: every expert's scales decoded
// as k_experts does → dec, and the block's expanded scales → ref (device, [512][102400 + 51200] each); get/set one
// expert's expanded scales (host [102400 + 51200]: gate/up then down, block layout); set rebuilds its 4-bit records
// (checked) and returns their stats in v[5].
bool moe_p014_built(const MoeW* w);
void moe_p014_info(const MoeW* w, long long* v);
void moe_p014_unpack(const MoeW* w, uint8_t* dec, uint8_t* ref, cudaStream_t s);
void moe_p014_get_scales(const MoeW* w, int e, uint8_t* s13s2);
void moe_p014_set_scales(MoeW* w, int e, const uint8_t* s13s2, long long* v);
// Tests only, P2605 router_pack12 (12-bit copy of the bf16 router, decode path): built at upload when the patch is on;
// info v[5] = values, exceptions, spans with exceptions, escaped spans, most exceptions in one span; unpack: the copy
// decoded as k_route does → out bf16 [512, 2560] row-major (device); set_router: replace the router (host bf16 bits
// [512, 2560]): its bf16 fragments and, when built, the 12-bit copy (rebuilt, host-checked), stats → v[5]; roundtrip:
// the same from host bits without a layer (build, upload, decode into out, free).
bool moe_p017_built(const MoeW* w);
void moe_p017_info(const MoeW* w, long long* v);
void moe_p017_unpack(const MoeW* w, bf16* out, cudaStream_t s);
void moe_p017_set_router(MoeW* w, const uint16_t* bits, long long* v);
void moe_p017_roundtrip(const uint16_t* bits, bf16* out, long long* v, cudaStream_t s);
// Tests only, P2606 route_cta48: the routing state the last decode call (M ≤ 64) on w left — its Plan as raw ints
// (moe_p022_plan_ints() of them: U, uexp[512], ucnt[512], uoff[512], utok[640], uw[640] (fp32 bits), tpair[640], NT,
// tt_u[592], tt_t[592]), the shared gate sig [M] fp32 and v in B-fragment order xf [M, 2560] (device pointers).
void moe_p022_state(const MoeW* w, int M, int* plan, float* sig, bf16* xf, cudaStream_t s);
int moe_p022_plan_ints();

}  // namespace q38
