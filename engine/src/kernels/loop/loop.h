// loop.h — the loop adapter's kernels (docs/loop.md): LoRA (bf16 weights, fp32 sums), the workspace entry and the
// cross-pass mixer (fp32, as the reference keeps them), the mean squares they normalise with, and the loop layers'
// shared-expert combine. One path for every M: a row's bits never depend on M or on the other rows (fixed K splits
// by shape, partials summed in a fixed order, no atomics) — deterministic, batch-invariant, graph-capturable (no
// allocation, no host sync; workspaces are the caller's).
#pragma once
#include "core/common.h"

namespace q38 {

constexpr int kLoopR = 128;         // entry / mixer rank
constexpr int kLoraR = 16;          // LoRA rank
constexpr int kLoopChunks = 16;     // K splits of the entry / mixer down GEMMs (640 a split for the mixer, 1280 the entry)
constexpr int kLoopMaxRows = 8192;  // rows a call (the workspaces' size)
constexpr float kLoopEps = 1e-6f;

// ms[r·ldms + s] = mean over the 2560 values of stream s of x[r]² (fp32 squares summed in a fixed order); x bf16 [M][10240]
void loop_ms(const bf16* x, float* ms, int ldms, int M, cudaStream_t s);

// the cross-pass mixer of one (pass, layer): norm = 1 + (w − 1) [10240] fp32, a = mix_a [128][10240], b = mix_b
// [10240][128], g = γ [10240], dk = δκ [10240] (the pass's folded gates)
struct LoopMixW {
  const float *norm, *a, *b, *g, *dk;
};
// the workspace entry of one pass: norm_s / norm_a = 1 + (w − 1), a = entry_a [128][20480], b = entry_b [10240][128],
// gs = tanh(g_state) [10240], gm = g_mix [10240]
struct LoopEntryW {
  const float *norm_s, *norm_a, *a, *b, *gs, *gm;
};
// X ← bf16((X + δκ·X) + γ·δ), δ = (u · mix_aᵀ) · mix_bᵀ, u = (S · rsqrt(msS + ε)) · norm (per stream).
// msS: S's mean squares (stride ldms). part: [kLoopChunks][kLoopMaxRows][128] fp32, mid: [kLoopMaxRows][128] fp32.
void loop_mixer(const LoopMixW& w, bf16* X, const bf16* S, const float* msS, int ldms, float* part, float* mid, int M,
                cudaStream_t s);
// X ← bf16((A + gs·(ŝ − A)) + gm·δ), ns = (S·rsqrt(msS + ε))·norm_s, na = (A·rsqrt(msA + ε))·norm_a,
// ŝ = ns·sqrt(msA + ε), δ = ([ns ‖ na] · entry_aᵀ) · entry_bᵀ
void loop_entry(const LoopEntryW& w, bf16* X, const bf16* A, const bf16* S, const float* msA, const float* msS,
                int ldms, float* part, float* mid, int M, cudaStream_t s);

// LoRA down: mid[r][j] = bf16(Σ_k x[r][k] · A[j][k]) for j < R (fp32 sums: bf16 MMAs, the K steps split in a fixed
// number of parts by K alone, parts added in order). x bf16 rows ldx apart (elements), A bf16 [R][K], R % 8 == 0,
// K % 16 == 0, mid bf16 [M][R].
void lora_down(const bf16* x, int ldx, int K, const bf16* A, int R, bf16* mid, int M, cudaStream_t s);
// LoRA up, one output slice: acc = Σ_{j<16} mid[r][moff + j] · B[o][j] (fp32 FMAs in j order); y[r][o] = bf16(y + acc)
// (y bf16, rows ldy apart), or yf[r·N + o] = acc (yf fp32, y null). B bf16 [N][16].
struct LoraUp {
  const bf16* B;
  int N, moff;
  bf16* y;
  int ldy;
  float* yf;
};
constexpr int kLoraUpSegs = 4;
// up to kLoraUpSegs slices in one launch; mid bf16 [M][R]
void lora_up(const bf16* mid, int R, const LoraUp* seg, int nseg, int M, cudaStream_t s);

// the loop layers' shared expert: σ = bf16(sigmoid(bf16(v · sg))) (k_route's dot order), bo = bf16(bo + bf16(σ · dn))
// — the fused MoE kernel's shared term, added to its routed sum (moe_forward_loop). v, dn, bo [M][2560], sg [2560].
void loop_shared_combine(const bf16* v, const bf16* sg, const bf16* dn, bf16* bo, int M, cudaStream_t s);

}  // namespace q38
