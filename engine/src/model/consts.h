// consts.h — Qwen3.8-Flash-Next's part of core/common.h (included at its end, namespace PLUS_NS = q38): the model's
// constants and its 4-bit code, read by every kernel family.
//
// Weight formats as stored in the checkpoint (row-major [N, K], N = output rows, K = input):
//   MXFP8  : E4M3 bytes [N, K] + UE8M0 scale bytes [N, K/32];       w = e4m3(q) · 2^(s-127)
//   NVFP4  : packed e2m1 [N, K/2] (low nibble = even k) + E4M3 scale [N, K/16] + fp32 global g;
//            w = e2m1(code) · e4m3(scale) · g          (routed experts: CSF-encoded scales, decoded at load)
//   bf16   : HC, router, lm_head, embed, PLE projections, norms, conv weights
// Activations between kernels are bf16; math inside kernels is fp32 (see tools/byte_floor.py / golden dump).
#pragma once
#include <cstdint>

namespace PLUS_NS {

// ---- model constants (config.json text_config; checked against the config at load) ------------------------------
constexpr int kHidden = 2560, kLayers = 48, kStreams = 4, kHcRank = 320, kHcDown = 324;  // 320 lora + 4 inject
constexpr int kVocab = 248320, kVocabHalf = 124160;
constexpr int kExperts = 512, kTopK = 10, kExpInter = 640, kSharedInter = 640;
// GDN (per rank: 8 k-heads, 24 v-heads)
constexpr int kGdnKHeads = 16, kGdnVHeads = 48, kGdnDk = 128, kGdnDv = 128, kGdnConv = 4;
// QSA (per rank: 12 q heads, 1 kv head)
constexpr int kQHeads = 24, kKvHeads = 2, kHeadDim = 256, kRotDim = 64;
constexpr int kIdxHeads = 4, kIdxDim = 128, kIdxRatio = 4, kIdxBudgetBlocks = 512;  // 2048 tokens
constexpr float kEps = 1e-6f;
// the EOS id of the PLE n-gram (248044, one of generation_config.json's eos ids): the predecessors before a sequence
// (model.cc step) and the kernel's rule behind an EOS (kernels/hc ng_id) — one constant for both
constexpr int kEos = 248044;
inline bool is_qsa_layer(int i) { return i % 4 == 3; }

// ---- number formats (device) -------------------------------------------------------------------------------------
__host__ __device__ inline float e2m1_to_float(uint32_t c) {  // 4-bit code: s eem
  const float mag[8] = {0.f, 0.5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f};
  float v = mag[c & 7];
  return (c & 8) ? -v : v;
}

}  // namespace PLUS_NS
