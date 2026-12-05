// loop.h — the loop adapter's weights on this rank (docs/loop.md): read from its .safetensors (+ .json), every pass's
// gates folded as the reference folds them, this rank's TP slices, one device arena. Only built when the engine's
// loop is on (EngineCfg::loop_adapter set, loop_passes ≥ 2).
#pragma once
#include <string>
#include <vector>

#include "core/comm.h"
#include "core/common.h"
#include "core/weights.h"
#include "kernels/linear/linear.h"
#include "kernels/loop/loop.h"

namespace q38 {

// One LoRA'd layer instance: a core layer of an extra pass (its pass gates folded) or a coda layer (no gate). Device
// pointers into LoopW's arena, this rank's slices; A bf16 [R][K], B_eff bf16 [N][16].
struct LoopLora {
  int layer = -1, pass = 0;  // the base layer; pass ≥ 1 a core pass, 0 the coda
  bool qsa = false;
  const bf16* a_attn = nullptr;                                    // GDN [64][2560] qkv ‖ z ‖ b ‖ a · QSA [48][2560] q ‖ k ‖ v
  const bf16 *b_qkv = nullptr, *b_z = nullptr, *b_b = nullptr, *b_a = nullptr;  // GDN [5120 | 3072 | 24 | 24][16]
  const bf16 *b_q = nullptr, *b_k = nullptr, *b_v = nullptr;       // QSA [6144 | 256 | 256][16]
  const bf16 *a_o = nullptr, *b_o = nullptr;                       // out_proj / o_proj: [16][3072] (K half), [2560][16]
  const bf16* a_mlp = nullptr;                                     // [48][2560] router ‖ shared gate ‖ shared up
  const bf16 *b_r = nullptr, *b_g = nullptr, *b_u = nullptr;       // [512 | 320 | 320][16]
  const bf16 *a_dn = nullptr, *b_dn = nullptr;                     // shared down: [16][320] (K half), [2560][16]
  // the base layer's shared expert (shared by its passes): gate ‖ up MXFP8 [640 = 320 ‖ 320][2560], down bf16 (exact
  // e4m3·2^(s−127)) [2560][320], the sigmoid gate's weights bf16 [2560]
  const Lin *sh_gu = nullptr, *sh_dn = nullptr;
  const bf16* sg = nullptr;
};

struct LoopW {
  int T = 1;                       // passes
  std::vector<LoopEntryW> entry;   // [T − 1]: pass p's at p − 1
  std::vector<LoopMixW> mix;       // [(T − 1)·16]: pass p, core layer 16 + k at (p − 1)·16 + k
  std::vector<LoopLora> core;      // [(T − 1)·16], as mix
  std::vector<LoopLora> coda;      // [8]: layers 32 … 39
  std::vector<Lin> sh_gu, sh_dn;   // [24]: layers 16 … 39
  std::vector<bf16*> sg;           // [24]
  uint8_t* arena = nullptr;
  size_t arena_bytes = 0, lin_bytes = 0;
  std::string note;                // the load line's words
};

// Loads the adapter for T passes on this rank (of 2). W: the checkpoint (the shared experts' tensors). path: the
// .safetensors in the container (its .json beside it), read where the checkpoint's files are — this rank's own copy, or
// with cluster.weights_on "head" / "worker" the other rank's, its bytes over comm (an all-gather on s at init; both
// ranks call this together). Fails on a file that is not the release's v3 schema (layers 16 … 31 looped, coda 8,
// ranks 128 / 16, LoopCD ω 0).
LoopW* loop_load(const std::string& path, int T, int rank, const Weights& W, Comm& comm, cudaStream_t s);
void loop_free(LoopW* w);

}  // namespace q38
