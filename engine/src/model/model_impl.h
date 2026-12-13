// model_impl.h — Engine internals shared by model.cc (target step, op table) and mtp.cc (MTP drafter). Not a public header.
#pragma once
#include <algorithm>
#include <string>
#include <vector>

#include "core/log.h"
#include "model/model.h"

namespace q38 {

inline constexpr int kEos = 248044;
inline const std::string kP = "model.language_model.";
inline constexpr int kGdnLayers = 36, kQsaLayers = 12;  // every 4th of the 48 layers is QSA
inline constexpr int kX = kStreams * kHidden;           // multi-stream row (10,240)
inline constexpr int kCall = 8192;                      // rows a kernel call (workspaces; linear.h kMaxRows)
inline constexpr int kGraphRows = 128;                  // decode-path steps / passes (P201's graphs)
inline constexpr size_t kGdnSB = sizeof(float) * 24 * 128 * 128, kGdnConvB = sizeof(bf16) * 3 * 5120;  // a rank's GDN state
inline constexpr size_t kPleRow = sizeof(bf16) * kX;    // one PLE conv-window row
inline constexpr int kPleWin = 9;                       // rows of the PLE window

struct Engine::Layer {
  bool qsa = false;
  int gi = -1, qi = -1;  // its GDN / QSA index
  HcW ahc, mhc;
  GdnW gdn;
  QsaW q;
  MoeW* moe = nullptr;
};

// MTP draft head (mtp.cc). Projections are bf16 in the checkpoint (not MXFP8 as in the decoder layers).
struct Engine::Mtp {
  Lin fc_e, fc_h;                               // fc_embedding / fc_hidden [2560, 2560], replicated
  const bf16 *nw_e = nullptr, *nw_h = nullptr;  // pre_fc_norm_embedding [2560] / pre_fc_norm_hidden [10240]
  HcW ahc, mhc, mixer;
  QsaW q;                                       // q.qkv = q ‖ k ‖ v ‖ indexer, q.o (bf16, TP split as the decoder)
  MoeW* moe = nullptr;                          // routed experts only (zero shared term)
  Lin sh_gu, sh_dn;                             // bf16 shared expert: gate ‖ up (col split), down (row split)
  const bf16* sh_g = nullptr;                   // shared_expert_gate [2560]
  Lin lm_q;                                     // P801: NVFP4 / MXFP8 copy of this rank's lm_head half (draft passes)
  bf16 *Xa = nullptr, *Xb = nullptr;            // gathered / normed hidden rows, the head's state [max_rows][10240]
  GraphCache graphs;
  StepInputs si;  // decode-size pass inputs and the draw keys first (one pinned copy), then ids / drafts, then prefill-size
  int *pos = nullptr, *src = nullptr, *rp = nullptr, *seq = nullptr;   // ≤ kGraphRows rows
  int *src2 = nullptr, *pos2 = nullptr, *seq3 = nullptr, *rp2 = nullptr;  // P3002: the last rows'
  QsaCache** qp = nullptr;
  float *temp = nullptr, *topp = nullptr, *minp = nullptr;
  int* topk = nullptr;
  uint64_t *seed = nullptr, *ctr = nullptr;  // ctr [kGdnRecRows][slots]: the chain's draws
  int *ids = nullptr, *drafts = nullptr;     // [max_rows] · [slots][kGdnRecRows]
  int *posL = nullptr, *srcL = nullptr, *rpL = nullptr;  // > kGraphRows rows
  // each draw's own probability (sample_rows' prob; greedy rows under P809 their argmax's at temperature 1) — device
  // [kGdnRecRows][slots], step i at prb + i·B — and a pinned host copy (P684's decisions, SpecSeq::qp)
  float *prb = nullptr, *h_prb = nullptr;
  std::vector<int> last;  // after a pass: the row of Xb holding each sequence's next hidden (P3002)
  // the draw keys of the current draft call (sent with every pass of its chain: a pinned copy rewrites the block)
  std::vector<float> h_temp, h_topp, h_minp;
  std::vector<int> h_topk;
  std::vector<uint64_t> h_seed, h_ctr;
};

// zeroed device array. The memset runs on the legacy stream, which does not order with the engine's non-blocking
// streams: wait for it, so work issued later on the engine stream never races the zeroing.
template <class T>
T* dalloc(size_t n) {
  T* p = nullptr;
  CUDA_CHECK(cudaMalloc(&p, std::max<size_t>(n, 1) * sizeof(T)));
  CUDA_CHECK(cudaMemset(p, 0, std::max<size_t>(n, 1) * sizeof(T)));
  CUDA_CHECK(cudaStreamSynchronize(nullptr));
  return p;
}

}  // namespace q38
