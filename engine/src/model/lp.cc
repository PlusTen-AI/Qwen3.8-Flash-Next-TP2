// lp.cc — the optional iface call prompt_lp (docs/iface.md §1.2): Qwen3.8's hook on the common pass (kernels/lp/lp.h).
// The head is head_compute's (model.cc): lm_head bf16 through kernels/linear (lin_forward_f32: fp32 logits, the copy
// its rule picks — the same bits) over y_, the final mixer's rows every step writes for all its rows; this rank's
// vocabulary half.
#include "core/log.h"
#include "model/model.h"

namespace q38 {

LpOut Engine::prompt_lp(int row0, const std::vector<int>& targets, int top) {
  if (row0 < 0 || row0 + int(targets.size()) > M_)
    qlog::fail("lp", "rows %d … %zu of the last step's %d", row0, row0 + targets.size(), M_);
  if (!lp_) lp_ = std::make_unique<Lp>(*comm_, kVocab, kVocabHalf, c_.rank * kVocabHalf);
  return lp_->run([this](int r0, int n, float* y, cudaStream_t s) {
    lin_forward_f32(lm_, y_ + size_t(r0) * kHidden, y, n, s);
  }, row0, targets, top, s_);
}

}  // namespace q38
