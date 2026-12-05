// loop.cpp — test binding of the loop adapter's kernels (src/kernels/loop/loop.h): engine/tests/test_loop.py.
#include <ATen/cuda/CUDAContext.h>
#include <torch/extension.h>

#include "kernels/loop/loop.h"

using namespace q38;

namespace {
cudaStream_t cur() { return at::cuda::getCurrentCUDAStream(); }
template <class T>
T* P(const torch::Tensor& t) {
  return reinterpret_cast<T*>(t.data_ptr());
}
const float* F(const torch::Tensor& t) { return t.defined() && t.numel() ? P<float>(t) : nullptr; }
// fp32 workspaces of the mixer / entry
torch::Tensor g_part, g_mid;
void ws() {
  if (!g_part.defined()) {
    auto o = torch::dtype(torch::kFloat32).device(torch::kCUDA);
    g_part = torch::zeros({kLoopChunks, kLoopMaxRows, kLoopR}, o), g_mid = torch::zeros({kLoopMaxRows, kLoopR}, o);
  }
}
}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("ms", [](torch::Tensor x, torch::Tensor ms, int ldms) {
    loop_ms(P<bf16>(x), P<float>(ms), ldms, int(x.size(0)), cur());
  });
  m.def("mixer", [](torch::Tensor X, torch::Tensor S, torch::Tensor msS, int ldms, torch::Tensor norm, torch::Tensor a,
                    torch::Tensor b, torch::Tensor g, torch::Tensor dk) {
    ws();
    loop_mixer(LoopMixW{F(norm), F(a), F(b), F(g), F(dk)}, P<bf16>(X), P<bf16>(S), P<float>(msS), ldms, P<float>(g_part),
               P<float>(g_mid), int(X.size(0)), cur());
  });
  m.def("entry", [](torch::Tensor X, torch::Tensor A, torch::Tensor S, torch::Tensor msA, torch::Tensor msS, int ldms,
                    torch::Tensor ns, torch::Tensor na, torch::Tensor a, torch::Tensor b, torch::Tensor gs,
                    torch::Tensor gm) {
    ws();
    loop_entry(LoopEntryW{F(ns), F(na), F(a), F(b), F(gs), F(gm)}, P<bf16>(X), P<bf16>(A), P<bf16>(S), P<float>(msA),
               P<float>(msS), ldms, P<float>(g_part), P<float>(g_mid), int(X.size(0)), cur());
  });
  m.def("lora_down", [](torch::Tensor x, torch::Tensor A, torch::Tensor mid) {
    lora_down(P<bf16>(x), int(x.stride(0)), int(x.size(1)), P<bf16>(A), int(A.size(0)), P<bf16>(mid), int(x.size(0)), cur());
  });
  // segs: (B [N][16] bf16, moff, y bf16 [M][≥ N] view or an fp32 [M][N] tensor)
  m.def("lora_up", [](torch::Tensor mid, std::vector<std::tuple<torch::Tensor, int, torch::Tensor>> segs) {
    std::vector<LoraUp> u;
    for (auto& [B, moff, y] : segs) {
      LoraUp s{P<bf16>(B), int(B.size(0)), moff, nullptr, 0, nullptr};
      if (y.scalar_type() == torch::kFloat32) s.yf = P<float>(y);
      else s.y = P<bf16>(y), s.ldy = int(y.stride(0));
      u.push_back(s);
    }
    lora_up(P<bf16>(mid), int(mid.size(1)), u.data(), int(u.size()), int(mid.size(0)), cur());
  });
  m.def("shared_combine", [](torch::Tensor v, torch::Tensor sg, torch::Tensor dn, torch::Tensor bo) {
    loop_shared_combine(P<bf16>(v), P<bf16>(sg), P<bf16>(dn), P<bf16>(bo), int(v.size(0)), cur());
  });
}
