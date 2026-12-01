// p380_pdl.cuh — P380 dec_pdl (decode-path calls, ≤ kMaxRows rows): kernels of the step that were plain launches become
// programmatic dependents. Such a kernel takes a `pdl` argument; when set it starts with p380::enter() —
// griddepcontrol.launch_dependents (a programmatic dependent behind it may become resident and request its weights),
// then griddepcontrol.wait (nothing its predecessors write is read and nothing they read is written before they
// completed) — and p380::launch gives it the programmatic stream serialization attribute. The rest of the kernel is
// the base's code: the same bits. (Weight-streaming kernels request their first stages' weights before the wait.)
#pragma once
#include <cuda_runtime.h>

#include "core/common.h"
#include "core/log.h"
#include "model/patches.h"

namespace q38 {
namespace p380 {

constexpr int kMaxRows = 128;  // decode / verify steps (up to 16 sequences × 5 rows at depth 4 = 80) and head passes
inline bool on(int M) { return M <= kMaxRows && patch::on(patch::dec_pdl); }

#ifdef __CUDACC__  // (model code includes this header for on() alone)
__device__ __forceinline__ void enter() {
  asm volatile("griddepcontrol.launch_dependents;\n" :::);
  asm volatile("griddepcontrol.wait;\n" ::: "memory");
}

template <typename... P, typename... A>
inline void launch(bool pdl, void (*k)(P...), dim3 grid, dim3 block, size_t smem, cudaStream_t s, A... args) {
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  at[0].val.programmaticStreamSerializationAllowed = 1;
  cudaLaunchConfig_t cfg{grid, block, smem, s, at, pdl ? 1u : 0u};
  CUDA_CHECK(cudaLaunchKernelEx(&cfg, k, static_cast<P>(args)...));
}
#endif

}  // namespace p380
}  // namespace q38
