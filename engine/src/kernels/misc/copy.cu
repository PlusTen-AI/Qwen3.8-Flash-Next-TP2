// copy.cu — copy_jobs (contract: copy.h).
#include "kernels/misc/copy.h"

#include <algorithm>
#include <cstdint>

#include "kernels/misc/p380_pdl.cuh"

namespace q38 {
namespace {

constexpr int kJobs = 32, kT = 256;
struct Jobs {
  CopyJob j[kJobs];
  int n;
};

// block (x, y): a grid-stride slice of job y, in the widest unit the job's addresses and size allow
template <bool PDL = false>
__global__ void __launch_bounds__(kT) k_copy_jobs(Jobs a) {
  if constexpr (PDL) p380::enter();
  if (int(blockIdx.y) >= a.n) return;
  const CopyJob c = a.j[blockIdx.y];
  const size_t t = size_t(blockIdx.x) * kT + threadIdx.x, st = size_t(gridDim.x) * kT;
  const uintptr_t al = reinterpret_cast<uintptr_t>(c.dst) | reinterpret_cast<uintptr_t>(c.src) | c.bytes;
  if ((al & 15) == 0) {
    const uint4* s = static_cast<const uint4*>(c.src);
    uint4* d = static_cast<uint4*>(c.dst);
    for (size_t i = t; i < c.bytes / 16; i += st) d[i] = s[i];
  } else if ((al & 7) == 0) {
    const uint2* s = static_cast<const uint2*>(c.src);
    uint2* d = static_cast<uint2*>(c.dst);
    for (size_t i = t; i < c.bytes / 8; i += st) d[i] = s[i];
  } else {
    const uint8_t* s = static_cast<const uint8_t*>(c.src);
    uint8_t* d = static_cast<uint8_t*>(c.dst);
    for (size_t i = t; i < c.bytes; i += st) d[i] = s[i];
  }
}

}  // namespace

void copy_jobs(const std::vector<CopyJob>& jobs, cudaStream_t s, bool pdl) {
  for (size_t o = 0; o < jobs.size(); o += kJobs) {
    Jobs a{};
    a.n = int(std::min<size_t>(kJobs, jobs.size() - o));
    size_t mx = 0;
    for (int k = 0; k < a.n; k++) a.j[k] = jobs[o + k], mx = std::max(mx, jobs[o + k].bytes);
    const int gx = int(std::min<size_t>(64, std::max<size_t>(1, (mx + kT * 16 - 1) / (kT * 16))));
    if (pdl) p380::launch(k_copy_jobs<true>, dim3(gx, a.n), dim3(kT), 0, s, a);
    else k_copy_jobs<<<dim3(gx, a.n), kT, 0, s>>>(a);
  }
}

}  // namespace q38
