// copy.h — many device-to-device copies in one launch (P201: a round's per-sequence copies — the drafts' q rows, the
// P019 records, the PLE windows, the head's last rows — instead of one copy-engine call each). Bytes as cudaMemcpy.
#pragma once
#include <cuda_runtime.h>

#include <cstddef>
#include <vector>

namespace q38 {

struct CopyJob {
  void* dst;
  const void* src;
  size_t bytes;
};
// The jobs' destinations must not overlap each other or any job's source (they run concurrently). One kernel per 32
// jobs; pdl: a programmatic dependent of the kernel before it (P380).
void copy_jobs(const std::vector<CopyJob>& jobs, cudaStream_t s, bool pdl);

}  // namespace q38
