// p024_qsa_split_select.cuh — P2120 qsa_split_select (patches.def): TP2 prefill calls, each rank selects half the rows.
// Included by qsa.cu inside its anonymous namespace (after P2119: the workspace, Tier, the prefill indexer).
//
// The indexer's inputs are replicated on both ranks (indexer q and keys from the replicated index_qk_proj columns, the
// same compressed keys), so without the patch both ranks compute the same selection for every row. With it,
// qsa_split_select runs k_prepare over all rows and the prefill indexer (P2119 or base, unchanged) over this rank's
// share only — rank 0 rows [0, M/2), rank 1 rows [M/2, M) — and k_p24_pack writes those rows' selected blocks compactly:
// 512 per row, ascending (block = token column 4k / 4; 16-bit when the call sees ≤ kMaxBlk blocks, else 32-bit).
// The caller all-gathers the compact rows (model.cc: NCCL on the compute stream, a copy; on a side stream under the
// own rows' attention it was slower: 16K chunk at 512K 3,474 vs 3,445 ms). qsa_split_attn's k_p24_expand rebuilds the
// other share's rows in the indexer's format (tokens 4b … 4b+3 per block, open tail, −1, count; rows that see ≤ 512
// blocks: dense 0 … p, from the position alone) and k_pattn runs over all rows as in qsa_core. Each row's selection
// comes from the same kernels on the same values on one rank ⇒ the same sel rows on both, the same output bits.

constexpr int kP24T = 128;  // threads per row (4 blocks each)

template <class T>  // uint16_t (base tier) or uint32_t (wide tier)
__global__ void __launch_bounds__(kP24T) k_p24_pack(const int* __restrict__ pos, const int* __restrict__ sel,
                                                    T* __restrict__ out, int r0) {
  pdl_wait();
  const int r = r0 + blockIdx.x;
  if (((pos[r] + 1) >> 2) <= kBudget) return;  // dense row: rebuilt from its position
  const int* srow = sel + size_t(r) * kSelW;
  T* o = out + size_t(blockIdx.x) * kBudget;
#pragma unroll
  for (int i = 0; i < kBudget / kP24T; i++) {
    const int k = threadIdx.x + i * kP24T;
    o[k] = T(uint32_t(srow[k * kIdxRatio]) / kIdxRatio);
  }
}

template <class T>
__global__ void __launch_bounds__(kP24T) k_p24_expand(const int* __restrict__ pos, const T* __restrict__ in,
                                                      int* __restrict__ sel, int r0) {
  pdl_wait();
  const int r = r0 + blockIdx.x, tid = threadIdx.x;
  const int p = pos[r], vis = (p + 1) >> 2, tail0 = vis * kIdxRatio, ntail = p + 1 - tail0;
  int* out = sel + size_t(r) * kSelW;
  if (vis <= kBudget) {  // dense: tokens 0..p (as k_select / k_cselect)
    for (int i = tid; i < kSelCols; i += kP24T) out[i] = i <= p ? i : -1;
    if (tid == 0) out[kSelCols] = p + 1;
    return;
  }
  const T* src = in + size_t(blockIdx.x) * kBudget;
#pragma unroll
  for (int i = 0; i < kBudget / kP24T; i++) {
    const int k = tid + i * kP24T, t0 = int(src[k]) * kIdxRatio;
    *reinterpret_cast<int4*>(out + k * kIdxRatio) = make_int4(t0, t0 + 1, t0 + 2, t0 + 3);
  }
  if (tid < kIdxRatio - 1) out[kBudget * kIdxRatio + tid] = tid < ntail ? tail0 + tid : -1;
  if (tid == 0) out[kSelCols] = kBudget * kIdxRatio + ntail;
}

// Compact rows of this rank's share and the all-gathered pair (grow-only; 32-bit entries so either tier fits).
struct P24Ws {
  void *mine = nullptr, *all = nullptr;
  size_t share = 0;  // bytes of one share
} g_p24;

void p24_reserve(int M) {
  const size_t share = size_t(M - M / 2) * kBudget * 4;
  if (share <= g_p24.share) return;
  if (g_p24.share) {
    CUDA_CHECK(cudaDeviceSynchronize());
    cudaFree(g_p24.mine), cudaFree(g_p24.all);
  }
  g_p24.mine = dmalloc<unsigned char>(share);
  g_p24.all = dmalloc<unsigned char>(2 * share);
  g_p24.share = share;
}
