#include "argsort.cuh"

#ifdef GGML_CUDA_USE_CUB
#    include <cub/cub.cuh>
    // strided_iterator was added in CCCL 3.1
#    if (CCCL_MAJOR_VERSION > 3 || (CCCL_MAJOR_VERSION == 3 && CCCL_MINOR_VERSION >= 1))
#        define STRIDED_ITERATOR_AVAILABLE
#        include <cuda/iterator>
#    endif
using namespace cub;
#endif  // GGML_CUDA_USE_CUB

static __global__ void init_indices(int * indices, const int ncols, const int nrows) {
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    const int row = blockIdx.y;

    if (col < ncols && row < nrows) {
        indices[row * ncols + col] = col;
    }
}

#ifndef STRIDED_ITERATOR_AVAILABLE
static __global__ void init_offsets(int * offsets, const int ncols, const int nrows) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= nrows) {
        offsets[idx] = idx * ncols;
    }
}
#endif  // STRIDED_ITERATOR_AVAILABLE

// returns the suggested maximum number of rows to process at once, given the temporary buffer bytes per row
int ggml_cuda_chunk_nrows(const size_t row_bytes, const int64_t nrows) {
    // process rows in chunks up to approximately this size (currently 64MB)
    // to avoid excessive temporary buffers memory usage
    const int chunk_bytes = 1 << 26;

    // calculate how many rows will fit in one chunk (must be at least one)
    const int chunk_nrows = std::max((int) (chunk_bytes / row_bytes), 1);

    // limit the resulting amount to total nrows
    return std::min((int64_t) chunk_nrows, nrows);
}

#ifdef GGML_CUDA_USE_CUB

void argsort_f32_i32_cuda_cub(ggml_cuda_pool & pool,
                              const float *    x,
                              int *            dst,
                              const int        ncols,
                              const int        nrows,
                              ggml_sort_order  order,
                              cudaStream_t     stream) {
    ggml_cuda_pool_alloc<int>   temp_indices_alloc(pool, ncols * nrows);
    ggml_cuda_pool_alloc<float> temp_keys_alloc(pool, ncols * nrows);
    // Device*Sort algorithms currently do not allow for in-place sorting/aliasing of input/outputs
    ggml_cuda_pool_alloc<float> temp_keys_out_alloc(pool, ncols * nrows);

    int *   temp_indices = temp_indices_alloc.get();
    float * temp_keys    = temp_keys_alloc.get();
    float * temp_keys_out = temp_keys_out_alloc.get();

    static const int block_size = 256;
    const dim3 grid_size((ncols + block_size - 1) / block_size, nrows);
    init_indices<<<grid_size, block_size, 0, stream>>>(temp_indices, ncols, nrows);

#ifdef STRIDED_ITERATOR_AVAILABLE
    auto offset_iterator = cuda::make_strided_iterator(cuda::make_counting_iterator(0), ncols);
#else
    // offset_iterator needs to populate nrows + 1 elements, so we also have to ceildiv nrows + 1 by block_size
    const int                 nrows_offset = nrows + 1;
    ggml_cuda_pool_alloc<int> offsets_alloc(pool, nrows_offset);
    int *                     offset_iterator = offsets_alloc.get();
    const dim3                offset_grid((nrows_offset + block_size - 1) / block_size);
    init_offsets<<<offset_grid, block_size, 0, stream>>>(offset_iterator, ncols, nrows);
#endif
    CUDA_CHECK(cudaMemcpyAsync(temp_keys, x, ncols * nrows * sizeof(float), cudaMemcpyDeviceToDevice, stream));

    size_t temp_storage_bytes = 0;

    bool is_capturing = false;
#ifdef USE_CUDA_GRAPH
    // Currently (confirmed for CCCL <= 3.2) DeviceSegmentedSort does not support stream capture, while DeviceSegmentedRadixSort does.
    // See https://github.com/NVIDIA/cccl/issues/5661#issuecomment-3229037149
    // TODO: constrain this to the CCCL versions that have this issue once it's resolved in a future CCCL release.
    cudaStreamCaptureStatus capture_status;
    CUDA_CHECK(cudaStreamIsCapturing(stream, &capture_status));
    is_capturing = (capture_status != cudaStreamCaptureStatusNone);
#endif  // USE_CUDA_GRAPH

    if (order == GGML_SORT_ORDER_ASC) {
        if (nrows == 1) {
            CUDA_CHECK(DeviceRadixSort::SortPairs(nullptr, temp_storage_bytes, temp_keys, temp_keys_out,  // keys in, keys out
                                                  temp_indices, dst,  // values (indices)
                                                  ncols, 0, sizeof(float) * 8, stream));
        } else if (is_capturing) {
            CUDA_CHECK(DeviceSegmentedRadixSort::SortPairs(
                nullptr, temp_storage_bytes, temp_keys, temp_keys_out,  // keys in, keys out
                temp_indices, dst,                                  // values (indices)
                ncols * nrows, nrows,                               // num items, num segments
                offset_iterator, offset_iterator + 1, 0, sizeof(float) * 8, stream));
        } else {
            CUDA_CHECK(DeviceSegmentedSort::SortPairs(nullptr, temp_storage_bytes, temp_keys,
                                                      temp_keys_out, // keys out
                                                      temp_indices, dst,     // values (indices)
                                                      ncols * nrows, nrows,  // num items, num segments
                                                      offset_iterator, offset_iterator + 1, stream));
        }
    } else {
        if (nrows == 1) {
            CUDA_CHECK(DeviceRadixSort::SortPairsDescending(nullptr, temp_storage_bytes, temp_keys,
                                                            temp_keys_out, // keys out
                                                            temp_indices, dst,  // values (indices)
                                                            ncols, 0, sizeof(float) * 8, stream));
        } else if (is_capturing) {
            CUDA_CHECK(DeviceSegmentedRadixSort::SortPairsDescending(
                nullptr, temp_storage_bytes, temp_keys, temp_keys_out, temp_indices, dst, ncols * nrows, nrows,
                offset_iterator, offset_iterator + 1, 0, sizeof(float) * 8, stream));
        } else {
            CUDA_CHECK(DeviceSegmentedSort::SortPairsDescending(nullptr, temp_storage_bytes, temp_keys, temp_keys_out,
                                                                temp_indices, dst, ncols * nrows, nrows,
                                                                offset_iterator, offset_iterator + 1, stream));
        }
    }

    ggml_cuda_pool_alloc<uint8_t> temp_storage_alloc(pool, temp_storage_bytes);
    void *                        d_temp_storage = temp_storage_alloc.get();

    if (order == GGML_SORT_ORDER_ASC) {
        if (nrows == 1) {
            CUDA_CHECK(DeviceRadixSort::SortPairs(d_temp_storage, temp_storage_bytes, temp_keys,
                                                  temp_keys_out, // keys out
                                                  temp_indices, dst,  // values (indices)
                                                  ncols, 0, sizeof(float) * 8, stream));
        } else if (is_capturing) {
            CUDA_CHECK(DeviceSegmentedRadixSort::SortPairs(d_temp_storage, temp_storage_bytes, temp_keys, temp_keys_out,
                                                           temp_indices, dst, ncols * nrows, nrows, offset_iterator,
                                                           offset_iterator + 1, 0, sizeof(float) * 8, stream));
        } else {
            CUDA_CHECK(DeviceSegmentedSort::SortPairs(d_temp_storage, temp_storage_bytes, temp_keys, temp_keys_out,
                                                      temp_indices, dst, ncols * nrows, nrows, offset_iterator,
                                                      offset_iterator + 1, stream));
        }
    } else {
        if (nrows == 1) {
            CUDA_CHECK(DeviceRadixSort::SortPairsDescending(d_temp_storage, temp_storage_bytes, temp_keys,
                                                            temp_keys_out, // keys out
                                                            temp_indices, dst,  // values (indices)
                                                            ncols, 0, sizeof(float) * 8, stream));
        } else if (is_capturing) {
            CUDA_CHECK(DeviceSegmentedRadixSort::SortPairsDescending(
                d_temp_storage, temp_storage_bytes, temp_keys, temp_keys_out, temp_indices, dst, ncols * nrows, nrows,
                offset_iterator, offset_iterator + 1, 0, sizeof(float) * 8, stream));
        } else {
            CUDA_CHECK(DeviceSegmentedSort::SortPairsDescending(d_temp_storage, temp_storage_bytes, temp_keys,
                                                                temp_keys_out, temp_indices, dst, ncols * nrows, nrows,
                                                                offset_iterator, offset_iterator + 1, stream));
        }
    }
}
#endif  // GGML_CUDA_USE_CUB

// Bitonic sort implementation
template<typename T>
static inline __device__ void ggml_cuda_swap(T & a, T & b) {
    T tmp = a;
    a = b;
    b = tmp;
}

// One compare-exchange of the bitonic network at (k, j) for column col.
template<ggml_sort_order order>
static inline __device__ void bitonic_step(const float * x_row, int * dst_row, const int ncols, const int col, const int k, const int j) {
    const int ixj = col ^ j;
    if (ixj <= col) {
        return;
    }
    if ((col & k) == 0) {
        if (dst_row[col] >= ncols ||
            (dst_row[ixj] < ncols && (order == GGML_SORT_ORDER_ASC ?
                x_row[dst_row[col]] > x_row[dst_row[ixj]] :
                x_row[dst_row[col]] < x_row[dst_row[ixj]]))
        ) {
            ggml_cuda_swap(dst_row[col], dst_row[ixj]);
        }
    } else {
        if (dst_row[ixj] >= ncols ||
            (dst_row[col] < ncols && (order == GGML_SORT_ORDER_ASC ?
                x_row[dst_row[col]] < x_row[dst_row[ixj]] :
                x_row[dst_row[col]] > x_row[dst_row[ixj]]))
        ) {
            ggml_cuda_swap(dst_row[col], dst_row[ixj]);
        }
    }
}

// Bitonic sort of one row per block. Each thread owns the columns
// threadIdx.x + i * blockDim.x, so rows wider than the block (up to the
// shared memory limit) sort with several columns per thread. Every
// (k, j) stage runs all owned columns before the barrier; a pair
// (col, col ^ j) is exchanged by the owner of its lower index only.
template<ggml_sort_order order>
static inline __device__ bool argsort_pair_less(const float v0, const int i0, const float v1, const int i1, const int ncols) {
    if (i0 >= ncols) {
        return false;
    }
    if (i1 >= ncols) {
        return true;
    }
    return order == GGML_SORT_ORDER_ASC ? (v0 < v1) : (v0 > v1);
}

template<ggml_sort_order order>
static inline __device__ void warp_bitonic_merge32(float & val, int & idx, const int ncols, const int col, const int k, const int j_start) {
    const bool dir_asc = ((col & k) == 0);
#pragma unroll
    for (int j = j_start; j > 0; j >>= 1) {
#ifdef GGML_USE_HIP
        const float other_val = __shfl_xor(val, j, 32);
        const int   other_idx = __shfl_xor(idx, j, 32);
#else
        const float other_val = __shfl_xor_sync(0xFFFFFFFFu, val, j, 32);
        const int   other_idx = __shfl_xor_sync(0xFFFFFFFFu, idx, j, 32);
#endif
        const bool  is_hi     = (col & j) != 0;
        const bool  want_min  = (dir_asc != is_hi);
        // Pick the preferred element: if want_min, keep the one that should come first (argsort_pair_less).
        const bool  other_first = argsort_pair_less<order>(other_val, other_idx, val, idx, ncols);
        const bool  self_first  = argsort_pair_less<order>(val, idx, other_val, other_idx, ncols);
        const bool  take_other  = want_min ? other_first : self_first;
        if (take_other) {
            val = other_val;
            idx = other_idx;
        }
    }
}

// Fast bitonic sort for ncols_pad in [32..1024] using 256-thread blocks (<= ncols_pad) and Wave32 warp shuffles
// for all j < 32 stages (eliminates 40 of 55 barriers at ncols=1024 and avoids 1024-thread WGP occupancy cliffs).
template<ggml_sort_order order>
static __global__ void k_argsort_f32_i32_warp(const float * __restrict__ x, int * __restrict__ dst, const int ncols, const int ncols_pad, const int k_out) {
    const int row = blockIdx.x;
    const float * x_row = x + (size_t) row * ncols;

    extern __shared__ char smem[];
    int *   idx_row = (int *) smem;
    float * val_row = (float *) (idx_row + ncols_pad);

    const int tid    = threadIdx.x;
    const int nthr   = blockDim.x;
    const int nwarps = nthr >> 5;
    const int warp   = tid >> 5;
    const int lane   = tid & 31;

    // 1. Load row and immediately run intra-warp bitonic sort (k = 2..32) in registers.
    const int n_chunks32 = ncols_pad >> 5;
    for (int c = warp; c < n_chunks32; c += nwarps) {
        const int col = (c << 5) + lane;
        float val = (col < ncols) ? x_row[col] : 0.0f;
        int   idx = (col < ncols) ? col : ncols;
#pragma unroll
        for (int k = 2; k <= 32; k <<= 1) {
            warp_bitonic_merge32<order>(val, idx, ncols, col, k, k >> 1);
        }
        val_row[col] = val;
        idx_row[col] = idx;
    }

    if (ncols_pad > 32) {
        __syncthreads();
    }

    // 2. Inter-warp stages (k = 64..ncols_pad): LDS for j >= 32, then register warp-shuffle for j = 16..1.
    const int half_n = ncols_pad >> 1;
    for (int k = 64; k <= ncols_pad; k <<= 1) {
        for (int j = k >> 1; j >= 32; j >>= 1) {
            const int mask = j - 1;
            for (int p = tid; p < half_n; p += nthr) {
                const int lo = ((p & ~mask) << 1) | (p & mask);
                const int hi = lo | j;
                const int   i0 = idx_row[lo];
                const int   i1 = idx_row[hi];
                const float v0 = val_row[lo];
                const float v1 = val_row[hi];
                const bool dir_asc = ((lo & k) == 0);
                const bool do_swap = dir_asc
                    ? argsort_pair_less<order>(v1, i1, v0, i0, ncols)
                    : argsort_pair_less<order>(v0, i0, v1, i1, ncols);
                if (do_swap) {
                    idx_row[lo] = i1;
                    idx_row[hi] = i0;
                    val_row[lo] = v1;
                    val_row[hi] = v0;
                }
            }
            __syncthreads();
        }
        // Finish j = 16, 8, 4, 2, 1 in registers per 32-element chunk.
        for (int c = warp; c < n_chunks32; c += nwarps) {
            const int col = (c << 5) + lane;
            float val = val_row[col];
            int   idx = idx_row[col];
            warp_bitonic_merge32<order>(val, idx, ncols, col, k, 16);
            val_row[col] = val;
            idx_row[col] = idx;
        }
        if (k < ncols_pad) {
            __syncthreads();
        }
    }

    int * dst_row = dst + (size_t) row * k_out;
    for (int col = tid; col < k_out; col += nthr) {
        dst_row[col] = idx_row[col];
    }
}

// Bitonic sort with values cached in shared memory to avoid global-memory gathers at every stage.
template<ggml_sort_order order>
static inline __device__ void bitonic_step_smem(float * val_row, int * idx_row, const int ncols, const int col, const int k, const int j) {
    const int ixj = col ^ j;
    if (ixj <= col) {
        return;
    }
    const int   i0 = idx_row[col];
    const int   i1 = idx_row[ixj];
    const float v0 = val_row[col];
    const float v1 = val_row[ixj];
    bool do_swap;
    if ((col & k) == 0) {
        do_swap = (i0 >= ncols) || (i1 < ncols && (order == GGML_SORT_ORDER_ASC ? v0 > v1 : v0 < v1));
    } else {
        do_swap = (i1 >= ncols) || (i0 < ncols && (order == GGML_SORT_ORDER_ASC ? v0 < v1 : v0 > v1));
    }
    if (do_swap) {
        idx_row[col] = i1;
        idx_row[ixj] = i0;
        val_row[col] = v1;
        val_row[ixj] = v0;
    }
}

template<ggml_sort_order order>
static __global__ void k_argsort_f32_i32_smem(const float * __restrict__ x, int * __restrict__ dst, const int ncols, const int ncols_pad, const int k_out) {
    const int row = blockIdx.x;

    const float * x_row = x + (size_t) row * ncols;
    extern __shared__ char smem[];
    int *   idx_row = (int *) smem;
    float * val_row = (float *) (idx_row + ncols_pad);

    for (int col = threadIdx.x; col < ncols_pad; col += blockDim.x) {
        if (col < ncols) {
            idx_row[col] = col;
            val_row[col] = x_row[col];
        } else {
            idx_row[col] = ncols;
            val_row[col] = 0.0f;
        }
    }

    __syncthreads();

    for (int k = 2; k <= ncols_pad; k *= 2) {
        for (int j = k / 2; j > 0; j /= 2) {
            for (int col = threadIdx.x; col < ncols_pad; col += blockDim.x) {
                bitonic_step_smem<order>(val_row, idx_row, ncols, col, k, j);
            }
            __syncthreads();
        }
    }

    int * dst_row = dst + (size_t) row * k_out;
    for (int col = threadIdx.x; col < k_out; col += blockDim.x) {
        dst_row[col] = idx_row[col];
    }
}

template<ggml_sort_order order>
static __global__ void k_argsort_f32_i32(const float * x, int * dst, const int ncols, int ncols_pad, const int k_out) {
    const int row = blockIdx.x;

    const float * x_row = x + (size_t) row * ncols;
    extern __shared__ int dst_row[];

    // initialize indices
    for (int col = threadIdx.x; col < ncols_pad; col += blockDim.x) {
        dst_row[col] = col;
    }

    __syncthreads();

    for (int k = 2; k <= ncols_pad; k *= 2) {
        for (int j = k / 2; j > 0; j /= 2) {
            for (int col = threadIdx.x; col < ncols_pad; col += blockDim.x) {
                bitonic_step<order>(x_row, dst_row, ncols, col, k, j);
            }
            __syncthreads();
        }
    }

    // copy the result to dst without the padding
    int * dst_out = dst + (size_t) row * k_out;
    for (int col = threadIdx.x; col < k_out; col += blockDim.x) {
        dst_out[col] = dst_row[col];
    }
}

static int next_power_of_2(int x) {
    int n = 1;
    while (n < x) {
        n *= 2;
    }
    return n;
}

void argsort_f32_i32_cuda_bitonic(const float *   x,
                                  int *           dst,
                                  const int       ncols,
                                  const int       nrows,
                                  ggml_sort_order order,
                                  cudaStream_t    stream,
                                  const int       k_out) {
    // bitonic sort requires ncols to be power of 2
    const int ncols_pad = next_power_of_2(ncols);
    const int out_cols  = (k_out > 0 && k_out < ncols) ? k_out : ncols;

    // one thread per column up to the block limit, several columns per
    // thread beyond it; shared memory is the remaining bound
    const dim3 block_dims(ncols_pad < CUDA_ARGSORT_BLOCK_SIZE ? ncols_pad : CUDA_ARGSORT_BLOCK_SIZE, 1, 1);
    const dim3 block_nums(nrows, 1, 1);
    const size_t smpb = ggml_cuda_info().devices[ggml_cuda_get_device()].smpb;
    const size_t shared_mem_pair = ncols_pad * (sizeof(int) + sizeof(float));
    const size_t shared_mem_idx  = ncols_pad * sizeof(int);

    if (shared_mem_pair <= smpb) {
        const int warp_size = ggml_cuda_info().devices[ggml_cuda_get_device()].warp_size;
        if (warp_size == 32 && ncols_pad >= 32 && ncols_pad <= 4096) {
            const dim3 warp_block(ncols_pad < 256 ? ncols_pad : 256, 1, 1);
            if (order == GGML_SORT_ORDER_ASC) {
                k_argsort_f32_i32_warp<GGML_SORT_ORDER_ASC>
                    <<<block_nums, warp_block, shared_mem_pair, stream>>>(x, dst, ncols, ncols_pad, out_cols);
            } else if (order == GGML_SORT_ORDER_DESC) {
                k_argsort_f32_i32_warp<GGML_SORT_ORDER_DESC>
                    <<<block_nums, warp_block, shared_mem_pair, stream>>>(x, dst, ncols, ncols_pad, out_cols);
            } else {
                GGML_ABORT("fatal error");
            }
            return;
        }
        if (order == GGML_SORT_ORDER_ASC) {
            k_argsort_f32_i32_smem<GGML_SORT_ORDER_ASC>
                <<<block_nums, block_dims, shared_mem_pair, stream>>>(x, dst, ncols, ncols_pad, out_cols);
        } else if (order == GGML_SORT_ORDER_DESC) {
            k_argsort_f32_i32_smem<GGML_SORT_ORDER_DESC>
                <<<block_nums, block_dims, shared_mem_pair, stream>>>(x, dst, ncols, ncols_pad, out_cols);
        } else {
            GGML_ABORT("fatal error");
        }
        return;
    }

    // FIXME: this limit could be raised by ~2-4x on Ampere or newer
    GGML_ASSERT(shared_mem_idx <= smpb);

    if (order == GGML_SORT_ORDER_ASC) {
        k_argsort_f32_i32<GGML_SORT_ORDER_ASC>
            <<<block_nums, block_dims, shared_mem_idx, stream>>>(x, dst, ncols, ncols_pad, out_cols);
    } else if (order == GGML_SORT_ORDER_DESC) {
        k_argsort_f32_i32<GGML_SORT_ORDER_DESC>
            <<<block_nums, block_dims, shared_mem_idx, stream>>>(x, dst, ncols, ncols_pad, out_cols);
    } else {
        GGML_ABORT("fatal error");
    }
}

void ggml_cuda_op_argsort(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    const float * src0_d = (const float *)src0->data;
    float * dst_d = (float *)dst->data;
    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT( dst->type == GGML_TYPE_I32);
    GGML_ASSERT(ggml_is_contiguous(src0));

    const int64_t ncols = src0->ne[0];
    const int64_t nrows = ggml_nrows(src0);

    enum ggml_sort_order order = (enum ggml_sort_order) dst->op_params[0];

#ifdef GGML_CUDA_USE_CUB
    const int    ncols_pad      = next_power_of_2(ncols);
    const size_t shared_mem     = ncols_pad * sizeof(int);
    const size_t max_shared_mem = ggml_cuda_info().devices[ggml_cuda_get_device()].smpb;

    // early return if we can use bitonic argsort
    if (shared_mem <= max_shared_mem && ncols <= 1024) {
        argsort_f32_i32_cuda_bitonic(src0_d, (int *) dst_d, ncols, nrows, order, stream);
        return;
    }

    const int chunk_nrows = ggml_cuda_chunk_nrows(src0->nb[1], nrows);

    ggml_cuda_pool & pool = ctx.pool();

    for (int64_t i = 0; i < nrows; i += chunk_nrows) {
        int iter_nrows = std::min((int64_t) chunk_nrows, nrows - i);

        argsort_f32_i32_cuda_cub(pool, src0_d, (int *) dst_d, ncols, iter_nrows, order, stream);

        src0_d += ncols * iter_nrows;
        dst_d  += ncols * iter_nrows;
    }
#else
    argsort_f32_i32_cuda_bitonic(src0_d, (int *) dst_d, ncols, nrows, order, stream);
#endif
}
