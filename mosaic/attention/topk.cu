#include <cuda_runtime.h>

#define TOPK_N 16
#define MAX_ITER 4

__inline__ __device__ int warp_prefix_sum(unsigned mask, int flag, int lane) {
    unsigned ballot = __ballot_sync(mask, flag);
    unsigned lower  = ballot & ((1u << lane) - 1);
    return __popc(lower);
}

__inline__ __device__ void T_init(
    const float* __restrict__ w,    // [L]
    float* __restrict__ T,      // [TOPK_N]
    int L
) {
    // Launch: <<<grid(G), grid(1024)>>>

    int tid = threadIdx.x;
    int bsz = blockDim.x;
    unsigned mask = 0xffffffffu;

    // 1) find max and min
    float local_min = 1e20f;
    float local_max = -1e20f;
    for (int i = tid; i < L; i += bsz) {
        float v = w[i];
        if (v < local_min) local_min = v;
        if (v > local_max) local_max = v;
    }

    for (int off = 16; off > 0; off >>= 1){
        local_min = fminf(local_min, __shfl_down_sync(mask, local_min, off));
        local_max = fmaxf(local_max, __shfl_down_sync(mask, local_max, off));
    }

    __shared__ float warp_min[32],  warp_max[32];
    int lane = threadIdx.x & 31;
    int warp_id = threadIdx.x >> 5;
    int warp_num = (blockDim.x + 31) / 32;
    if (lane == 0) {
        warp_min[warp_id] = local_min;
        warp_max[warp_id] = local_max;
    }
    __syncthreads();

    float total_min = (lane < warp_num) ? warp_min[lane] : 1e20f;
    float total_max = (lane < warp_num) ? warp_max[lane] : -1e20f;
    if (warp_id == 0) {
        for (int off = 16; off > 0; off >>= 1){
            total_min = fminf(total_min, __shfl_down_sync(mask, total_min, off));
            total_max = fmaxf(total_max, __shfl_down_sync(mask, total_max, off));
        }
    }

    // 2) Initialize T_shared (linear interpolation same as T_init)
    if (tid == 0) {
        float left = total_max;
        float right = total_min;
        for(int nn = 0; nn < TOPK_N; ++nn){
            T[nn] = left - (left - right) * nn / (TOPK_N - 1);
        }
    }
    __syncthreads();
}

__inline__ __device__ void find_num(
    const float* __restrict__ w, // [L]
    float* __restrict__ T, // [TOPK_N]
    float* __restrict__ P, // [TOPK_N]
    int L
) {
    // Launch: <<<grid(G), grid(1024)>>>
    if (T[0] == -1e8f) return;

    int tid = threadIdx.x;
    int bsz = blockDim.x;
    unsigned mask = 0xffffffffu;

    int local_count[TOPK_N];
    for(int i = 0; i < TOPK_N; ++i) local_count[i] = 0;

    for (int i = tid; i < L; i += bsz) {
        float v = w[i];
        for (int n = 0; n < TOPK_N; ++n) {
            if (v > T[n]) local_count[n]++;
        }
    }
    __syncthreads();

    for (int n = 0; n < TOPK_N; ++n) {
        for (int offset = 16; offset > 0; offset >>= 1) {
            local_count[n] += __shfl_down_sync(mask, local_count[n], offset);
        }

        __shared__ unsigned int warp_sums[32];
        int lane = threadIdx.x & 31;
        int warp_id = threadIdx.x >> 5;
        int warp_num = (blockDim.x + 31) / 32;
        if (lane == 0) warp_sums[warp_id] = local_count[n];
        __syncthreads();

        if (warp_id == 0) {
            unsigned int v = (tid < warp_num) ? warp_sums[lane] : 0u;
            for (int offset = 16; offset > 0; offset >>= 1) {
                v += __shfl_down_sync(mask, v, offset);
            }
            if (lane == 0) {
                P[n] = (float)v;
            }
        }
        __syncthreads();
    }
}

__inline__ __device__ void Set_T(
    float* __restrict__ T,      // [TOPK_N]
    float* __restrict__ P,      // [TOPK_N]
    int k
) {
    // Launch: <<<grid(G), grid(1024)>>>
    if (T[0] == -1e8f) return;

    int tid = threadIdx.x;
    if (tid == 0) {
        for(int n = 1; n < TOPK_N; ++n) {
            float curr_b = P[n];
            if(curr_b >= k) {
                bool flag = (curr_b < k * 1.1f);
                if(flag){
                    T[0] = -1e8f;
                    T[TOPK_N - 1] = T[n];
                } else{
                    float left = T[n - 1];
                    float right = T[n];
                    for(int nn = 0; nn < TOPK_N; ++nn){
                        T[nn] = left - (left - right) * nn / (TOPK_N - 1);
                    }
                }
                break;
            }
        }
    }
    __syncthreads();
}

__inline__ __device__ void Get_Index(
    const float* __restrict__ w, // [L]
    int* __restrict__ idx, // [max_length]
    int* __restrict__ nnz, // [1]
    float* __restrict__ T, // [TOPK_N]
    int L
) {

    float threshold = T[TOPK_N - 1];

    int tid   = threadIdx.x;
    int lane  = tid % 32;
    int warpId = tid / 32;
    const int nw = (blockDim.x + 31) / 32;
    unsigned mask = 0xffffffff;

    __shared__ int warp_counts[32];
    __shared__ int warp_offsets[32];
    __shared__ int local_total;

    if (tid == 0) local_total = 0;
    __syncthreads();

    for (int i = tid; i < L; i += blockDim.x) {
        float val = w[i];
        int flag = (val > threshold);

        int offset_in_warp = warp_prefix_sum(mask, flag, lane);
        int warp_total = __popc(__ballot_sync(mask, flag));

        if (lane == 0) warp_counts[warpId] = warp_total;
        __syncthreads();

        if (warpId == 0 && tid < nw) {
            int sum = 0;
            for (int iwarp = 0; iwarp < tid; ++iwarp) sum += warp_counts[iwarp];
            warp_offsets[tid] = sum;
        }
        __syncthreads();

        int base_offset = warp_offsets[warpId];

        int my_total = local_total;
        if (flag) {
            int pos = my_total + base_offset + offset_in_warp;
            idx[pos] = i;
        }

        if (tid == 0) {
            int remaining = min(blockDim.x, L - i);
            int curr_nw = (remaining + 31) / 32;
            local_total += warp_offsets[curr_nw - 1] + warp_counts[curr_nw - 1];
        }
        __syncthreads();
    }

    if (tid == 0) {
        nnz[0] = local_total;
    }
}

__global__ void TopK(
    const float* __restrict__ w,    // [G, L]
    const float* __restrict__ Budget,// [G]
    int* nnz, // [G, 16]
    int* idx, // [G, max_length]
    int G, int L, int max_length, int iter_max
) {
    // Launch: <<<grid(G), grid(1024)>>>
    int g = blockIdx.x;
    if (g >= G) return;

    const float* row_ptr = w + g * L;
    int k = max(1, int(L * Budget[g]));

    extern __shared__ float sdata_f[]; // dynamic shared (float view)
    float* T_shared = sdata_f;                            // TOPK_N floats
    float* P_shared = T_shared + TOPK_N;                        // TOPK_N floats

    // 1) find max and min
    T_init(row_ptr, T_shared, L);

    // 2) Initialize T_shared (linear interpolation same as T_init)
    for (int iter = 0; iter < iter_max; ++iter) {
        find_num(row_ptr, T_shared, P_shared, L);

        Set_T(T_shared, P_shared, k);
    }

    // 3) Get Index
    Get_Index(row_ptr, idx + g * max_length, nnz + g * 16, T_shared, L);
}

void approx_topk(
    float* w, // [G, L]
    float* Budget, // [G]
    int* nnz, // [G, 16]
    int* idx, // [G, max_length]
    int G,
    int L,
    int max_length,
    cudaStream_t stream = 0
) {
    size_t bytes = (TOPK_N + TOPK_N) * sizeof(float);
    TopK<<<G, 1024, bytes, stream>>>(w, Budget, nnz, idx, G, L, max_length, MAX_ITER);

}
