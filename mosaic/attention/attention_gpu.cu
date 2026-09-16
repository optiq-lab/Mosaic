#include"attention_gpu.h"
#include "topk.cu"

__device__ void qk(
    const __nv_bfloat16* __restrict__ q, // [G, D]
    const __nv_bfloat16* __restrict__ k, // [D]
    float* w, // [G]
    float* warp_sum,
    int G, int D, float scaling
) {
    int Tid = threadIdx.x;

    float val[32];
    for (int g = 0; g < G; ++g){
        int query_idx = g * D + Tid;
        val[g] = __bfloat162float(q[query_idx]) * __bfloat162float(k[Tid]);
    }

    // warp-level reduction
    unsigned full = 0xffffffffu;
    for (int off = 16; off > 0; off >>= 1){
        for (int g = 0; g < G; ++g){
            val[g] += __shfl_down_sync(full, val[g], off);
        }
    }

    int lane = Tid & 31;
    int warp_id = Tid >> 5;
    int warp_num = (blockDim.x + 31) / 32;
    if (lane == 0) {
        int base = warp_id * G;
        for (int g = 0; g < G; ++g) {
            warp_sum[base + g] = val[g];
        }
    }
    __syncthreads();

    if (warp_id == 0) {
        for (int g = 0; g < G; ++g) {
            float total = (lane < warp_num) ? warp_sum[lane * G + g] : 0.0f;
            for (int off = 16; off > 0; off >>= 1) {
                total += __shfl_down_sync(full, total, off);
            }
            if (lane == 0) {
                w[g] = total * scaling;
            }
        }
    }

}

__device__ void wv(
    float* __restrict__ o, // [G, D]
    const __nv_bfloat16* __restrict__ v, // [D]
    float* w1, // [G]
    float* w2, // [G]
    int G, int D
) {
    int Tid = threadIdx.x;

    for (int g = 0; g < G; ++g){
        int o_idx = g * D + Tid;
        o[o_idx] = o[o_idx] * w2[g] + __bfloat162float(v[Tid]) * w1[g];
    }
}

__global__ void full_group_flash_attention(
    const __nv_bfloat16* __restrict__ q,    // [G, D]
    const __nv_bfloat16* __restrict__ k,    // [L, D]
    const __nv_bfloat16* __restrict__ v,    // [L, D]
    float* __restrict__ o, // [BN, G, D]
    float* __restrict__ lse, // [BN, G]
    int G, int L, int D, float scaling
) {
    /* Launch: <<<grid(BN), grid(D)>>> */
    int Bid = blockIdx.x;
    int BN = gridDim.x;
    int Tid = threadIdx.x;
    int block_size = (L + BN - 1) / BN;

    // [G * D + G * 64]
    extern __shared__ float smem[];
    float* o_buffer = smem;
    float* lse_buffer = smem + G * D;
    float* old_max = smem + G * D + G;
    float* w = smem + G * D + G + G;
    float* w1 = smem + G * D + G + G + G;
    float* w2 = smem + G * D + G + G + G + G;
    float* warp_sum = smem + G * D + G + G + G + G + G;

    if (Tid < G) {
        old_max[Tid] = -1e9f;
        lse_buffer[Tid] = 1e-9f;
    }
    for (int g = 0; g < G; ++g) o_buffer[g * D + Tid] = 0.0f;

    int start = Bid * block_size;
    int end = min(L, start + block_size);
    for(int i = start; i < end; ++i) {
        qk(q, k + D * i, w, warp_sum, G, D, scaling);
        if (Tid < G) {
            float new_max = max(old_max[Tid], w[Tid]);
            float tmp1 = expf(w[Tid] - new_max);
            float tmp2 = lse_buffer[Tid] * expf(old_max[Tid] - new_max);
            float s = tmp1 + tmp2;
            w1[Tid] = tmp1 / s;
            w2[Tid] = tmp2 / s;
            old_max[Tid] = new_max;
            lse_buffer[Tid] = s;
        }
        __syncthreads();

        wv(o_buffer, v + D * i, w1, w2, G, D);
    }

    for (int g = 0; g < G; ++g) {
        if (Tid == 0) lse[Bid * G + g] = logf(lse_buffer[g]) + old_max[g];
        o[Bid * G * D + g * D + Tid] = o_buffer[g * D + Tid];
    }
}

__global__ void sparse_group_flash_attention(
    const __nv_bfloat16* __restrict__ q,    // [G, D]
    const __nv_bfloat16* __restrict__ k,    // [L, D]
    const __nv_bfloat16* __restrict__ v,    // [L, D]
    float* __restrict__ o, // [BN, G, D]
    float* __restrict__ lse, // [BN, G]
    int G, int* nnz, int* idx, int D, float scaling
) {
    /* Launch: <<<grid(BN), grid(D)>>> */
    int Bid = blockIdx.x;
    int BN = gridDim.x;
    int Tid = threadIdx.x;
    int block_size = (nnz[0] + BN - 1) / BN;

    // [G * D + G * 64]
    extern __shared__ float smem[];
    float* o_buffer = smem;
    float* lse_buffer = smem + G * D;
    float* old_max = smem + G * D + G;
    float* w = smem + G * D + G + G;
    float* w1 = smem + G * D + G + G + G;
    float* w2 = smem + G * D + G + G + G + G;
    float* warp_sum = smem + G * D + G + G + G + G + G;

    if (Tid < G) {
        old_max[Tid] = -1e9f;
        lse_buffer[Tid] = 1e-9f;
    }
    for (int g = 0; g < G; ++g) o_buffer[g * D + Tid] = 0.0f;

    int start = Bid * block_size;
    int end = min(nnz[0], start + block_size);
    for(int i = start; i < end; ++i) {
        qk(q, k + D * idx[i], w, warp_sum, G, D, scaling);
        if (Tid < G) {
            float new_max = max(old_max[Tid], w[Tid]);
            float tmp1 = expf(w[Tid] - new_max);
            float tmp2 = lse_buffer[Tid] * expf(old_max[Tid] - new_max);
            float s = tmp1 + tmp2;
            w1[Tid] = tmp1 / s;
            w2[Tid] = tmp2 / s;
            old_max[Tid] = new_max;
            lse_buffer[Tid] = s;
        }
        __syncthreads();
        wv(o_buffer, v + D * idx[i], w1, w2, G, D);
    }

    for (int g = 0; g < G; ++g) {
        if (Tid == 0) lse[Bid * G + g] = logf(lse_buffer[g]) + old_max[g];
        o[Bid * G * D + g * D + Tid] = o_buffer[g * D + Tid];
    }
}

__global__ void group_flash_merge(
    const float* __restrict__ o,    // [BN, G, D]
    const float* __restrict__ lse,    // [BN, G]
    __nv_bfloat16* __restrict__ d_output_pt,     // [G, D]
    float* __restrict__ d_lse_pt,    // [G]
    int BN, int G, int D
) {
    /*
        flash decode
        Launch: <<<grid(G), grid(D)>>>
    */

    int Gid = blockIdx.x;
    int Tid = threadIdx.x;

    float y_res = 0;
    float lse_buffer = 1e-9f;
    float old_max = -1e9f;
    float w1, w2;

    for(int i = 0; i < BN; ++i) {
        float w1_tmp = lse[i * G + Gid];

        float new_max = max(w1_tmp, old_max);

        w1_tmp = expf(w1_tmp - new_max);
        float w2_tmp = lse_buffer * expf(old_max - new_max);
        lse_buffer = w1_tmp + w2_tmp;
        old_max = new_max;

        w1 = w1_tmp / (w1_tmp + w2_tmp);
        w2 = w2_tmp / (w1_tmp + w2_tmp);
        y_res = y_res * w2 + o[i * G * D + Gid * D + Tid] * w1;
    }

    d_output_pt[Gid * D + Tid] = __float2bfloat16(y_res);
    if (Tid == 0) d_lse_pt[Gid] = (logf(lse_buffer) + old_max) / 0.69314718056f;
}

__global__ void quest_qk_kernel(
    const __nv_bfloat16* __restrict__ q,    // [G, D]
    const __nv_bfloat16* __restrict__ k_max,    // [L, D]
    const __nv_bfloat16* __restrict__ k_min,    // [L, D]
    float* __restrict__ w,          // [G, L]
    int G, int D, int L
) {
    /* Launch: <<<grid(L), grid(D)>>> */

    int l = blockIdx.x;
    int tid = threadIdx.x;

    float val[32];
    int key_idx = l * D + tid;
    for (int g = 0; g < G; ++g){
        int query_idx = g * D + tid;
        float val_max = __bfloat162float(q[query_idx]) * __bfloat162float(k_max[key_idx]);
        float val_min = __bfloat162float(q[query_idx]) * __bfloat162float(k_min[key_idx]);
        val[g] = max(val_max, val_min);
    }

    // warp-level reduction
    unsigned full = 0xffffffffu;
    for (int off = 16; off > 0; off >>= 1){
        for (int g = 0; g < G; ++g){
            val[g] += __shfl_down_sync(full, val[g], off);
        }
    }

    extern __shared__ float warp_sum[];

    int lane = tid & 31;
    int warp_id = tid >> 5;
    int warp_num = (blockDim.x + 31) / 32;
    if (lane == 0) {
        int base = warp_id * G;
        for (int g = 0; g < G; ++g) {
            warp_sum[base + g] = val[g];
        }
    }
    __syncthreads();

    if (warp_id == 0) {
        for (int g = 0; g < G; ++g) {
            float total = (lane < warp_num) ? warp_sum[lane * G + g] : 0.0f;
            for (int off = 16; off > 0; off >>= 1) {
                total += __shfl_down_sync(full, total, off);
            }
            if (lane == 0) {
                w[g * L + l] = total;
            }
        }
    }
}

// Mean metadata: per-block score is the plain inner product with the query.
__global__ void mean_qk_kernel(
    const __nv_bfloat16* __restrict__ q,       // [G, D]
    const __nv_bfloat16* __restrict__ k_mean,  // [L, D]
    float* __restrict__ w,                     // [G, L]
    int G, int D, int L
) {
    /* Launch: <<<grid(L), grid(D)>>> */

    int l = blockIdx.x;
    int tid = threadIdx.x;

    float val[32];
    int key_idx = l * D + tid;
    for (int g = 0; g < G; ++g){
        int query_idx = g * D + tid;
        val[g] = __bfloat162float(q[query_idx]) * __bfloat162float(k_mean[key_idx]);
    }

    // warp-level reduction (same as quest_qk_kernel)
    unsigned full = 0xffffffffu;
    for (int off = 16; off > 0; off >>= 1){
        for (int g = 0; g < G; ++g){
            val[g] += __shfl_down_sync(full, val[g], off);
        }
    }

    extern __shared__ float warp_sum[];

    int lane = tid & 31;
    int warp_id = tid >> 5;
    int warp_num = (blockDim.x + 31) / 32;
    if (lane == 0) {
        int base = warp_id * G;
        for (int g = 0; g < G; ++g) {
            warp_sum[base + g] = val[g];
        }
    }
    __syncthreads();

    if (warp_id == 0) {
        for (int g = 0; g < G; ++g) {
            float total = (lane < warp_num) ? warp_sum[lane * G + g] : 0.0f;
            for (int off = 16; off > 0; off >>= 1) {
                total += __shfl_down_sync(full, total, off);
            }
            if (lane == 0) {
                w[g * L + l] = total;
            }
        }
    }
}

// InfLLM metadata: per-block score is the double-load sum q·k1 + q·k2 over the
// two representative keys (NOT the max of the two products as in quest).
__global__ void infllm_qk_kernel(
    const __nv_bfloat16* __restrict__ q,          // [G, D]
    const __nv_bfloat16* __restrict__ k_repr1,    // [L, D]
    const __nv_bfloat16* __restrict__ k_repr2,    // [L, D]
    float* __restrict__ w,                        // [G, L]
    int G, int D, int L
) {
    /* Launch: <<<grid(L), grid(D)>>> */

    int l = blockIdx.x;
    int tid = threadIdx.x;

    float val[32];
    int key_idx = l * D + tid;
    for (int g = 0; g < G; ++g){
        int query_idx = g * D + tid;
        float prod1 = __bfloat162float(q[query_idx]) * __bfloat162float(k_repr1[key_idx]);
        float prod2 = __bfloat162float(q[query_idx]) * __bfloat162float(k_repr2[key_idx]);
        val[g] = prod1 + prod2;
    }

    // warp-level reduction (same as quest_qk_kernel)
    unsigned full = 0xffffffffu;
    for (int off = 16; off > 0; off >>= 1){
        for (int g = 0; g < G; ++g){
            val[g] += __shfl_down_sync(full, val[g], off);
        }
    }

    extern __shared__ float warp_sum[];

    int lane = tid & 31;
    int warp_id = tid >> 5;
    int warp_num = (blockDim.x + 31) / 32;
    if (lane == 0) {
        int base = warp_id * G;
        for (int g = 0; g < G; ++g) {
            warp_sum[base + g] = val[g];
        }
    }
    __syncthreads();

    if (warp_id == 0) {
        for (int g = 0; g < G; ++g) {
            float total = (lane < warp_num) ? warp_sum[lane * G + g] : 0.0f;
            for (int off = 16; off > 0; off >>= 1) {
                total += __shfl_down_sync(full, total, off);
            }
            if (lane == 0) {
                w[g * L + l] = total;
            }
        }
    }
}

__global__ void merge_expand_kernel(
    int* __restrict__ nnz,       // [G, 16]
    int* __restrict__ idx,       // [G, max_len]
    int* __restrict__ buffer_int,// [G, max_len]
    int G,                       // kv_head_groups
    int max_length,              // max_length
    int block_size
) {

    int tid = threadIdx.x;
    __shared__ int curr[32];
    __shared__ int end[32];
    __shared__ int union_size;

    if (tid == 0) {
        for (int head = 0; head < G; ++head) {
            curr[head] = head * max_length;
            end[head] = curr[head] + nnz[head * 16];
        }
        union_size = 0;
        while (true) {
            int min_val = 1e9;
            bool any_left = false;

            for (int head = 0; head < G; ++head) {
                if (curr[head] < end[head]) {
                    any_left = true;
                    int val = idx[curr[head]];
                    if (val < min_val) min_val = val;
                }
            }

            if (!any_left) break;

            if (union_size == 0 || buffer_int[union_size - 1] != min_val)
                buffer_int[union_size++] = min_val;

            for (int head = 0; head < G; ++head) {
                if (curr[head] < end[head] && idx[curr[head]] == min_val)
                    curr[head]++;
            }
        }
        nnz[0] = union_size * block_size;
    }
    __syncthreads();

    int total = union_size * block_size;
    for (int i = tid; i < total; i += blockDim.x) {
        int blk = i / block_size;
        int off = i % block_size;
        idx[i] = buffer_int[blk] * block_size + off;
    }
}

attention_gpu::attention_gpu(int kv_head_groups, int max_length, int head_dim, int stream_num)
: kv_head_groups(kv_head_groups), max_length(max_length), head_dim(head_dim), stream_num(stream_num) {
    this->scaling = 1.0 / sqrt(head_dim);

    cudaMalloc(&this->output_buffer, this->stream_num * this->BN * this->kv_head_groups * this->head_dim * sizeof(float));
    cudaMalloc(&this->lse_buffer, this->stream_num * this->BN * this->kv_head_groups * sizeof(float));
}

attention_gpu::~attention_gpu() {
    if (this->output_buffer) cudaFree(this->output_buffer);
    if (this->lse_buffer) cudaFree(this->lse_buffer);
}

void attention_gpu::full_group_gpu_attention(
    bfloat16* curr_query_pt,
    bfloat16* curr_key_pt,
    bfloat16* curr_value_pt,
    bfloat16* curr_output_pt,
    float* curr_lse_pt,
    int L,
    int stream_idx,
    cudaStream_t stream
) {
    __nv_bfloat16* d_query_pt = reinterpret_cast<__nv_bfloat16*>(curr_query_pt);
    __nv_bfloat16* d_key_pt = reinterpret_cast<__nv_bfloat16*>(curr_key_pt);
    __nv_bfloat16* d_value_pt = reinterpret_cast<__nv_bfloat16*>(curr_value_pt);

    __nv_bfloat16* d_output_pt = reinterpret_cast<__nv_bfloat16*>(curr_output_pt);
    float* d_lse_pt = curr_lse_pt;

    float* d_output_buffer = this->output_buffer + stream_idx * this->BN * this->kv_head_groups * this->head_dim;
    float* d_lse_buffer = this->lse_buffer + stream_idx * this->BN * this->kv_head_groups;

    dim3 grid1(this->BN);
    dim3 block1(this->head_dim);
    size_t bytes = (this->kv_head_groups * this->head_dim + this->kv_head_groups * 64) * sizeof(float);
    full_group_flash_attention<<<grid1, block1, bytes, stream>>>(
        d_query_pt,
        d_key_pt,
        d_value_pt,
        d_output_buffer,
        d_lse_buffer,
        this->kv_head_groups,
        L,
        this->head_dim,
        this->scaling
    );

    dim3 grid2(this->kv_head_groups);
    dim3 block2(this->head_dim);
    group_flash_merge<<<grid2, block2, 0, stream>>>(
        d_output_buffer,
        d_lse_buffer,
        d_output_pt,
        d_lse_pt,
        this->BN,
        this->kv_head_groups,
        this->head_dim
    );
}

Block_attention_gpu::Block_attention_gpu(int kv_head_groups, int max_length, int head_dim, int stream_num, MetaMethod method)
: attention_gpu(kv_head_groups, max_length, head_dim, stream_num) {
    this->meta_method_ = method;
    cudaMalloc((void**)&this->buffer_gpu, this->stream_num * this->max_length * sizeof(int));
    cudaMalloc(&this->attention_score, this->stream_num * this->kv_head_groups * this->max_length * sizeof(float));

    cudaMalloc((void**)&this->nnz, this->stream_num * this->kv_head_groups * 16 * sizeof(int));
    cudaMalloc((void**)&this->idx, this->stream_num * this->kv_head_groups * this->max_length * sizeof(int));
}

Block_attention_gpu::~Block_attention_gpu() {
    cudaFree(this->buffer_gpu);
    cudaFree(this->attention_score);
    cudaFree(this->nnz);
    cudaFree(this->idx);
}

void Block_attention_gpu::sparse_group_gpu_attention(
    bfloat16* curr_query_pt,
    bfloat16* curr_key_pt,
    bfloat16* curr_value_pt,
    bfloat16* meta_key1_pt,
    bfloat16* meta_key2_pt,
    bfloat16* curr_output_pt,
    float* curr_lse_pt,
    float* budget,
    int block_size,
    int block_L,
    int stream_idx,
    cudaStream_t stream
) {
    /*
        curr_query_pt           [group_size, head_dim]
        curr_key_pt             [max_length, head_dim]
        curr_value_pt           [max_length, head_dim]
        meta_key1_pt            [block_L, head_dim]   (primary: quest max / mean / infllm repr1)
        meta_key2_pt            [block_L, head_dim]   (secondary: quest min / infllm repr2; unused by mean)
        curr_output_pt          [group_size, head_dim]
        curr_lse_pt             [group_size]
        budget                  [kv_head_groups]
    */

    __nv_bfloat16* d_query_pt = reinterpret_cast<__nv_bfloat16*>(curr_query_pt);
    __nv_bfloat16* d_key_pt = reinterpret_cast<__nv_bfloat16*>(curr_key_pt);
    __nv_bfloat16* d_value_pt = reinterpret_cast<__nv_bfloat16*>(curr_value_pt);
    __nv_bfloat16* d_meta_key1_pt = reinterpret_cast<__nv_bfloat16*>(meta_key1_pt);
    __nv_bfloat16* d_meta_key2_pt = reinterpret_cast<__nv_bfloat16*>(meta_key2_pt);
    __nv_bfloat16* d_output_pt = reinterpret_cast<__nv_bfloat16*>(curr_output_pt);
    float* d_lse_pt = curr_lse_pt;

    float* d_attn_weight_tmp = this->attention_score + stream_idx * this->kv_head_groups * this->max_length;
    int* curr_nnz = this->nnz + stream_idx * this->kv_head_groups * 16;
    int* curr_idx = this->idx + stream_idx * this->kv_head_groups * this->max_length;
    float* d_output_buffer = this->output_buffer + stream_idx * this->BN * this->kv_head_groups * this->head_dim;
    float* d_lse_buffer = this->lse_buffer + stream_idx * this->BN * this->kv_head_groups;
    int* d_buffer_gpu = this->buffer_gpu + stream_idx * this->max_length;

    size_t bytes = this->kv_head_groups * (this->head_dim / 32) * sizeof(float);
    if (this->meta_method_ == MetaMethod::Mean) {
        mean_qk_kernel<<<block_L, this->head_dim, bytes, stream>>>(
            d_query_pt,
            d_meta_key1_pt,
            d_attn_weight_tmp,
            this->kv_head_groups,
            this->head_dim,
            block_L
        );
    } else if (this->meta_method_ == MetaMethod::InfLLM) {
        infllm_qk_kernel<<<block_L, this->head_dim, bytes, stream>>>(
            d_query_pt,
            d_meta_key1_pt,
            d_meta_key2_pt,
            d_attn_weight_tmp,
            this->kv_head_groups,
            this->head_dim,
            block_L
        );
    } else if (this->meta_method_ == MetaMethod::Quest) {
        quest_qk_kernel<<<block_L, this->head_dim, bytes, stream>>>(
            d_query_pt,
            d_meta_key1_pt,
            d_meta_key2_pt,
            d_attn_weight_tmp,
            this->kv_head_groups,
            this->head_dim,
            block_L
        );
    } else {
        TORCH_CHECK(false, "unknown MetaMethod");
    }

    approx_topk(
        d_attn_weight_tmp,
        budget,
        curr_nnz,
        curr_idx,
        this->kv_head_groups,
        block_L,
        this->max_length,
        stream
    );

    merge_expand_kernel<<<1, 32, 0, stream>>>(
        curr_nnz,
        curr_idx,
        d_buffer_gpu,
        this->kv_head_groups,
        this->max_length,
        block_size
    );

    bytes = (this->kv_head_groups * this->head_dim + this->kv_head_groups * 64) * sizeof(float);
    sparse_group_flash_attention<<<this->BN, this->head_dim, bytes, stream>>>(
        d_query_pt,
        d_key_pt,
        d_value_pt,
        d_output_buffer,
        d_lse_buffer,
        this->kv_head_groups,
        curr_nnz,
        curr_idx,
        this->head_dim,
        this->scaling
    );

    group_flash_merge<<<this->kv_head_groups, this->head_dim, 0, stream>>>(
        d_output_buffer,
        d_lse_buffer,
        d_output_pt,
        d_lse_pt,
        this->BN,
        this->kv_head_groups,
        this->head_dim
    );
}
