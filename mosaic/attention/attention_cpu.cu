#include "attention_cpu.h"

inline float horizontal_sum_avx(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 sum = _mm_add_ps(lo, hi);

    sum = _mm_hadd_ps(sum, sum);
    sum = _mm_hadd_ps(sum, sum);

    return _mm_cvtss_f32(sum);
}

attention_cpu::attention_cpu(int kv_head_groups, int max_length, int head_dim)
    :   kv_head_groups(kv_head_groups),
        max_length(max_length),
        head_dim(head_dim)
{
    this->attention_threads_cpu = omp_get_max_threads();
    this->scaling = 1.0 / sqrt(head_dim);

    cudaMallocHost((void**)&this->output_buffer, this->attention_threads_cpu * this->kv_head_groups * this->head_dim * sizeof(float));
    cudaMallocHost((void**)&this->lse_buffer, this->attention_threads_cpu * this->kv_head_groups * 16 * sizeof(float));

    cudaMallocHost((void**)&this->output_cpu_pt, this->kv_head_groups * this->head_dim * sizeof(bfloat16));
    cudaMallocHost((void**)&this->lse_cpu_pt, this->kv_head_groups * sizeof(float));

    cudaStreamCreate(&this->stream);
}

attention_cpu::~attention_cpu() {
    cudaFreeHost(this->output_buffer);
    cudaFreeHost(this->lse_buffer);
    cudaFreeHost(this->output_cpu_pt);
    cudaFreeHost(this->lse_cpu_pt);
    cudaStreamDestroy(this->stream);
}

void attention_cpu::full_group_cpu_attention(
    float* curr_query_pt,
    bfloat16* curr_key_pt,
    bfloat16* curr_value_pt,
    bfloat16* curr_output_pt,
    float* curr_lse_pt,
    int L
) {
    const int BLOCK = std::max(4, L / this->attention_threads_cpu + 1);
    const int num_threads = (L + BLOCK - 1) / BLOCK;

    #pragma omp parallel
    {
        int tid = omp_get_thread_num();
        if (tid < num_threads){
            int start = BLOCK * tid;
            int end = std::min(start + BLOCK, L);
            float* curr_output_buffer = this->output_buffer + tid * this->kv_head_groups * this->head_dim;
            float* curr_lse_buffer = this->lse_buffer + tid * this->kv_head_groups * 16;

            this->full_group_attention(
                curr_query_pt,
                curr_key_pt,
                curr_value_pt,
                curr_output_buffer,
                curr_lse_buffer,
                start,
                end
            );
        }
    }

    this->merge_output_buffer(
        num_threads,
        this->output_buffer,
        this->lse_buffer,
        curr_output_pt,
        curr_lse_pt
    );
}

void attention_cpu::full_group_attention(
    float* h_query_pt,
    bfloat16* h_key_pt,
    bfloat16* h_value_pt,
    float* h_output_pt,
    float* h_lse_pt,
    int start,
    int end
) {
    /*
        q [group_size, head_dim]
        k [N, head_dim]
        v [N, head_dim]
        o [group_size, head_dim]
        lse [group_size]
    */

    float old_max[this->kv_head_groups];
    __m256 sum_vec[this->kv_head_groups];
    alignas(32) float k_f32[8];
    const int NUM_BLOCK = this->head_dim / 8;
    __m256 query_256[NUM_BLOCK][this->kv_head_groups];
    __m256 y_res[NUM_BLOCK][this->kv_head_groups];
    __m256 w1[this->kv_head_groups], w2[this->kv_head_groups];

    for (int i = 0; i < this->kv_head_groups; ++i) {
        old_max[i] = -1e9f;
        h_lse_pt[i] = 1e-9f; // store se here(temporary), not lse
        for (int j = 0; j < NUM_BLOCK; ++j) {
            y_res[j][i] = _mm256_setzero_ps();
            query_256[j][i] = _mm256_loadu_ps(h_query_pt + i * this->head_dim + j * 8);
        }
    }

    for(int i = start; i < end; ++i){

        for (int j = 0; j < this->kv_head_groups; ++j)
            sum_vec[j] = _mm256_setzero_ps();

        for (int j = 0; j < NUM_BLOCK; ++j) {
            Bfloat16ToFloat_avx2(h_key_pt + i * this->head_dim + j * 8, k_f32, 8);
            __m256 key = _mm256_loadu_ps(k_f32);

            for (int k = 0; k < this->kv_head_groups; ++k){
                sum_vec[k] = _mm256_fmadd_ps(query_256[j][k], key, sum_vec[k]);
            }
        }

        for (int k = 0; k < this->kv_head_groups; ++k) {
            float w1_tmp = horizontal_sum_avx(sum_vec[k]) * this->scaling;
            float new_max = std::max(old_max[k], w1_tmp);

            w1_tmp = expf(w1_tmp - new_max);
            float w2_tmp = h_lse_pt[k] * expf(old_max[k] - new_max);

            h_lse_pt[k] = w1_tmp + w2_tmp;
            old_max[k] = new_max;

            w1[k] = _mm256_set1_ps(w1_tmp / h_lse_pt[k]);
            w2[k] = _mm256_set1_ps(w2_tmp / h_lse_pt[k]);
        }

        for (int j = 0; j < NUM_BLOCK; ++j) {
            Bfloat16ToFloat_avx2(h_value_pt + i * this->head_dim + j * 8, k_f32, 8);
            __m256 v = _mm256_loadu_ps(k_f32);
            for (int k = 0; k < this->kv_head_groups; ++k){
                __m256 prod = _mm256_mul_ps(w1[k], v);
                y_res[j][k] = _mm256_fmadd_ps(w2[k], y_res[j][k], prod);
            }
        }
    }

    for (int jb = 0; jb < NUM_BLOCK; ++jb) {
        for (int k = 0; k < this->kv_head_groups; ++k) {
            _mm256_storeu_ps(h_output_pt + k * this->head_dim + jb * 8, y_res[jb][k]);
        }
    }
    for (int k = 0; k < this->kv_head_groups; k++) {
        h_lse_pt[k] = logf(h_lse_pt[k]) + old_max[k];
    }
}

void attention_cpu::merge_output_buffer(
    int num_thread,
    float* h_output_pt,
    float* h_lse_pt,
    bfloat16* d_output_pt,
    float* d_lse_pt
) {
    /*
        h_o [num_thread, group_size, head_dim]
        h_lse [num_thread, group_size, 16]
        d_o [group_size, head_dim]
        d_lse [group_size]
    */
    cudaStreamSynchronize(this->stream);
    const int NUM_BLOCK = this->head_dim / 8;

    for (int k = 0; k < this->kv_head_groups; ++k) {
        float old_max = -1e9f;
        float lse_buffer = 1e-9f; // store se here(temporary), not lse
        float w1, w2;

        __m256 y_res[NUM_BLOCK];
        for (int j = 0; j < NUM_BLOCK; ++j) y_res[j] = _mm256_setzero_ps();

        for (int tid = 0; tid < num_thread; ++tid) {
            float w1_tmp = h_lse_pt[tid * this->kv_head_groups * 16 + k];
            float new_max = max(w1_tmp, old_max);

            w1_tmp = expf(w1_tmp - new_max);
            float w2_tmp = lse_buffer * expf(old_max - new_max);
            lse_buffer = w1_tmp + w2_tmp;
            old_max = new_max;

            w1 = w1_tmp / (w1_tmp + w2_tmp);
            w2 = w2_tmp / (w1_tmp + w2_tmp);

            __m256 w1_256 = _mm256_set1_ps(w1);
            __m256 w2_256 = _mm256_set1_ps(w2);
            float* o = h_output_pt + tid * this->kv_head_groups * this->head_dim + k * this->head_dim;
            for (int j = 0; j < NUM_BLOCK; ++j) {
                __m256 v = _mm256_loadu_ps(o + j * 8);

                __m256 prod = _mm256_mul_ps(w1_256, v);
                y_res[j] = _mm256_fmadd_ps(w2_256, y_res[j], prod);
            }
        }

        alignas(32) float tmp[8];
        for (int j = 0; j < NUM_BLOCK; ++j) {
            _mm256_store_ps(tmp, y_res[j]);
            FloatToBfloat16_avx2(tmp, this->output_cpu_pt + k * this->head_dim + j * 8, 8);
        }
        this->lse_cpu_pt[k] = (logf(lse_buffer) + old_max) / 0.69314718056f;
    }

    // Device tensors (pure modes) or the shared pinned host buffer (parallel
    // modes). Host destinations use a plain memcpy: the runtime's
    // cudaMemcpyAsync host-to-host path measured ~4x slower per task.
    size_t out_bytes = this->kv_head_groups * this->head_dim * sizeof(bfloat16);
    size_t lse_bytes = this->kv_head_groups * sizeof(float);
    cudaPointerAttributes attr;
    cudaPointerGetAttributes(&attr, d_output_pt);
    if (attr.type == cudaMemoryTypeHost) {
        memcpy(d_output_pt, this->output_cpu_pt, out_bytes);
        memcpy(d_lse_pt, this->lse_cpu_pt, lse_bytes);
    } else {
        cudaMemcpyAsync(d_output_pt, this->output_cpu_pt, out_bytes, cudaMemcpyHostToDevice, this->stream);
        cudaMemcpyAsync(d_lse_pt, this->lse_cpu_pt, lse_bytes, cudaMemcpyHostToDevice, this->stream);
    }
}

Block_attention_cpu::Block_attention_cpu(int kv_head_groups, int max_length, int head_dim, MetaMethod method)
:attention_cpu(kv_head_groups, max_length, head_dim) {
    this->meta_method_ = method;
    cudaMallocHost((void**)&this->attention_score, this->kv_head_groups * this->max_length * sizeof(float));
    cudaMallocHost((void**)&this->buffer_int, this->kv_head_groups * this->max_length * sizeof(int));

    cudaMallocHost((void**)&this->nnz, this->kv_head_groups * 16 * sizeof(int));
    cudaMallocHost((void**)&this->idx, this->kv_head_groups * this->max_length * sizeof(int));

}

Block_attention_cpu::~Block_attention_cpu() {
    cudaFreeHost(this->attention_score);
    cudaFreeHost(this->buffer_int);
    cudaFreeHost(this->nnz);
    cudaFreeHost(this->idx);
}

// Quest metadata scoring: score = q·max + (q·min if q·min > q·max), i.e. the
// per-dimension max of the two products summed over dims (an upper bound on
// every token's qk in the block).
void Block_attention_cpu::block_qk_quest(
    float* query_pt,
    bfloat16* max_key_pt,
    bfloat16* min_key_pt,
    float* attn_weight_pt,
    int block_L
) {
    /*
        query_pt        [group_size, head_dim]
        max_key_pt      [block_L, head_dim]   (quest max key)
        min_key_pt      [block_L, head_dim]   (quest min key)
        attn_weight_pt  [group_size, max_length]
    */
    const int BLOCK = std::max(4, block_L / this->attention_threads_cpu + 1);

    #pragma omp parallel
    {
        alignas(32) float k_f32[8];
        #pragma omp for schedule(static, BLOCK)
        for (int i = 0; i < block_L; ++i) {
            __m256 sum_vec[this->kv_head_groups];
            for (int j = 0; j < this->kv_head_groups; ++j)
                sum_vec[j] = _mm256_setzero_ps();
            for (int j = 0; j < this->head_dim; j += 8) {
                Bfloat16ToFloat_avx2(max_key_pt + i * this->head_dim + j, k_f32, 8);
                __m256 key_max = _mm256_loadu_ps(k_f32);

                Bfloat16ToFloat_avx2(min_key_pt + i * this->head_dim + j, k_f32, 8);
                __m256 key_min = _mm256_loadu_ps(k_f32);

                for (int k = 0; k < this->kv_head_groups; ++k){
                    __m256 query = _mm256_loadu_ps(query_pt + k * this->head_dim + j);
                    __m256 prod = _mm256_max_ps(_mm256_mul_ps(query, key_max), _mm256_mul_ps(query, key_min));
                    sum_vec[k] = _mm256_add_ps(prod, sum_vec[k]);
                }
            }

            for (int k = 0; k < this->kv_head_groups; ++k){
                (attn_weight_pt + k * this->max_length)[i] = horizontal_sum_avx(sum_vec[k]);
            }
        }
    }
}

// Mean metadata scoring: one load per block, score = q·mean (plain inner
// product with the single aggregated key vector).
void Block_attention_cpu::block_qk_mean(
    float* query_pt,
    bfloat16* mean_key_pt,
    float* attn_weight_pt,
    int block_L
) {
    /*
        query_pt        [group_size, head_dim]
        mean_key_pt     [block_L, head_dim]   (mean key)
        attn_weight_pt  [group_size, max_length]
    */
    const int BLOCK = std::max(4, block_L / this->attention_threads_cpu + 1);

    #pragma omp parallel
    {
        alignas(32) float k_f32[8];
        #pragma omp for schedule(static, BLOCK)
        for (int i = 0; i < block_L; ++i) {
            __m256 sum_vec[this->kv_head_groups];
            for (int j = 0; j < this->kv_head_groups; ++j)
                sum_vec[j] = _mm256_setzero_ps();
            for (int j = 0; j < this->head_dim; j += 8) {
                Bfloat16ToFloat_avx2(mean_key_pt + i * this->head_dim + j, k_f32, 8);
                __m256 key_mean = _mm256_loadu_ps(k_f32);

                for (int k = 0; k < this->kv_head_groups; ++k) {
                    __m256 query = _mm256_loadu_ps(query_pt + k * this->head_dim + j);
                    sum_vec[k] = _mm256_fmadd_ps(query, key_mean, sum_vec[k]);
                }
            }

            for (int k = 0; k < this->kv_head_groups; ++k) {
                (attn_weight_pt + k * this->max_length)[i] = horizontal_sum_avx(sum_vec[k]);
            }
        }
    }
}

// InfLLM metadata scoring: two loads per block, the products are SUMmed
// (score = q·k1 + q·k2), unlike quest's max of the two products.
void Block_attention_cpu::block_qk_infllm(
    float* query_pt,
    bfloat16* repr_key1_pt,
    bfloat16* repr_key2_pt,
    float* attn_weight_pt,
    int block_L
) {
    /*
        query_pt        [group_size, head_dim]
        repr_key1_pt    [block_L, head_dim]   (first representative key)
        repr_key2_pt    [block_L, head_dim]   (second representative key)
        attn_weight_pt  [group_size, max_length]
    */
    const int BLOCK = std::max(4, block_L / this->attention_threads_cpu + 1);

    #pragma omp parallel
    {
        alignas(32) float k_f32[8];
        #pragma omp for schedule(static, BLOCK)
        for (int i = 0; i < block_L; ++i) {
            __m256 sum_vec[this->kv_head_groups];
            for (int j = 0; j < this->kv_head_groups; ++j)
                sum_vec[j] = _mm256_setzero_ps();
            for (int j = 0; j < this->head_dim; j += 8) {
                Bfloat16ToFloat_avx2(repr_key1_pt + i * this->head_dim + j, k_f32, 8);
                __m256 key_repr1 = _mm256_loadu_ps(k_f32);

                Bfloat16ToFloat_avx2(repr_key2_pt + i * this->head_dim + j, k_f32, 8);
                __m256 key_repr2 = _mm256_loadu_ps(k_f32);

                for (int k = 0; k < this->kv_head_groups; ++k) {
                    __m256 query = _mm256_loadu_ps(query_pt + k * this->head_dim + j);
                    __m256 prod1 = _mm256_mul_ps(query, key_repr1);
                    __m256 prod2 = _mm256_mul_ps(query, key_repr2);
                    sum_vec[k] = _mm256_add_ps(_mm256_add_ps(prod1, prod2), sum_vec[k]);
                }
            }

            for (int k = 0; k < this->kv_head_groups; ++k) {
                (attn_weight_pt + k * this->max_length)[i] = horizontal_sum_avx(sum_vec[k]);
            }
        }
    }
}

void Block_attention_cpu::block_Topk(
    float* attn_weight_pt,
    int* nnz,
    int* idx,
    int* buffer_int_pt,
    float* budget,
    int block_L
) {
    /*
        attn_weight_pt [group_size, max_length]
        nnz            [group_size, 16]
        idx            [group_size, max_length]  // block indices, not expanded token indices
        buffer_int_pt  [group_size, max_length]
        budget         [group_size]
    */

    #pragma omp parallel for schedule(static, 1)
    for (int g = 0; g < this->kv_head_groups; ++g) {
        int K = std::max(1, int(budget[g] * block_L));

        const float* const weight_ptr = attn_weight_pt + g * this->max_length;
        int* buffer_ptr = buffer_int_pt + g * this->max_length;
        int* idx_ptr = idx + g * this->max_length;

        int ii = 0;
        if (K >= block_L) {
            // The budget covers every block: select them all. nth_element with
            // middle == last would be out of range and read a stale slot.
            for (int i = 0; i < block_L; ++i) idx_ptr[ii++] = i;
        } else {
            std::iota(buffer_ptr, buffer_ptr + block_L, 0);
            std::nth_element(buffer_ptr, buffer_ptr + K, buffer_ptr + block_L, [weight_ptr](int a, int b) { return weight_ptr[a] > weight_ptr[b]; });
            float topK_element = weight_ptr[buffer_ptr[K]];
            for (int i = 0; i < block_L; ++i) {
                if (weight_ptr[i] > topK_element) {
                    idx_ptr[ii++] = i;
                }
            }
        }
        nnz[g * 16] = ii;
    }
}

void Block_attention_cpu::merge_and_expand_blocks(int* nnz, int* idx, int* buffer_int_pt, int block_size) {
    /*
        nnz             [group_size, 16]
        idx             [group_size, max_length]
        buffer_int_pt   [group_size, max_length]
    */

    int* curr[this->kv_head_groups];
    int* end[this->kv_head_groups];
    int* union_ptr = buffer_int_pt;
    int union_size = 0;

    for (int g = 0; g < this->kv_head_groups; ++g) {
        curr[g] = idx + g * this->max_length;
        end[g] = curr[g] + nnz[g * 16];
    }

    // k-way merge to build the union
    while (true) {
        int min_val = 1e9;
        bool any_left = false;

        for (int g = 0; g < this->kv_head_groups; ++g) {
            if (curr[g] < end[g]) {
                any_left = true;
                if (*curr[g] < min_val) min_val = *curr[g];
            }
        }
        if (!any_left) break;

        if (union_size == 0 || union_ptr[union_size - 1] != min_val)
            union_ptr[union_size++] = min_val;

        for (int g = 0; g < this->kv_head_groups; ++g) {
            if (curr[g] < end[g] && *curr[g] == min_val) curr[g]++;
        }
    }

    // --- expand to token indices ---
    int* out_idx = idx;
    for (int i = 0; i < union_size; ++i) {
        int base = union_ptr[i] * block_size;
        std::iota(out_idx, out_idx + block_size, base);
        out_idx += block_size;
    }
    nnz[0] = union_size * block_size;
}

void Block_attention_cpu::sparse_group_attention(
    float* query_pt,
    bfloat16* key_pt,
    bfloat16* value_pt,
    float* output_pt,
    float* lse_pt,
    int start,
    int end,
    int* idx
) {
    /*
        q [group_size, head_dim]
        k [max_length, head_dim]
        v [max_length, head_dim]
        o [group_size, head_dim]
        lse [group_size]
    */
    float old_max[this->kv_head_groups];
    __m256 sum_vec[this->kv_head_groups];
    alignas(32) float k_f32[8];
    const int NUM_BLOCK = this->head_dim / 8;
    __m256 query_256[NUM_BLOCK][this->kv_head_groups];
    __m256 y_res[NUM_BLOCK][this->kv_head_groups];
    __m256 w1[this->kv_head_groups], w2[this->kv_head_groups];

    for (int i = 0; i < this->kv_head_groups; ++i){
        old_max[i] = -1e9f;
        lse_pt[i] = 1e-9f;
        for (int j = 0; j < NUM_BLOCK; ++j){
            y_res[j][i] = _mm256_setzero_ps();
            query_256[j][i] = _mm256_loadu_ps(query_pt + i * this->head_dim + j * 8);
        }

    }

    for(int i = start; i < end; ++i) {
            for (int j = 0; j < this->kv_head_groups; ++j)
                sum_vec[j] = _mm256_setzero_ps();
            for (int j = 0; j < NUM_BLOCK; ++j) {
                Bfloat16ToFloat_avx2(key_pt + idx[i] * this->head_dim + j * 8, k_f32, 8);
                __m256 key = _mm256_loadu_ps(k_f32);

                for (int k = 0; k < this->kv_head_groups; ++k){
                    sum_vec[k] = _mm256_fmadd_ps(query_256[j][k], key, sum_vec[k]);
                }
            }

            for (int k = 0; k < this->kv_head_groups; ++k){
                float w1_tmp = horizontal_sum_avx(sum_vec[k]) * this->scaling;
                float new_max = std::max(old_max[k], w1_tmp);

                w1_tmp = expf(w1_tmp - new_max);
                float w2_tmp = lse_pt[k] * expf(old_max[k] - new_max);

                lse_pt[k] = w1_tmp + w2_tmp;
                old_max[k] = new_max;

                w1[k] = _mm256_set1_ps(w1_tmp / lse_pt[k]);
                w2[k] = _mm256_set1_ps(w2_tmp / lse_pt[k]);
            }

            for (int j = 0; j < NUM_BLOCK; ++j) {
                Bfloat16ToFloat_avx2(value_pt + idx[i] * this->head_dim + j * 8, k_f32, 8);
                __m256 v = _mm256_loadu_ps(k_f32);
                for (int k = 0; k < this->kv_head_groups; ++k) {
                    __m256 prod = _mm256_mul_ps(w1[k], v);
                    y_res[j][k] = _mm256_fmadd_ps(w2[k], y_res[j][k], prod);
                }
            }
    }

    for (int jb = 0; jb < NUM_BLOCK; ++jb) {
        for (int k = 0; k < this->kv_head_groups; ++k) {
            _mm256_storeu_ps(output_pt + k * this->head_dim + jb * 8, y_res[jb][k]);
        }
    }
    for (int k = 0; k < this->kv_head_groups; k++) {
        lse_pt[k] = logf(lse_pt[k]) + old_max[k];
    }
}

void Block_attention_cpu::sparse_group_cpu_attention(
    float* curr_query_pt,
    bfloat16* curr_key_pt,
    bfloat16* curr_value_pt,
    bfloat16* meta_key1_pt,
    bfloat16* meta_key2_pt,
    bfloat16* curr_output_pt,
    float* curr_lse_pt,
    float* budget,
    int block_size,
    int block_L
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

    if (this->meta_method_ == MetaMethod::Mean) {
        this->block_qk_mean(
            curr_query_pt,
            meta_key1_pt,
            this->attention_score,
            block_L
        );
    } else if (this->meta_method_ == MetaMethod::InfLLM) {
        this->block_qk_infllm(
            curr_query_pt,
            meta_key1_pt,
            meta_key2_pt,
            this->attention_score,
            block_L
        );
    } else if (this->meta_method_ == MetaMethod::Quest) {
        this->block_qk_quest(
            curr_query_pt,
            meta_key1_pt,
            meta_key2_pt,
            this->attention_score,
            block_L
        );
    } else {
        TORCH_CHECK(false, "unknown MetaMethod");
    }

    this->block_Topk(
        this->attention_score,
        this->nnz,
        this->idx,
        this->buffer_int,
        budget,
        block_L
    );

    this->merge_and_expand_blocks(
        this->nnz,
        this->idx,
        this->buffer_int,
        block_size
    );

    const int BLOCK = std::max(4, nnz[0] / this->attention_threads_cpu + 1);
    const int num_threads = (nnz[0] + BLOCK - 1) / BLOCK;
    #pragma omp parallel
    {
        int tid = omp_get_thread_num();
        if (tid < num_threads) {
            int start = BLOCK * tid;
            int end = std::min(start + BLOCK, nnz[0]);
            float* curr_output_buffer = this->output_buffer + tid * this->kv_head_groups * this->head_dim;
            float* curr_lse_buffer = this->lse_buffer + tid * this->kv_head_groups * 16;

            this->sparse_group_attention(
                curr_query_pt,
                curr_key_pt,
                curr_value_pt,
                curr_output_buffer,
                curr_lse_buffer,
                start,
                end,
                idx
            );
        }
    }
    this->merge_output_buffer(
        num_threads,
        this->output_buffer,
        this->lse_buffer,
        curr_output_pt,
        curr_lse_pt
    );
}
