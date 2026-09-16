#pragma once

#include "fbgemm/FbgemmConvert.h"
#include "blockmetatable.h"
#include <cuda_runtime.h>
#include <immintrin.h>
#include <algorithm>
#include <cmath>
#include <numeric>
#include <omp.h>
using namespace fbgemm;

class attention_cpu {
protected:
    const int kv_head_groups;
    const int max_length;
    const int head_dim;
    float scaling;
    int attention_threads_cpu;

    float* output_buffer;
    float* lse_buffer;

    bfloat16* output_cpu_pt;
    float* lse_cpu_pt;
    cudaStream_t stream;

public:
    attention_cpu(int kv_head_groups, int max_length, int head_dim);
    virtual ~attention_cpu();

    void full_group_cpu_attention(float* curr_query_pt, bfloat16* curr_key_pt, bfloat16* curr_value_pt, bfloat16* curr_output_pt, float* curr_lse_pt, int L);
    void full_group_attention(float* query_pt, bfloat16* key_pt, bfloat16* value_pt, float* output_pt, float* lse_pt, int start, int end);
    void merge_output_buffer(int num_thread, float* h_output_pt, float* h_lse_pt, bfloat16* d_output_pt, float* d_lse_pt);
};

class Block_attention_cpu : public attention_cpu {
protected:
    MetaMethod meta_method_;
    float* attention_score;
    int* buffer_int;

    int* nnz;
    int* idx;
public:
    Block_attention_cpu(int kv_head_groups, int max_length, int head_dim, MetaMethod method = MetaMethod::Quest);
    ~Block_attention_cpu();

    void block_qk_quest(float* query_pt, bfloat16* max_key_pt, bfloat16* min_key_pt, float* attn_weight_pt, int block_L);
    void block_qk_mean(float* query_pt, bfloat16* mean_key_pt, float* attn_weight_pt, int block_L);
    void block_qk_infllm(float* query_pt, bfloat16* repr_key1_pt, bfloat16* repr_key2_pt, float* attn_weight_pt, int block_L);
    void block_Topk(float* attn_weight_pt, int* nnz, int* idx, int* buffer_int_pt, float* budget, int block_L);
    void merge_and_expand_blocks(int* nnz, int* idx, int* buffer_int_pt, int block_size);
    void sparse_group_attention(float* query_pt, bfloat16* key_pt, bfloat16* value_pt, float* output_pt, float* lse_pt, int start, int end, int* idx);

    void sparse_group_cpu_attention(float* curr_query_pt, bfloat16* curr_key_pt, bfloat16* curr_value_pt, bfloat16* meta_key1_pt, bfloat16* meta_key2_pt, bfloat16* curr_output_pt, float* curr_lse_pt, float* budget, int block_size, int block_L);
};
