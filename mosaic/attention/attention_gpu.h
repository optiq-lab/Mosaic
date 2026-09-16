#pragma once

#include "fbgemm/FbgemmConvert.h"
#include "blockmetatable.h"
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cmath>
#include <iostream>

using namespace fbgemm;

class attention_gpu {
protected:
    const int kv_head_groups;
    const int head_dim;
    const int max_length;
    float scaling;

    int BN = 96;

    float* output_buffer;
    float* lse_buffer;

    int stream_num;

public:
    attention_gpu(int kv_head_groups, int max_length, int head_dim, int stream_num = 4);
    virtual ~attention_gpu();

    void full_group_gpu_attention(bfloat16* curr_query_pt, bfloat16* curr_key_pt, bfloat16* curr_value_pt, bfloat16* curr_output_pt, float* curr_lse_pt, int L, int stream_idx=0, cudaStream_t stream=0);
};

class Block_attention_gpu : public attention_gpu {
protected:

    MetaMethod meta_method_;
    int* buffer_gpu;
    float* attention_score;

    int* nnz;
    int* idx;

public:
    Block_attention_gpu(int kv_head_groups, int max_length, int head_dim, int stream_num = 4, MetaMethod method = MetaMethod::Quest);
    ~Block_attention_gpu();

    void sparse_group_gpu_attention(bfloat16* curr_query_pt, bfloat16* curr_key_pt, bfloat16* curr_value_pt, bfloat16* meta_key1_pt, bfloat16* meta_key2_pt, bfloat16* curr_output_pt, float* curr_lse_pt, float* budget, int block_size, int block_L, int stream_idx=0, cudaStream_t stream=0);
};
