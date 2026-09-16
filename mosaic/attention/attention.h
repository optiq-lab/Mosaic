#pragma once

#include <torch/extension.h>
#include <immintrin.h>
#include "fbgemm/FbgemmConvert.h"
#include<math.h>
#include<vector>
#include<omp.h>
#include <algorithm>
#include <cuda_runtime.h>
#include <thread>
#include <string>

#include "attention_cpu.h"
#include "attention_gpu.h"
#include "blockmetatable.h"
#include "thread_worker.cc"
using namespace fbgemm;

// Per-GPU worker context: one pinned thread worker per device. query/bgt
// buffers exist only for non-main devices; results go to the shared host buffer.
struct GpuWorkerContext {
    int device_id;
    WorkerThread* worker;
    Block_attention_gpu* attn_gpu;
    cudaStream_t* streams;
    bfloat16* query_buffer;
    float* bgt_buffer;
    std::vector<int> completed_tasks; // auto mode: tasks pulled by this worker
};

class attention {
protected:
    const int num_layers;
    const int num_reqs;
    const int q_head;
    const int kv_head;
    const int kv_head_groups;
    int max_length;
    const int head_dim;

    std::vector<int> offload_length;
    int curr_reqs;
    std::vector<bfloat16 *>key_cache;
    std::vector<bfloat16 *>value_cache;

    attention_gpu* attn_gpu;
    attention_cpu* attn_cpu;

    float* query_buffer;
    bfloat16* query_bf16_buffer; // bf16 query snapshot (pinned), for non-main GPU workers

    int stream_num = 4;
    cudaStream_t* stream_ptr;
public:
    attention(int num_layers, int num_reqs, int q_head, int kv_head, int max_length, int head_dim);
    virtual ~attention();

    virtual void init();
    void alloc();
    void fill_kv(int layer_idx, int req_id, torch::Tensor key, torch::Tensor value);

    void full_cpu_attention(int layer_idx, torch::Tensor query, torch::Tensor output, torch::Tensor lse);
    void full_gpu_attention(int layer_idx, torch::Tensor query, torch::Tensor output, torch::Tensor lse);
    void clear();
};

class Block_attention : public attention {
protected:

    BlockMetaTable* blk_table;
    int block_size;
    MetaMethod meta_method_;

    // Block mode's host mirror of the budget: one fp32 plane [num_reqs, q_head]
    // filled by load_budget(), read by the CPU task and the non-main workers.
    float* budget_cpu_buffer;

    // The caller's fp32 device tensor, not owned here. Block mode: one constant
    // budget plane [num_reqs, q_head]. Mosaic: three planes [3, num_reqs,
    // q_head] = budget, k, stream, read by the per-layer D2H, never written.
    float* budget_gpu_buffer;

    int main_device_id;
    std::vector<int> worker_devices;
    std::vector<GpuWorkerContext*> gpu_workers;

    // Uniform result path: the main-device kernels, the non-main workers (UVA
    // writes) and the CPU path all write here at task offsets; one H2D copy per
    // layer moves the whole buffer to the main-device tensors.
    bfloat16* host_output;
    float* host_lse;

public:
    Block_attention(int num_layers, int num_reqs, int q_head, int kv_head, int max_length, int head_dim, int block_size, torch::Tensor blk_list, torch::Tensor offload_flag_list, torch::Tensor budget_buffer, std::string metadata_method = "quest", std::vector<int> devices = {});
    ~Block_attention();

    void init();
    void init_workers();
    void alloc(torch::Tensor blk_list, torch::Tensor offload_flag_list);
    // Fills one request's per-block metadata. `key1` is the primary tensor
    // (max / mean / first representative key); `key2` is required for quest
    // (min) and infllm (second key), and empty (numel() == 0) for mean.
    void fill_metadata(int layer_idx, int req_id, int blk, torch::Tensor key1, torch::Tensor key2);

    // Shared orchestration helpers. Budget pointers travel as parameters so
    // neither class can reach into the other's storage.
    void prepare_layer_inputs(int layer_idx, torch::Tensor& query, torch::Tensor& output, torch::Tensor& lse,
                              bfloat16*& key_pt, bfloat16*& value_pt, bfloat16*& query_pt, bfloat16*& output_pt, float*& lse_pt);
    virtual void prepare_layer(int layer_idx, torch::Tensor& query, torch::Tensor& output, torch::Tensor& lse,
                               bfloat16*& key_pt, bfloat16*& value_pt, bfloat16*& query_pt, bfloat16*& output_pt, float*& lse_pt);
    // Refreshes this class's host budget mirror from the caller's device
    // tensor. Defined once per class: block copies one plane, mosaic three.
    virtual void load_budget();
    void run_cpu_task(int i, int layer_idx, int blk, bfloat16* key_pt, bfloat16* value_pt, float* budget_pt);
    void copy_back_results(bfloat16* output_pt, float* lse_pt);
    std::future<void> post_gpu_tasks(GpuWorkerContext* ctx, std::vector<int>& tasks, int layer_idx,
                                     bfloat16* key_pt, bfloat16* value_pt, bfloat16* query_pt, int* blk_pt,
                                     float* budget_host_pt, float* budget_pt,
                                     std::atomic<int>* task_count = nullptr, int* task_indices = nullptr, int num_tasks = 0);
    void sparse_cpu_attention(int layer_idx, torch::Tensor query, torch::Tensor output, torch::Tensor lse);
    void sparse_gpu_attention(int layer_idx, torch::Tensor query, torch::Tensor output, torch::Tensor lse);
    void sparse_half_parallel_attention(int layer_idx, torch::Tensor query, torch::Tensor output, torch::Tensor lse);
};

class Mosaic_attention : public Block_attention {
protected:
    // Mosaic owns the three-plane host slab: get_blk rewrites plane 0 in place,
    // so it IS the live budget, read by the CPU and main-device kernels over
    // UVA. Only the non-main workers get a device copy (ctx->bgt_buffer).
    float* net_cpu_buffer;
    float* bgt_cpu_buffer;
    float* k_cpu_buffer;
    float* stream_cpu_buffer;

    int *blk;
    bool use_dynamic_block_size;
    bool skip_streaming_head;
    float* cost;
    int* task_indices;

public:
    Mosaic_attention(int num_layers, int num_reqs, int q_head, int kv_head, int max_length, int head_dim, int block_size, torch::Tensor blk_list, torch::Tensor offload_flag_list, torch::Tensor budget_buffer, int use_dynamic_block_size, int skip_streaming_head, std::string metadata_method = "quest", std::vector<int> devices = {});
    ~Mosaic_attention();

    void init();
    void alloc();

    void prepare_layer(int layer_idx, torch::Tensor& query, torch::Tensor& output, torch::Tensor& lse,
                       bfloat16*& key_pt, bfloat16*& value_pt, bfloat16*& query_pt, bfloat16*& output_pt, float*& lse_pt) override;
    void load_budget() override;

    void sparse_cpu_attention(int layer_idx, torch::Tensor query, torch::Tensor output, torch::Tensor lse);
    void sparse_gpu_attention(int layer_idx, torch::Tensor query, torch::Tensor output, torch::Tensor lse);
    void sparse_half_parallel_attention(int layer_idx, torch::Tensor query, torch::Tensor output, torch::Tensor lse);
    void sparse_auto_parallel_attention(int layer_idx, torch::Tensor query, torch::Tensor output, torch::Tensor lse);
    void sparse_static_parallel_attention(int layer_idx, torch::Tensor query, torch::Tensor output, torch::Tensor lse);
    void apply_streaming_sentinel(torch::Tensor& lse, int kv_r);

};
