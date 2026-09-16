#include "attention.h"
#include <pybind11/stl.h>
#include <atomic>
#include <vector>
#include <numeric>
#include <algorithm>

attention::attention(int num_layers, int num_reqs, int q_head, int kv_head, int max_length, int head_dim)
    : num_layers(num_layers),
      num_reqs(num_reqs),
      q_head(q_head),
      kv_head(kv_head),
      kv_head_groups(q_head / kv_head),
      head_dim(head_dim),
      offload_length(num_reqs, 0)
{
    this->max_length = max_length;
    this->curr_reqs = 0;

    this->alloc();
}

attention::~attention() {
    for(int i = 0; i < this->num_layers; ++i) {
        cudaFreeHost(this->key_cache[i]);
        cudaFreeHost(this->value_cache[i]);
    }

    delete this->attn_gpu;
    delete this->attn_cpu;
    cudaFreeHost(this->query_buffer);
    cudaFreeHost(this->query_bf16_buffer);

    for (int i = 0; i < this->stream_num; i++)
        cudaStreamDestroy(this->stream_ptr[i]);
    delete[] this->stream_ptr;
}

void attention::alloc() {
    const size_t B = (size_t)this->num_reqs * this->kv_head * this->max_length * this->head_dim * sizeof(bfloat16);
    for(int i = 0; i < this->num_layers; ++i) {
        bfloat16* key_pt;
        cudaMallocHost((void**)&key_pt, B);
        memset(key_pt, 0, B);
        bfloat16* value_pt;
        cudaMallocHost((void**)&value_pt, B);
        memset(value_pt, 0, B);

        this->key_cache.push_back(key_pt);
        this->value_cache.push_back(value_pt);
    }
    cudaMallocHost((void**)&this->query_buffer, this->num_reqs * this->q_head * this->head_dim * sizeof(float));
    cudaMallocHost((void**)&this->query_bf16_buffer, this->num_reqs * this->q_head * this->head_dim * sizeof(bfloat16));

    this->stream_ptr = new cudaStream_t[this->stream_num];
    for (int i = 0; i < this->stream_num; i++) cudaStreamCreate(this->stream_ptr + i);
}

void attention::init() {
    this->attn_gpu = new attention_gpu(this->kv_head_groups, this->max_length, this->head_dim, this->stream_num);
    this->attn_cpu = new attention_cpu(this->kv_head_groups, this->max_length, this->head_dim);
}

void attention::fill_kv(int layer_idx, int req_id, torch::Tensor key, torch::Tensor value) {

    bfloat16* src_key = (bfloat16*)key.data_ptr();
    bfloat16* src_value = (bfloat16*)value.data_ptr();

    int B = this->kv_head * this->max_length * this->head_dim;
    bfloat16* dst_key = this->key_cache[layer_idx] + B * req_id;
    bfloat16* dst_value = this->value_cache[layer_idx] + B * req_id;

    this->offload_length[req_id] = key.size(2);
    if (layer_idx == 0) this->curr_reqs++;

    size_t copy_bytes = this->offload_length[req_id] * this->head_dim * sizeof(bfloat16);

    for (int i = 0; i < this->kv_head; ++i) {
        cudaMemcpyAsync(dst_key + i * this->max_length * this->head_dim, src_key + i * this->offload_length[req_id] * this->head_dim, copy_bytes, cudaMemcpyDeviceToHost);
        cudaMemcpyAsync(dst_value + i * this->max_length * this->head_dim, src_value + i * this->offload_length[req_id] * this->head_dim, copy_bytes, cudaMemcpyDeviceToHost);
    }
}

void attention::full_cpu_attention(int layer_idx, torch::Tensor query, torch::Tensor output, torch::Tensor lse){
    bfloat16* key_pt = this->key_cache[layer_idx];
    bfloat16* value_pt = this->value_cache[layer_idx];

    auto query_float32 = query.to(torch::kFloat32);
    cudaMemcpy(this->query_buffer, query_float32.data_ptr<float>(), this->curr_reqs * this->q_head * this->head_dim * sizeof(float), cudaMemcpyDeviceToHost);
    bfloat16* output_pt = static_cast<bfloat16 *>(output.data_ptr());
    float* lse_pt =  static_cast<float *>(lse.data_ptr());
    int kv_r = this->curr_reqs * this->kv_head;
    for (int i = 0; i < kv_r; ++i) {
        this->attn_cpu->full_group_cpu_attention(
            this->query_buffer + i * this->kv_head_groups * this->head_dim,
            key_pt + i * this->max_length * this->head_dim,
            value_pt + i * this->max_length * this->head_dim,
            output_pt + i * this->kv_head_groups * this->head_dim,
            lse_pt + i * this->kv_head_groups,
            this->offload_length[i / this->kv_head]
        );
    }
    cudaDeviceSynchronize();
}

void attention::full_gpu_attention(int layer_idx, torch::Tensor query, torch::Tensor output, torch::Tensor lse){
    bfloat16* key_pt = this->key_cache[layer_idx];
    bfloat16* value_pt = this->value_cache[layer_idx];

    bfloat16* query_pt = static_cast<bfloat16 *>(query.data_ptr());
    bfloat16* output_pt = static_cast<bfloat16 *>(output.data_ptr());
    float* lse_pt =  static_cast<float *>(lse.data_ptr());
    int kv_r = this->curr_reqs * this->kv_head;
    for (int i = 0; i < kv_r; ++i) {
        this->attn_gpu->full_group_gpu_attention(
            query_pt + i * this->kv_head_groups * this->head_dim,
            key_pt + i * this->max_length * this->head_dim,
            value_pt + i * this->max_length * this->head_dim,
            output_pt + i * this->kv_head_groups * this->head_dim,
            lse_pt + i * this->kv_head_groups,
            this->offload_length[i / this->kv_head],
            i % this->stream_num,
            this->stream_ptr[i % this->stream_num]
        );
    }
    cudaDeviceSynchronize();
}
void attention::clear() {
    this->curr_reqs = 0;
}

Block_attention::Block_attention(int num_layers, int num_reqs, int q_head, int kv_head, int max_length, int head_dim, int block_size, torch::Tensor blk_list, torch::Tensor offload_flag_list, torch::Tensor budget_buffer, std::string metadata_method, std::vector<int> devices)
:attention(num_layers, num_reqs, q_head, kv_head, max_length, head_dim) {
    // Resolve the metadata method before any allocation: the metadata table
    // (alloc below) and the per-worker attention objects (init/init_workers)
    // are all constructed with this flag.
    if (metadata_method == "mean") {
        this->meta_method_ = MetaMethod::Mean;
    } else if (metadata_method == "quest") {
        this->meta_method_ = MetaMethod::Quest;
    } else if (metadata_method == "infllm") {
        this->meta_method_ = MetaMethod::InfLLM;
    } else {
        TORCH_CHECK(false, "Unknown metadata_method: ", metadata_method, " (expected 'quest', 'mean' or 'infllm')");
    }
    // The Python main thread's device is the main device: query/output/lse live there.
    cudaGetDevice(&this->main_device_id);

    this->budget_gpu_buffer = budget_buffer.data_ptr<float>();

    this->block_size = block_size;

    // Resolve worker devices: one thread worker per GPU. Empty devices means
    // the legacy single-GPU (main device) setup.
    if (devices.empty()) {
        this->worker_devices.push_back(this->main_device_id);
    } else {
        this->worker_devices = devices;
    }

    this->alloc(blk_list, offload_flag_list);
}

Block_attention::~Block_attention() {
    // Workers are idle here: every parallel mode joins its futures before returning.
    for (GpuWorkerContext* ctx : this->gpu_workers) {
        delete ctx->worker;
        cudaSetDevice(ctx->device_id);
        if (ctx->streams != nullptr) {
            for (int s = 0; s < this->stream_num; s++) cudaStreamDestroy(ctx->streams[s]);
            delete[] ctx->streams;
        }
        delete ctx->attn_gpu;
        if (ctx->query_buffer != nullptr) cudaFree(ctx->query_buffer);
        if (ctx->bgt_buffer != nullptr) cudaFree(ctx->bgt_buffer);
        delete ctx;
    }
    cudaSetDevice(this->main_device_id);
    delete this->blk_table;
    cudaFreeHost(this->budget_cpu_buffer);
    cudaFreeHost(this->host_output);
    cudaFreeHost(this->host_lse);
}

void Block_attention::alloc(torch::Tensor blk_list, torch::Tensor offload_flag_list) {
    if (this->meta_method_ == MetaMethod::Mean) {
        this->blk_table = new MeanBlockMetaTable(this->num_layers, this->num_reqs, this->kv_head, this->kv_head_groups, this->head_dim, this->max_length, blk_list, offload_flag_list, this->block_size);
    } else if (this->meta_method_ == MetaMethod::InfLLM) {
        this->blk_table = new InfLLMBlockMetaTable(this->num_layers, this->num_reqs, this->kv_head, this->kv_head_groups, this->head_dim, this->max_length, blk_list, offload_flag_list, this->block_size);
    } else if (this->meta_method_ == MetaMethod::Quest) {
        this->blk_table = new QuestBlockMetaTable(this->num_layers, this->num_reqs, this->kv_head, this->kv_head_groups, this->head_dim, this->max_length, blk_list, offload_flag_list, this->block_size);
    } else {
        TORCH_CHECK(false, "unknown MetaMethod");
    }
    cudaMallocHost((void**)&this->host_output, (size_t)this->num_reqs * this->q_head * this->head_dim * sizeof(bfloat16));
    cudaMallocHost((void**)&this->host_lse, (size_t)this->num_reqs * this->q_head * sizeof(float));
    cudaMallocHost((void**)&this->budget_cpu_buffer, this->num_reqs * this->q_head * sizeof(float));

    for (size_t w = 0; w < this->worker_devices.size(); ++w) {
        GpuWorkerContext* ctx = new GpuWorkerContext();
        ctx->device_id = this->worker_devices[w];
        ctx->worker = new WorkerThread(1024, ctx->device_id);
        ctx->attn_gpu = nullptr;
        ctx->streams = nullptr;
        ctx->query_buffer = nullptr;
        ctx->bgt_buffer = nullptr;
        this->gpu_workers.push_back(ctx);
    }
}

void Block_attention::init() {
    this->attn_gpu = new Block_attention_gpu(this->kv_head_groups, this->max_length, this->head_dim, this->stream_num, this->meta_method_);
    this->attn_cpu = new Block_attention_cpu(this->kv_head_groups, this->max_length, this->head_dim, this->meta_method_);
    this->init_workers();
}

void Block_attention::init_workers() {
    // Touch every device on the main thread first: avoids multi-thread lazy context creation.
    for (GpuWorkerContext* ctx : this->gpu_workers) {
        cudaSetDevice(ctx->device_id);
        cudaFree(0);

        ctx->streams = new cudaStream_t[this->stream_num];
        for (int s = 0; s < this->stream_num; s++) cudaStreamCreate(ctx->streams + s);
        ctx->attn_gpu = new Block_attention_gpu(this->kv_head_groups, this->max_length, this->head_dim, this->stream_num, this->meta_method_);

        if (ctx->device_id != this->main_device_id) {
            cudaMalloc((void**)&ctx->query_buffer, (size_t)this->num_reqs * this->q_head * this->head_dim * sizeof(bfloat16));
            cudaMalloc((void**)&ctx->bgt_buffer, (size_t)this->num_reqs * this->q_head * sizeof(float));
        }
    }
    cudaSetDevice(this->main_device_id);
}

void Block_attention::fill_metadata(int layer_idx, int req_id, int blk, torch::Tensor key1, torch::Tensor key2) {
    this->blk_table->fill(layer_idx, req_id, blk, key1, key2);
}

void Block_attention::sparse_cpu_attention(
    int layer_idx,
    torch::Tensor query,
    torch::Tensor output,
    torch::Tensor lse
) {
    bfloat16* key_pt = this->key_cache[layer_idx];
    bfloat16* value_pt = this->value_cache[layer_idx];

    bfloat16 *meta_key1_pt, *meta_key2_pt;
    int max_block_num;
    this->blk_table->get_metadata(layer_idx, this->block_size, &meta_key1_pt, &meta_key2_pt, &max_block_num);

    auto query_float32 = query.to(torch::kFloat32);
    this->load_budget();
    cudaMemcpy(this->query_buffer, query_float32.data_ptr<float>(), this->curr_reqs * this->q_head * this->head_dim * sizeof(float), cudaMemcpyDeviceToHost);

    bfloat16* output_pt = static_cast<bfloat16 *>(output.data_ptr());
    float* lse_pt =  static_cast<float *>(lse.data_ptr());
    int kv_r = this->curr_reqs * this->kv_head;
    for (int i = 0; i < kv_r; ++i) {
        static_cast<Block_attention_cpu*>(this->attn_cpu)->sparse_group_cpu_attention(
            this->query_buffer + i * this->kv_head_groups * this->head_dim,
            key_pt + i * this->max_length * this->head_dim,
            value_pt + i * this->max_length * this->head_dim,
            meta_key1_pt + i * max_block_num * this->head_dim,
            meta_key2_pt ? meta_key2_pt + i * max_block_num * this->head_dim : nullptr,
            output_pt + i * this->kv_head_groups * this->head_dim,
            lse_pt + i * this->kv_head_groups,
            this->budget_cpu_buffer + i * this->kv_head_groups,
            this->block_size,
            this->offload_length[i / this->kv_head] / this->block_size
        );
    }
    cudaDeviceSynchronize();
}

void Block_attention::sparse_gpu_attention(
    int layer_idx,
    torch::Tensor query,
    torch::Tensor output,
    torch::Tensor lse
) {
    bfloat16* key_pt = this->key_cache[layer_idx];
    bfloat16* value_pt = this->value_cache[layer_idx];

    bfloat16 *meta_key1_pt, *meta_key2_pt;
    int max_block_num;
    this->blk_table->get_metadata(layer_idx, this->block_size, &meta_key1_pt, &meta_key2_pt, &max_block_num);

    bfloat16* query_pt = static_cast<bfloat16 *>(query.data_ptr());
    bfloat16* output_pt = static_cast<bfloat16 *>(output.data_ptr());
    float* lse_pt =  static_cast<float *>(lse.data_ptr());
    int kv_r = this->curr_reqs * this->kv_head;
    for (int i = 0; i < kv_r; ++i) {
        static_cast<Block_attention_gpu*>(this->attn_gpu)->sparse_group_gpu_attention(
            query_pt + i * this->kv_head_groups * this->head_dim,
            key_pt + i * this->max_length * this->head_dim,
            value_pt + i * this->max_length * this->head_dim,
            meta_key1_pt + i * max_block_num * this->head_dim,
            meta_key2_pt ? meta_key2_pt + i * max_block_num * this->head_dim : nullptr,
            output_pt + i * this->kv_head_groups * this->head_dim,
            lse_pt + i * this->kv_head_groups,
            this->budget_gpu_buffer + i * this->kv_head_groups,
            this->block_size,
            this->offload_length[i / this->kv_head] / this->block_size,
            i % this->stream_num,
            this->stream_ptr[i % this->stream_num]
        );
    }
    cudaDeviceSynchronize();
}

// ---- Shared orchestration helpers (parallel modes) ----

// Per-layer input preparation shared by both classes: pins the layer KV,
// snapshots the query and resolves the output pointers. The budget is NOT
// touched here -- each class loads it in its own load_budget().
void Block_attention::prepare_layer_inputs(int layer_idx, torch::Tensor& query, torch::Tensor& output, torch::Tensor& lse,
                                           bfloat16*& key_pt, bfloat16*& value_pt, bfloat16*& query_pt, bfloat16*& output_pt, float*& lse_pt) {
    key_pt = this->key_cache[layer_idx];
    value_pt = this->value_cache[layer_idx];
    auto query_float32 = query.to(torch::kFloat32);
    query_pt = static_cast<bfloat16 *>(query.data_ptr());
    cudaMemcpyAsync(this->query_bf16_buffer, query_pt, this->curr_reqs * this->q_head * this->head_dim * sizeof(bfloat16), cudaMemcpyDeviceToHost);
    cudaMemcpy(this->query_buffer, query_float32.data_ptr<float>(), this->curr_reqs * this->q_head * this->head_dim * sizeof(float), cudaMemcpyDeviceToHost);
    output_pt = static_cast<bfloat16 *>(output.data_ptr());
    lse_pt =  static_cast<float *>(lse.data_ptr());
}

void Block_attention::load_budget() {
    cudaMemcpy(this->budget_cpu_buffer, this->budget_gpu_buffer, this->num_reqs * this->q_head * sizeof(float), cudaMemcpyDeviceToHost);
}

void Block_attention::prepare_layer(int layer_idx, torch::Tensor& query, torch::Tensor& output, torch::Tensor& lse,
                                    bfloat16*& key_pt, bfloat16*& value_pt, bfloat16*& query_pt, bfloat16*& output_pt, float*& lse_pt) {
    this->prepare_layer_inputs(layer_idx, query, output, lse, key_pt, value_pt, query_pt, output_pt, lse_pt);
    this->load_budget();
}

// One CPU attention task for task id `i` (Mosaic: per-task block size).
void Block_attention::run_cpu_task(int i, int layer_idx, int blk, bfloat16* key_pt, bfloat16* value_pt, float* budget_pt) {
    bfloat16 *meta_key1_pt, *meta_key2_pt;
    int max_block_num;
    this->blk_table->get_metadata(layer_idx, blk, &meta_key1_pt, &meta_key2_pt, &max_block_num);
    static_cast<Block_attention_cpu*>(this->attn_cpu)->sparse_group_cpu_attention(
        this->query_buffer + i * this->kv_head_groups * this->head_dim,
        key_pt + i * this->max_length * this->head_dim,
        value_pt + i * this->max_length * this->head_dim,
        meta_key1_pt + i * max_block_num * this->head_dim,
        meta_key2_pt ? meta_key2_pt + i * max_block_num * this->head_dim : nullptr,
        this->host_output + i * this->kv_head_groups * this->head_dim,
        this->host_lse + i * this->kv_head_groups,
        budget_pt + i * this->kv_head_groups,
        blk,
        this->offload_length[i / this->kv_head] / blk
    );
}

void Block_attention::copy_back_results(bfloat16* output_pt, float* lse_pt) {
    cudaMemcpyAsync(output_pt, this->host_output, (size_t)this->num_reqs * this->q_head * this->head_dim * sizeof(bfloat16), cudaMemcpyHostToDevice);
    cudaMemcpyAsync(lse_pt, this->host_lse, (size_t)this->num_reqs * this->q_head * sizeof(float), cudaMemcpyHostToDevice);
    cudaDeviceSynchronize();
}

// Post GPU attention tasks for one worker. With `task_count` set (auto mode)
// the worker pulls from the shared counter once a stream is free, pacing the
// pull by GPU consumption (the original algorithm's key property). `tasks`
// must outlive the future.
std::future<void> Block_attention::post_gpu_tasks(
    GpuWorkerContext* ctx,
    std::vector<int>& tasks,
    int layer_idx,
    bfloat16* key_pt, bfloat16* value_pt,
    bfloat16* query_pt, int* blk_pt,
    float* budget_host_pt, float* budget_pt,
    std::atomic<int>* task_count, int* task_indices, int num_tasks)
{
    return ctx->worker->postTask([this, ctx, &tasks, layer_idx, key_pt, value_pt, query_pt, blk_pt, budget_host_pt, budget_pt, task_count, task_indices, num_tasks]() {
        cudaSetDevice(ctx->device_id);

        if (ctx->device_id != this->main_device_id) {
            // Query and budget (both complete before postTask) are copied once
            // per layer, with a stream 0 sync to publish them to the kernels
            // below. An on-main worker reads the main-device pointers directly.
            cudaMemcpyAsync(ctx->query_buffer, this->query_bf16_buffer, (size_t)this->curr_reqs * this->q_head * this->head_dim * sizeof(bfloat16), cudaMemcpyHostToDevice, ctx->streams[0]);
            cudaMemcpyAsync(ctx->bgt_buffer, budget_host_pt, (size_t)this->num_reqs * this->q_head * sizeof(float), cudaMemcpyHostToDevice, ctx->streams[0]);
            cudaStreamSynchronize(ctx->streams[0]);
        }

        bool on_main = (ctx->device_id == this->main_device_id);
        auto run_task = [&](int i, int stream_idx) {
            int block_size_i = blk_pt != nullptr ? blk_pt[i] : this->block_size;
            bfloat16 *meta_key1_pt, *meta_key2_pt;
            int max_block_num;
            this->blk_table->get_metadata(layer_idx, block_size_i, &meta_key1_pt, &meta_key2_pt, &max_block_num);
            ctx->attn_gpu->sparse_group_gpu_attention(
                (on_main ? query_pt : ctx->query_buffer) + i * this->kv_head_groups * this->head_dim,
                key_pt + i * this->max_length * this->head_dim,
                value_pt + i * this->max_length * this->head_dim,
                meta_key1_pt + i * max_block_num * this->head_dim,
                meta_key2_pt ? meta_key2_pt + i * max_block_num * this->head_dim : nullptr,
                this->host_output + i * this->kv_head_groups * this->head_dim,
                this->host_lse + i * this->kv_head_groups,
                (on_main ? budget_pt : ctx->bgt_buffer) + i * this->kv_head_groups,
                block_size_i,
                this->offload_length[i / this->kv_head] / block_size_i,
                stream_idx,
                ctx->streams[stream_idx]
            );
        };

        if (task_count != nullptr) {
            // auto mode: backpressure pull in cost order
            while (true) {
                int stream_idx = -1;
                while (stream_idx == -1) {
                    for (int s = 0; s < this->stream_num; ++s) {
                        if (cudaStreamQuery(ctx->streams[s]) == cudaSuccess) {
                            stream_idx = s;
                            break;
                        }
                    }
                }
                if (task_count->load() >= num_tasks) break;
                int idx = task_count->fetch_add(1);
                if (idx >= num_tasks) break;
                int i = task_indices[idx];
                ctx->completed_tasks.push_back(i);
                run_task(i, stream_idx);
            }
        } else {
            for (size_t t_idx = 0; t_idx < tasks.size(); ++t_idx) {
                run_task(tasks[t_idx], (int)(t_idx % this->stream_num));
            }
        }
        cudaDeviceSynchronize();
        cudaGetLastError();
    });
}

void Block_attention::sparse_half_parallel_attention(
    int layer_idx,
    torch::Tensor query,
    torch::Tensor output,
    torch::Tensor lse)
{
    bfloat16 *key_pt, *value_pt, *query_pt, *output_pt;
    float* lse_pt;
    this->prepare_layer(layer_idx, query, output, lse, key_pt, value_pt, query_pt, output_pt, lse_pt);

    // Static split: CPU takes chunk 0, each GPU worker the next.
    int kv_r = this->curr_reqs * this->kv_head;
    int n_workers = (int)this->gpu_workers.size();
    int chunk = (kv_r + n_workers) / (n_workers + 1);

    std::vector<std::future<void>> futures;
    for (int w = 0; w < n_workers; ++w) {
        GpuWorkerContext* ctx = this->gpu_workers[w];
        ctx->completed_tasks.clear();
        int start = std::min(kv_r, chunk * (w + 1));
        int end = std::min(kv_r, chunk * (w + 2));
        for (int i = start; i < end; ++i) ctx->completed_tasks.push_back(i);
        futures.push_back(this->post_gpu_tasks(ctx, ctx->completed_tasks, layer_idx, key_pt, value_pt, query_pt, nullptr,
                                               this->budget_cpu_buffer, this->budget_gpu_buffer));
    }

    for (int i = 0; i < std::min(kv_r, chunk); ++i) {
        this->run_cpu_task(i, layer_idx, this->block_size, key_pt, value_pt, this->budget_cpu_buffer);
    }
    for (auto& fut : futures) fut.get();
    this->copy_back_results(output_pt, lse_pt);
}

Mosaic_attention::Mosaic_attention(int num_layers, int num_reqs, int q_head, int kv_head, int max_length, int head_dim, int block_size, torch::Tensor blk_list, torch::Tensor offload_flag_list, torch::Tensor budget_buffer, int use_dynamic_block_size, int skip_streaming_head, std::string metadata_method, std::vector<int> devices)
:Block_attention(num_layers, num_reqs, q_head, kv_head, max_length, head_dim, block_size, blk_list, offload_flag_list, budget_buffer, metadata_method, std::move(devices)) {
    this->alloc();
    this->use_dynamic_block_size = (use_dynamic_block_size != 0);
    this->skip_streaming_head = (skip_streaming_head != 0);
}

Mosaic_attention::~Mosaic_attention() {
    cudaFreeHost(this->net_cpu_buffer);
    cudaFreeHost(this->blk);
    cudaFreeHost(this->cost);
    cudaFreeHost(this->task_indices);
}

void Mosaic_attention::alloc() {
    // Block mode allocated this; mosaic uses plane 0 of its own slab instead.
    cudaFreeHost(this->budget_cpu_buffer);
    this->budget_cpu_buffer = nullptr;

    // get_blk rewrites plane 0 in place: it IS the live budget.
    cudaMallocHost((void**)&this->net_cpu_buffer, this->num_reqs * this->q_head * 3 * sizeof(float));
    this->bgt_cpu_buffer = this->net_cpu_buffer;
    this->k_cpu_buffer = this->bgt_cpu_buffer + this->num_reqs * this->q_head;
    this->stream_cpu_buffer = this->k_cpu_buffer + this->num_reqs * this->q_head;

    cudaMallocHost((void**)&this->blk, this->num_reqs * this->kv_head * sizeof(int));
    cudaMallocHost((void**)&this->cost, this->num_reqs * this->kv_head * sizeof(float));
    cudaMallocHost((void**)&this->task_indices, this->num_reqs * this->kv_head * sizeof(int));
}

// The net's three planes D2H'd into the slab above; get_blk then rewrites
// plane 0 in place, so mosaic makes no budget H2D (the kernels read the host
// plane over UVA) and only the non-main workers get a device copy.
void Mosaic_attention::load_budget() {
    cudaMemcpy(this->net_cpu_buffer, this->budget_gpu_buffer, this->num_reqs * this->q_head * 3 * sizeof(float), cudaMemcpyDeviceToHost);
}

void Mosaic_attention::prepare_layer(int layer_idx, torch::Tensor& query, torch::Tensor& output, torch::Tensor& lse,
                                     bfloat16*& key_pt, bfloat16*& value_pt, bfloat16*& query_pt, bfloat16*& output_pt, float*& lse_pt) {
    this->prepare_layer_inputs(layer_idx, query, output, lse, key_pt, value_pt, query_pt, output_pt, lse_pt);
    this->load_budget();
}

void Mosaic_attention::init() {
    Block_attention::init();
}

void Mosaic_attention::sparse_cpu_attention(
    int layer_idx,
    torch::Tensor query,
    torch::Tensor output,
    torch::Tensor lse
) {
    bfloat16* key_pt = this->key_cache[layer_idx];
    bfloat16* value_pt = this->value_cache[layer_idx];

    auto query_float32 = query.to(torch::kFloat32);
    this->load_budget();
    cudaMemcpy(this->query_buffer, query_float32.data_ptr<float>(), this->curr_reqs * this->q_head * this->head_dim * sizeof(float), cudaMemcpyDeviceToHost);
    bfloat16* output_pt = static_cast<bfloat16 *>(output.data_ptr());
    float* lse_pt =  static_cast<float *>(lse.data_ptr());

    int kv_r = this->curr_reqs * this->kv_head;
    for (int i = 0; i < kv_r; ++i) {
        this->cost[i] = this->blk_table->get_blk(this->blk + i, this->bgt_cpu_buffer + i * this->kv_head_groups, this->k_cpu_buffer + i * this->kv_head_groups, this->stream_cpu_buffer + i * this->kv_head_groups, this->use_dynamic_block_size, this->skip_streaming_head);
        if (this->skip_streaming_head && this->cost[i] <= 1e-6) {
            lse.index_put_({i / this->kv_head , torch::indexing::Slice((i % this->kv_head) * this->kv_head_groups, ((i % this->kv_head) + 1) * this->kv_head_groups)}, -1e9);
        }
    }
    for (int i = 0; i < kv_r; ++i) {
        if (this->skip_streaming_head && this->cost[i] <= 1e-6) continue;

        bfloat16 *meta_key1_pt, *meta_key2_pt;
        int max_block_num;
        this->blk_table->get_metadata(layer_idx, this->blk[i], &meta_key1_pt, &meta_key2_pt, &max_block_num);
        static_cast<Block_attention_cpu*>(this->attn_cpu)->sparse_group_cpu_attention(
            this->query_buffer + i * this->kv_head_groups * this->head_dim,
            key_pt + i * this->max_length * this->head_dim,
            value_pt + i * this->max_length * this->head_dim,
            meta_key1_pt + i * max_block_num * this->head_dim,
            meta_key2_pt ? meta_key2_pt + i * max_block_num * this->head_dim : nullptr,
            output_pt + i * this->kv_head_groups * this->head_dim,
            lse_pt + i * this->kv_head_groups,
            this->bgt_cpu_buffer + i * this->kv_head_groups,
            this->blk[i],
            this->offload_length[i / this->kv_head] / this->blk[i]
        );
    }
    cudaDeviceSynchronize();
}

void Mosaic_attention::sparse_gpu_attention(
    int layer_idx,
    torch::Tensor query,
    torch::Tensor output,
    torch::Tensor lse
) {
    bfloat16* key_pt = this->key_cache[layer_idx];
    bfloat16* value_pt = this->value_cache[layer_idx];

    bfloat16* query_pt = static_cast<bfloat16 *>(query.data_ptr());
    this->load_budget();
    bfloat16* output_pt = static_cast<bfloat16 *>(output.data_ptr());
    float* lse_pt =  static_cast<float *>(lse.data_ptr());

    int kv_r = this->curr_reqs * this->kv_head;
    for (int i = 0; i < kv_r; ++i) {
        this->cost[i] = this->blk_table->get_blk(this->blk + i, this->bgt_cpu_buffer + i * this->kv_head_groups, this->k_cpu_buffer + i * this->kv_head_groups, this->stream_cpu_buffer + i * this->kv_head_groups, this->use_dynamic_block_size, this->skip_streaming_head);
        if (this->skip_streaming_head && this->cost[i] <= 1e-6) {
            lse.index_put_({i / this->kv_head , torch::indexing::Slice((i % this->kv_head) * this->kv_head_groups, ((i % this->kv_head) + 1) * this->kv_head_groups)}, -1e9);
        }
    }

    for (int i = 0; i < kv_r; ++i) {
        if (this->skip_streaming_head && this->cost[i] <= 1e-6) continue;

        bfloat16 *meta_key1_pt, *meta_key2_pt;
        int max_block_num;
        this->blk_table->get_metadata(layer_idx, this->blk[i], &meta_key1_pt, &meta_key2_pt, &max_block_num);

        static_cast<Block_attention_gpu*>(this->attn_gpu)->sparse_group_gpu_attention(
            query_pt + i * this->kv_head_groups * this->head_dim,
            key_pt + i * this->max_length * this->head_dim,
            value_pt + i * this->max_length * this->head_dim,
            meta_key1_pt + i * max_block_num * this->head_dim,
            meta_key2_pt ? meta_key2_pt + i * max_block_num * this->head_dim : nullptr,
            output_pt + i * this->kv_head_groups * this->head_dim,
            lse_pt + i * this->kv_head_groups,
            this->bgt_cpu_buffer + i * this->kv_head_groups,
            this->blk[i],
            this->offload_length[i / this->kv_head] / this->blk[i],
            i % this->stream_num,
            this->stream_ptr[i % this->stream_num]
        );
    }
    cudaDeviceSynchronize();
}

void Mosaic_attention::sparse_half_parallel_attention(
    int layer_idx,
    torch::Tensor query,
    torch::Tensor output,
    torch::Tensor lse)
{
    bfloat16 *key_pt, *value_pt, *query_pt, *output_pt;
    float* lse_pt;
    this->prepare_layer(layer_idx, query, output, lse, key_pt, value_pt, query_pt, output_pt, lse_pt);

    int kv_r = this->curr_reqs * this->kv_head;
    for (int i = 0; i < kv_r; ++i) {
        this->cost[i] = this->blk_table->get_blk(this->blk + i, this->bgt_cpu_buffer + i * this->kv_head_groups, this->k_cpu_buffer + i * this->kv_head_groups, this->stream_cpu_buffer + i * this->kv_head_groups, this->use_dynamic_block_size, this->skip_streaming_head);
    }

    // Static split: CPU takes chunk 0, each GPU worker the next.
    int n_workers = (int)this->gpu_workers.size();
    int chunk = (kv_r + n_workers) / (n_workers + 1);
    std::vector<std::vector<int>> bin_tasks(n_workers + 1);
    for (int i = 0; i < kv_r; ++i) {
        if (this->skip_streaming_head && this->cost[i] <= 1e-6) continue;
        bin_tasks[std::min(i / chunk, n_workers)].push_back(i);
    }

    std::vector<std::future<void>> futures;
    for (int w = 0; w < n_workers; ++w) {
        GpuWorkerContext* ctx = this->gpu_workers[w];
        ctx->completed_tasks = bin_tasks[w + 1];
        futures.push_back(this->post_gpu_tasks(ctx, ctx->completed_tasks, layer_idx, key_pt, value_pt, query_pt, this->blk,
                                               this->bgt_cpu_buffer, this->bgt_cpu_buffer));
    }

    for (int i : bin_tasks[0]) {
        this->run_cpu_task(i, layer_idx, this->blk[i], key_pt, value_pt, this->bgt_cpu_buffer);
    }
    for (auto& fut : futures) fut.get();
    this->copy_back_results(output_pt, lse_pt);
    this->apply_streaming_sentinel(lse, kv_r);
}

void Mosaic_attention::sparse_auto_parallel_attention(
    int layer_idx,
    torch::Tensor query,
    torch::Tensor output,
    torch::Tensor lse)
{
    bfloat16 *key_pt, *value_pt, *query_pt, *output_pt;
    float* lse_pt;
    this->prepare_layer(layer_idx, query, output, lse, key_pt, value_pt, query_pt, output_pt, lse_pt);

    int kv_r = this->curr_reqs * this->kv_head;
    for (int i = 0; i < kv_r; ++i) {
        // scale by each head's own length
        this->cost[i] = this->offload_length[i / this->kv_head] * this->blk_table->get_blk(this->blk + i, this->bgt_cpu_buffer + i * this->kv_head_groups, this->k_cpu_buffer + i * this->kv_head_groups, this->stream_cpu_buffer + i * this->kv_head_groups, this->use_dynamic_block_size, this->skip_streaming_head);
    }

    int num_tasks = 0;
    for (int i = 0; i < kv_r; ++i) {
        if (!(this->skip_streaming_head && this->cost[i] <= 1e-6)) {
            this->task_indices[num_tasks++] = i;
        }
    }
    std::sort(this->task_indices, this->task_indices + num_tasks, [this](int a, int b) {
        return this->cost[a] > this->cost[b];
    });

    // Dynamic allocation (the original algorithm, over N GPU workers): one
    // shared atomic counter, pulled in priority (cost) order.
    std::atomic<int> task_count{0};
    std::vector<std::future<void>> futures;
    for (GpuWorkerContext* ctx : this->gpu_workers) {
        ctx->completed_tasks.clear();
        futures.push_back(this->post_gpu_tasks(ctx, ctx->completed_tasks, layer_idx, key_pt, value_pt, query_pt, this->blk,
                                               this->bgt_cpu_buffer, this->bgt_cpu_buffer,
                                               &task_count, this->task_indices, num_tasks));
    }

    while (true) {
        int idx = task_count.fetch_add(1);
        if (idx >= num_tasks) break;
        int i = this->task_indices[idx];
        this->run_cpu_task(i, layer_idx, this->blk[i], key_pt, value_pt, this->bgt_cpu_buffer);
    }
    for (auto& fut : futures) fut.get();
    this->copy_back_results(output_pt, lse_pt);
    this->apply_streaming_sentinel(lse, kv_r);
}

void Mosaic_attention::sparse_static_parallel_attention(
    int layer_idx,
    torch::Tensor query,
    torch::Tensor output,
    torch::Tensor lse)
{
    bfloat16 *key_pt, *value_pt, *query_pt, *output_pt;
    float* lse_pt;
    this->prepare_layer(layer_idx, query, output, lse, key_pt, value_pt, query_pt, output_pt, lse_pt);

    int kv_r = this->curr_reqs * this->kv_head;
    for (int i = 0; i < kv_r; ++i) {
        this->cost[i] = this->blk_table->get_blk(this->blk + i, this->bgt_cpu_buffer + i * this->kv_head_groups, this->k_cpu_buffer + i * this->kv_head_groups, this->stream_cpu_buffer + i * this->kv_head_groups, this->use_dynamic_block_size, this->skip_streaming_head);
    }

    int num_tasks = 0;
    for (int i = 0; i < kv_r; ++i) {
        if (!(this->skip_streaming_head && this->cost[i] <= 1e-6)) {
            this->task_indices[num_tasks++] = i;
        }
    }
    std::sort(this->task_indices, this->task_indices + num_tasks, [this](int a, int b) {
        return this->offload_length[a / this->kv_head] > this->offload_length[b / this->kv_head];
    });

    // Length-based allocation (the original algorithm, over N GPU workers):
    // greedy LPT by offload length, ties preferring the CPU.
    int n_workers = (int)this->gpu_workers.size();
    int n_bins = n_workers + 1;
    std::vector<std::vector<int>> bin_tasks(n_bins);
    std::vector<long long> bin_load(n_bins, 0);
    for (int idx = 0; idx < num_tasks; ++idx) {
        int i = this->task_indices[idx];
        long long weight = this->offload_length[i / this->kv_head];
        int best = 0;
        for (int b = 1; b < n_bins; ++b) {
            if (bin_load[b] < bin_load[best]) best = b;
        }
        bin_tasks[best].push_back(i);
        bin_load[best] += weight;
    }

    std::vector<std::future<void>> futures;
    for (int w = 0; w < n_workers; ++w) {
        GpuWorkerContext* ctx = this->gpu_workers[w];
        ctx->completed_tasks = bin_tasks[w + 1];
        futures.push_back(this->post_gpu_tasks(ctx, ctx->completed_tasks, layer_idx, key_pt, value_pt, query_pt, this->blk,
                                               this->bgt_cpu_buffer, this->bgt_cpu_buffer));
    }

    for (int i : bin_tasks[0]) {
        this->run_cpu_task(i, layer_idx, this->blk[i], key_pt, value_pt, this->bgt_cpu_buffer);
    }
    for (auto& fut : futures) fut.get();
    this->copy_back_results(output_pt, lse_pt);
    this->apply_streaming_sentinel(lse, kv_r);
}

// Streaming-head sentinel: skipped heads carry -1e9 in lse so the Python-side
// merge_state ignores them. Applied after copy_back_results so the H2D cannot
// overwrite it.
void Mosaic_attention::apply_streaming_sentinel(torch::Tensor& lse, int kv_r) {
    if (!this->skip_streaming_head) return;
    for (int i = 0; i < kv_r; ++i) {
        if (this->cost[i] <= 1e-6) {
            lse.index_put_({i / this->kv_head, torch::indexing::Slice((i % this->kv_head) * this->kv_head_groups, ((i % this->kv_head) + 1) * this->kv_head_groups)}, -1e9);
        }
    }
}

PYBIND11_MODULE(_attention, m) {
    py::class_<attention>(m, "attention")
        .def(py::init<int, int, int, int, int, int>(),
            py::arg("num_layers"), py::arg("num_reqs"), py::arg("q_head"), py::arg("kv_head"), py::arg("max_length"), py::arg("head_dim"))
        .def("init", &attention::init)
        .def("fill_kv", &attention::fill_kv)
        .def("full_cpu_attention", &attention::full_cpu_attention)
        .def("full_gpu_attention", &attention::full_gpu_attention)
        .def("clear", &attention::clear);

    py::class_<Block_attention>(m, "Block_attention")
        .def(py::init<int, int, int, int, int, int, int, torch::Tensor, torch::Tensor, torch::Tensor, std::string, std::vector<int>>(),
            py::arg("num_layers"), py::arg("num_reqs"), py::arg("q_head"), py::arg("kv_head"), py::arg("max_length"), py::arg("head_dim"), py::arg("block_size"),
            py::arg("blk_list"), py::arg("offload_flag_list"), py::arg("budget_buffer"),
            py::arg("metadata_method") = std::string("quest"),
            py::arg("devices") = std::vector<int>())
        .def("init", &Block_attention::init)
        .def("fill_kv", &Block_attention::fill_kv)
        .def("fill_metadata", &Block_attention::fill_metadata,
            py::arg("layer_idx"), py::arg("req_id"), py::arg("blk"), py::arg("key1"), py::arg("key2"))
        .def("sparse_cpu_attention", &Block_attention::sparse_cpu_attention)
        .def("sparse_gpu_attention", &Block_attention::sparse_gpu_attention)
        .def("sparse_half_parallel_attention", &Block_attention::sparse_half_parallel_attention, py::call_guard<py::gil_scoped_release>())
        .def("full_cpu_attention", &Block_attention::full_cpu_attention)
        .def("full_gpu_attention", &Block_attention::full_gpu_attention)
        .def("clear", &Block_attention::clear);

    py::class_<Mosaic_attention>(m, "Mosaic_attention")
        .def(py::init<int, int, int, int, int, int, int, torch::Tensor, torch::Tensor, torch::Tensor, int, int, std::string, std::vector<int>>(),
            py::arg("num_layers"), py::arg("num_reqs"), py::arg("q_head"), py::arg("kv_head"), py::arg("max_length"), py::arg("head_dim"), py::arg("block_size"),
            py::arg("blk_list"), py::arg("offload_flag_list"), py::arg("budget_buffer"), py::arg("use_dynamic_block_size"), py::arg("skip_streaming_head"),
            py::arg("metadata_method") = std::string("quest"),
            py::arg("devices") = std::vector<int>())
        .def("init", &Mosaic_attention::init)
        .def("fill_kv", &Mosaic_attention::fill_kv)
        .def("fill_metadata", &Mosaic_attention::fill_metadata,
            py::arg("layer_idx"), py::arg("req_id"), py::arg("blk"), py::arg("key1"), py::arg("key2"))
        .def("sparse_cpu_attention", &Mosaic_attention::sparse_cpu_attention)
        .def("sparse_gpu_attention", &Mosaic_attention::sparse_gpu_attention)
        .def("sparse_half_parallel_attention", &Mosaic_attention::sparse_half_parallel_attention, py::call_guard<py::gil_scoped_release>())
        .def("sparse_auto_parallel_attention", &Mosaic_attention::sparse_auto_parallel_attention, py::call_guard<py::gil_scoped_release>())
        .def("sparse_static_parallel_attention", &Mosaic_attention::sparse_static_parallel_attention, py::call_guard<py::gil_scoped_release>())
        .def("full_cpu_attention", &Mosaic_attention::full_cpu_attention)
        .def("full_gpu_attention", &Mosaic_attention::full_gpu_attention)
        .def("clear", &Mosaic_attention::clear);
}
