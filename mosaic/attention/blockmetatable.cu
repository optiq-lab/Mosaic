#include "blockmetatable.h"
#include <string>
#include <stdexcept>
#include <cuda_runtime.h>

static void check_cuda(cudaError_t err, const char* what) {
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string(what) + " failed: " + cudaGetErrorString(err));
    }
}

BlockMeta::BlockMeta(int block_size, int max_block_num, bool offload_flag) {
    this->block_size = block_size;
    this->max_block_num = max_block_num;
    this->offload_flag = offload_flag;
}

BlockMeta::~BlockMeta() {
}

QuestBlockMeta::QuestBlockMeta(int block_size, int max_block_num, size_t Bytes, bool offload_flag)
    : BlockMeta(block_size, max_block_num, offload_flag) {
    if (this->offload_flag) {
        check_cuda(cudaMallocHost((void**)&this->max_key, Bytes), "cudaMallocHost");
        check_cuda(cudaMallocHost((void**)&this->min_key, Bytes), "cudaMallocHost");
    } else {
        check_cuda(cudaMalloc((void**)&this->max_key, Bytes), "cudaMalloc");
        check_cuda(cudaMalloc((void**)&this->min_key, Bytes), "cudaMalloc");
    }
}

QuestBlockMeta::~QuestBlockMeta() {
    if (this->offload_flag) {
        cudaFreeHost(this->max_key);
        cudaFreeHost(this->min_key);
    } else {
        cudaFree(this->max_key);
        cudaFree(this->min_key);
    }
}

MeanBlockMeta::MeanBlockMeta(int block_size, int max_block_num, size_t Bytes, bool offload_flag)
    : BlockMeta(block_size, max_block_num, offload_flag) {
    if (this->offload_flag) {
        check_cuda(cudaMallocHost((void**)&this->mean_key, Bytes), "cudaMallocHost");
    } else {
        check_cuda(cudaMalloc((void**)&this->mean_key, Bytes), "cudaMalloc");
    }
}

MeanBlockMeta::~MeanBlockMeta() {
    if (this->offload_flag) {
        cudaFreeHost(this->mean_key);
    } else {
        cudaFree(this->mean_key);
    }
}

InfLLMBlockMeta::InfLLMBlockMeta(int block_size, int max_block_num, size_t Bytes, bool offload_flag)
    : BlockMeta(block_size, max_block_num, offload_flag) {
    if (this->offload_flag) {
        check_cuda(cudaMallocHost((void**)&this->repr_key1, Bytes), "cudaMallocHost");
        check_cuda(cudaMallocHost((void**)&this->repr_key2, Bytes), "cudaMallocHost");
    } else {
        check_cuda(cudaMalloc((void**)&this->repr_key1, Bytes), "cudaMalloc");
        check_cuda(cudaMalloc((void**)&this->repr_key2, Bytes), "cudaMalloc");
    }
}

InfLLMBlockMeta::~InfLLMBlockMeta() {
    if (this->offload_flag) {
        cudaFreeHost(this->repr_key1);
        cudaFreeHost(this->repr_key2);
    } else {
        cudaFree(this->repr_key1);
        cudaFree(this->repr_key2);
    }
}

BlockMetaTable::BlockMetaTable(const int num_layers, const int num_reqs, const int kv_head, const int kv_head_groups, const int head_dim, const int max_length, int block_size)
    : num_layers(num_layers), num_reqs(num_reqs), kv_head(kv_head), kv_head_groups(kv_head_groups), head_dim(head_dim), max_length(max_length), block_size(block_size)
{
    metadata.resize(num_layers);
}

BlockMetaTable::~BlockMetaTable() {
    for (auto& layer_meta : metadata) {
        for (auto& kv : layer_meta) {
            delete kv.second;
        }
        layer_meta.clear();
    }
    metadata.clear();
}

void BlockMetaTable::init_tables(torch::Tensor blk_list, torch::Tensor offload_flag_list) {
    const int* blk_ptr = blk_list.data_ptr<int>();
    const bool* offload_ptr = offload_flag_list.data_ptr<bool>();
    int blk_num = blk_list.numel();
    for (int layer_idx = 0; layer_idx < num_layers; layer_idx++) {
        for (int i = 0; i < blk_num; ++i) {
            this->alloc(layer_idx, blk_ptr[i], offload_ptr[i]);
        }
    }
}

void BlockMetaTable::alloc(int layer_idx, int block_size, bool offload_flag) {
    int max_block_num = this->max_length / block_size;
    if (max_block_num <= 0) return;

    auto& layer_meta = this->metadata[layer_idx];
    // blk_list may repeat a block size. The first table wins: rebuilding it
    // would strand the existing buffers, and building a second one only for
    // emplace to drop it would strand the new ones.
    if (layer_meta.count(block_size) != 0) return;

    size_t Bytes = static_cast<size_t>(this->num_reqs) * this->kv_head * max_block_num * this->head_dim * sizeof(bfloat16);
    layer_meta.emplace(block_size, this->make_block_meta(block_size, max_block_num, Bytes, offload_flag));
}

BlockMeta* BlockMetaTable::find_meta(int layer_idx, int block_size) const {
    if (layer_idx < 0 || layer_idx >= this->num_layers) {
        throw std::out_of_range("Invalid layer_idx");
    }

    auto it = metadata[layer_idx].find(block_size);
    if (it == metadata[layer_idx].end() || it->second == nullptr) {
        throw std::runtime_error("BlockMeta not found for given block_size");
    }

    return it->second;
}

// Copies one kv-head slice of metadata from a device tensor into the table.
static void copy_meta_buffer(bfloat16* dst, const bfloat16* src, size_t copy_bytes, bool offload_flag) {
    if (offload_flag) {
        check_cuda(cudaMemcpy(dst, src, copy_bytes, cudaMemcpyDeviceToHost), "cudaMemcpy");
    } else {
        check_cuda(cudaMemcpy(dst, src, copy_bytes, cudaMemcpyDeviceToDevice), "cudaMemcpy");
    }
}

QuestBlockMetaTable::QuestBlockMetaTable(const int num_layers, const int num_reqs, const int kv_head, const int kv_head_groups, const int head_dim, const int max_length, torch::Tensor blk_list, torch::Tensor offload_flag_list, int block_size)
    : BlockMetaTable(num_layers, num_reqs, kv_head, kv_head_groups, head_dim, max_length, block_size)
{
    this->init_tables(blk_list, offload_flag_list);
}

BlockMeta* QuestBlockMetaTable::make_block_meta(int block_size, int max_block_num, size_t Bytes, bool offload_flag) {
    return new QuestBlockMeta(block_size, max_block_num, Bytes, offload_flag);
}

void QuestBlockMetaTable::fill(int layer_idx, int req_id, int blk, torch::Tensor key1, torch::Tensor key2) {
    if (key2.numel() == 0) {
        throw std::runtime_error("quest metadata fill requires both key1 (max) and key2 (min)");
    }

    // The per-head copy below assumes a contiguous [req, kv_head, block_num,
    // head_dim] layout. Accept any caller layout (e.g. sliced views) and
    // materialize contiguous copies instead of silently misreading strides.
    key1 = key1.contiguous();
    key2 = key2.contiguous();

    bfloat16* key1_ptr_tmp;
    bfloat16* key2_ptr_tmp;
    int max_block_num;
    bool offload_flag = this->get_metadata(layer_idx, blk, &key1_ptr_tmp, &key2_ptr_tmp, &max_block_num);

    int offload_block_num = key1.size(-2);
    size_t copy_bytes = offload_block_num * head_dim * sizeof(bfloat16);
    for (int h = 0; h < kv_head; ++h) {
        bfloat16* dst_key1_ptr = key1_ptr_tmp + (req_id * kv_head + h) * max_block_num * head_dim;
        bfloat16* dst_key2_ptr = key2_ptr_tmp + (req_id * kv_head + h) * max_block_num * head_dim;
        const bfloat16* src_key1_ptr = static_cast<bfloat16*>(key1.data_ptr()) + h * offload_block_num * head_dim;
        const bfloat16* src_key2_ptr = static_cast<bfloat16*>(key2.data_ptr()) + h * offload_block_num * head_dim;

        copy_meta_buffer(dst_key1_ptr, src_key1_ptr, copy_bytes, offload_flag);
        copy_meta_buffer(dst_key2_ptr, src_key2_ptr, copy_bytes, offload_flag);
    }
}

bool QuestBlockMetaTable::get_metadata(int layer_idx, int block_size, bfloat16** key1_ptr, bfloat16** key2_ptr, int* max_block_num_ptr) {
    QuestBlockMeta* meta = static_cast<QuestBlockMeta*>(this->find_meta(layer_idx, block_size));
    *key1_ptr = meta->max_key;
    *key2_ptr = meta->min_key;
    *max_block_num_ptr = meta->max_block_num;

    return meta->offload_flag;
}

MeanBlockMetaTable::MeanBlockMetaTable(const int num_layers, const int num_reqs, const int kv_head, const int kv_head_groups, const int head_dim, const int max_length, torch::Tensor blk_list, torch::Tensor offload_flag_list, int block_size)
    : BlockMetaTable(num_layers, num_reqs, kv_head, kv_head_groups, head_dim, max_length, block_size)
{
    this->init_tables(blk_list, offload_flag_list);
}

BlockMeta* MeanBlockMetaTable::make_block_meta(int block_size, int max_block_num, size_t Bytes, bool offload_flag) {
    return new MeanBlockMeta(block_size, max_block_num, Bytes, offload_flag);
}

void MeanBlockMetaTable::fill(int layer_idx, int req_id, int blk, torch::Tensor key1, torch::Tensor key2) {
    if (key2.numel() != 0) {
        throw std::runtime_error("mean metadata fill requires only key1 (the mean); key2 must be empty");
    }

    // Same contiguous-layout contract as QuestBlockMetaTable::fill (no-op for
    // the empty key2).
    key1 = key1.contiguous();
    key2 = key2.contiguous();

    bfloat16* key1_ptr_tmp;
    bfloat16* key2_ptr_tmp;
    int max_block_num;
    bool offload_flag = this->get_metadata(layer_idx, blk, &key1_ptr_tmp, &key2_ptr_tmp, &max_block_num);

    int offload_block_num = key1.size(-2);
    size_t copy_bytes = offload_block_num * head_dim * sizeof(bfloat16);
    for (int h = 0; h < kv_head; ++h) {
        bfloat16* dst_key1_ptr = key1_ptr_tmp + (req_id * kv_head + h) * max_block_num * head_dim;
        const bfloat16* src_key1_ptr = static_cast<bfloat16*>(key1.data_ptr()) + h * offload_block_num * head_dim;

        copy_meta_buffer(dst_key1_ptr, src_key1_ptr, copy_bytes, offload_flag);
    }
}

bool MeanBlockMetaTable::get_metadata(int layer_idx, int block_size, bfloat16** key1_ptr, bfloat16** key2_ptr, int* max_block_num_ptr) {
    MeanBlockMeta* meta = static_cast<MeanBlockMeta*>(this->find_meta(layer_idx, block_size));
    *key1_ptr = meta->mean_key;
    *key2_ptr = nullptr;
    *max_block_num_ptr = meta->max_block_num;

    return meta->offload_flag;
}

InfLLMBlockMetaTable::InfLLMBlockMetaTable(const int num_layers, const int num_reqs, const int kv_head, const int kv_head_groups, const int head_dim, const int max_length, torch::Tensor blk_list, torch::Tensor offload_flag_list, int block_size)
    : BlockMetaTable(num_layers, num_reqs, kv_head, kv_head_groups, head_dim, max_length, block_size)
{
    this->init_tables(blk_list, offload_flag_list);
}

BlockMeta* InfLLMBlockMetaTable::make_block_meta(int block_size, int max_block_num, size_t Bytes, bool offload_flag) {
    return new InfLLMBlockMeta(block_size, max_block_num, Bytes, offload_flag);
}

void InfLLMBlockMetaTable::fill(int layer_idx, int req_id, int blk, torch::Tensor key1, torch::Tensor key2) {
    if (key2.numel() == 0) {
        throw std::runtime_error("infllm metadata fill requires both key1 and key2 (representative keys)");
    }

    // Same contiguous-layout contract as QuestBlockMetaTable::fill. The
    // caller's representative keys come from a top-2 gather slice
    // (mosaic/model/metadata.py) and are non-contiguous views; materialize
    // them before the per-head linear copy.
    key1 = key1.contiguous();
    key2 = key2.contiguous();

    bfloat16* key1_ptr_tmp;
    bfloat16* key2_ptr_tmp;
    int max_block_num;
    bool offload_flag = this->get_metadata(layer_idx, blk, &key1_ptr_tmp, &key2_ptr_tmp, &max_block_num);

    int offload_block_num = key1.size(-2);
    size_t copy_bytes = offload_block_num * head_dim * sizeof(bfloat16);
    for (int h = 0; h < kv_head; ++h) {
        bfloat16* dst_key1_ptr = key1_ptr_tmp + (req_id * kv_head + h) * max_block_num * head_dim;
        bfloat16* dst_key2_ptr = key2_ptr_tmp + (req_id * kv_head + h) * max_block_num * head_dim;
        const bfloat16* src_key1_ptr = static_cast<bfloat16*>(key1.data_ptr()) + h * offload_block_num * head_dim;
        const bfloat16* src_key2_ptr = static_cast<bfloat16*>(key2.data_ptr()) + h * offload_block_num * head_dim;

        copy_meta_buffer(dst_key1_ptr, src_key1_ptr, copy_bytes, offload_flag);
        copy_meta_buffer(dst_key2_ptr, src_key2_ptr, copy_bytes, offload_flag);
    }
}

bool InfLLMBlockMetaTable::get_metadata(int layer_idx, int block_size, bfloat16** key1_ptr, bfloat16** key2_ptr, int* max_block_num_ptr) {
    InfLLMBlockMeta* meta = static_cast<InfLLMBlockMeta*>(this->find_meta(layer_idx, block_size));
    *key1_ptr = meta->repr_key1;
    *key2_ptr = meta->repr_key2;
    *max_block_num_ptr = meta->max_block_num;

    return meta->offload_flag;
}

float BlockMetaTable::get_blk(int* blk, float* bgt_buffer, float* k_buffer, float* stream_buffer, bool use_dynamic_block_size, bool skip_streaming_head) {

    bool SKIP = true;
    float res_cost = 1e9f;

    float k_sum = 0.0f, bgt_sum = 0.0f;
    for (int h = 0; h < this->kv_head_groups; ++h) {
        if (stream_buffer[h] < 0.5) {
            SKIP = false;
        }
        k_sum += k_buffer[h];
        bgt_sum += bgt_buffer[h];
    }

    if (use_dynamic_block_size) {
        auto& layer_meta = this->metadata[0];
        for (auto& kv : layer_meta) {
            int block_size_tmp = kv.first;
            float cost = this->block_cost_factor() / block_size_tmp + bgt_sum + k_sum * (log2f(block_size_tmp) - 4);
            if (cost < res_cost) res_cost = cost, *blk = block_size_tmp;
        }
    } else {
        *blk = this->block_size;
        res_cost = this->block_cost_factor() / block_size + bgt_sum + k_sum * (log2f(*blk) - 4);
    }
    for (int h = 0; h < this->kv_head_groups; ++h) {
        bgt_buffer[h] += k_buffer[h] * (log2f(*blk) - 4);
    }

    if (skip_streaming_head && SKIP) res_cost = 0;
    return res_cost;
}
