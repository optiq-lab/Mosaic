#pragma once

#include <vector>
#include <unordered_map>
#include <torch/torch.h>
#include "fbgemm/FbgemmConvert.h"
#include <cuda_runtime.h>

using namespace fbgemm;

// Per-block metadata aggregation method.
enum class MetaMethod : int {
    Quest = 0,   // per-block max/min vectors (2 token slots)
    Mean = 1,    // per-block mean vector (1 token slot)
    InfLLM = 2   // per-block representative-key pair (2 token slots)
};

// Number of representative keys per block for "infllm": the kReprTopk keys with
// the highest local-attention significance in the block, NOT averaged and
// scored as the double-load sum q·k1 + q·k2. Fixed, not configurable; Python
// (mosaic/model/metadata.py) uses the same value when extracting metadata.
static constexpr int kReprTopk = 2;


class BlockMeta {
public:
    int block_size;
    int max_block_num;
    bool offload_flag;

    BlockMeta(int block_size, int max_block_num, bool offload_flag=true);
    virtual ~BlockMeta();
};

// Quest: the per-block max and min vectors.
class QuestBlockMeta : public BlockMeta {
public:
    bfloat16* max_key;
    bfloat16* min_key;

    QuestBlockMeta(int block_size, int max_block_num, size_t Bytes, bool offload_flag=true);
    ~QuestBlockMeta() override;
};

// Mean: the single per-block mean vector.
class MeanBlockMeta : public BlockMeta {
public:
    bfloat16* mean_key;

    MeanBlockMeta(int block_size, int max_block_num, size_t Bytes, bool offload_flag=true);
    ~MeanBlockMeta() override;
};

// InfLLM: the pair of representative keys (see kReprTopk).
class InfLLMBlockMeta : public BlockMeta {
public:
    bfloat16* repr_key1;
    bfloat16* repr_key2;

    InfLLMBlockMeta(int block_size, int max_block_num, size_t Bytes, bool offload_flag=true);
    ~InfLLMBlockMeta() override;
};

// Per-layer map from block_size to the metadata buffers of that granularity.
// Shared bookkeeping (alloc / get_blk / find_meta) lives here; each method
// supplies its own metadata type, fill, cost factor and accessor, so nothing
// falls back on a base-class default.
class BlockMetaTable {
protected:
    const int num_layers;
    const int num_reqs;
    const int kv_head;
    const int head_dim;
    const int max_length;
    const int kv_head_groups;

    std::vector<std::unordered_map<int, BlockMeta*>> metadata;

    int block_size;

    // Factory for the method-specific BlockMeta subtype. Called through alloc()
    // from init_tables(), so a derived table must call init_tables() from its
    // own constructor body: virtual dispatch is sealed during base construction.
    virtual BlockMeta* make_block_meta(int block_size, int max_block_num, size_t Bytes, bool offload_flag) = 0;

    // Allocates metadata for every (layer, block_size) pair of blk_list.
    void init_tables(torch::Tensor blk_list, torch::Tensor offload_flag_list);

    BlockMeta* find_meta(int layer_idx, int block_size) const;

public:
    BlockMetaTable(const int num_layers, const int num_reqs, const int kv_head, const int kv_head_groups, const int head_dim, const int max_length, int block_size);
    virtual ~BlockMetaTable();

    void alloc(int layer_idx, int block_size, bool offload_flag=true);
    // key1 is the primary tensor; key2 the secondary one. key2 must be
    // non-empty for quest (min) and infllm (second representative key), and
    // empty (numel() == 0) for mean.
    virtual void fill(int layer_idx, int req_id, int blk, torch::Tensor key1, torch::Tensor key2) = 0;

    // Cost of reading one block's metadata, relative to the block size.
    virtual float block_cost_factor() const = 0;
    float get_blk(int* blk, float* bgt_buffer, float* k_buffer, float* stream_buffer, bool use_dynamic_block_size, bool skip_streaming_head);
    // This table's metadata pointers, in primary/secondary order; key2 is
    // nullptr for mean.
    virtual bool get_metadata(int layer_idx, int block_size, bfloat16** key1_ptr, bfloat16** key2_ptr, int* max_block_num_ptr) = 0;
};

class QuestBlockMetaTable : public BlockMetaTable {
public:
    QuestBlockMetaTable(const int num_layers, const int num_reqs, const int kv_head, const int kv_head_groups, const int head_dim, const int max_length, torch::Tensor blk_list, torch::Tensor offload_flag_list, int block_size);

    BlockMeta* make_block_meta(int block_size, int max_block_num, size_t Bytes, bool offload_flag) override;
    void fill(int layer_idx, int req_id, int blk, torch::Tensor key1, torch::Tensor key2) override;
    float block_cost_factor() const override { return 1.0f; }
    bool get_metadata(int layer_idx, int block_size, bfloat16** key1_ptr, bfloat16** key2_ptr, int* max_block_num_ptr) override;
};

class MeanBlockMetaTable : public BlockMetaTable {
public:
    MeanBlockMetaTable(const int num_layers, const int num_reqs, const int kv_head, const int kv_head_groups, const int head_dim, const int max_length, torch::Tensor blk_list, torch::Tensor offload_flag_list, int block_size);

    BlockMeta* make_block_meta(int block_size, int max_block_num, size_t Bytes, bool offload_flag) override;
    void fill(int layer_idx, int req_id, int blk, torch::Tensor key1, torch::Tensor key2) override;
    float block_cost_factor() const override { return 0.5f; }
    bool get_metadata(int layer_idx, int block_size, bfloat16** key1_ptr, bfloat16** key2_ptr, int* max_block_num_ptr) override;
};

class InfLLMBlockMetaTable : public BlockMetaTable {
public:
    InfLLMBlockMetaTable(const int num_layers, const int num_reqs, const int kv_head, const int kv_head_groups, const int head_dim, const int max_length, torch::Tensor blk_list, torch::Tensor offload_flag_list, int block_size);

    BlockMeta* make_block_meta(int block_size, int max_block_num, size_t Bytes, bool offload_flag) override;
    void fill(int layer_idx, int req_id, int blk, torch::Tensor key1, torch::Tensor key2) override;
    float block_cost_factor() const override { return 1.0f; }
    bool get_metadata(int layer_idx, int block_size, bfloat16** key1_ptr, bfloat16** key2_ptr, int* max_block_num_ptr) override;
};
