#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include <cuda_runtime.h>

#include "memory/kv_cache_backend.h"
#include "memory/paged_kv_cache.h"
#include "model/model_config.h"
#include "runtime/attention_metadata.h"

namespace mytrue_vllm {

struct ModelStepOutput {
  std::int32_t argmax_token_id = -1;
  std::int32_t processed_tokens = 0;
  std::int32_t kv_cache_seq_len = 0;
  std::int32_t kv_cache_logical_block_count = 0;
  std::string attention_backend;
  std::vector<std::int32_t> actual_decode_block_table;
  std::int32_t actual_decode_query_position = -1;
  std::int32_t actual_decode_kv_seq_len = 0;
  bool has_actual_decode_metadata = false;
};

struct PackedPrefillSegmentForwardInput {
  std::int32_t sequence_id = -1;
  std::int32_t chunk_start = 0;
  std::int32_t chunk_end = 0;
};

struct PrefillGraphBatchHostInput {
  std::vector<std::int32_t> token_ids;
  std::vector<std::int32_t> token_positions;
  std::vector<std::int32_t> entry_indptr;
  std::vector<std::int32_t> request_slots;
  std::vector<std::int32_t> sequence_ids;
  std::vector<std::int32_t> chunk_starts;
  std::vector<std::int32_t> chunk_ends;
};

struct PrefillGraphBatchDeviceView {
  const std::int32_t* token_ids = nullptr;
  const std::int32_t* token_positions = nullptr;
  const std::int32_t* entry_indptr = nullptr;
  const std::int32_t* request_slots = nullptr;
  const std::int32_t* sequence_ids = nullptr;
  const std::int32_t* chunk_starts = nullptr;
  const std::int32_t* chunk_ends = nullptr;
};

struct PrefillGraphBatchResultView {
  std::int32_t* argmax_token_ids = nullptr;
  std::int32_t* processed_tokens = nullptr;
  std::int32_t* kv_cache_seq_lens = nullptr;
  std::int32_t* kv_cache_logical_block_counts = nullptr;
};

struct DecodeGraphBatchHostInput {
  std::vector<std::int32_t> token_ids;
  std::vector<std::int32_t> positions;
  std::vector<std::int32_t> sequence_ids;
  std::vector<std::int32_t> kv_seq_lens;
  std::vector<std::int32_t> block_table_indptr;
  std::vector<std::int32_t> block_tables;
};

struct DecodeGraphBatchLayout {
  std::vector<std::int32_t> block_table_indptr;
  std::int32_t batch_size = 0;
};

struct DecodeGraphBatchDeviceView {
  const std::int32_t* token_ids = nullptr;
  const std::int32_t* positions = nullptr;
  const std::int32_t* sequence_ids = nullptr;
  const std::int32_t* kv_seq_lens = nullptr;
  const std::int32_t* logical_block_counts = nullptr;
  const std::int32_t* block_tables = nullptr;
};

struct DecodeGraphEntryResult {
  std::int32_t argmax_token_id = -1;
  std::int32_t kv_cache_seq_len = 0;
  std::int32_t kv_cache_logical_block_count = 0;
};

struct DecodeGraphEntryResultView {
  std::int32_t* argmax_token_ids = nullptr;
  std::int32_t* kv_cache_seq_lens = nullptr;
  std::int32_t* kv_cache_logical_block_counts = nullptr;
};

class CausalLMModel {
 public:
  virtual ~CausalLMModel() = default;

  virtual void Load(const std::string& model_dir) = 0;
  virtual ModelStepOutput ForwardPrefillArgmax(
      const std::vector<std::int32_t>& prompt_token_ids,
      KVCacheBackend& kv_cache,
      cudaStream_t compute_stream,
      std::int32_t sequence_id = -1) = 0;
  virtual ModelStepOutput ForwardPrefillArgmax(
      const std::vector<std::int32_t>& prompt_token_ids,
      KVCacheBackend& kv_cache,
      std::int32_t sequence_id = -1) = 0;
  virtual ModelStepOutput ForwardPrefillChunkArgmax(
      const std::vector<std::int32_t>& prompt_token_ids,
      std::int32_t start,
      std::int32_t end,
      KVCacheBackend& kv_cache,
      cudaStream_t compute_stream,
      std::int32_t sequence_id = -1) = 0;
  virtual ModelStepOutput ForwardPrefillChunkArgmax(
      const std::vector<std::int32_t>& prompt_token_ids,
      std::int32_t start,
      std::int32_t end,
      KVCacheBackend& kv_cache,
      std::int32_t sequence_id = -1) = 0;
  virtual ModelStepOutput ForwardPrefillChunkTokensArgmax(
      const std::vector<std::int32_t>& chunk_token_ids,
      std::int32_t chunk_start,
      KVCacheBackend& kv_cache,
      cudaStream_t compute_stream,
      std::int32_t sequence_id = -1) = 0;
  virtual std::vector<ModelStepOutput> ForwardPrefillGraphBatchArgmax(
      const PrefillGraphBatchHostInput& host_input,
      PagedKVCache& kv_cache,
      cudaStream_t compute_stream) = 0;
  virtual std::vector<ModelStepOutput> ForwardPackedPrefillGroupArgmax(
      const std::vector<PackedPrefillSegmentForwardInput>& segments,
      const std::vector<std::int32_t>& packed_token_ids,
      const std::vector<std::int32_t>& packed_token_positions,
      KVCacheBackend& kv_cache,
      cudaStream_t compute_stream) = 0;
  virtual std::vector<ModelStepOutput> ForwardPackedPrefillGroupArgmaxDevice(
      const std::vector<PackedPrefillSegmentForwardInput>& segments,
      const std::vector<std::int32_t>& packed_token_ids,
      const std::vector<std::int32_t>& packed_token_positions,
      PagedKVCache& kv_cache,
      cudaStream_t compute_stream,
      PackedPrefillCudaKernelMode cuda_kernel_mode,
      PackedPrefillDeviceTransferStats* device_transfer) = 0;
  virtual ModelStepOutput ForwardDecodeArgmax(
      std::int32_t token_id,
      std::int32_t position,
      KVCacheBackend& kv_cache,
      cudaStream_t compute_stream,
      std::int32_t sequence_id = -1) = 0;
  virtual ModelStepOutput ForwardDecodeArgmax(
      std::int32_t token_id,
      std::int32_t position,
      const DecodeAttentionMetadata& attention_metadata,
      KVCacheBackend& kv_cache,
      cudaStream_t compute_stream,
      std::int32_t sequence_id = -1) = 0;
  virtual ModelStepOutput ForwardDecodeArgmax(
      std::int32_t token_id,
      std::int32_t position,
      const DecodeAttentionMetadata& attention_metadata,
      KVCacheBackend& kv_cache,
      std::int32_t sequence_id = -1) = 0;
  virtual ModelStepOutput ForwardDecodeArgmax(
      std::int32_t token_id,
      std::int32_t position,
      KVCacheBackend& kv_cache,
      std::int32_t sequence_id = -1) = 0;
  virtual void ForwardDecodeGraphEntry(
      const DecodeGraphBatchLayout& layout,
      const DecodeGraphBatchDeviceView& batch_view,
      std::int32_t entry_idx,
      PagedKVCache& kv_cache,
      cudaStream_t compute_stream,
      const DecodeGraphEntryResultView& result_view) = 0;

  virtual const ModelConfig& config() const = 0;
};

}  // namespace mytrue_vllm
