#pragma once

#include <cstddef>
#include <cstdint>
#include <unordered_map>
#include <vector>

#include "memory/kv_cache_backend.h"
#include "runtime/device_buffer.h"
#include "runtime/tensor.h"

namespace mytrue_vllm {

struct PagedLayerKVCache {
  std::vector<float> key_pool;
  std::vector<float> value_pool;
  DeviceBuffer key_pool_device;
  DeviceBuffer value_pool_device;
  mutable bool host_view_dirty = false;
};

struct TokenBlockLocation {
  std::int32_t logical_block_idx = -1;
  std::int32_t physical_block_idx = -1;
  std::int32_t block_offset = -1;
};

struct PagedSequenceState {
  std::int32_t seq_len = 0;
  std::vector<std::int32_t> logical_to_physical_block;
};

struct PredictedAppendResult {
  std::vector<std::int32_t> current_block_table;
  std::vector<std::int32_t> predicted_block_table;
  std::int32_t query_position = -1;
  std::int32_t kv_seq_len = 0;
  bool reservation_added_block = false;
};

struct PagedKVRuntimeStats {
  std::int32_t block_tokens = 0;
  std::int32_t total_block_count = 0;
  std::int32_t free_block_count = 0;
  std::int32_t active_physical_block_count = 0;
  std::int32_t active_block_capacity_tokens = 0;
  std::int32_t live_token_count = 0;
  std::int32_t slack_token_count = 0;
  std::int64_t runtime_block_allocation_count = 0;
};

class PagedKVCache : public KVCacheBackend {
 public:
  void Allocate(const ModelConfig& cfg, std::int32_t max_seq_len) override;
  void Allocate(
      const ModelConfig& cfg,
      std::int32_t max_seq_len,
      std::int32_t block_tokens);

  // Returns a host-view layer accessor and synchronizes from the device mirror
  // first when the mirrored device state may be newer.
  PagedLayerKVCache& Layer(std::int32_t layer_idx);
  const PagedLayerKVCache& Layer(std::int32_t layer_idx) const;

  std::int32_t CreateSequence();
  void ReleaseSequence(std::int32_t sequence_id);
  TokenBlockLocation AppendTokenSlot(std::int32_t sequence_id);
  TokenBlockLocation AppendTokenSlot();
  PredictedAppendResult PredictAppendTokenSlot(std::int32_t sequence_id) const;
  PredictedAppendResult PredictAppendTokenSlot() const;
  void RestoreSequenceState(
      std::int32_t sequence_id,
      std::int32_t seq_len,
      const std::vector<std::int32_t>& logical_to_physical_block);
  TokenBlockLocation TokenLocation(std::int32_t sequence_id, std::int32_t token_idx) const;
  TokenBlockLocation TokenLocation(std::int32_t token_idx) const;
  std::int32_t physical_block_for_logical_block(
      std::int32_t sequence_id,
      std::int32_t logical_block_idx) const;
  std::int32_t physical_block_for_logical_block(std::int32_t logical_block_idx) const;
  void WriteToken(
      std::int32_t layer_idx,
      const TokenBlockLocation& location,
      const std::vector<float>& key_token,
      const std::vector<float>& value_token);
  void EnableDeviceMirror();
  bool device_mirror_enabled() const;
  // Returning a writable device view invalidates the host mirror until the
  // next explicit host-side synchronization point.
  TensorView LayerKeyDeviceTensor(std::int32_t layer_idx);
  TensorView LayerValueDeviceTensor(std::int32_t layer_idx);
  // This call is completion-synchronous for the provided stream so host
  // materialization can observe the write immediately after return.
  void WriteTokenDevice(
      std::int32_t layer_idx,
      const TokenBlockLocation& location,
      const float* key_token_device,
      const float* value_token_device,
      cudaStream_t stream);
  void MaterializeLayerDense(
      std::int32_t layer_idx,
      std::int32_t sequence_id,
      std::vector<float>& dense_key,
      std::vector<float>& dense_value) const;
  void MaterializeLayerDense(
      std::int32_t layer_idx,
      std::vector<float>& dense_key,
      std::vector<float>& dense_value) const;

  std::int32_t num_layers() const override;
  std::int32_t max_seq_len() const override;
  std::int32_t seq_len() const override;
  std::int32_t SequenceSeqLen(std::int32_t sequence_id) const;
  std::int32_t block_tokens() const;
  std::int32_t LogicalBlockCount(std::int32_t sequence_id) const;
  std::vector<std::int32_t> SequencePhysicalBlocks(std::int32_t sequence_id) const;
  std::vector<std::int32_t> PhysicalBlocksForTokenRange(
      std::int32_t sequence_id,
      std::int32_t start_token_idx,
      std::int32_t end_token_idx) const;
  std::int32_t logical_block_count() const;
  std::int32_t total_block_count() const;
  std::int32_t free_block_count() const;
  std::int32_t kv_hidden_size() const;
  std::int32_t num_key_value_heads() const;
  std::int32_t head_dim() const;
  // Runtime stats reflect request-managed sequences only and exclude the
  // default_sequence_id_ single-sequence convenience path from active usage.
  PagedKVRuntimeStats RuntimeStats() const;
  void Reset() override;

 private:
  std::int32_t AllocatePhysicalBlock();
  const PagedSequenceState& GetSequenceState(std::int32_t sequence_id) const;
  PagedSequenceState& GetMutableSequenceState(std::int32_t sequence_id);
  void ResetFreeBlocks();
  std::size_t ElementsPerLayerPool() const;
  std::size_t LayerPoolBytes() const;
  std::size_t PoolOffset(
      std::int32_t physical_block_idx,
      std::int32_t kv_head_idx,
      std::int32_t block_offset,
      std::int32_t dim_idx) const;
  void EnsureLayerHostSynchronized(std::int32_t layer_idx) const;

  std::vector<PagedLayerKVCache> layers_;
  std::unordered_map<std::int32_t, PagedSequenceState> sequences_;
  std::vector<std::int32_t> free_physical_blocks_;
  std::int32_t max_seq_len_ = 0;
  std::int32_t block_tokens_ = 0;
  std::int32_t total_block_count_ = 0;
  std::int32_t kv_hidden_size_ = 0;
  std::int32_t num_key_value_heads_ = 0;
  std::int32_t head_dim_ = 0;
  std::int32_t next_sequence_id_ = 0;
  std::int32_t default_sequence_id_ = -1;
  std::int64_t runtime_block_allocation_count_ = 0;
  bool device_mirror_enabled_ = false;
};

}  // namespace mytrue_vllm
