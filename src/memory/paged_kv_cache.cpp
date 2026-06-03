#include "memory/paged_kv_cache.h"

#include <algorithm>
#include <stdexcept>
#include <string>
#include <unordered_set>

#include "common/cuda_utils.h"

namespace mytrue_vllm {

namespace {

std::int32_t RoundUpDiv(std::int32_t value, std::int32_t divisor) {
  return (value + divisor - 1) / divisor;
}

}  // namespace

void PagedKVCache::Allocate(const ModelConfig& cfg, std::int32_t max_seq_len) {
  Allocate(cfg, max_seq_len, 16);
}

void PagedKVCache::Allocate(
    const ModelConfig& cfg,
    std::int32_t max_seq_len,
    std::int32_t block_tokens) {
  if (max_seq_len <= 0) {
    throw std::runtime_error("max_seq_len must be positive");
  }
  if (block_tokens <= 0) {
    throw std::runtime_error("block_tokens must be positive");
  }
  if (cfg.num_key_value_heads <= 0 || cfg.hidden_size <= 0 ||
      cfg.num_hidden_layers <= 0) {
    throw std::runtime_error("invalid model config for paged kv cache allocation");
  }

  const std::int32_t num_attention_heads =
      cfg.num_attention_heads > 0 ? cfg.num_attention_heads : cfg.num_key_value_heads;
  if (num_attention_heads <= 0 || cfg.hidden_size % num_attention_heads != 0) {
    throw std::runtime_error("invalid attention geometry for paged kv cache allocation");
  }

  head_dim_ = cfg.hidden_size / num_attention_heads;
  num_key_value_heads_ = cfg.num_key_value_heads;
  kv_hidden_size_ = num_key_value_heads_ * head_dim_;
  max_seq_len_ = max_seq_len;
  block_tokens_ = block_tokens;
  total_block_count_ = RoundUpDiv(max_seq_len_, block_tokens_);
  runtime_block_allocation_count_ = 0;
  device_mirror_enabled_ = false;

  layers_.clear();
  layers_.resize(static_cast<std::size_t>(cfg.num_hidden_layers));
  const std::size_t pool_elements = ElementsPerLayerPool();
  for (auto& layer : layers_) {
    layer.key_pool.assign(pool_elements, 0.0f);
    layer.value_pool.assign(pool_elements, 0.0f);
    layer.host_view_dirty = false;
  }

  sequences_.clear();
  next_sequence_id_ = 0;
  ResetFreeBlocks();
  default_sequence_id_ = CreateSequence();
}

PagedLayerKVCache& PagedKVCache::Layer(std::int32_t layer_idx) {
  if (layer_idx < 0 || layer_idx >= static_cast<std::int32_t>(layers_.size())) {
    throw std::runtime_error("paged kv cache layer index out of range");
  }
  EnsureLayerHostSynchronized(layer_idx);
  return layers_[static_cast<std::size_t>(layer_idx)];
}

const PagedLayerKVCache& PagedKVCache::Layer(std::int32_t layer_idx) const {
  if (layer_idx < 0 || layer_idx >= static_cast<std::int32_t>(layers_.size())) {
    throw std::runtime_error("paged kv cache layer index out of range");
  }
  EnsureLayerHostSynchronized(layer_idx);
  return layers_[static_cast<std::size_t>(layer_idx)];
}

std::int32_t PagedKVCache::CreateSequence() {
  const std::int32_t sequence_id = next_sequence_id_++;
  sequences_.emplace(sequence_id, PagedSequenceState{});
  return sequence_id;
}

void PagedKVCache::ReleaseSequence(std::int32_t sequence_id) {
  auto it = sequences_.find(sequence_id);
  if (it == sequences_.end()) {
    throw std::runtime_error("paged kv cache sequence id out of range");
  }

  for (const std::int32_t physical_block_idx : it->second.logical_to_physical_block) {
    free_physical_blocks_.push_back(physical_block_idx);
  }

  if (sequence_id == default_sequence_id_) {
    it->second = PagedSequenceState{};
    return;
  }

  sequences_.erase(it);
}

TokenBlockLocation PagedKVCache::AppendTokenSlot(std::int32_t sequence_id) {
  auto& state = GetMutableSequenceState(sequence_id);
  if (state.seq_len < 0 || state.seq_len >= max_seq_len_) {
    throw std::runtime_error("paged kv cache sequence length out of range");
  }

  const std::int32_t logical_block_idx = state.seq_len / block_tokens_;
  const std::int32_t block_offset = state.seq_len % block_tokens_;
  if (logical_block_idx ==
      static_cast<std::int32_t>(state.logical_to_physical_block.size())) {
    state.logical_to_physical_block.push_back(AllocatePhysicalBlock());
  }

  TokenBlockLocation location;
  location.logical_block_idx = logical_block_idx;
  location.physical_block_idx =
      state.logical_to_physical_block[static_cast<std::size_t>(logical_block_idx)];
  location.block_offset = block_offset;
  ++state.seq_len;
  return location;
}

TokenBlockLocation PagedKVCache::AppendTokenSlot() {
  return AppendTokenSlot(default_sequence_id_);
}

PredictedAppendResult PagedKVCache::PredictAppendTokenSlot(std::int32_t sequence_id) const {
  const auto& state = GetSequenceState(sequence_id);
  if (state.seq_len < 0 || state.seq_len >= max_seq_len_) {
    throw std::runtime_error("paged kv cache sequence length out of range");
  }

  PredictedAppendResult out;
  out.current_block_table = state.logical_to_physical_block;
  out.predicted_block_table = out.current_block_table;
  out.query_position = state.seq_len;
  out.kv_seq_len = state.seq_len + 1;

  const std::int32_t next_logical_block_idx = state.seq_len / block_tokens_;
  if (next_logical_block_idx ==
      static_cast<std::int32_t>(out.predicted_block_table.size())) {
    if (free_physical_blocks_.empty()) {
      throw std::runtime_error("paged kv cache ran out of physical blocks");
    }
    out.predicted_block_table.push_back(free_physical_blocks_.back());
    out.reservation_added_block = true;
  }

  return out;
}

PredictedAppendResult PagedKVCache::PredictAppendTokenSlot() const {
  return PredictAppendTokenSlot(default_sequence_id_);
}

void PagedKVCache::RestoreSequenceState(
    std::int32_t sequence_id,
    std::int32_t seq_len,
    const std::vector<std::int32_t>& logical_to_physical_block) {
  if (seq_len < 0 || seq_len > max_seq_len_) {
    throw std::runtime_error("paged kv cache restore received invalid sequence length");
  }

  auto& state = GetMutableSequenceState(sequence_id);
  const std::int32_t expected_block_count = seq_len == 0
      ? 0
      : RoundUpDiv(seq_len, block_tokens_);
  if (static_cast<std::int32_t>(logical_to_physical_block.size()) != expected_block_count) {
    throw std::runtime_error("paged kv cache restore received inconsistent block table");
  }
  if (state.logical_to_physical_block.size() < logical_to_physical_block.size()) {
    throw std::runtime_error("paged kv cache restore cannot grow the block table");
  }
  for (std::size_t idx = 0; idx < logical_to_physical_block.size(); ++idx) {
    if (state.logical_to_physical_block[idx] != logical_to_physical_block[idx]) {
      throw std::runtime_error("paged kv cache restore requires a prefix block table");
    }
  }
  for (std::size_t idx = logical_to_physical_block.size();
       idx < state.logical_to_physical_block.size();
       ++idx) {
    free_physical_blocks_.push_back(state.logical_to_physical_block[idx]);
  }
  state.logical_to_physical_block = logical_to_physical_block;
  state.seq_len = seq_len;
}

TokenBlockLocation PagedKVCache::TokenLocation(
    std::int32_t sequence_id,
    std::int32_t token_idx) const {
  const auto& state = GetSequenceState(sequence_id);
  if (token_idx < 0 || token_idx >= state.seq_len) {
    throw std::runtime_error("paged kv cache token index out of range");
  }

  TokenBlockLocation location;
  location.logical_block_idx = token_idx / block_tokens_;
  location.block_offset = token_idx % block_tokens_;
  location.physical_block_idx =
      physical_block_for_logical_block(sequence_id, location.logical_block_idx);
  return location;
}

TokenBlockLocation PagedKVCache::TokenLocation(std::int32_t token_idx) const {
  return TokenLocation(default_sequence_id_, token_idx);
}

std::int32_t PagedKVCache::physical_block_for_logical_block(
    std::int32_t sequence_id,
    std::int32_t logical_block_idx) const {
  const auto& state = GetSequenceState(sequence_id);
  if (logical_block_idx < 0 ||
      logical_block_idx >= static_cast<std::int32_t>(state.logical_to_physical_block.size())) {
    throw std::runtime_error("paged kv cache logical block index out of range");
  }
  return state.logical_to_physical_block[static_cast<std::size_t>(logical_block_idx)];
}

std::int32_t PagedKVCache::physical_block_for_logical_block(
    std::int32_t logical_block_idx) const {
  return physical_block_for_logical_block(default_sequence_id_, logical_block_idx);
}

void PagedKVCache::WriteToken(
    std::int32_t layer_idx,
    const TokenBlockLocation& location,
    const std::vector<float>& key_token,
    const std::vector<float>& value_token) {
  if (static_cast<std::int32_t>(key_token.size()) != kv_hidden_size_ ||
      static_cast<std::int32_t>(value_token.size()) != kv_hidden_size_) {
    throw std::runtime_error("paged kv cache token payload size mismatch");
  }
  if (location.logical_block_idx < 0) {
    throw std::runtime_error("paged kv cache write received invalid logical block");
  }
  if (location.physical_block_idx < 0 || location.physical_block_idx >= total_block_count_) {
    throw std::runtime_error("paged kv cache write received invalid physical block");
  }
  if (location.block_offset < 0 || location.block_offset >= block_tokens_) {
    throw std::runtime_error("paged kv cache write received invalid block offset");
  }

  EnsureLayerHostSynchronized(layer_idx);
  auto& layer = Layer(layer_idx);
  for (std::int32_t kv_head_idx = 0; kv_head_idx < num_key_value_heads_; ++kv_head_idx) {
    const std::size_t src_offset = static_cast<std::size_t>(kv_head_idx) * head_dim_;
    const std::size_t dst_offset = PoolOffset(
        location.physical_block_idx,
        kv_head_idx,
        location.block_offset,
        0);
    std::copy_n(
        key_token.data() + src_offset,
        head_dim_,
        layer.key_pool.begin() + static_cast<std::ptrdiff_t>(dst_offset));
    std::copy_n(
        value_token.data() + src_offset,
        head_dim_,
        layer.value_pool.begin() + static_cast<std::ptrdiff_t>(dst_offset));

    if (device_mirror_enabled_) {
      const std::size_t token_bytes = static_cast<std::size_t>(head_dim_) * sizeof(float);
      MYTRUE_CUDA_CHECK(cudaMemcpy(
          static_cast<float*>(layer.key_pool_device.data()) + dst_offset,
          key_token.data() + src_offset,
          token_bytes,
          cudaMemcpyHostToDevice));
      MYTRUE_CUDA_CHECK(cudaMemcpy(
          static_cast<float*>(layer.value_pool_device.data()) + dst_offset,
          value_token.data() + src_offset,
          token_bytes,
          cudaMemcpyHostToDevice));
    }
  }
}

void PagedKVCache::EnableDeviceMirror() {
  if (device_mirror_enabled_) {
    return;
  }

  const std::size_t layer_pool_bytes = LayerPoolBytes();
  for (std::size_t layer_idx = 0; layer_idx < layers_.size(); ++layer_idx) {
    auto& layer = layers_[layer_idx];
    try {
      layer.key_pool_device.AllocateBytes(layer_pool_bytes);
    } catch (const std::exception& ex) {
      throw std::runtime_error(
          "failed to allocate mirrored key pool for layer " +
          std::to_string(layer_idx) + ": " + ex.what());
    }
    try {
      layer.value_pool_device.AllocateBytes(layer_pool_bytes);
    } catch (const std::exception& ex) {
      throw std::runtime_error(
          "failed to allocate mirrored value pool for layer " +
          std::to_string(layer_idx) + ": " + ex.what());
    }
    try {
      if (layer_pool_bytes > 0) {
        layer.key_pool_device.CopyFromHost(layer.key_pool.data(), layer_pool_bytes);
      }
    } catch (const std::exception& ex) {
      throw std::runtime_error(
          "failed to seed mirrored key pool for layer " +
          std::to_string(layer_idx) + ": " + ex.what());
    }
    try {
      if (layer_pool_bytes > 0) {
        layer.value_pool_device.CopyFromHost(layer.value_pool.data(), layer_pool_bytes);
      }
      layer.host_view_dirty = false;
    } catch (const std::exception& ex) {
      throw std::runtime_error(
          "failed to seed mirrored value pool for layer " +
          std::to_string(layer_idx) + ": " + ex.what());
    }
  }
  device_mirror_enabled_ = true;
}

bool PagedKVCache::device_mirror_enabled() const {
  return device_mirror_enabled_;
}

TensorView PagedKVCache::LayerKeyDeviceTensor(std::int32_t layer_idx) {
  if (!device_mirror_enabled_) {
    throw std::runtime_error("paged kv cache device mirror is not enabled");
  }
  if (layer_idx < 0 || layer_idx >= static_cast<std::int32_t>(layers_.size())) {
    throw std::runtime_error("paged kv cache layer index out of range");
  }
  auto& layer = layers_[static_cast<std::size_t>(layer_idx)];
  layer.host_view_dirty = true;
  TensorView tensor;
  tensor.data = layer.key_pool_device.data();
  tensor.dtype = DType::kFloat32;
  tensor.device = DeviceType::kCUDA;
  tensor.shape = {
      total_block_count_,
      num_key_value_heads_,
      block_tokens_,
      head_dim_};
  tensor.stride = {
      static_cast<std::int64_t>(num_key_value_heads_) * block_tokens_ * head_dim_,
      static_cast<std::int64_t>(block_tokens_) * head_dim_,
      head_dim_,
      1};
  return tensor;
}

TensorView PagedKVCache::LayerValueDeviceTensor(std::int32_t layer_idx) {
  if (!device_mirror_enabled_) {
    throw std::runtime_error("paged kv cache device mirror is not enabled");
  }
  if (layer_idx < 0 || layer_idx >= static_cast<std::int32_t>(layers_.size())) {
    throw std::runtime_error("paged kv cache layer index out of range");
  }
  auto& layer = layers_[static_cast<std::size_t>(layer_idx)];
  layer.host_view_dirty = true;
  TensorView tensor;
  tensor.data = layer.value_pool_device.data();
  tensor.dtype = DType::kFloat32;
  tensor.device = DeviceType::kCUDA;
  tensor.shape = {
      total_block_count_,
      num_key_value_heads_,
      block_tokens_,
      head_dim_};
  tensor.stride = {
      static_cast<std::int64_t>(num_key_value_heads_) * block_tokens_ * head_dim_,
      static_cast<std::int64_t>(block_tokens_) * head_dim_,
      head_dim_,
      1};
  return tensor;
}

void PagedKVCache::WriteTokenDevice(
    std::int32_t layer_idx,
    const TokenBlockLocation& location,
    const float* key_token_device,
    const float* value_token_device,
    cudaStream_t stream) {
  if (!device_mirror_enabled_) {
    throw std::runtime_error("paged kv cache device mirror is not enabled");
  }
  if (layer_idx < 0 || layer_idx >= static_cast<std::int32_t>(layers_.size())) {
    throw std::runtime_error("paged kv cache layer index out of range");
  }
  if (key_token_device == nullptr || value_token_device == nullptr) {
    throw std::runtime_error("paged kv cache device token payload is null");
  }
  if (location.logical_block_idx < 0) {
    throw std::runtime_error("paged kv cache write received invalid logical block");
  }
  if (location.physical_block_idx < 0 || location.physical_block_idx >= total_block_count_) {
    throw std::runtime_error("paged kv cache write received invalid physical block");
  }
  if (location.block_offset < 0 || location.block_offset >= block_tokens_) {
    throw std::runtime_error("paged kv cache write received invalid block offset");
  }

  auto& layer = layers_[static_cast<std::size_t>(layer_idx)];
  const std::size_t token_bytes = static_cast<std::size_t>(head_dim_) * sizeof(float);
  for (std::int32_t kv_head_idx = 0; kv_head_idx < num_key_value_heads_; ++kv_head_idx) {
    const std::size_t src_offset = static_cast<std::size_t>(kv_head_idx) * head_dim_;
    const std::size_t dst_offset = PoolOffset(
        location.physical_block_idx,
        kv_head_idx,
        location.block_offset,
        0);
    if (stream == nullptr) {
      MYTRUE_CUDA_CHECK(cudaMemcpy(
          static_cast<float*>(layer.key_pool_device.data()) + dst_offset,
          key_token_device + src_offset,
          token_bytes,
          cudaMemcpyDeviceToDevice));
      MYTRUE_CUDA_CHECK(cudaMemcpy(
          static_cast<float*>(layer.value_pool_device.data()) + dst_offset,
          value_token_device + src_offset,
          token_bytes,
          cudaMemcpyDeviceToDevice));
    } else {
      MYTRUE_CUDA_CHECK(cudaMemcpyAsync(
          static_cast<float*>(layer.key_pool_device.data()) + dst_offset,
          key_token_device + src_offset,
          token_bytes,
          cudaMemcpyDeviceToDevice,
          stream));
      MYTRUE_CUDA_CHECK(cudaMemcpyAsync(
          static_cast<float*>(layer.value_pool_device.data()) + dst_offset,
          value_token_device + src_offset,
          token_bytes,
          cudaMemcpyDeviceToDevice,
          stream));
    }
  }
  if (stream != nullptr) {
    // Keep completion-synchronous semantics so host materialization can
    // immediately resynchronize from the device mirror after return.
    MYTRUE_CUDA_CHECK(cudaStreamSynchronize(stream));
  }
  layer.host_view_dirty = true;
}

void PagedKVCache::MaterializeLayerDense(
    std::int32_t layer_idx,
    std::int32_t sequence_id,
    std::vector<float>& dense_key,
    std::vector<float>& dense_value) const {
  const auto& state = GetSequenceState(sequence_id);
  EnsureLayerHostSynchronized(layer_idx);
  const auto& layer = Layer(layer_idx);
  dense_key.assign(static_cast<std::size_t>(state.seq_len) * kv_hidden_size_, 0.0f);
  dense_value.assign(static_cast<std::size_t>(state.seq_len) * kv_hidden_size_, 0.0f);

  for (std::int32_t token_idx = 0; token_idx < state.seq_len; ++token_idx) {
    const TokenBlockLocation location = TokenLocation(sequence_id, token_idx);
    for (std::int32_t kv_head_idx = 0; kv_head_idx < num_key_value_heads_; ++kv_head_idx) {
      const std::size_t dst_offset =
          static_cast<std::size_t>(token_idx) * kv_hidden_size_ +
          static_cast<std::size_t>(kv_head_idx) * head_dim_;
      const std::size_t src_offset = PoolOffset(
          location.physical_block_idx,
          kv_head_idx,
          location.block_offset,
          0);
      std::copy_n(
          layer.key_pool.data() + src_offset,
          head_dim_,
          dense_key.begin() + static_cast<std::ptrdiff_t>(dst_offset));
      std::copy_n(
          layer.value_pool.data() + src_offset,
          head_dim_,
          dense_value.begin() + static_cast<std::ptrdiff_t>(dst_offset));
    }
  }
}

void PagedKVCache::MaterializeLayerDense(
    std::int32_t layer_idx,
    std::vector<float>& dense_key,
    std::vector<float>& dense_value) const {
  MaterializeLayerDense(layer_idx, default_sequence_id_, dense_key, dense_value);
}

std::int32_t PagedKVCache::num_layers() const {
  return static_cast<std::int32_t>(layers_.size());
}

std::int32_t PagedKVCache::max_seq_len() const {
  return max_seq_len_;
}

std::int32_t PagedKVCache::seq_len() const {
  return SequenceSeqLen(default_sequence_id_);
}

std::int32_t PagedKVCache::SequenceSeqLen(std::int32_t sequence_id) const {
  return GetSequenceState(sequence_id).seq_len;
}

std::int32_t PagedKVCache::block_tokens() const {
  return block_tokens_;
}

std::int32_t PagedKVCache::LogicalBlockCount(std::int32_t sequence_id) const {
  return static_cast<std::int32_t>(
      GetSequenceState(sequence_id).logical_to_physical_block.size());
}

std::vector<std::int32_t> PagedKVCache::SequencePhysicalBlocks(std::int32_t sequence_id) const {
  return GetSequenceState(sequence_id).logical_to_physical_block;
}

std::vector<std::int32_t> PagedKVCache::PhysicalBlocksForTokenRange(
    std::int32_t sequence_id,
    std::int32_t start_token_idx,
    std::int32_t end_token_idx) const {
  const auto& state = GetSequenceState(sequence_id);
  if (start_token_idx < 0 || end_token_idx < start_token_idx || end_token_idx > state.seq_len) {
    throw std::runtime_error("paged kv cache token range is out of bounds");
  }

  std::vector<std::int32_t> physical_blocks;
  for (std::int32_t token_idx = start_token_idx; token_idx < end_token_idx; ++token_idx) {
    const std::int32_t physical_block_idx =
        TokenLocation(sequence_id, token_idx).physical_block_idx;
    if (physical_blocks.empty() || physical_blocks.back() != physical_block_idx) {
      physical_blocks.push_back(physical_block_idx);
    }
  }
  return physical_blocks;
}

std::int32_t PagedKVCache::logical_block_count() const {
  return LogicalBlockCount(default_sequence_id_);
}

std::int32_t PagedKVCache::total_block_count() const {
  return total_block_count_;
}

std::int32_t PagedKVCache::free_block_count() const {
  return static_cast<std::int32_t>(free_physical_blocks_.size());
}

std::int32_t PagedKVCache::kv_hidden_size() const {
  return kv_hidden_size_;
}

std::int32_t PagedKVCache::num_key_value_heads() const {
  return num_key_value_heads_;
}

std::int32_t PagedKVCache::head_dim() const {
  return head_dim_;
}

PagedKVRuntimeStats PagedKVCache::RuntimeStats() const {
  PagedKVRuntimeStats stats;
  stats.block_tokens = block_tokens_;
  stats.total_block_count = total_block_count_;
  stats.free_block_count = static_cast<std::int32_t>(free_physical_blocks_.size());
  stats.runtime_block_allocation_count = runtime_block_allocation_count_;

  std::unordered_set<std::int32_t> active_physical_blocks;
  for (const auto& entry : sequences_) {
    if (entry.first == default_sequence_id_) {
      continue;
    }

    const PagedSequenceState& state = entry.second;
    stats.live_token_count += state.seq_len;
    for (const std::int32_t physical_block_idx : state.logical_to_physical_block) {
      active_physical_blocks.insert(physical_block_idx);
    }
  }

  stats.active_physical_block_count =
      static_cast<std::int32_t>(active_physical_blocks.size());
  stats.active_block_capacity_tokens =
      stats.active_physical_block_count * block_tokens_;
  stats.slack_token_count =
      stats.active_block_capacity_tokens - stats.live_token_count;
  return stats;
}

void PagedKVCache::Reset() {
  for (auto& layer : layers_) {
    std::fill(layer.key_pool.begin(), layer.key_pool.end(), 0.0f);
    std::fill(layer.value_pool.begin(), layer.value_pool.end(), 0.0f);
    if (device_mirror_enabled_) {
      const std::size_t layer_pool_bytes = LayerPoolBytes();
      if (layer_pool_bytes > 0) {
        layer.key_pool_device.CopyFromHost(layer.key_pool.data(), layer_pool_bytes);
        layer.value_pool_device.CopyFromHost(layer.value_pool.data(), layer_pool_bytes);
      }
    }
    layer.host_view_dirty = false;
  }
  sequences_.clear();
  next_sequence_id_ = 0;
  runtime_block_allocation_count_ = 0;
  ResetFreeBlocks();
  default_sequence_id_ = CreateSequence();
}

std::int32_t PagedKVCache::AllocatePhysicalBlock() {
  if (free_physical_blocks_.empty()) {
    throw std::runtime_error("paged kv cache ran out of physical blocks");
  }

  const std::int32_t physical_block_idx = free_physical_blocks_.back();
  free_physical_blocks_.pop_back();
  ++runtime_block_allocation_count_;
  return physical_block_idx;
}

const PagedSequenceState& PagedKVCache::GetSequenceState(std::int32_t sequence_id) const {
  auto it = sequences_.find(sequence_id);
  if (it == sequences_.end()) {
    throw std::runtime_error("paged kv cache sequence id out of range");
  }
  return it->second;
}

PagedSequenceState& PagedKVCache::GetMutableSequenceState(std::int32_t sequence_id) {
  auto it = sequences_.find(sequence_id);
  if (it == sequences_.end()) {
    throw std::runtime_error("paged kv cache sequence id out of range");
  }
  return it->second;
}

void PagedKVCache::ResetFreeBlocks() {
  free_physical_blocks_.clear();
  free_physical_blocks_.reserve(static_cast<std::size_t>(total_block_count_));
  for (std::int32_t block_idx = 0; block_idx < total_block_count_; ++block_idx) {
    free_physical_blocks_.push_back(block_idx);
  }
}

std::size_t PagedKVCache::ElementsPerLayerPool() const {
  return static_cast<std::size_t>(total_block_count_) * num_key_value_heads_ *
         block_tokens_ * head_dim_;
}

std::size_t PagedKVCache::LayerPoolBytes() const {
  return ElementsPerLayerPool() * sizeof(float);
}

std::size_t PagedKVCache::PoolOffset(
    std::int32_t physical_block_idx,
    std::int32_t kv_head_idx,
    std::int32_t block_offset,
    std::int32_t dim_idx) const {
  return (((static_cast<std::size_t>(physical_block_idx) * num_key_value_heads_) +
           static_cast<std::size_t>(kv_head_idx)) *
              block_tokens_ +
          static_cast<std::size_t>(block_offset)) *
             head_dim_ +
         static_cast<std::size_t>(dim_idx);
}

void PagedKVCache::EnsureLayerHostSynchronized(std::int32_t layer_idx) const {
  if (!device_mirror_enabled_) {
    return;
  }
  if (layer_idx < 0 || layer_idx >= static_cast<std::int32_t>(layers_.size())) {
    throw std::runtime_error("paged kv cache layer index out of range");
  }

  auto& layer = const_cast<PagedLayerKVCache&>(layers_[static_cast<std::size_t>(layer_idx)]);
  if (!layer.host_view_dirty) {
    return;
  }

  const std::size_t layer_pool_bytes = LayerPoolBytes();
  if (layer_pool_bytes > 0) {
    layer.key_pool_device.CopyToHost(layer.key_pool.data(), layer_pool_bytes);
    layer.value_pool_device.CopyToHost(layer.value_pool.data(), layer_pool_bytes);
  }
  layer.host_view_dirty = false;
}

}  // namespace mytrue_vllm
