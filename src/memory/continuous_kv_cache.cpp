#include "memory/continuous_kv_cache.h"

#include <algorithm>
#include <stdexcept>

namespace mytrue_vllm {

void ContinuousKVCache::Allocate(const ModelConfig& cfg, std::int32_t max_seq_len) {
  if (max_seq_len <= 0) {
    throw std::runtime_error("max_seq_len must be positive");
  }
  if (cfg.num_key_value_heads <= 0 || cfg.hidden_size <= 0 ||
      cfg.num_hidden_layers <= 0) {
    throw std::runtime_error("invalid model config for kv cache allocation");
  }

  const std::int32_t num_attention_heads =
      cfg.num_attention_heads > 0 ? cfg.num_attention_heads : cfg.num_key_value_heads;
  if (num_attention_heads <= 0 || cfg.hidden_size % num_attention_heads != 0) {
    throw std::runtime_error("invalid attention geometry for kv cache allocation");
  }

  head_dim_ = cfg.hidden_size / num_attention_heads;
  num_key_value_heads_ = cfg.num_key_value_heads;
  kv_hidden_size_ = num_key_value_heads_ * head_dim_;
  max_seq_len_ = max_seq_len;
  seq_len_ = 0;

  layers_.clear();
  layers_.resize(cfg.num_hidden_layers);
  for (auto& layer : layers_) {
    layer.key.assign(static_cast<std::size_t>(max_seq_len_) * kv_hidden_size_, 0.0f);
    layer.value.assign(static_cast<std::size_t>(max_seq_len_) * kv_hidden_size_, 0.0f);
  }
}

LayerKVCache& ContinuousKVCache::Layer(std::int32_t layer_idx) {
  if (layer_idx < 0 || layer_idx >= static_cast<std::int32_t>(layers_.size())) {
    throw std::runtime_error("kv cache layer index out of range");
  }
  return layers_[layer_idx];
}

const LayerKVCache& ContinuousKVCache::Layer(std::int32_t layer_idx) const {
  if (layer_idx < 0 || layer_idx >= static_cast<std::int32_t>(layers_.size())) {
    throw std::runtime_error("kv cache layer index out of range");
  }
  return layers_[layer_idx];
}

std::int32_t ContinuousKVCache::num_layers() const {
  return static_cast<std::int32_t>(layers_.size());
}

std::int32_t ContinuousKVCache::max_seq_len() const {
  return max_seq_len_;
}

std::int32_t ContinuousKVCache::seq_len() const {
  return seq_len_;
}

std::int32_t ContinuousKVCache::kv_hidden_size() const {
  return kv_hidden_size_;
}

std::int32_t ContinuousKVCache::num_key_value_heads() const {
  return num_key_value_heads_;
}

std::int32_t ContinuousKVCache::head_dim() const {
  return head_dim_;
}

void ContinuousKVCache::SetSeqLen(std::int32_t seq_len) {
  if (seq_len < 0 || seq_len > max_seq_len_) {
    throw std::runtime_error("kv cache sequence length out of range");
  }
  seq_len_ = seq_len;
}

void ContinuousKVCache::Reset() {
  for (auto& layer : layers_) {
    std::fill(layer.key.begin(), layer.key.end(), 0.0f);
    std::fill(layer.value.begin(), layer.value.end(), 0.0f);
  }
  seq_len_ = 0;
}

}  // namespace mytrue_vllm
