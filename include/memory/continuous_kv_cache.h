#pragma once

#include <cstdint>
#include <vector>

#include "memory/kv_cache_backend.h"
#include "model/model_config.h"

namespace mytrue_vllm {

struct LayerKVCache {
  std::vector<float> key;
  std::vector<float> value;
};

class ContinuousKVCache : public KVCacheBackend {
 public:
  void Allocate(const ModelConfig& cfg, std::int32_t max_seq_len) override;
  LayerKVCache& Layer(std::int32_t layer_idx);
  const LayerKVCache& Layer(std::int32_t layer_idx) const;
  std::int32_t num_layers() const override;
  std::int32_t max_seq_len() const override;
  std::int32_t seq_len() const override;
  std::int32_t kv_hidden_size() const;
  std::int32_t num_key_value_heads() const;
  std::int32_t head_dim() const;
  void SetSeqLen(std::int32_t seq_len);
  void Reset() override;

 private:
  std::vector<LayerKVCache> layers_;
  std::int32_t max_seq_len_ = 0;
  std::int32_t seq_len_ = 0;
  std::int32_t kv_hidden_size_ = 0;
  std::int32_t num_key_value_heads_ = 0;
  std::int32_t head_dim_ = 0;
};

}  // namespace mytrue_vllm
