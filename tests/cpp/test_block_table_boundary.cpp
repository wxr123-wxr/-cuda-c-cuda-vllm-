#include <stdexcept>
#include <vector>

#include "memory/paged_kv_cache.h"
#include "model/model_config.h"

namespace {

mytrue_vllm::ModelConfig MakeTestConfig() {
  mytrue_vllm::ModelConfig cfg;
  cfg.num_hidden_layers = 2;
  cfg.num_attention_heads = 4;
  cfg.num_key_value_heads = 2;
  cfg.hidden_size = 16;
  return cfg;
}

}  // namespace

int main() {
  mytrue_vllm::PagedKVCache cache;
  cache.Allocate(MakeTestConfig(), 17, 4);

  for (int idx = 0; idx < 9; ++idx) {
    cache.AppendTokenSlot();
  }

  const auto token3 = cache.TokenLocation(3);
  const auto token4 = cache.TokenLocation(4);
  const auto token8 = cache.TokenLocation(8);

  if (token3.logical_block_idx != 0 || token3.block_offset != 3) {
    throw std::runtime_error("token 3 should remain in the first logical block");
  }
  if (token4.logical_block_idx != 1 || token4.block_offset != 0) {
    throw std::runtime_error("token 4 should start the second logical block");
  }
  if (token8.logical_block_idx != 2 || token8.block_offset != 0) {
    throw std::runtime_error("token 8 should start the third logical block");
  }
  if (cache.physical_block_for_logical_block(0) == cache.physical_block_for_logical_block(1) ||
      cache.physical_block_for_logical_block(1) == cache.physical_block_for_logical_block(2)) {
    throw std::runtime_error("logical blocks should map to distinct physical blocks");
  }

  mytrue_vllm::PagedKVCache data_cache;
  data_cache.Allocate(MakeTestConfig(), 8, 4);
  const auto slot0 = data_cache.AppendTokenSlot();
  const auto slot1 = data_cache.AppendTokenSlot();

  const std::vector<float> key0(data_cache.kv_hidden_size(), 1.0f);
  const std::vector<float> value0(data_cache.kv_hidden_size(), 10.0f);
  const std::vector<float> key1(data_cache.kv_hidden_size(), 2.0f);
  const std::vector<float> value1(data_cache.kv_hidden_size(), 20.0f);
  data_cache.WriteToken(0, slot0, key0, value0);
  data_cache.WriteToken(0, slot1, key1, value1);

  std::vector<float> dense_key;
  std::vector<float> dense_value;
  data_cache.MaterializeLayerDense(0, dense_key, dense_value);
  if (dense_key.size() != static_cast<std::size_t>(2 * data_cache.kv_hidden_size()) ||
      dense_value.size() != static_cast<std::size_t>(2 * data_cache.kv_hidden_size())) {
    throw std::runtime_error("materialized dense kv shape mismatch");
  }
  for (std::int32_t idx = 0; idx < data_cache.kv_hidden_size(); ++idx) {
    if (dense_key[static_cast<std::size_t>(idx)] != 1.0f ||
        dense_value[static_cast<std::size_t>(idx)] != 10.0f) {
      throw std::runtime_error("first token did not round-trip through paged cache");
    }
    if (dense_key[static_cast<std::size_t>(data_cache.kv_hidden_size() + idx)] != 2.0f ||
        dense_value[static_cast<std::size_t>(data_cache.kv_hidden_size() + idx)] != 20.0f) {
      throw std::runtime_error("second token did not round-trip through paged cache");
    }
  }

  return 0;
}
