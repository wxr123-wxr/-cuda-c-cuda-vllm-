#include <cstdint>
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
  {
    mytrue_vllm::PagedKVCache cache;
    cache.Allocate(MakeTestConfig(), 16, 4);
    const std::int32_t sequence_id = cache.CreateSequence();
    for (std::int32_t idx = 0; idx < 3; ++idx) {
      cache.AppendTokenSlot(sequence_id);
    }

    const auto prediction = cache.PredictAppendTokenSlot(sequence_id);
    if (prediction.query_position != 3 || prediction.kv_seq_len != 4) {
      throw std::runtime_error("prediction should advance query position and kv seq len by one");
    }
    if (prediction.reservation_added_block) {
      throw std::runtime_error("prediction should not grow block table before block boundary");
    }
    if (prediction.current_block_table != prediction.predicted_block_table) {
      throw std::runtime_error("non-boundary prediction should preserve block table");
    }
    if (cache.SequenceSeqLen(sequence_id) != 3 || cache.free_block_count() != 3) {
      throw std::runtime_error("prediction must be read-only");
    }
  }

  {
    mytrue_vllm::PagedKVCache cache;
    cache.Allocate(MakeTestConfig(), 16, 4);
    const std::int32_t sequence_id = cache.CreateSequence();
    for (std::int32_t idx = 0; idx < 4; ++idx) {
      cache.AppendTokenSlot(sequence_id);
    }

    const auto prediction = cache.PredictAppendTokenSlot(sequence_id);
    if (!prediction.reservation_added_block) {
      throw std::runtime_error("prediction should reserve a new block on boundary");
    }
    if (prediction.query_position != 4 || prediction.kv_seq_len != 5) {
      throw std::runtime_error("boundary prediction should describe the next decode token");
    }
    if (prediction.predicted_block_table.size() != prediction.current_block_table.size() + 1) {
      throw std::runtime_error("boundary prediction should append one physical block");
    }
    const auto actual_slot = cache.AppendTokenSlot(sequence_id);
    if (actual_slot.physical_block_idx != prediction.predicted_block_table.back()) {
      throw std::runtime_error("prediction should match the next allocated physical block");
    }
  }

  return 0;
}
