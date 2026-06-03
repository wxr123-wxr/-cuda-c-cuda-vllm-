#include <stdexcept>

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
  cache.Allocate(MakeTestConfig(), 12, 4);

  const std::int32_t seq_a = cache.CreateSequence();
  const std::int32_t seq_b = cache.CreateSequence();
  if (seq_a == seq_b) {
    throw std::runtime_error("shared paged cache sequence ids must be unique");
  }

  mytrue_vllm::TokenBlockLocation seq_a_first{};
  mytrue_vllm::TokenBlockLocation seq_a_boundary{};
  for (int idx = 0; idx < 5; ++idx) {
    const auto location = cache.AppendTokenSlot(seq_a);
    if (idx == 0) {
      seq_a_first = location;
    }
    if (idx == 4) {
      seq_a_boundary = location;
    }
  }
  const auto seq_b_first = cache.AppendTokenSlot(seq_b);

  if (cache.SequenceSeqLen(seq_a) != 5 || cache.SequenceSeqLen(seq_b) != 1) {
    throw std::runtime_error("per-sequence seq_len tracking is incorrect");
  }
  if (cache.LogicalBlockCount(seq_a) != 2 || cache.LogicalBlockCount(seq_b) != 1) {
    throw std::runtime_error("per-sequence logical block tables are incorrect");
  }
  if (seq_b_first.logical_block_idx != 0 || seq_b_first.block_offset != 0) {
    throw std::runtime_error("a new sequence should start from logical block 0 offset 0");
  }

  const std::int32_t released_block0 = cache.physical_block_for_logical_block(seq_a, 0);
  const std::int32_t released_block1 = cache.physical_block_for_logical_block(seq_a, 1);
  cache.ReleaseSequence(seq_a);
  if (cache.free_block_count() != 2) {
    throw std::runtime_error("releasing a sequence should recycle all of its physical blocks");
  }
  if (cache.SequenceSeqLen(seq_b) != 1 || cache.LogicalBlockCount(seq_b) != 1) {
    throw std::runtime_error("releasing one sequence must not affect another live sequence");
  }

  const std::int32_t seq_c = cache.CreateSequence();
  const auto seq_c_first = cache.AppendTokenSlot(seq_c);
  if (seq_c_first.physical_block_idx != released_block0 &&
      seq_c_first.physical_block_idx != released_block1) {
    throw std::runtime_error("new sequence did not reuse a released physical block");
  }
  if (cache.SequenceSeqLen(seq_c) != 1 || cache.LogicalBlockCount(seq_c) != 1) {
    throw std::runtime_error("new sequence state was not initialized correctly");
  }

  return 0;
}
