#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

#include "memory/paged_kv_cache.h"
#include "runtime/attention_metadata.h"
#include "runtime/batch_metadata.h"

namespace mytrue_vllm {

struct PredictedDecodeEntry {
  std::string request_id;
  std::int32_t sequence_id = -1;
  std::int32_t query_position = -1;
  std::int32_t kv_seq_len = 0;
  std::int32_t block_table_begin = 0;
  std::int32_t block_table_end = 0;
  bool reservation_added_block = false;
};

class PredictedDecodeBatchMetadata {
 public:
  void Build(
      const BatchMetadata& batch_metadata,
      const std::unordered_map<std::int32_t, PredictedAppendResult>& predictions);
  void Reset();

  const std::vector<PredictedDecodeEntry>& decode_entries() const;
  const std::vector<std::int32_t>& block_tables() const;

 private:
  std::vector<PredictedDecodeEntry> decode_entries_;
  std::vector<std::int32_t> block_tables_;
};

DecodeAttentionMetadata MakePredictedDecodeAttentionMetadata(
    const PredictedDecodeBatchMetadata& metadata,
    std::size_t decode_entry_idx);

}  // namespace mytrue_vllm
