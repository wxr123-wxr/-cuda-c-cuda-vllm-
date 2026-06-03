#pragma once

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

#include "engine/request_state.h"
#include "engine/scheduler.h"

namespace mytrue_vllm {

enum class BatchKind : std::int32_t {
  kEmpty = 0,
  kPrefillOnly = 1,
  kDecodeOnly = 2,
  kMixed = 3,
};

std::string ToString(BatchKind batch_kind);

struct DecodeMetadataEntry {
  std::string request_id;
  std::int32_t sequence_id = -1;
  std::int32_t query_position = -1;
  std::int32_t kv_seq_len = 0;
  std::int32_t block_table_begin = 0;
  std::int32_t block_table_end = 0;
};

struct PrefillMetadataEntry {
  std::string request_id;
  std::int32_t sequence_id = -1;
  std::int32_t chunk_start = 0;
  std::int32_t chunk_end = 0;
  std::int32_t kv_seq_len_before_chunk = 0;
};

class BatchMetadata {
 public:
  void Build(
      const IterationPlan& plan,
      const std::vector<RequestState*>& request_states,
      const std::unordered_map<std::int32_t, std::vector<std::int32_t>>& sequence_block_tables);
  void Reset();

  BatchKind batch_kind() const;
  const std::vector<DecodeMetadataEntry>& decode_entries() const;
  const std::vector<PrefillMetadataEntry>& prefill_entries() const;
  const std::vector<std::int32_t>& block_table_indptr() const;
  const std::vector<std::int32_t>& block_tables() const;
  const std::vector<std::int32_t>& query_positions() const;
  const std::vector<std::int32_t>& kv_seq_lens() const;
  const std::vector<std::int32_t>& prefill_token_counts() const;
  const std::vector<std::int32_t>& prefill_group_indptr() const;
  const std::vector<std::int32_t>& prefill_packed_token_indptr() const;

 private:
  BatchKind batch_kind_ = BatchKind::kEmpty;
  std::vector<DecodeMetadataEntry> decode_entries_;
  std::vector<PrefillMetadataEntry> prefill_entries_;
  std::vector<std::int32_t> block_table_indptr_;
  std::vector<std::int32_t> block_tables_;
  std::vector<std::int32_t> query_positions_;
  std::vector<std::int32_t> kv_seq_lens_;
  std::vector<std::int32_t> prefill_token_counts_;
  std::vector<std::int32_t> prefill_group_indptr_;
  std::vector<std::int32_t> prefill_packed_token_indptr_;
};

}  // namespace mytrue_vllm
