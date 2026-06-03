#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "engine/request_state.h"
#include "engine/scheduler.h"
#include "runtime/batch_metadata.h"
#include "runtime/predicted_decode_metadata.h"

namespace mytrue_vllm {

enum class PrefillExecutionMode : std::int32_t {
  kChunked = 0,
  kFullPrompt = 1,
};

std::string ToString(PrefillExecutionMode mode);

struct DecodeExecutionEntry {
  std::string request_id;
  std::int32_t request_slot = -1;
  std::int32_t sequence_id = -1;
  std::int32_t input_token_id = -1;
  std::int32_t query_position = -1;
  std::int32_t kv_seq_len = 0;
  std::int32_t block_table_begin = 0;
  std::int32_t block_table_end = 0;
  bool reservation_added_block = false;
};

struct PrefillExecutionEntry {
  std::string request_id;
  std::int32_t request_slot = -1;
  std::int32_t sequence_id = -1;
  std::int32_t chunk_start = 0;
  std::int32_t chunk_end = 0;
  std::vector<std::int32_t> prompt_token_ids;
  PrefillExecutionMode prefill_mode = PrefillExecutionMode::kChunked;
};

struct DecodeHostMetadataBuffer {
  std::vector<std::int32_t> block_tables;
  std::vector<std::int32_t> block_table_indptr;
  std::vector<std::int32_t> query_positions;
  std::vector<std::int32_t> kv_seq_lens;
  std::vector<std::int32_t> sequence_ids;
  std::vector<std::int32_t> request_slots;
};

struct PrefillHostMetadataBuffer {
  std::vector<std::int32_t> sequence_ids;
  std::vector<std::int32_t> chunk_starts;
  std::vector<std::int32_t> chunk_ends;
  std::vector<std::int32_t> request_slots;
};

struct PackedPrefillExecutionGroup {
  std::int32_t entry_begin = 0;
  std::int32_t entry_end = 0;
  std::int32_t packed_token_begin = 0;
  std::int32_t packed_token_end = 0;
};

struct PackedPrefillHostMetadataBuffer {
  std::vector<std::int32_t> group_indptr{0};
  std::vector<std::int32_t> packed_token_indptr{0};
  std::vector<std::int32_t> token_ids;
  std::vector<std::int32_t> token_positions;
  std::vector<std::int32_t> segment_request_slots;
  std::vector<std::int32_t> segment_sequence_ids;
  std::vector<std::int32_t> segment_chunk_starts;
  std::vector<std::int32_t> segment_chunk_ends;
};

struct BatchExecutionContext {
  BatchKind batch_kind = BatchKind::kEmpty;
  std::int32_t total_token_count = 0;
  std::vector<DecodeExecutionEntry> decode_entries;
  std::vector<PrefillExecutionEntry> prefill_entries;
  std::vector<PackedPrefillExecutionGroup> packed_prefill_groups;
  DecodeHostMetadataBuffer decode_host;
  PrefillHostMetadataBuffer prefill_host;
  PackedPrefillHostMetadataBuffer packed_prefill_host;

  void Validate() const;
  std::size_t SerializedMetadataBytes() const;
};

BatchExecutionContext BuildBatchExecutionContext(
    const IterationPlan& plan,
    const std::vector<RequestState*>& request_states,
    const BatchMetadata& batch_metadata,
    const PredictedDecodeBatchMetadata& predicted_metadata);

}  // namespace mytrue_vllm
