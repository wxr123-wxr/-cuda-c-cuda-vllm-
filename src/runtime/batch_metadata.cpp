#include "runtime/batch_metadata.h"

#include <stdexcept>

namespace mytrue_vllm {

namespace {

const RequestState& FindRequestState(
    const std::vector<RequestState*>& request_states,
    const std::string& request_id) {
  for (const RequestState* request_state : request_states) {
    if (request_state != nullptr &&
        request_state->request.request_id == request_id) {
      return *request_state;
    }
  }
  throw std::runtime_error("batch metadata referenced an unknown request");
}

BatchKind InferBatchKind(const IterationPlan& plan) {
  const bool has_decode = !plan.decode_request_ids.empty();
  const bool has_prefill = !plan.prefill_chunks.empty();
  if (has_decode && has_prefill) {
    return BatchKind::kMixed;
  }
  if (has_decode) {
    return BatchKind::kDecodeOnly;
  }
  if (has_prefill) {
    return BatchKind::kPrefillOnly;
  }
  return BatchKind::kEmpty;
}

}  // namespace

std::string ToString(BatchKind batch_kind) {
  switch (batch_kind) {
    case BatchKind::kEmpty:
      return "empty";
    case BatchKind::kPrefillOnly:
      return "prefill-only";
    case BatchKind::kDecodeOnly:
      return "decode-only";
    case BatchKind::kMixed:
      return "mixed";
  }
  throw std::runtime_error("unknown batch kind");
}

void BatchMetadata::Build(
    const IterationPlan& plan,
    const std::vector<RequestState*>& request_states,
    const std::unordered_map<std::int32_t, std::vector<std::int32_t>>&
        sequence_block_tables) {
  Reset();
  batch_kind_ = InferBatchKind(plan);
  block_table_indptr_.push_back(0);

  for (const std::string& request_id : plan.decode_request_ids) {
    const RequestState& request_state = FindRequestState(request_states, request_id);
    auto it = sequence_block_tables.find(request_state.sequence_id);
    if (it == sequence_block_tables.end()) {
      throw std::runtime_error("missing block table for decode request sequence");
    }

    DecodeMetadataEntry entry;
    entry.request_id = request_id;
    entry.sequence_id = request_state.sequence_id;
    entry.query_position = request_state.request.cur_seq_len - 1;
    entry.kv_seq_len = request_state.request.cur_seq_len;
    entry.block_table_begin = static_cast<std::int32_t>(block_tables_.size());
    block_tables_.insert(block_tables_.end(), it->second.begin(), it->second.end());
    entry.block_table_end = static_cast<std::int32_t>(block_tables_.size());

    decode_entries_.push_back(entry);
    query_positions_.push_back(entry.query_position);
    kv_seq_lens_.push_back(entry.kv_seq_len);
    block_table_indptr_.push_back(entry.block_table_end);
  }

  for (const PrefillChunk& chunk : plan.prefill_chunks) {
    const RequestState& request_state = FindRequestState(request_states, chunk.request_id);

    PrefillMetadataEntry entry;
    entry.request_id = chunk.request_id;
    entry.sequence_id = request_state.sequence_id;
    entry.chunk_start = chunk.chunk_start;
    entry.chunk_end = chunk.chunk_end;
    entry.kv_seq_len_before_chunk = request_state.num_prompt_tokens_consumed;
    prefill_entries_.push_back(entry);
    prefill_token_counts_.push_back(chunk.chunk_end - chunk.chunk_start);
  }

  prefill_group_indptr_.push_back(0);
  prefill_packed_token_indptr_.push_back(0);
  std::int32_t segment_count = 0;
  std::int32_t packed_token_count = 0;
  for (const PackedPrefillGroup& group : plan.packed_prefill_groups) {
    segment_count += static_cast<std::int32_t>(group.segments.size());
    packed_token_count += group.packed_token_count;
    prefill_group_indptr_.push_back(segment_count);
    prefill_packed_token_indptr_.push_back(packed_token_count);
  }
}

void BatchMetadata::Reset() {
  batch_kind_ = BatchKind::kEmpty;
  decode_entries_.clear();
  prefill_entries_.clear();
  block_table_indptr_.clear();
  block_tables_.clear();
  query_positions_.clear();
  kv_seq_lens_.clear();
  prefill_token_counts_.clear();
  prefill_group_indptr_.clear();
  prefill_packed_token_indptr_.clear();
}

BatchKind BatchMetadata::batch_kind() const {
  return batch_kind_;
}

const std::vector<DecodeMetadataEntry>& BatchMetadata::decode_entries() const {
  return decode_entries_;
}

const std::vector<PrefillMetadataEntry>& BatchMetadata::prefill_entries() const {
  return prefill_entries_;
}

const std::vector<std::int32_t>& BatchMetadata::block_table_indptr() const {
  return block_table_indptr_;
}

const std::vector<std::int32_t>& BatchMetadata::block_tables() const {
  return block_tables_;
}

const std::vector<std::int32_t>& BatchMetadata::query_positions() const {
  return query_positions_;
}

const std::vector<std::int32_t>& BatchMetadata::kv_seq_lens() const {
  return kv_seq_lens_;
}

const std::vector<std::int32_t>& BatchMetadata::prefill_token_counts() const {
  return prefill_token_counts_;
}

const std::vector<std::int32_t>& BatchMetadata::prefill_group_indptr() const {
  return prefill_group_indptr_;
}

const std::vector<std::int32_t>& BatchMetadata::prefill_packed_token_indptr() const {
  return prefill_packed_token_indptr_;
}

}  // namespace mytrue_vllm
