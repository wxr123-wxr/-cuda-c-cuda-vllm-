#include "runtime/batch_execution_context.h"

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
  throw std::runtime_error("batch execution context referenced an unknown request");
}

std::size_t SerializedBytesForVector(const std::vector<std::int32_t>& values) {
  return values.size() * sizeof(std::int32_t);
}

bool CoversWholePromptSpan(
    std::int32_t chunk_start,
    std::int32_t chunk_end,
    std::size_t prompt_token_count) {
  return chunk_start == 0 &&
         chunk_end == static_cast<std::int32_t>(prompt_token_count);
}

void ValidatePromptChunkBounds(
    std::int32_t chunk_start,
    std::int32_t chunk_end,
    std::size_t prompt_token_count,
    const char* error_prefix) {
  if (chunk_start < 0) {
    throw std::runtime_error(std::string(error_prefix) + " chunk_start must be non-negative");
  }
  if (chunk_end <= chunk_start) {
    throw std::runtime_error(
        std::string(error_prefix) + " chunk_end must be greater than chunk_start");
  }
  if (chunk_end > static_cast<std::int32_t>(prompt_token_count)) {
    throw std::runtime_error(
        std::string(error_prefix) + " chunk_end must not exceed prompt token ids");
  }
}

}  // namespace

std::string ToString(PrefillExecutionMode mode) {
  switch (mode) {
    case PrefillExecutionMode::kChunked:
      return "kChunked";
    case PrefillExecutionMode::kFullPrompt:
      return "kFullPrompt";
  }
  throw std::runtime_error("unknown prefill execution mode");
}

void BatchExecutionContext::Validate() const {
  const std::size_t decode_size = decode_entries.size();
  if (decode_host.query_positions.size() != decode_size ||
      decode_host.kv_seq_lens.size() != decode_size ||
      decode_host.sequence_ids.size() != decode_size ||
      decode_host.request_slots.size() != decode_size) {
    throw std::runtime_error("decode host metadata buffer sizes do not match decode entries");
  }
  if (decode_host.block_table_indptr.size() != decode_size + 1) {
    throw std::runtime_error("decode block_table_indptr size must equal decode entries plus one");
  }
  if (!decode_host.block_table_indptr.empty() &&
      decode_host.block_table_indptr.front() != 0) {
    throw std::runtime_error("decode block_table_indptr must start at zero");
  }
  for (std::size_t idx = 1; idx < decode_host.block_table_indptr.size(); ++idx) {
    if (decode_host.block_table_indptr[idx - 1] > decode_host.block_table_indptr[idx]) {
      throw std::runtime_error("decode block_table_indptr must be non-decreasing");
    }
  }
  if (!decode_host.block_table_indptr.empty() &&
      decode_host.block_table_indptr.back() !=
          static_cast<std::int32_t>(decode_host.block_tables.size())) {
    throw std::runtime_error("decode block_table_indptr must terminate at block_tables size");
  }
  for (std::size_t idx = 0; idx < decode_size; ++idx) {
    const std::int32_t expected_begin = decode_host.block_table_indptr[idx];
    const std::int32_t expected_end = decode_host.block_table_indptr[idx + 1];
    const DecodeExecutionEntry& decode_entry = decode_entries[idx];
    if (decode_entry.block_table_begin != expected_begin ||
        decode_entry.block_table_end != expected_end) {
      throw std::runtime_error("decode entry span must match decode block_table_indptr");
    }
  }

  const std::size_t prefill_size = prefill_entries.size();
  if (prefill_host.sequence_ids.size() != prefill_size ||
      prefill_host.chunk_starts.size() != prefill_size ||
      prefill_host.chunk_ends.size() != prefill_size ||
      prefill_host.request_slots.size() != prefill_size) {
    throw std::runtime_error("prefill host metadata buffer sizes do not match prefill entries");
  }
  for (std::size_t idx = 0; idx < prefill_size; ++idx) {
    const PrefillExecutionEntry& prefill_entry = prefill_entries[idx];
    if (prefill_entry.prompt_token_ids.empty()) {
      throw std::runtime_error("prefill entry must contain prompt token ids");
    }
    ValidatePromptChunkBounds(
        prefill_entry.chunk_start,
        prefill_entry.chunk_end,
        prefill_entry.prompt_token_ids.size(),
        "prefill entry");
    const PrefillExecutionMode expected_mode = CoversWholePromptSpan(
        prefill_entry.chunk_start,
        prefill_entry.chunk_end,
        prefill_entry.prompt_token_ids.size())
        ? PrefillExecutionMode::kFullPrompt
        : PrefillExecutionMode::kChunked;
    if (prefill_entry.prefill_mode != expected_mode) {
      throw std::runtime_error("prefill entry mode does not match its chunk span");
    }
  }

  if (packed_prefill_host.group_indptr.size() !=
      packed_prefill_host.packed_token_indptr.size()) {
    throw std::runtime_error(
        "packed prefill host metadata indptr buffers must have the same size");
  }
  if (packed_prefill_host.segment_request_slots.size() !=
          packed_prefill_host.segment_sequence_ids.size() ||
      packed_prefill_host.segment_request_slots.size() !=
          packed_prefill_host.segment_chunk_starts.size() ||
      packed_prefill_host.segment_request_slots.size() !=
          packed_prefill_host.segment_chunk_ends.size()) {
    throw std::runtime_error(
        "packed prefill segment metadata buffers must have the same size");
  }
  if (packed_prefill_host.token_ids.size() !=
      packed_prefill_host.token_positions.size()) {
    throw std::runtime_error(
        "packed prefill token ids and positions must stay aligned");
  }
  if (!packed_prefill_host.group_indptr.empty() &&
      packed_prefill_host.group_indptr.front() != 0) {
    throw std::runtime_error("packed prefill group_indptr must start at zero");
  }
  if (!packed_prefill_host.packed_token_indptr.empty() &&
      packed_prefill_host.packed_token_indptr.front() != 0) {
    throw std::runtime_error("packed prefill packed_token_indptr must start at zero");
  }
  for (std::size_t idx = 1; idx < packed_prefill_host.group_indptr.size(); ++idx) {
    if (packed_prefill_host.group_indptr[idx - 1] >
        packed_prefill_host.group_indptr[idx]) {
      throw std::runtime_error("packed prefill group_indptr must be non-decreasing");
    }
    if (packed_prefill_host.packed_token_indptr[idx - 1] >
        packed_prefill_host.packed_token_indptr[idx]) {
      throw std::runtime_error(
          "packed prefill packed_token_indptr must be non-decreasing");
    }
  }
  if (packed_prefill_groups.size() + 1 != packed_prefill_host.group_indptr.size()) {
    throw std::runtime_error(
        "packed prefill execution groups must align with packed prefill group_indptr");
  }
  const bool has_packed_prefill_groups = !packed_prefill_groups.empty();
  const std::size_t covered_prefill_entries = has_packed_prefill_groups
      ? static_cast<std::size_t>(packed_prefill_host.group_indptr.back())
      : 0;
  if (has_packed_prefill_groups &&
      !packed_prefill_host.group_indptr.empty() &&
      packed_prefill_host.group_indptr.back() >
          static_cast<std::int32_t>(prefill_entries.size())) {
    throw std::runtime_error(
        "packed prefill group_indptr must not exceed the prefill entry count");
  }
  if (has_packed_prefill_groups &&
      packed_prefill_host.segment_request_slots.size() != covered_prefill_entries) {
    throw std::runtime_error(
        "packed prefill segment metadata must align with the packed-covered prefill prefix");
  }
  if (packed_prefill_host.packed_token_indptr.empty() ||
      packed_prefill_host.packed_token_indptr.back() !=
          static_cast<std::int32_t>(packed_prefill_host.token_ids.size())) {
    throw std::runtime_error(
        "packed prefill token indptr must terminate at packed token count");
  }
  if (has_packed_prefill_groups) {
    for (std::size_t idx = 0; idx < covered_prefill_entries; ++idx) {
      const PrefillExecutionEntry& entry = prefill_entries[idx];
      if (packed_prefill_host.segment_request_slots[idx] != entry.request_slot ||
          packed_prefill_host.segment_sequence_ids[idx] != entry.sequence_id ||
          packed_prefill_host.segment_chunk_starts[idx] != entry.chunk_start ||
          packed_prefill_host.segment_chunk_ends[idx] != entry.chunk_end) {
        throw std::runtime_error(
            "packed prefill segment metadata must match the covered prefill entry prefix");
      }
    }
  } else if (!packed_prefill_host.segment_request_slots.empty() ||
             !packed_prefill_host.segment_sequence_ids.empty() ||
             !packed_prefill_host.segment_chunk_starts.empty() ||
             !packed_prefill_host.segment_chunk_ends.empty() ||
             !packed_prefill_host.token_ids.empty() ||
             !packed_prefill_host.token_positions.empty()) {
    throw std::runtime_error(
        "packed prefill metadata buffers must stay empty when there are no packed groups");
  }
  for (std::size_t idx = 0; idx < packed_prefill_groups.size(); ++idx) {
    const PackedPrefillExecutionGroup& group = packed_prefill_groups[idx];
    if (group.entry_begin != packed_prefill_host.group_indptr[idx] ||
        group.entry_end != packed_prefill_host.group_indptr[idx + 1]) {
      throw std::runtime_error(
          "packed prefill execution group entry bounds must align with group_indptr");
    }
    if (group.packed_token_begin != packed_prefill_host.packed_token_indptr[idx] ||
        group.packed_token_end != packed_prefill_host.packed_token_indptr[idx + 1]) {
      throw std::runtime_error(
          "packed prefill execution group token bounds must align with packed_token_indptr");
    }
    if (group.entry_begin < 0 ||
        group.entry_end < group.entry_begin ||
        group.entry_end > static_cast<std::int32_t>(covered_prefill_entries)) {
      throw std::runtime_error(
          "packed prefill execution group entry bounds must stay within the packed-covered prefix");
    }
    std::int32_t covered_chunk_tokens = 0;
    std::size_t packed_token_idx = static_cast<std::size_t>(group.packed_token_begin);
    for (std::int32_t entry_idx = group.entry_begin; entry_idx < group.entry_end; ++entry_idx) {
      const std::size_t segment_idx = static_cast<std::size_t>(entry_idx);
      const PrefillExecutionEntry& entry = prefill_entries[segment_idx];
      covered_chunk_tokens +=
          packed_prefill_host.segment_chunk_ends[segment_idx] -
          packed_prefill_host.segment_chunk_starts[segment_idx];
      for (std::int32_t token_position = packed_prefill_host.segment_chunk_starts[segment_idx];
           token_position < packed_prefill_host.segment_chunk_ends[segment_idx];
           ++token_position, ++packed_token_idx) {
        if (packed_token_idx >= packed_prefill_host.token_positions.size()) {
          throw std::runtime_error(
              "packed prefill token layout terminated before covering all segment tokens");
        }
        if (packed_prefill_host.token_positions[packed_token_idx] != token_position) {
          throw std::runtime_error(
              "packed prefill token positions must follow segment chunk order");
        }
        if (packed_prefill_host.token_ids[packed_token_idx] !=
            entry.prompt_token_ids[static_cast<std::size_t>(token_position)]) {
          throw std::runtime_error(
              "packed prefill token ids must follow segment prompt token order");
        }
      }
    }
    if (covered_chunk_tokens != group.packed_token_end - group.packed_token_begin) {
      throw std::runtime_error(
          "packed prefill execution group token span must match covered chunk tokens");
    }
    if (packed_token_idx != static_cast<std::size_t>(group.packed_token_end)) {
      throw std::runtime_error(
          "packed prefill execution group token span must match expanded segment tokens");
    }
  }
}

std::size_t BatchExecutionContext::SerializedMetadataBytes() const {
  return SerializedBytesForVector(decode_host.block_tables) +
         SerializedBytesForVector(decode_host.block_table_indptr) +
         SerializedBytesForVector(decode_host.query_positions) +
         SerializedBytesForVector(decode_host.kv_seq_lens) +
         SerializedBytesForVector(decode_host.sequence_ids) +
         SerializedBytesForVector(decode_host.request_slots) +
         SerializedBytesForVector(prefill_host.sequence_ids) +
         SerializedBytesForVector(prefill_host.chunk_starts) +
         SerializedBytesForVector(prefill_host.chunk_ends) +
         SerializedBytesForVector(prefill_host.request_slots) +
         SerializedBytesForVector(packed_prefill_host.group_indptr) +
         SerializedBytesForVector(packed_prefill_host.packed_token_indptr) +
         SerializedBytesForVector(packed_prefill_host.token_ids) +
         SerializedBytesForVector(packed_prefill_host.token_positions) +
         SerializedBytesForVector(packed_prefill_host.segment_request_slots) +
         SerializedBytesForVector(packed_prefill_host.segment_sequence_ids) +
         SerializedBytesForVector(packed_prefill_host.segment_chunk_starts) +
         SerializedBytesForVector(packed_prefill_host.segment_chunk_ends);
}

BatchExecutionContext BuildBatchExecutionContext(
    const IterationPlan& plan,
    const std::vector<RequestState*>& request_states,
    const BatchMetadata& batch_metadata,
    const PredictedDecodeBatchMetadata& predicted_metadata) {
  BatchExecutionContext context;
  context.batch_kind = batch_metadata.batch_kind();
  context.total_token_count = plan.total_token_count;
  context.decode_host.block_table_indptr.push_back(0);

  const auto& batch_decode_entries = batch_metadata.decode_entries();
  const auto& predicted_decode_entries = predicted_metadata.decode_entries();
  if (batch_decode_entries.size() != predicted_decode_entries.size()) {
    throw std::runtime_error("predicted decode metadata does not match batch metadata size");
  }
  for (std::size_t idx = 0; idx < batch_decode_entries.size(); ++idx) {
    const DecodeMetadataEntry& batch_entry = batch_decode_entries[idx];
    const PredictedDecodeEntry& predicted_entry = predicted_decode_entries[idx];
    if (batch_entry.request_id != predicted_entry.request_id ||
        batch_entry.sequence_id != predicted_entry.sequence_id) {
      throw std::runtime_error("predicted decode metadata does not match batch metadata identity");
    }
  }

  const auto& predicted_block_tables = predicted_metadata.block_tables();
  for (const PredictedDecodeEntry& predicted_entry : predicted_decode_entries) {
    const RequestState& request_state =
        FindRequestState(request_states, predicted_entry.request_id);
    if (predicted_entry.block_table_begin < 0 ||
        predicted_entry.block_table_end < predicted_entry.block_table_begin ||
        predicted_entry.block_table_end >
            static_cast<std::int32_t>(predicted_block_tables.size())) {
      throw std::runtime_error("predicted decode block table span is out of bounds");
    }

    DecodeExecutionEntry decode_entry;
    decode_entry.request_id = predicted_entry.request_id;
    decode_entry.request_slot = request_state.arrival_order;
    decode_entry.sequence_id = predicted_entry.sequence_id;
    if (!request_state.request.generated_token_ids.empty()) {
      decode_entry.input_token_id = request_state.request.generated_token_ids.back();
    }
    decode_entry.query_position = predicted_entry.query_position;
    decode_entry.kv_seq_len = predicted_entry.kv_seq_len;
    decode_entry.block_table_begin =
        static_cast<std::int32_t>(context.decode_host.block_tables.size());
    context.decode_host.block_tables.insert(
        context.decode_host.block_tables.end(),
        predicted_block_tables.begin() + predicted_entry.block_table_begin,
        predicted_block_tables.begin() + predicted_entry.block_table_end);
    decode_entry.block_table_end =
        static_cast<std::int32_t>(context.decode_host.block_tables.size());
    decode_entry.reservation_added_block = predicted_entry.reservation_added_block;

    context.decode_entries.push_back(decode_entry);
    context.decode_host.block_table_indptr.push_back(decode_entry.block_table_end);
    context.decode_host.query_positions.push_back(decode_entry.query_position);
    context.decode_host.kv_seq_lens.push_back(decode_entry.kv_seq_len);
    context.decode_host.sequence_ids.push_back(decode_entry.sequence_id);
    context.decode_host.request_slots.push_back(decode_entry.request_slot);
  }

  for (const PrefillMetadataEntry& prefill_entry : batch_metadata.prefill_entries()) {
    const RequestState& request_state =
        FindRequestState(request_states, prefill_entry.request_id);
    if (prefill_entry.kv_seq_len_before_chunk !=
        request_state.num_prompt_tokens_consumed) {
      throw std::runtime_error(
          "prefill metadata consumed progress does not match request state");
    }
    if (prefill_entry.chunk_start != prefill_entry.kv_seq_len_before_chunk) {
      throw std::runtime_error(
          "prefill metadata chunk start does not match consumed progress");
    }

    PrefillExecutionEntry entry;
    entry.request_id = prefill_entry.request_id;
    entry.request_slot = request_state.arrival_order;
    entry.sequence_id = prefill_entry.sequence_id;
    entry.chunk_start = prefill_entry.chunk_start;
    entry.chunk_end = prefill_entry.chunk_end;
    entry.prompt_token_ids = request_state.request.prompt_token_ids;
    const bool is_full_prompt_span =
        request_state.num_prompt_tokens_consumed == 0 &&
        CoversWholePromptSpan(
            entry.chunk_start,
            entry.chunk_end,
            request_state.request.prompt_token_ids.size());
    entry.prefill_mode = is_full_prompt_span ? PrefillExecutionMode::kFullPrompt
                                             : PrefillExecutionMode::kChunked;

    context.prefill_entries.push_back(entry);
    context.prefill_host.sequence_ids.push_back(entry.sequence_id);
    context.prefill_host.chunk_starts.push_back(entry.chunk_start);
    context.prefill_host.chunk_ends.push_back(entry.chunk_end);
    context.prefill_host.request_slots.push_back(entry.request_slot);
  }

  context.packed_prefill_host.group_indptr = batch_metadata.prefill_group_indptr();
  context.packed_prefill_host.packed_token_indptr =
      batch_metadata.prefill_packed_token_indptr();
  for (std::size_t idx = 1; idx < context.packed_prefill_host.group_indptr.size(); ++idx) {
    PackedPrefillExecutionGroup group;
    group.entry_begin = context.packed_prefill_host.group_indptr[idx - 1];
    group.entry_end = context.packed_prefill_host.group_indptr[idx];
    group.packed_token_begin =
        context.packed_prefill_host.packed_token_indptr[idx - 1];
    group.packed_token_end = context.packed_prefill_host.packed_token_indptr[idx];
    context.packed_prefill_groups.push_back(group);
  }
  for (const PackedPrefillGroup& group : plan.packed_prefill_groups) {
    for (const PackedPrefillSegment& segment : group.segments) {
      const RequestState& request_state =
          FindRequestState(request_states, segment.request_id);
      if (request_state.sequence_id != segment.sequence_id) {
        throw std::runtime_error("packed prefill segment sequence does not match request state");
      }
      ValidatePromptChunkBounds(
          segment.chunk_start,
          segment.chunk_end,
          request_state.request.prompt_token_ids.size(),
          "packed prefill segment");
      if (segment.packed_token_end - segment.packed_token_begin !=
          segment.chunk_end - segment.chunk_start) {
        throw std::runtime_error(
            "packed prefill segment token span must match its chunk span");
      }

      context.packed_prefill_host.segment_request_slots.push_back(
          request_state.arrival_order);
      context.packed_prefill_host.segment_sequence_ids.push_back(segment.sequence_id);
      context.packed_prefill_host.segment_chunk_starts.push_back(segment.chunk_start);
      context.packed_prefill_host.segment_chunk_ends.push_back(segment.chunk_end);
      for (std::int32_t token_position = segment.chunk_start;
           token_position < segment.chunk_end;
           ++token_position) {
        context.packed_prefill_host.token_ids.push_back(
            request_state.request.prompt_token_ids[static_cast<std::size_t>(token_position)]);
        context.packed_prefill_host.token_positions.push_back(token_position);
      }
    }
  }

  context.Validate();
  return context;
}

}  // namespace mytrue_vllm
