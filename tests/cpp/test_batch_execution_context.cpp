#include <cstdint>
#include <exception>
#include <iostream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "engine/request.h"
#include "engine/request_state.h"
#include "engine/scheduler.h"
#include "memory/paged_kv_cache.h"
#include "model/model_config.h"
#include "runtime/batch_execution_context.h"
#include "runtime/batch_metadata.h"
#include "runtime/predicted_decode_metadata.h"

namespace {

mytrue_vllm::ModelConfig MakeModelConfig() {
  mytrue_vllm::ModelConfig cfg;
  cfg.hidden_size = 8;
  cfg.intermediate_size = 16;
  cfg.num_hidden_layers = 1;
  cfg.num_attention_heads = 2;
  cfg.num_key_value_heads = 2;
  return cfg;
}

mytrue_vllm::RequestState MakeRequestState(
    const std::string& request_id,
    std::vector<std::int32_t> prompt_token_ids,
    std::int32_t max_new_tokens,
    std::int32_t arrival_order,
    std::int32_t arrival_iteration,
    std::int32_t sequence_id) {
  mytrue_vllm::Request request;
  request.request_id = request_id;
  request.prompt_token_ids = std::move(prompt_token_ids);
  request.all_token_ids = request.prompt_token_ids;
  request.num_prompt_tokens = static_cast<std::int32_t>(request.prompt_token_ids.size());
  request.cur_seq_len = request.num_prompt_tokens;
  request.max_new_tokens = max_new_tokens;
  return mytrue_vllm::RequestState::FromRequest(
      std::move(request),
      arrival_order,
      arrival_iteration,
      sequence_id);
}

std::unordered_map<std::int32_t, std::vector<std::int32_t>> BuildBlockTables(
    const mytrue_vllm::PagedKVCache& cache,
    const std::vector<std::int32_t>& sequence_ids) {
  std::unordered_map<std::int32_t, std::vector<std::int32_t>> out;
  for (const std::int32_t sequence_id : sequence_ids) {
    out.emplace(sequence_id, cache.SequencePhysicalBlocks(sequence_id));
  }
  return out;
}

void AddPackedPrefillGroup(
    mytrue_vllm::IterationPlan& plan,
    const std::vector<mytrue_vllm::PrefillChunk>& chunks) {
  mytrue_vllm::PackedPrefillGroup packed_group;
  std::int32_t packed_token_count = 0;
  for (const mytrue_vllm::PrefillChunk& chunk : chunks) {
    mytrue_vllm::PackedPrefillSegment packed_segment;
    packed_segment.request_id = chunk.request_id;
    packed_segment.sequence_id = chunk.sequence_id;
    packed_segment.chunk_start = chunk.chunk_start;
    packed_segment.chunk_end = chunk.chunk_end;
    packed_segment.packed_token_begin = packed_token_count;
    packed_token_count += chunk.chunk_end - chunk.chunk_start;
    packed_segment.packed_token_end = packed_token_count;
    packed_group.segments.push_back(packed_segment);
  }
  packed_group.packed_token_count = packed_token_count;
  plan.packed_prefill_groups.push_back(packed_group);
}

void AddSinglePackedPrefillGroup(
    mytrue_vllm::IterationPlan& plan,
    const mytrue_vllm::PrefillChunk& chunk) {
  AddPackedPrefillGroup(plan, {chunk});
}

}  // namespace

int main() {
  try {
  using mytrue_vllm::BatchExecutionContext;
  using mytrue_vllm::BatchKind;
  using mytrue_vllm::BatchMetadata;
  using mytrue_vllm::BuildBatchExecutionContext;
  using mytrue_vllm::IterationPlan;
  using mytrue_vllm::PagedKVCache;
  using mytrue_vllm::PackedPrefillGroup;
  using mytrue_vllm::PackedPrefillSegment;
  using mytrue_vllm::PrefillChunk;
  using mytrue_vllm::PredictedDecodeBatchMetadata;
  using mytrue_vllm::RequestState;
  using mytrue_vllm::SchedulerState;

  PagedKVCache cache;
  cache.Allocate(MakeModelConfig(), 16, 4);
  const std::int32_t decode_sequence_id = cache.CreateSequence();
  const std::int32_t prefill_sequence_id = cache.CreateSequence();
  for (std::int32_t idx = 0; idx < 4; ++idx) {
    cache.AppendTokenSlot(decode_sequence_id);
  }
  for (std::int32_t idx = 0; idx < 1; ++idx) {
    cache.AppendTokenSlot(prefill_sequence_id);
  }

  RequestState decode_state =
      MakeRequestState("decode", {10, 11, 12}, 3, 0, 0, decode_sequence_id);
  decode_state.scheduler_state = SchedulerState::kReadyDecode;
  decode_state.request.generated_token_ids.push_back(77);
  decode_state.request.all_token_ids.push_back(77);
  decode_state.request.num_generated_tokens = 1;
  decode_state.request.cur_seq_len = 4;

  RequestState prefill_state =
      MakeRequestState("prefill", {21, 22, 23, 24}, 2, 1, 0, prefill_sequence_id);
  prefill_state.scheduler_state = SchedulerState::kRunningPrefill;
  prefill_state.num_prompt_tokens_consumed = 1;
  prefill_state.request.cur_seq_len = 1;
  prefill_state.request.all_token_ids = {21};

  IterationPlan plan;
  plan.decode_request_ids = {"decode"};
  PrefillChunk chunk;
  chunk.request_id = "prefill";
  chunk.sequence_id = prefill_sequence_id;
  chunk.chunk_start = 1;
  chunk.chunk_end = 3;
  plan.prefill_chunks.push_back(chunk);
  AddSinglePackedPrefillGroup(plan, chunk);
  plan.total_token_count = 3;

  BatchMetadata batch_metadata;
  batch_metadata.Build(
      plan,
      {&decode_state, &prefill_state},
      BuildBlockTables(cache, {decode_sequence_id, prefill_sequence_id}));

  PredictedDecodeBatchMetadata predicted_metadata;
  predicted_metadata.Build(
      batch_metadata,
      {{decode_sequence_id, cache.PredictAppendTokenSlot(decode_sequence_id)}});

  const BatchExecutionContext context = BuildBatchExecutionContext(
      plan,
      {&decode_state, &prefill_state},
      batch_metadata,
      predicted_metadata);

  if (context.batch_kind != BatchKind::kMixed) {
    throw std::runtime_error("batch execution context should preserve mixed batch kind");
  }
  if (context.decode_entries.size() != 1 || context.prefill_entries.size() != 1) {
    throw std::runtime_error("batch execution context should keep one decode and one prefill entry");
  }
  if (context.decode_entries[0].request_slot != 0 ||
      context.prefill_entries[0].request_slot != 1) {
    throw std::runtime_error("request slots should track request arrival order");
  }
  if (context.decode_entries[0].input_token_id != 77) {
    throw std::runtime_error("decode input token should use the last generated token");
  }
  if (context.decode_host.block_table_indptr != std::vector<std::int32_t>({0, 2})) {
    throw std::runtime_error("decode block table indptr should describe the predicted span");
  }
  if (context.prefill_entries[0].chunk_start != 1 ||
      context.prefill_entries[0].chunk_end != 3) {
    throw std::runtime_error("prefill chunk bounds should be preserved");
  }
  if (context.prefill_entries[0].prefill_mode !=
      mytrue_vllm::PrefillExecutionMode::kChunked) {
    throw std::runtime_error("continued prefill should be marked as chunked");
  }
  if (context.prefill_entries[0].prompt_token_ids !=
      std::vector<std::int32_t>({21, 22, 23, 24})) {
    throw std::runtime_error("prefill prompt tokens should preserve the full prompt");
  }
  if (context.packed_prefill_host.group_indptr != std::vector<std::int32_t>({0, 1}) ||
      context.packed_prefill_host.packed_token_indptr != std::vector<std::int32_t>({0, 2})) {
    throw std::runtime_error("packed prefill indptr metadata should preserve group boundaries");
  }
  if (context.packed_prefill_host.token_ids != std::vector<std::int32_t>({22, 23})) {
    throw std::runtime_error("packed prefill token ids should preserve the packed prompt layout");
  }
  if (context.packed_prefill_host.token_positions != std::vector<std::int32_t>({1, 2})) {
    throw std::runtime_error(
        "packed prefill token positions should preserve original sequence positions");
  }
  if (context.packed_prefill_host.segment_request_slots != std::vector<std::int32_t>({1}) ||
      context.packed_prefill_host.segment_sequence_ids !=
          std::vector<std::int32_t>({prefill_sequence_id}) ||
      context.packed_prefill_host.segment_chunk_starts != std::vector<std::int32_t>({1}) ||
      context.packed_prefill_host.segment_chunk_ends != std::vector<std::int32_t>({3})) {
    throw std::runtime_error("packed prefill segment metadata should preserve segment order");
  }
  const std::size_t expected_serialized_bytes =
      sizeof(std::int32_t) *
      (context.decode_host.block_tables.size() +
       context.decode_host.block_table_indptr.size() +
       context.decode_host.query_positions.size() +
       context.decode_host.kv_seq_lens.size() +
       context.decode_host.sequence_ids.size() +
       context.decode_host.request_slots.size() +
       context.prefill_host.sequence_ids.size() +
       context.prefill_host.chunk_starts.size() +
       context.prefill_host.chunk_ends.size() +
       context.prefill_host.request_slots.size() +
       context.packed_prefill_host.group_indptr.size() +
       context.packed_prefill_host.packed_token_indptr.size() +
       context.packed_prefill_host.token_ids.size() +
       context.packed_prefill_host.token_positions.size() +
       context.packed_prefill_host.segment_request_slots.size() +
       context.packed_prefill_host.segment_sequence_ids.size() +
       context.packed_prefill_host.segment_chunk_starts.size() +
       context.packed_prefill_host.segment_chunk_ends.size());
  if (context.SerializedMetadataBytes() != expected_serialized_bytes) {
    throw std::runtime_error("serialized metadata bytes should match the exact host buffer footprint");
  }

  BatchExecutionContext invalid_context = context;
  invalid_context.decode_host.request_slots.clear();
  bool threw = false;
  try {
    invalid_context.Validate();
  } catch (const std::runtime_error&) {
    threw = true;
  }
  if (!threw) {
    throw std::runtime_error("Validate should reject inconsistent decode host metadata sizes");
  }

  BatchExecutionContext malformed_offsets = context;
  malformed_offsets.decode_host.block_tables.pop_back();
  threw = false;
  try {
    malformed_offsets.Validate();
  } catch (const std::runtime_error&) {
    threw = true;
  }
  if (!threw) {
    throw std::runtime_error("Validate should reject decode indptr and block table size mismatches");
  }

  BatchExecutionContext malformed_packed_span = context;
  malformed_packed_span.packed_prefill_groups[0].packed_token_end += 1;
  malformed_packed_span.packed_prefill_host.packed_token_indptr[1] += 1;
  threw = false;
  try {
    malformed_packed_span.Validate();
  } catch (const std::runtime_error&) {
    threw = true;
  }
  if (!threw) {
    throw std::runtime_error(
        "Validate should reject packed prefill metadata whose packed token span does not match chunk tokens");
  }

  BatchExecutionContext malformed_packed_layout = context;
  malformed_packed_layout.packed_prefill_host.token_positions.pop_back();
  threw = false;
  try {
    malformed_packed_layout.Validate();
  } catch (const std::runtime_error&) {
    threw = true;
  }
  if (!threw) {
    throw std::runtime_error(
        "Validate should reject packed prefill metadata whose token ids and positions diverge");
  }

  BatchExecutionContext malformed_packed_token_terminator = context;
  malformed_packed_token_terminator.packed_prefill_host.token_ids.pop_back();
  threw = false;
  try {
    malformed_packed_token_terminator.Validate();
  } catch (const std::runtime_error&) {
    threw = true;
  }
  if (!threw) {
    throw std::runtime_error(
        "Validate should reject packed prefill metadata whose token indptr terminator does not match token ids size");
  }

  BatchExecutionContext malformed_packed_token_positions = context;
  std::swap(
      malformed_packed_token_positions.packed_prefill_host.token_positions[0],
      malformed_packed_token_positions.packed_prefill_host.token_positions[1]);
  threw = false;
  try {
    malformed_packed_token_positions.Validate();
  } catch (const std::runtime_error&) {
    threw = true;
  }
  if (!threw) {
    throw std::runtime_error(
        "Validate should reject packed prefill metadata whose token positions do not follow segment order");
  }

  BatchExecutionContext malformed_packed_token_ids = context;
  std::swap(
      malformed_packed_token_ids.packed_prefill_host.token_ids[0],
      malformed_packed_token_ids.packed_prefill_host.token_ids[1]);
  threw = false;
  try {
    malformed_packed_token_ids.Validate();
  } catch (const std::runtime_error&) {
    threw = true;
  }
  if (!threw) {
    throw std::runtime_error(
        "Validate should reject packed prefill metadata whose token ids do not follow segment order");
  }

  PredictedDecodeBatchMetadata mismatched_predicted_metadata;
  threw = false;
  try {
    BuildBatchExecutionContext(
        plan,
        {&decode_state, &prefill_state},
        batch_metadata,
        mismatched_predicted_metadata);
  } catch (const std::runtime_error&) {
    threw = true;
  }
  if (!threw) {
    throw std::runtime_error("BuildBatchExecutionContext should reject mismatched decode metadata");
  }

  const std::int32_t alternate_decode_sequence_id = cache.CreateSequence();
  for (std::int32_t idx = 0; idx < 2; ++idx) {
    cache.AppendTokenSlot(alternate_decode_sequence_id);
  }
  RequestState alternate_decode_state =
      MakeRequestState("alternate-decode", {31, 32}, 2, 2, 0, alternate_decode_sequence_id);
  alternate_decode_state.scheduler_state = SchedulerState::kReadyDecode;
  alternate_decode_state.request.generated_token_ids.push_back(88);
  alternate_decode_state.request.all_token_ids.push_back(88);
  alternate_decode_state.request.num_generated_tokens = 1;
  alternate_decode_state.request.cur_seq_len = 3;

  IterationPlan alternate_plan;
  alternate_plan.decode_request_ids = {"alternate-decode"};
  alternate_plan.total_token_count = 1;
  BatchMetadata alternate_batch_metadata;
  alternate_batch_metadata.Build(
      alternate_plan,
      {&alternate_decode_state},
      BuildBlockTables(cache, {alternate_decode_sequence_id}));
  PredictedDecodeBatchMetadata mismatched_identity_metadata;
  mismatched_identity_metadata.Build(
      alternate_batch_metadata,
      {{alternate_decode_sequence_id, cache.PredictAppendTokenSlot(alternate_decode_sequence_id)}});
  threw = false;
  try {
    BuildBatchExecutionContext(
        plan,
        {&decode_state, &prefill_state},
        batch_metadata,
        mismatched_identity_metadata);
  } catch (const std::runtime_error&) {
    threw = true;
  }
  if (!threw) {
    throw std::runtime_error("BuildBatchExecutionContext should reject decode identity mismatches");
  }

  PagedKVCache full_prefill_cache;
  full_prefill_cache.Allocate(MakeModelConfig(), 16, 4);
  const std::int32_t full_prefill_sequence_id = full_prefill_cache.CreateSequence();
  for (std::int32_t idx = 0; idx < 4; ++idx) {
    full_prefill_cache.AppendTokenSlot(full_prefill_sequence_id);
  }

  RequestState full_prefill_state =
      MakeRequestState("prefill-full", {61, 62, 63, 64}, 2, 0, 0, full_prefill_sequence_id);
  full_prefill_state.scheduler_state = SchedulerState::kRunningPrefill;

  IterationPlan full_prefill_plan;
  PrefillChunk full_prefill_chunk;
  full_prefill_chunk.request_id = "prefill-full";
  full_prefill_chunk.sequence_id = full_prefill_sequence_id;
  full_prefill_chunk.chunk_start = 0;
  full_prefill_chunk.chunk_end = 4;
  full_prefill_plan.prefill_chunks.push_back(full_prefill_chunk);
  AddSinglePackedPrefillGroup(full_prefill_plan, full_prefill_chunk);
  full_prefill_plan.total_token_count = 4;

  BatchMetadata full_prefill_metadata;
  full_prefill_metadata.Build(
      full_prefill_plan,
      {&full_prefill_state},
      BuildBlockTables(full_prefill_cache, {full_prefill_sequence_id}));

  PredictedDecodeBatchMetadata empty_full_prefill_predicted_metadata;
  const BatchExecutionContext full_context = BuildBatchExecutionContext(
      full_prefill_plan,
      {&full_prefill_state},
      full_prefill_metadata,
      empty_full_prefill_predicted_metadata);
  if (full_context.prefill_entries.size() != 1) {
    throw std::runtime_error("full prefill should produce exactly one prefill entry");
  }
  if (full_context.prefill_entries[0].prefill_mode !=
      mytrue_vllm::PrefillExecutionMode::kFullPrompt) {
    throw std::runtime_error("full prefill should be marked as a full prompt");
  }
  if (full_context.packed_prefill_groups.size() != 1) {
    throw std::runtime_error("full packed prefill should produce one execution group");
  }
  if (full_context.packed_prefill_groups[0].entry_begin != 0 ||
      full_context.packed_prefill_groups[0].entry_end != 1 ||
      full_context.packed_prefill_groups[0].packed_token_begin != 0 ||
      full_context.packed_prefill_groups[0].packed_token_end != 4) {
    throw std::runtime_error("full packed prefill execution group bounds are incorrect");
  }
  if (full_context.packed_prefill_host.token_ids !=
          std::vector<std::int32_t>({61, 62, 63, 64}) ||
      full_context.packed_prefill_host.token_positions !=
          std::vector<std::int32_t>({0, 1, 2, 3})) {
    throw std::runtime_error("full packed prefill should preserve the full token layout");
  }

  const std::int32_t packed_sequence_a = full_prefill_cache.CreateSequence();
  const std::int32_t packed_sequence_b = full_prefill_cache.CreateSequence();
  RequestState packed_state_a =
      MakeRequestState("packed-a", {101, 102, 103, 104}, 2, 3, 0, packed_sequence_a);
  RequestState packed_state_b =
      MakeRequestState("packed-b", {201, 202, 203, 204, 205}, 2, 4, 0, packed_sequence_b);
  packed_state_a.scheduler_state = SchedulerState::kRunningPrefill;
  packed_state_b.scheduler_state = SchedulerState::kRunningPrefill;
  packed_state_a.num_prompt_tokens_consumed = 1;
  packed_state_b.num_prompt_tokens_consumed = 2;
  packed_state_a.request.cur_seq_len = 1;
  packed_state_b.request.cur_seq_len = 2;
  packed_state_a.request.all_token_ids = {101};
  packed_state_b.request.all_token_ids = {201, 202};

  IterationPlan packed_group_plan;
  PrefillChunk packed_chunk_a;
  packed_chunk_a.request_id = "packed-a";
  packed_chunk_a.sequence_id = packed_sequence_a;
  packed_chunk_a.chunk_start = 1;
  packed_chunk_a.chunk_end = 3;
  PrefillChunk packed_chunk_b;
  packed_chunk_b.request_id = "packed-b";
  packed_chunk_b.sequence_id = packed_sequence_b;
  packed_chunk_b.chunk_start = 2;
  packed_chunk_b.chunk_end = 5;
  packed_group_plan.prefill_chunks = {packed_chunk_a, packed_chunk_b};
  AddPackedPrefillGroup(packed_group_plan, packed_group_plan.prefill_chunks);
  packed_group_plan.total_token_count = 5;

  BatchMetadata packed_group_metadata;
  packed_group_metadata.Build(
      packed_group_plan,
      {&packed_state_a, &packed_state_b},
      BuildBlockTables(full_prefill_cache, {packed_sequence_a, packed_sequence_b}));
  const BatchExecutionContext packed_group_context = BuildBatchExecutionContext(
      packed_group_plan,
      {&packed_state_a, &packed_state_b},
      packed_group_metadata,
      PredictedDecodeBatchMetadata{});
  if (packed_group_context.packed_prefill_groups.size() != 1 ||
      packed_group_context.packed_prefill_host.group_indptr !=
          std::vector<std::int32_t>({0, 2}) ||
      packed_group_context.packed_prefill_host.packed_token_indptr !=
          std::vector<std::int32_t>({0, 5})) {
    throw std::runtime_error("packed prefill multi-segment group bounds are incorrect");
  }
  if (packed_group_context.packed_prefill_host.token_ids !=
          std::vector<std::int32_t>({102, 103, 203, 204, 205}) ||
      packed_group_context.packed_prefill_host.token_positions !=
          std::vector<std::int32_t>({1, 2, 2, 3, 4})) {
    throw std::runtime_error("packed prefill token layout should follow segment order");
  }
  if (packed_group_context.packed_prefill_host.segment_request_slots !=
          std::vector<std::int32_t>({3, 4}) ||
      packed_group_context.packed_prefill_host.segment_sequence_ids !=
          std::vector<std::int32_t>({packed_sequence_a, packed_sequence_b}) ||
      packed_group_context.packed_prefill_host.segment_chunk_starts !=
          std::vector<std::int32_t>({1, 2}) ||
      packed_group_context.packed_prefill_host.segment_chunk_ends !=
          std::vector<std::int32_t>({3, 5})) {
    throw std::runtime_error("packed prefill segment metadata should follow segment order");
  }

  const std::int32_t prefix_packed_sequence_a = full_prefill_cache.CreateSequence();
  const std::int32_t prefix_packed_sequence_b = full_prefill_cache.CreateSequence();
  RequestState prefix_packed_state_a =
      MakeRequestState("prefix-packed-a", {301, 302, 303}, 2, 5, 0, prefix_packed_sequence_a);
  RequestState prefix_packed_state_b =
      MakeRequestState("prefix-packed-b", {401, 402, 403, 404}, 2, 6, 0, prefix_packed_sequence_b);
  prefix_packed_state_a.scheduler_state = SchedulerState::kRunningPrefill;
  prefix_packed_state_b.scheduler_state = SchedulerState::kRunningPrefill;

  IterationPlan prefix_packed_plan;
  PrefillChunk prefix_packed_chunk_a;
  prefix_packed_chunk_a.request_id = "prefix-packed-a";
  prefix_packed_chunk_a.sequence_id = prefix_packed_sequence_a;
  prefix_packed_chunk_a.chunk_start = 0;
  prefix_packed_chunk_a.chunk_end = 3;
  PrefillChunk prefix_packed_chunk_b;
  prefix_packed_chunk_b.request_id = "prefix-packed-b";
  prefix_packed_chunk_b.sequence_id = prefix_packed_sequence_b;
  prefix_packed_chunk_b.chunk_start = 0;
  prefix_packed_chunk_b.chunk_end = 4;
  prefix_packed_plan.prefill_chunks = {prefix_packed_chunk_a, prefix_packed_chunk_b};
  AddSinglePackedPrefillGroup(prefix_packed_plan, prefix_packed_chunk_a);
  prefix_packed_plan.total_token_count = 7;

  BatchMetadata prefix_packed_metadata;
  prefix_packed_metadata.Build(
      prefix_packed_plan,
      {&prefix_packed_state_a, &prefix_packed_state_b},
      BuildBlockTables(
          full_prefill_cache,
          {prefix_packed_sequence_a, prefix_packed_sequence_b}));
  const BatchExecutionContext prefix_packed_context = BuildBatchExecutionContext(
      prefix_packed_plan,
      {&prefix_packed_state_a, &prefix_packed_state_b},
      prefix_packed_metadata,
      PredictedDecodeBatchMetadata{});
  if (prefix_packed_context.prefill_entries.size() != 2 ||
      prefix_packed_context.packed_prefill_groups.size() != 1) {
    throw std::runtime_error(
        "prefix-packed prefill should preserve two entries and one packed execution group");
  }
  if (prefix_packed_context.packed_prefill_host.group_indptr !=
          std::vector<std::int32_t>({0, 1}) ||
      prefix_packed_context.packed_prefill_host.packed_token_indptr !=
          std::vector<std::int32_t>({0, 3}) ||
      prefix_packed_context.packed_prefill_host.segment_request_slots !=
          std::vector<std::int32_t>({5}) ||
      prefix_packed_context.packed_prefill_host.segment_sequence_ids !=
          std::vector<std::int32_t>({prefix_packed_sequence_a}) ||
      prefix_packed_context.packed_prefill_host.segment_chunk_starts !=
          std::vector<std::int32_t>({0}) ||
      prefix_packed_context.packed_prefill_host.segment_chunk_ends !=
          std::vector<std::int32_t>({3})) {
    throw std::runtime_error(
        "prefix-packed metadata should only cover the packed prefill entry prefix");
  }
  if (prefix_packed_context.packed_prefill_host.token_ids !=
          std::vector<std::int32_t>({301, 302, 303}) ||
      prefix_packed_context.packed_prefill_host.token_positions !=
          std::vector<std::int32_t>({0, 1, 2})) {
    throw std::runtime_error(
        "prefix-packed token layout should cover only the packed entry prefix");
  }

  RequestState stale_prefill_state =
      MakeRequestState("prefill-stale", {71, 72, 73, 74}, 2, 1, 0, full_prefill_sequence_id);
  stale_prefill_state.scheduler_state = SchedulerState::kRunningPrefill;
  stale_prefill_state.num_prompt_tokens_consumed = 1;

  IterationPlan stale_prefill_plan;
  PrefillChunk stale_prefill_chunk;
  stale_prefill_chunk.request_id = "prefill-stale";
  stale_prefill_chunk.sequence_id = full_prefill_sequence_id;
  stale_prefill_chunk.chunk_start = 1;
  stale_prefill_chunk.chunk_end = 4;
  stale_prefill_plan.prefill_chunks.push_back(stale_prefill_chunk);
  AddSinglePackedPrefillGroup(stale_prefill_plan, stale_prefill_chunk);
  stale_prefill_plan.total_token_count = 3;

  BatchMetadata stale_prefill_metadata;
  stale_prefill_metadata.Build(
      stale_prefill_plan,
      {&stale_prefill_state},
      BuildBlockTables(full_prefill_cache, {full_prefill_sequence_id}));
  stale_prefill_state.num_prompt_tokens_consumed = 2;

  threw = false;
  try {
    BuildBatchExecutionContext(
        stale_prefill_plan,
        {&stale_prefill_state},
        stale_prefill_metadata,
        empty_full_prefill_predicted_metadata);
  } catch (const std::runtime_error&) {
    threw = true;
  }
  if (!threw) {
    throw std::runtime_error(
        "BuildBatchExecutionContext should reject stale consumed-progress for prefill");
  }

  RequestState mismatched_chunk_state =
      MakeRequestState("prefill-mismatched-chunk", {81, 82, 83, 84}, 2, 2, 0, full_prefill_sequence_id);
  mismatched_chunk_state.scheduler_state = SchedulerState::kRunningPrefill;
  mismatched_chunk_state.num_prompt_tokens_consumed = 2;

  IterationPlan mismatched_chunk_plan;
  PrefillChunk mismatched_chunk;
  mismatched_chunk.request_id = "prefill-mismatched-chunk";
  mismatched_chunk.sequence_id = full_prefill_sequence_id;
  mismatched_chunk.chunk_start = 0;
  mismatched_chunk.chunk_end = 4;
  mismatched_chunk_plan.prefill_chunks.push_back(mismatched_chunk);
  AddSinglePackedPrefillGroup(mismatched_chunk_plan, mismatched_chunk);
  mismatched_chunk_plan.total_token_count = 4;

  BatchMetadata mismatched_chunk_metadata;
  mismatched_chunk_metadata.Build(
      mismatched_chunk_plan,
      {&mismatched_chunk_state},
      BuildBlockTables(full_prefill_cache, {full_prefill_sequence_id}));

  threw = false;
  try {
    BuildBatchExecutionContext(
        mismatched_chunk_plan,
        {&mismatched_chunk_state},
        mismatched_chunk_metadata,
        empty_full_prefill_predicted_metadata);
  } catch (const std::runtime_error&) {
    threw = true;
  }
  if (!threw) {
    throw std::runtime_error(
        "BuildBatchExecutionContext should reject prefill chunks that do not start at consumed progress");
  }

  return 0;
  } catch (const std::exception& ex) {
    std::cerr << ex.what() << '\n';
    return 1;
  }
}
