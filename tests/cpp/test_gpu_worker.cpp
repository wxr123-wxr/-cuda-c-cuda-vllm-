#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "engine/request.h"
#include "engine/request_state.h"
#include "engine/scheduler.h"
#include "memory/kv_cache_backend.h"
#include "runtime/batch_execution_context.h"
#include "runtime/batch_metadata.h"
#include "runtime/gpu_worker.h"
#include "runtime/predicted_decode_metadata.h"
#include "runtime/staged_prefill_metadata.h"

namespace {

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
    mytrue_vllm::GPUWorker& worker,
    const std::vector<std::int32_t>& sequence_ids) {
  std::unordered_map<std::int32_t, std::vector<std::int32_t>> out;
  for (const std::int32_t sequence_id : sequence_ids) {
    out.emplace(sequence_id, worker.SequencePhysicalBlocks(sequence_id));
  }
  return out;
}

void AddSinglePackedPrefillGroup(
    mytrue_vllm::IterationPlan& plan,
    const mytrue_vllm::PrefillChunk& chunk) {
  mytrue_vllm::PackedPrefillGroup group;
  mytrue_vllm::PackedPrefillSegment segment;
  segment.request_id = chunk.request_id;
  segment.sequence_id = chunk.sequence_id;
  segment.chunk_start = chunk.chunk_start;
  segment.chunk_end = chunk.chunk_end;
  segment.packed_token_begin = 0;
  segment.packed_token_end = chunk.chunk_end - chunk.chunk_start;
  group.segments.push_back(segment);
  group.packed_token_count = segment.packed_token_end;
  plan.packed_prefill_groups.push_back(group);
}

void AddPackedPrefillGroup(
    mytrue_vllm::IterationPlan& plan,
    const std::vector<mytrue_vllm::PrefillChunk>& chunks) {
  mytrue_vllm::PackedPrefillGroup group;
  std::int32_t packed_token_count = 0;
  for (const mytrue_vllm::PrefillChunk& chunk : chunks) {
    mytrue_vllm::PackedPrefillSegment segment;
    segment.request_id = chunk.request_id;
    segment.sequence_id = chunk.sequence_id;
    segment.chunk_start = chunk.chunk_start;
    segment.chunk_end = chunk.chunk_end;
    segment.packed_token_begin = packed_token_count;
    packed_token_count += chunk.chunk_end - chunk.chunk_start;
    segment.packed_token_end = packed_token_count;
    group.segments.push_back(segment);
  }
  group.packed_token_count = packed_token_count;
  plan.packed_prefill_groups.push_back(group);
}

void AssertDecodeIdentity(
    const mytrue_vllm::DecodeExecutionOutput& actual,
    const mytrue_vllm::DecodeExecutionEntry& expected,
    const char* label) {
  if (actual.request_slot != expected.request_slot) {
    throw std::runtime_error(
        std::string(label) + " decode result should preserve request slot");
  }
  if (actual.sequence_id != expected.sequence_id) {
    throw std::runtime_error(
        std::string(label) + " decode result should preserve sequence id");
  }
}

void AssertPrefillIdentity(
    const mytrue_vllm::PrefillExecutionOutput& actual,
    const mytrue_vllm::PrefillExecutionEntry& expected,
    const char* label) {
  if (actual.request_slot != expected.request_slot) {
    throw std::runtime_error(
        std::string(label) + " prefill result should preserve request slot");
  }
  if (actual.sequence_id != expected.sequence_id) {
    throw std::runtime_error(
        std::string(label) + " prefill result should preserve sequence id");
  }
  if (actual.chunk_start != expected.chunk_start) {
    throw std::runtime_error(
        std::string(label) + " prefill result should preserve chunk_start");
  }
  if (actual.chunk_end != expected.chunk_end) {
    throw std::runtime_error(
        std::string(label) + " prefill result should preserve chunk_end");
  }
  if (actual.prefill_mode != expected.prefill_mode) {
    throw std::runtime_error(
        std::string(label) + " prefill result should preserve prefill mode");
  }
}

void AssertPrefillDispatchBehavior(
    const mytrue_vllm::PrefillExecutionOutput& actual,
    const std::string& expected_attention_backend,
    std::int32_t expected_processed_tokens,
    const char* label) {
  if (actual.model_output.attention_backend != expected_attention_backend) {
    throw std::runtime_error(
        std::string(label) + " prefill result should use attention backend " +
        expected_attention_backend + ", got " + actual.model_output.attention_backend);
  }
  if (actual.model_output.processed_tokens != expected_processed_tokens) {
    throw std::runtime_error(
        std::string(label) + " prefill result should report processed_tokens=" +
        std::to_string(expected_processed_tokens) + ", got " +
        std::to_string(actual.model_output.processed_tokens));
  }
}

std::int32_t ExpectedMetadataCopyCount(
    const mytrue_vllm::BatchExecutionContext& context) {
  std::int32_t copy_count = 0;
  auto add_if_non_empty = [&copy_count](const std::vector<std::int32_t>& values) {
    if (!values.empty()) {
      ++copy_count;
    }
  };

  add_if_non_empty(context.decode_host.block_tables);
  add_if_non_empty(context.decode_host.block_table_indptr);
  add_if_non_empty(context.decode_host.query_positions);
  add_if_non_empty(context.decode_host.kv_seq_lens);
  add_if_non_empty(context.decode_host.sequence_ids);
  add_if_non_empty(context.decode_host.request_slots);

  add_if_non_empty(context.prefill_host.sequence_ids);
  add_if_non_empty(context.prefill_host.chunk_starts);
  add_if_non_empty(context.prefill_host.chunk_ends);
  add_if_non_empty(context.prefill_host.request_slots);

  add_if_non_empty(context.packed_prefill_host.group_indptr);
  add_if_non_empty(context.packed_prefill_host.packed_token_indptr);
  add_if_non_empty(context.packed_prefill_host.token_ids);
  add_if_non_empty(context.packed_prefill_host.token_positions);
  add_if_non_empty(context.packed_prefill_host.segment_request_slots);
  add_if_non_empty(context.packed_prefill_host.segment_sequence_ids);
  add_if_non_empty(context.packed_prefill_host.segment_chunk_starts);
  add_if_non_empty(context.packed_prefill_host.segment_chunk_ends);

  return copy_count;
}

class CorruptingPackedPrefillGPUWorker : public mytrue_vllm::GPUWorker {
 public:
  enum class CorruptionMode {
    kNone,
    kTokenId,
    kTokenPosition,
  };

  void SetCorruptionMode(CorruptionMode mode) {
    corruption_mode_ = mode;
  }

 protected:
  void OnStagedPrefillBatchMaterialized(
      mytrue_vllm::StagedPrefillExecutionMetadataBatch& batch) override {
    if (batch.packed_groups.empty()) {
      return;
    }
    if (corruption_mode_ == CorruptionMode::kTokenId &&
        !batch.packed_groups[0].token_ids.empty()) {
      batch.packed_groups[0].token_ids[0] += 99;
    }
    if (corruption_mode_ == CorruptionMode::kTokenPosition &&
        !batch.packed_groups[0].token_positions.empty()) {
      batch.packed_groups[0].token_positions[0] += 1;
    }
  }

 private:
  CorruptionMode corruption_mode_ = CorruptionMode::kNone;
};

}  // namespace

int main() {
  try {
    using mytrue_vllm::BatchExecutionContext;
    using mytrue_vllm::BatchKind;
    using mytrue_vllm::BatchMetadata;
    using mytrue_vllm::BuildBatchExecutionContext;
    using mytrue_vllm::GPUWorker;
    using mytrue_vllm::IterationExecutionResult;
    using mytrue_vllm::IterationPlan;
    using mytrue_vllm::KVCacheBackendType;
    using mytrue_vllm::PackedPrefillGroup;
    using mytrue_vllm::PackedPrefillSegment;
    using mytrue_vllm::PrefillChunk;
    using mytrue_vllm::PredictedDecodeBatchMetadata;
    using mytrue_vllm::RequestState;
    using mytrue_vllm::SchedulerState;

    auto assert_transfer_stats = [](
                                     const char* label,
                                     const BatchExecutionContext& context,
                                     const IterationExecutionResult& result) {
      if (result.metadata_transfer.metadata_bytes != context.SerializedMetadataBytes()) {
        throw std::runtime_error(
            std::string(label) +
            " iteration should report staged metadata bytes exactly as serialized");
      }
      const std::int32_t expected_copy_count = ExpectedMetadataCopyCount(context);
      if (result.metadata_transfer.metadata_copy_count != expected_copy_count) {
        throw std::runtime_error(
            std::string(label) + " iteration should stage exactly " +
            std::to_string(expected_copy_count) + " metadata copies, got " +
            std::to_string(result.metadata_transfer.metadata_copy_count));
      }
    };

    GPUWorker worker;
    worker.LoadModel("mytrue_vllm/tests/fixtures/toy_qwen");
    worker.Prepare(256, KVCacheBackendType::kPaged);

    const std::int32_t sequence_id = worker.CreateSequence();
    RequestState request_state =
        MakeRequestState("req-0", {1, 2, 3}, 4, 0, 0, sequence_id);

    IterationPlan prefill_plan;
    PrefillChunk prefill_chunk;
    prefill_chunk.request_id = request_state.request.request_id;
    prefill_chunk.sequence_id = sequence_id;
    prefill_chunk.chunk_start = 0;
    prefill_chunk.chunk_end = 3;
    prefill_plan.prefill_chunks.push_back(prefill_chunk);
    AddSinglePackedPrefillGroup(prefill_plan, prefill_chunk);
    prefill_plan.total_token_count = 3;

    BatchMetadata prefill_metadata;
    prefill_metadata.Build(
        prefill_plan,
        {&request_state},
        BuildBlockTables(worker, {sequence_id}));

    PredictedDecodeBatchMetadata empty_predicted_metadata;
    const BatchExecutionContext prefill_context = BuildBatchExecutionContext(
        prefill_plan,
        {&request_state},
        prefill_metadata,
        empty_predicted_metadata);
    const IterationExecutionResult prefill_result = worker.ExecuteIteration(prefill_context);

    if (prefill_result.batch_kind != BatchKind::kPrefillOnly) {
      throw std::runtime_error("prefill iteration should report a prefill-only batch kind");
    }
    if (!prefill_result.decode_results.empty()) {
      throw std::runtime_error("prefill iteration should not produce decode results");
    }
    if (prefill_result.prefill_results.size() != 1) {
      throw std::runtime_error("prefill iteration should produce exactly one prefill result");
    }
    if (!prefill_result.used_packed_prefill_execution) {
      throw std::runtime_error("prefill iteration should use packed prefill execution");
    }
    if (prefill_result.packed_prefill_execution_mode !=
        mytrue_vllm::PackedPrefillExecutionMode::kGroupPrefillMath) {
      throw std::runtime_error(
          "prefill iteration should default to the group packed prefill execution mode");
    }
    if (prefill_result.packed_prefill_device_path_enabled) {
      throw std::runtime_error(
          "default packed prefill iteration should not report the device-backed path");
    }
    if (prefill_result.kv_cache_device_mirror_used) {
      throw std::runtime_error(
          "default packed prefill iteration should not report paged kv device-mirror usage");
    }
    if (prefill_result.device_bytes_h2d != 0 || prefill_result.device_bytes_d2h != 0) {
      throw std::runtime_error(
          "default packed prefill iteration should report zero device transfer bytes");
    }
    if (prefill_result.device_transfer_bytes_are_lower_bounds) {
      throw std::runtime_error(
          "default packed prefill iteration should not mark device transfer bytes as lower-bound estimates");
    }
    if (prefill_result.packed_prefill_group_execution_count != 1) {
      throw std::runtime_error("prefill iteration should execute exactly one packed prefill group");
    }
    if (prefill_result.prefill_results[0].prefill_mode !=
        mytrue_vllm::PrefillExecutionMode::kFullPrompt) {
      throw std::runtime_error("prefill-only iteration should be marked as a full prompt");
    }
    AssertPrefillIdentity(
        prefill_result.prefill_results[0],
        prefill_context.prefill_entries[0],
        "prefill-only");
    AssertPrefillDispatchBehavior(
        prefill_result.prefill_results[0],
        "paged_prefill",
        3,
        "prefill-only");
    assert_transfer_stats("prefill-only", prefill_context, prefill_result);

    const std::int32_t continued_sequence_id = worker.CreateSequence();
    RequestState continued_state =
        MakeRequestState("req-continued", {5, 6, 7, 8, 9}, 2, 1, 0, continued_sequence_id);

    IterationPlan continued_seed_plan;
    PrefillChunk continued_seed_chunk;
    continued_seed_chunk.request_id = continued_state.request.request_id;
    continued_seed_chunk.sequence_id = continued_sequence_id;
    continued_seed_chunk.chunk_start = 0;
    continued_seed_chunk.chunk_end = 2;
    continued_seed_plan.prefill_chunks.push_back(continued_seed_chunk);
    AddSinglePackedPrefillGroup(continued_seed_plan, continued_seed_chunk);
    continued_seed_plan.total_token_count = 2;

    BatchMetadata continued_seed_metadata;
    continued_seed_metadata.Build(
        continued_seed_plan,
        {&continued_state},
        BuildBlockTables(worker, {continued_sequence_id}));

    const BatchExecutionContext continued_seed_context = BuildBatchExecutionContext(
        continued_seed_plan,
        {&continued_state},
        continued_seed_metadata,
        empty_predicted_metadata);
    const IterationExecutionResult continued_seed_result =
        worker.ExecuteIteration(continued_seed_context);
    if (continued_seed_result.prefill_results.size() != 1) {
      throw std::runtime_error("continued prefill seed iteration should produce exactly one prefill result");
    }
    if (!continued_seed_result.used_packed_prefill_execution ||
        continued_seed_result.packed_prefill_group_execution_count != 1) {
      throw std::runtime_error(
          "continued prefill seed iteration should report one packed prefill group execution");
    }
    AssertPrefillDispatchBehavior(
        continued_seed_result.prefill_results[0],
        "paged_prefill",
        2,
        "continued-prefill-seed");

    continued_state.num_prompt_tokens_consumed = 2;
    continued_state.request.cur_seq_len = 2;
    continued_state.scheduler_state = SchedulerState::kRunningPrefill;

    IterationPlan continued_plan;
    PrefillChunk continued_chunk;
    continued_chunk.request_id = continued_state.request.request_id;
    continued_chunk.sequence_id = continued_sequence_id;
    continued_chunk.chunk_start = 2;
    continued_chunk.chunk_end = 5;
    continued_plan.prefill_chunks.push_back(continued_chunk);
    AddSinglePackedPrefillGroup(continued_plan, continued_chunk);
    continued_plan.total_token_count = 3;

    BatchMetadata continued_metadata;
    continued_metadata.Build(
        continued_plan,
        {&continued_state},
        BuildBlockTables(worker, {continued_sequence_id}));

    const BatchExecutionContext continued_context = BuildBatchExecutionContext(
        continued_plan,
        {&continued_state},
        continued_metadata,
        empty_predicted_metadata);
    const IterationExecutionResult continued_result =
        worker.ExecuteIteration(continued_context);
    if (continued_result.prefill_results.size() != 1) {
      throw std::runtime_error("continued prefill iteration should produce exactly one prefill result");
    }
    if (!continued_result.used_packed_prefill_execution ||
        continued_result.packed_prefill_group_execution_count != 1) {
      throw std::runtime_error(
          "continued prefill iteration should report one packed prefill group execution");
    }
    if (continued_result.packed_prefill_execution_mode !=
        mytrue_vllm::PackedPrefillExecutionMode::kGroupPrefillMath) {
      throw std::runtime_error(
          "continued prefill iteration should keep the default group execution mode");
    }
    if (continued_result.prefill_results[0].prefill_mode !=
        mytrue_vllm::PrefillExecutionMode::kChunked) {
      throw std::runtime_error("continued prefill iteration should be marked as chunked");
    }
    AssertPrefillIdentity(
        continued_result.prefill_results[0],
        continued_context.prefill_entries[0],
        "continued-prefill");
    AssertPrefillDispatchBehavior(
        continued_result.prefill_results[0],
        "paged_prefill",
        5,
        "continued-prefill");
    assert_transfer_stats("continued-prefill", continued_context, continued_result);

    const std::int32_t corrupted_prefill_request_slot_sequence_id = worker.CreateSequence();
    RequestState corrupted_prefill_request_slot_state = MakeRequestState(
        "req-prefill-slot-mismatch",
        {9, 10, 11},
        3,
        4,
        0,
        corrupted_prefill_request_slot_sequence_id);

    IterationPlan corrupted_prefill_request_slot_plan;
    PrefillChunk corrupted_prefill_request_slot_chunk;
    corrupted_prefill_request_slot_chunk.request_id =
        corrupted_prefill_request_slot_state.request.request_id;
    corrupted_prefill_request_slot_chunk.sequence_id =
        corrupted_prefill_request_slot_sequence_id;
    corrupted_prefill_request_slot_chunk.chunk_start = 0;
    corrupted_prefill_request_slot_chunk.chunk_end = 3;
    corrupted_prefill_request_slot_plan.prefill_chunks.push_back(
        corrupted_prefill_request_slot_chunk);
    AddSinglePackedPrefillGroup(
        corrupted_prefill_request_slot_plan,
        corrupted_prefill_request_slot_chunk);
    corrupted_prefill_request_slot_plan.total_token_count = 3;

    BatchMetadata corrupted_prefill_request_slot_metadata;
    corrupted_prefill_request_slot_metadata.Build(
        corrupted_prefill_request_slot_plan,
        {&corrupted_prefill_request_slot_state},
        BuildBlockTables(worker, {corrupted_prefill_request_slot_sequence_id}));

    BatchExecutionContext corrupted_prefill_request_slot_context =
        BuildBatchExecutionContext(
            corrupted_prefill_request_slot_plan,
            {&corrupted_prefill_request_slot_state},
            corrupted_prefill_request_slot_metadata,
            empty_predicted_metadata);
    corrupted_prefill_request_slot_context.prefill_host.request_slots[0] += 29;

    bool threw = false;
    std::string mismatch_error;
    try {
      static_cast<void>(worker.ExecuteIteration(corrupted_prefill_request_slot_context));
    } catch (const std::runtime_error& ex) {
      threw = true;
      mismatch_error = ex.what();
    }
    if (!threw) {
      throw std::runtime_error(
          "prefill iteration should reject staged request-slot identity mismatches");
    }
    if (
        mismatch_error !=
        "packed prefill segment metadata must match the staged prefill entry prefix") {
      throw std::runtime_error(
          "prefill iteration should fail specifically on staged request-slot identity mismatch");
    }

    const std::int32_t corrupted_prefill_chunk_span_sequence_id = worker.CreateSequence();
    RequestState corrupted_prefill_chunk_span_state = MakeRequestState(
        "req-prefill-span-mismatch",
        {12, 13, 14, 15},
        4,
        5,
        0,
        corrupted_prefill_chunk_span_sequence_id);

    IterationPlan corrupted_prefill_chunk_span_seed_plan;
    PrefillChunk corrupted_prefill_chunk_span_seed_chunk;
    corrupted_prefill_chunk_span_seed_chunk.request_id =
        corrupted_prefill_chunk_span_state.request.request_id;
    corrupted_prefill_chunk_span_seed_chunk.sequence_id =
        corrupted_prefill_chunk_span_sequence_id;
    corrupted_prefill_chunk_span_seed_chunk.chunk_start = 0;
    corrupted_prefill_chunk_span_seed_chunk.chunk_end = 1;
    corrupted_prefill_chunk_span_seed_plan.prefill_chunks.push_back(
        corrupted_prefill_chunk_span_seed_chunk);
    AddSinglePackedPrefillGroup(
        corrupted_prefill_chunk_span_seed_plan,
        corrupted_prefill_chunk_span_seed_chunk);
    corrupted_prefill_chunk_span_seed_plan.total_token_count = 1;

    BatchMetadata corrupted_prefill_chunk_span_seed_metadata;
    corrupted_prefill_chunk_span_seed_metadata.Build(
        corrupted_prefill_chunk_span_seed_plan,
        {&corrupted_prefill_chunk_span_state},
        BuildBlockTables(worker, {corrupted_prefill_chunk_span_sequence_id}));

    const BatchExecutionContext corrupted_prefill_chunk_span_seed_context =
        BuildBatchExecutionContext(
            corrupted_prefill_chunk_span_seed_plan,
            {&corrupted_prefill_chunk_span_state},
            corrupted_prefill_chunk_span_seed_metadata,
            empty_predicted_metadata);
    const IterationExecutionResult corrupted_prefill_chunk_span_seed_result =
        worker.ExecuteIteration(corrupted_prefill_chunk_span_seed_context);
    if (corrupted_prefill_chunk_span_seed_result.prefill_results.size() != 1) {
      throw std::runtime_error(
          "corrupted prefill chunk-span seed iteration should produce exactly one prefill result");
    }

    corrupted_prefill_chunk_span_state.num_prompt_tokens_consumed = 1;
    corrupted_prefill_chunk_span_state.request.cur_seq_len = 1;
    corrupted_prefill_chunk_span_state.scheduler_state = SchedulerState::kRunningPrefill;

    IterationPlan corrupted_prefill_chunk_span_plan;
    PrefillChunk corrupted_prefill_chunk_span_chunk;
    corrupted_prefill_chunk_span_chunk.request_id =
        corrupted_prefill_chunk_span_state.request.request_id;
    corrupted_prefill_chunk_span_chunk.sequence_id =
        corrupted_prefill_chunk_span_sequence_id;
    corrupted_prefill_chunk_span_chunk.chunk_start = 1;
    corrupted_prefill_chunk_span_chunk.chunk_end = 4;
    corrupted_prefill_chunk_span_plan.prefill_chunks.push_back(
        corrupted_prefill_chunk_span_chunk);
    AddSinglePackedPrefillGroup(
        corrupted_prefill_chunk_span_plan,
        corrupted_prefill_chunk_span_chunk);
    corrupted_prefill_chunk_span_plan.total_token_count = 3;

    BatchMetadata corrupted_prefill_chunk_span_metadata;
    corrupted_prefill_chunk_span_metadata.Build(
        corrupted_prefill_chunk_span_plan,
        {&corrupted_prefill_chunk_span_state},
        BuildBlockTables(worker, {corrupted_prefill_chunk_span_sequence_id}));

    BatchExecutionContext corrupted_prefill_chunk_span_context =
        BuildBatchExecutionContext(
            corrupted_prefill_chunk_span_plan,
            {&corrupted_prefill_chunk_span_state},
            corrupted_prefill_chunk_span_metadata,
            empty_predicted_metadata);
    corrupted_prefill_chunk_span_context.prefill_host.chunk_ends[0] += 1;

    threw = false;
    mismatch_error.clear();
    try {
      static_cast<void>(worker.ExecuteIteration(corrupted_prefill_chunk_span_context));
    } catch (const std::runtime_error& ex) {
      threw = true;
      mismatch_error = ex.what();
    }
    if (!threw) {
      throw std::runtime_error("prefill iteration should reject staged chunk-span mismatches");
    }
    if (
        mismatch_error !=
        "packed prefill segment metadata must match the staged prefill entry prefix") {
      throw std::runtime_error(
          "prefill iteration should fail specifically on staged chunk-span mismatch");
    }

    request_state.num_prompt_tokens_consumed = prefill_chunk.chunk_end;
    request_state.request.AppendGeneratedToken(
      prefill_result.prefill_results[0].model_output.argmax_token_id);
    request_state.scheduler_state = SchedulerState::kReadyDecode;

    IterationPlan decode_plan;
    decode_plan.decode_request_ids = {request_state.request.request_id};
    decode_plan.total_token_count = 1;

    BatchMetadata decode_metadata;
    decode_metadata.Build(
        decode_plan,
        {&request_state},
        BuildBlockTables(worker, {sequence_id}));

    PredictedDecodeBatchMetadata predicted_decode_metadata;
    predicted_decode_metadata.Build(
        decode_metadata,
        {{sequence_id, worker.PredictAppendTokenSlot(sequence_id)}});

    const BatchExecutionContext decode_context = BuildBatchExecutionContext(
        decode_plan,
        {&request_state},
        decode_metadata,
        predicted_decode_metadata);
    const IterationExecutionResult decode_result = worker.ExecuteIteration(decode_context);

    if (decode_result.batch_kind != BatchKind::kDecodeOnly) {
      throw std::runtime_error("decode iteration should report a decode-only batch kind");
    }
    if (decode_result.used_packed_prefill_execution ||
        decode_result.packed_prefill_group_execution_count != 0) {
      throw std::runtime_error("decode-only iteration should not report packed prefill execution");
    }
    if (!decode_result.prefill_results.empty()) {
      throw std::runtime_error("decode iteration should not produce prefill results");
    }
    if (decode_result.decode_results.size() != 1) {
      throw std::runtime_error("decode iteration should produce exactly one decode result");
    }
    if (!decode_result.decode_results[0].model_output.has_actual_decode_metadata) {
      throw std::runtime_error("decode iteration should return actual decode metadata");
    }
    AssertDecodeIdentity(
        decode_result.decode_results[0],
        decode_context.decode_entries[0],
        "decode-only");
    assert_transfer_stats("decode-only", decode_context, decode_result);
    if (decode_result.decode_cuda_graph.mode != mytrue_vllm::DecodeCudaGraphMode::kAuto ||
        decode_result.decode_cuda_graph.used ||
        decode_result.decode_cuda_graph.cache_hit ||
        decode_result.decode_cuda_graph.captured ||
        decode_result.decode_cuda_graph.fallback_reason != "warmup" ||
        decode_result.decode_cuda_graph.key_repr.empty()) {
      throw std::runtime_error(
          "first graphable decode-only iteration should stay in warmup and expose a graph key");
    }

    request_state.request.AppendGeneratedToken(
        decode_result.decode_results[0].model_output.argmax_token_id);
    request_state.scheduler_state = SchedulerState::kReadyDecode;

    const auto build_graphable_decode_context =
        [&empty_predicted_metadata](
            GPUWorker& graph_worker,
            const std::string& request_id,
            std::int32_t arrival_order) {
          const std::int32_t graph_sequence_id = graph_worker.CreateSequence();
          RequestState graph_state =
              MakeRequestState(request_id, {21, 22, 23}, 2, arrival_order, 0, graph_sequence_id);

          IterationPlan graph_prefill_plan;
          PrefillChunk graph_prefill_chunk;
          graph_prefill_chunk.request_id = graph_state.request.request_id;
          graph_prefill_chunk.sequence_id = graph_sequence_id;
          graph_prefill_chunk.chunk_start = 0;
          graph_prefill_chunk.chunk_end = 3;
          graph_prefill_plan.prefill_chunks.push_back(graph_prefill_chunk);
          AddSinglePackedPrefillGroup(graph_prefill_plan, graph_prefill_chunk);
          graph_prefill_plan.total_token_count = 3;

          BatchMetadata graph_prefill_metadata;
          graph_prefill_metadata.Build(
              graph_prefill_plan,
              {&graph_state},
              BuildBlockTables(graph_worker, {graph_sequence_id}));

          const BatchExecutionContext graph_prefill_context = BuildBatchExecutionContext(
              graph_prefill_plan,
              {&graph_state},
              graph_prefill_metadata,
              empty_predicted_metadata);
          const IterationExecutionResult graph_prefill_result =
              graph_worker.ExecuteIteration(graph_prefill_context);
          if (graph_prefill_result.prefill_results.size() != 1) {
            throw std::runtime_error(
                "graphable decode setup should produce exactly one prefill result");
          }

          graph_state.num_prompt_tokens_consumed = graph_prefill_chunk.chunk_end;
          graph_state.request.AppendGeneratedToken(
              graph_prefill_result.prefill_results[0].model_output.argmax_token_id);
          graph_state.scheduler_state = SchedulerState::kReadyDecode;

          IterationPlan graph_decode_plan;
          graph_decode_plan.decode_request_ids = {graph_state.request.request_id};
          graph_decode_plan.total_token_count = 1;

          BatchMetadata graph_decode_metadata;
          graph_decode_metadata.Build(
              graph_decode_plan,
              {&graph_state},
              BuildBlockTables(graph_worker, {graph_sequence_id}));

          PredictedDecodeBatchMetadata graph_predicted_metadata;
          graph_predicted_metadata.Build(
              graph_decode_metadata,
              {{graph_sequence_id, graph_worker.PredictAppendTokenSlot(graph_sequence_id)}});

          BatchExecutionContext graph_decode_context = BuildBatchExecutionContext(
              graph_decode_plan,
              {&graph_state},
              graph_decode_metadata,
              graph_predicted_metadata);

          return std::pair<std::int32_t, BatchExecutionContext>{
              graph_sequence_id,
              std::move(graph_decode_context)};
        };

    GPUWorker decode_graph_worker;
    decode_graph_worker.LoadModel("mytrue_vllm/tests/fixtures/toy_qwen");
    decode_graph_worker.Prepare(256, KVCacheBackendType::kPaged);
    decode_graph_worker.SetDecodeCudaGraphMode(mytrue_vllm::DecodeCudaGraphMode::kAuto);

    const auto [graph_warmup_sequence_id, graph_warmup_context] =
        build_graphable_decode_context(
            decode_graph_worker,
            "req-graph-warmup",
            20);
    const IterationExecutionResult graph_warmup_result =
        decode_graph_worker.ExecuteIteration(graph_warmup_context);
    if (graph_warmup_result.decode_cuda_graph.mode != mytrue_vllm::DecodeCudaGraphMode::kAuto ||
        graph_warmup_result.decode_cuda_graph.used ||
        graph_warmup_result.decode_cuda_graph.cache_hit ||
        graph_warmup_result.decode_cuda_graph.captured ||
        graph_warmup_result.decode_cuda_graph.fallback_reason != "warmup" ||
        graph_warmup_result.decode_cuda_graph.key_repr.empty()) {
      throw std::runtime_error(
          "first exact-shape decode-only iteration should remain in warmup");
    }

    const auto [graph_capture_sequence_id, graph_capture_context] =
        build_graphable_decode_context(
            decode_graph_worker,
            "req-graph-capture",
            21);
    const IterationExecutionResult graph_capture_result =
        decode_graph_worker.ExecuteIteration(graph_capture_context);
    if (graph_capture_result.decode_cuda_graph.mode != mytrue_vllm::DecodeCudaGraphMode::kAuto ||
        !graph_capture_result.decode_cuda_graph.used ||
        graph_capture_result.decode_cuda_graph.cache_hit ||
        !graph_capture_result.decode_cuda_graph.captured ||
        !graph_capture_result.decode_cuda_graph.fallback_reason.empty() ||
        graph_capture_result.decode_cuda_graph.key_repr !=
            graph_warmup_result.decode_cuda_graph.key_repr) {
      throw std::runtime_error(
          "second identical decode-only iteration should capture and execute the decode graph");
    }

    const auto [graph_replay_sequence_id, graph_replay_context] =
        build_graphable_decode_context(
            decode_graph_worker,
            "req-graph-replay",
            22);
    const IterationExecutionResult graph_replay_result =
        decode_graph_worker.ExecuteIteration(graph_replay_context);
    if (graph_replay_result.decode_cuda_graph.mode != mytrue_vllm::DecodeCudaGraphMode::kAuto ||
        !graph_replay_result.decode_cuda_graph.used ||
        !graph_replay_result.decode_cuda_graph.cache_hit ||
        graph_replay_result.decode_cuda_graph.captured ||
        !graph_replay_result.decode_cuda_graph.fallback_reason.empty() ||
        graph_replay_result.decode_cuda_graph.key_repr !=
            graph_warmup_result.decode_cuda_graph.key_repr) {
      throw std::runtime_error(
          "third identical decode-only iteration should replay the cached decode graph");
    }

    decode_graph_worker.ReleaseSequence(graph_warmup_sequence_id);
    decode_graph_worker.ReleaseSequence(graph_capture_sequence_id);
    decode_graph_worker.ReleaseSequence(graph_replay_sequence_id);

    const std::int32_t staged_query_sequence_id = worker.CreateSequence();
    RequestState staged_query_state =
        MakeRequestState("req-staged-query", {4, 5, 6}, 3, 2, 0, staged_query_sequence_id);

    IterationPlan staged_query_prefill_plan;
    PrefillChunk staged_query_prefill_chunk;
    staged_query_prefill_chunk.request_id = staged_query_state.request.request_id;
    staged_query_prefill_chunk.sequence_id = staged_query_sequence_id;
    staged_query_prefill_chunk.chunk_start = 0;
    staged_query_prefill_chunk.chunk_end = 3;
    staged_query_prefill_plan.prefill_chunks.push_back(staged_query_prefill_chunk);
    AddSinglePackedPrefillGroup(
        staged_query_prefill_plan,
        staged_query_prefill_chunk);
    staged_query_prefill_plan.total_token_count = 3;

    BatchMetadata staged_query_prefill_metadata;
    staged_query_prefill_metadata.Build(
        staged_query_prefill_plan,
        {&staged_query_state},
        BuildBlockTables(worker, {staged_query_sequence_id}));

    const BatchExecutionContext staged_query_prefill_context = BuildBatchExecutionContext(
        staged_query_prefill_plan,
        {&staged_query_state},
        staged_query_prefill_metadata,
        empty_predicted_metadata);
    const IterationExecutionResult staged_query_prefill_result =
        worker.ExecuteIteration(staged_query_prefill_context);
    if (!staged_query_prefill_result.used_packed_prefill_execution ||
        staged_query_prefill_result.packed_prefill_group_execution_count != 1) {
      throw std::runtime_error(
          "staged-query prefill iteration should report one packed prefill group execution");
    }

    staged_query_state.num_prompt_tokens_consumed = staged_query_prefill_chunk.chunk_end;
    staged_query_state.request.AppendGeneratedToken(
        staged_query_prefill_result.prefill_results[0].model_output.argmax_token_id);
    staged_query_state.scheduler_state = SchedulerState::kReadyDecode;

    IterationPlan staged_query_decode_plan;
    staged_query_decode_plan.decode_request_ids = {staged_query_state.request.request_id};
    staged_query_decode_plan.total_token_count = 1;

    BatchMetadata staged_query_decode_metadata;
    staged_query_decode_metadata.Build(
        staged_query_decode_plan,
        {&staged_query_state},
        BuildBlockTables(worker, {staged_query_sequence_id}));

    PredictedDecodeBatchMetadata staged_query_predicted_metadata;
    staged_query_predicted_metadata.Build(
        staged_query_decode_metadata,
        {{staged_query_sequence_id, worker.PredictAppendTokenSlot(staged_query_sequence_id)}});

    const BatchExecutionContext staged_query_context = BuildBatchExecutionContext(
        staged_query_decode_plan,
        {&staged_query_state},
        staged_query_decode_metadata,
        staged_query_predicted_metadata);
    const std::int32_t staged_query_position = staged_query_context.decode_host.query_positions[0];
    BatchExecutionContext corrupted_entry_query_context = staged_query_context;
    corrupted_entry_query_context.decode_entries[0].query_position = staged_query_position + 11;

    const IterationExecutionResult corrupted_entry_query_result =
        worker.ExecuteIteration(corrupted_entry_query_context);
    if (corrupted_entry_query_result.decode_results.size() != 1) {
      throw std::runtime_error(
          "corrupted decode-entry query position case should still produce one decode result");
    }
    if (!corrupted_entry_query_result.decode_results[0].model_output.has_actual_decode_metadata) {
      throw std::runtime_error(
          "corrupted decode-entry query position case should return actual decode metadata");
    }
    if (corrupted_entry_query_result.decode_results[0].model_output.actual_decode_query_position !=
        staged_query_position) {
      throw std::runtime_error(
          "decode execution should use staged query position instead of DecodeExecutionEntry");
    }

    const std::int32_t mismatch_sequence_id = worker.CreateSequence();
    RequestState mismatch_state =
        MakeRequestState("req-mismatch", {14, 15, 16}, 3, 3, 0, mismatch_sequence_id);

    IterationPlan mismatch_prefill_plan;
    PrefillChunk mismatch_prefill_chunk;
    mismatch_prefill_chunk.request_id = mismatch_state.request.request_id;
    mismatch_prefill_chunk.sequence_id = mismatch_sequence_id;
    mismatch_prefill_chunk.chunk_start = 0;
    mismatch_prefill_chunk.chunk_end = 3;
    mismatch_prefill_plan.prefill_chunks.push_back(mismatch_prefill_chunk);
    AddSinglePackedPrefillGroup(mismatch_prefill_plan, mismatch_prefill_chunk);
    mismatch_prefill_plan.total_token_count = 3;

    BatchMetadata mismatch_prefill_metadata;
    mismatch_prefill_metadata.Build(
        mismatch_prefill_plan,
        {&mismatch_state},
        BuildBlockTables(worker, {mismatch_sequence_id}));

    const BatchExecutionContext mismatch_prefill_context = BuildBatchExecutionContext(
        mismatch_prefill_plan,
        {&mismatch_state},
        mismatch_prefill_metadata,
        empty_predicted_metadata);
    const IterationExecutionResult mismatch_prefill_result =
        worker.ExecuteIteration(mismatch_prefill_context);

    mismatch_state.num_prompt_tokens_consumed = mismatch_prefill_chunk.chunk_end;
    mismatch_state.request.AppendGeneratedToken(
        mismatch_prefill_result.prefill_results[0].model_output.argmax_token_id);
    mismatch_state.scheduler_state = SchedulerState::kReadyDecode;

    IterationPlan mismatch_decode_plan;
    mismatch_decode_plan.decode_request_ids = {mismatch_state.request.request_id};
    mismatch_decode_plan.total_token_count = 1;

    BatchMetadata mismatch_decode_metadata;
    mismatch_decode_metadata.Build(
        mismatch_decode_plan,
        {&mismatch_state},
        BuildBlockTables(worker, {mismatch_sequence_id}));

    PredictedDecodeBatchMetadata mismatch_predicted_metadata;
    mismatch_predicted_metadata.Build(
        mismatch_decode_metadata,
        {{mismatch_sequence_id, worker.PredictAppendTokenSlot(mismatch_sequence_id)}});

    BatchExecutionContext corrupted_decode_context = BuildBatchExecutionContext(
        mismatch_decode_plan,
        {&mismatch_state},
        mismatch_decode_metadata,
        mismatch_predicted_metadata);
    corrupted_decode_context.decode_host.request_slots[0] += 97;

    threw = false;
    mismatch_error.clear();
    try {
      static_cast<void>(worker.ExecuteIteration(corrupted_decode_context));
    } catch (const std::runtime_error& ex) {
      threw = true;
      mismatch_error = ex.what();
    }
    if (!threw) {
      throw std::runtime_error(
          "decode iteration should reject staged request-slot identity mismatches");
    }
    if (mismatch_error.find("staged decode request slot") == std::string::npos) {
      throw std::runtime_error(
          "decode iteration should fail specifically on staged request-slot identity mismatch");
    }

    const std::int32_t mixed_prefill_sequence_id = worker.CreateSequence();
    RequestState mixed_prefill_state =
        MakeRequestState("req-1", {7, 8}, 2, 1, 0, mixed_prefill_sequence_id);

    IterationPlan mixed_plan;
    mixed_plan.decode_request_ids = {request_state.request.request_id};
    PrefillChunk mixed_prefill_chunk;
    mixed_prefill_chunk.request_id = mixed_prefill_state.request.request_id;
    mixed_prefill_chunk.sequence_id = mixed_prefill_sequence_id;
    mixed_prefill_chunk.chunk_start = 0;
    mixed_prefill_chunk.chunk_end = 2;
    mixed_plan.prefill_chunks.push_back(mixed_prefill_chunk);
    AddSinglePackedPrefillGroup(mixed_plan, mixed_prefill_chunk);
    mixed_plan.total_token_count = 3;

    BatchMetadata mixed_metadata;
    mixed_metadata.Build(
        mixed_plan,
        {&request_state, &mixed_prefill_state},
        BuildBlockTables(worker, {sequence_id, mixed_prefill_sequence_id}));

    PredictedDecodeBatchMetadata mixed_predicted_metadata;
    mixed_predicted_metadata.Build(
        mixed_metadata,
        {{sequence_id, worker.PredictAppendTokenSlot(sequence_id)}});

    const BatchExecutionContext mixed_context = BuildBatchExecutionContext(
        mixed_plan,
        {&request_state, &mixed_prefill_state},
        mixed_metadata,
        mixed_predicted_metadata);
    const IterationExecutionResult mixed_result = worker.ExecuteIteration(mixed_context);

    if (mixed_result.batch_kind != BatchKind::kMixed) {
      throw std::runtime_error("mixed iteration should report a mixed batch kind");
    }
    if (!mixed_result.used_packed_prefill_execution ||
        mixed_result.packed_prefill_group_execution_count != 1) {
      throw std::runtime_error("mixed iteration should report one packed prefill group execution");
    }
    if (mixed_result.decode_results.size() != 1 ||
        mixed_result.prefill_results.size() != 1) {
      throw std::runtime_error("mixed iteration should produce one decode and one prefill result");
    }
    if (!mixed_result.decode_results[0].model_output.has_actual_decode_metadata) {
      throw std::runtime_error("mixed decode iteration should return actual decode metadata");
    }
    AssertDecodeIdentity(
        mixed_result.decode_results[0],
        mixed_context.decode_entries[0],
        "mixed");
    AssertPrefillIdentity(
        mixed_result.prefill_results[0],
        mixed_context.prefill_entries[0],
        "mixed");
    assert_transfer_stats("mixed", mixed_context, mixed_result);

    const std::int32_t packed_group_first_sequence_id = worker.CreateSequence();
    const std::int32_t packed_group_second_sequence_id = worker.CreateSequence();
    RequestState packed_group_first_state = MakeRequestState(
        "req-packed-a",
        {20, 21, 22},
        2,
        6,
        0,
        packed_group_first_sequence_id);
    RequestState packed_group_second_state = MakeRequestState(
        "req-packed-b",
        {30, 31, 32, 33},
        2,
        7,
        0,
        packed_group_second_sequence_id);

    IterationPlan packed_group_plan;
    PrefillChunk packed_group_first_chunk;
    packed_group_first_chunk.request_id = packed_group_first_state.request.request_id;
    packed_group_first_chunk.sequence_id = packed_group_first_sequence_id;
    packed_group_first_chunk.chunk_start = 0;
    packed_group_first_chunk.chunk_end = 3;
    packed_group_plan.prefill_chunks.push_back(packed_group_first_chunk);
    PrefillChunk packed_group_second_chunk;
    packed_group_second_chunk.request_id = packed_group_second_state.request.request_id;
    packed_group_second_chunk.sequence_id = packed_group_second_sequence_id;
    packed_group_second_chunk.chunk_start = 0;
    packed_group_second_chunk.chunk_end = 4;
    packed_group_plan.prefill_chunks.push_back(packed_group_second_chunk);
    AddPackedPrefillGroup(
        packed_group_plan,
        {packed_group_first_chunk, packed_group_second_chunk});
    packed_group_plan.total_token_count = 7;

    BatchMetadata packed_group_metadata;
    packed_group_metadata.Build(
        packed_group_plan,
        {&packed_group_first_state, &packed_group_second_state},
        BuildBlockTables(
            worker,
            {packed_group_first_sequence_id, packed_group_second_sequence_id}));

    const BatchExecutionContext packed_group_context = BuildBatchExecutionContext(
        packed_group_plan,
        {&packed_group_first_state, &packed_group_second_state},
        packed_group_metadata,
        empty_predicted_metadata);
    const IterationExecutionResult packed_group_result =
        worker.ExecuteIteration(packed_group_context);
    if (!packed_group_result.used_packed_prefill_execution ||
        packed_group_result.packed_prefill_group_execution_count != 1) {
      throw std::runtime_error(
          "multi-segment packed prefill iteration should report one packed group execution");
    }
    if (packed_group_result.packed_prefill_execution_mode !=
        mytrue_vllm::PackedPrefillExecutionMode::kGroupPrefillMath) {
      throw std::runtime_error(
          "multi-segment packed prefill iteration should expose the group execution mode");
    }
    if (packed_group_result.prefill_results.size() != 2) {
      throw std::runtime_error(
          "multi-segment packed prefill iteration should return one result per segment");
    }
    AssertPrefillIdentity(
        packed_group_result.prefill_results[0],
        packed_group_context.prefill_entries[0],
        "packed-group-first");
    AssertPrefillIdentity(
        packed_group_result.prefill_results[1],
        packed_group_context.prefill_entries[1],
        "packed-group-second");
    AssertPrefillDispatchBehavior(
        packed_group_result.prefill_results[0],
        "paged_prefill",
        3,
        "packed-group-first");
    AssertPrefillDispatchBehavior(
        packed_group_result.prefill_results[1],
        "paged_prefill",
        4,
        "packed-group-second");
    if (packed_group_result.prefill_results[0].physical_blocks !=
            worker.PhysicalBlocksForTokenRange(
                packed_group_first_sequence_id,
                0,
                3) ||
        packed_group_result.prefill_results[1].physical_blocks !=
            worker.PhysicalBlocksForTokenRange(
                packed_group_second_sequence_id,
                0,
                4)) {
      throw std::runtime_error(
          "multi-segment packed prefill iteration should backfill physical blocks per segment");
    }

    const std::int32_t mixed_prefill_prefix_packed_sequence_id = worker.CreateSequence();
    const std::int32_t mixed_prefill_suffix_fallback_sequence_id = worker.CreateSequence();
    RequestState mixed_prefill_prefix_packed_state = MakeRequestState(
        "req-packed-prefix",
        {50, 51, 52},
        2,
        9,
        0,
        mixed_prefill_prefix_packed_sequence_id);
    RequestState mixed_prefill_suffix_fallback_state = MakeRequestState(
        "req-fallback-suffix",
        {60, 61, 62, 63},
        2,
        10,
        0,
        mixed_prefill_suffix_fallback_sequence_id);

    IterationPlan mixed_prefill_mode_plan;
    PrefillChunk mixed_packed_prefix_chunk;
    mixed_packed_prefix_chunk.request_id =
        mixed_prefill_prefix_packed_state.request.request_id;
    mixed_packed_prefix_chunk.sequence_id = mixed_prefill_prefix_packed_sequence_id;
    mixed_packed_prefix_chunk.chunk_start = 0;
    mixed_packed_prefix_chunk.chunk_end = 3;
    mixed_prefill_mode_plan.prefill_chunks.push_back(mixed_packed_prefix_chunk);
    PrefillChunk mixed_fallback_suffix_chunk;
    mixed_fallback_suffix_chunk.request_id =
        mixed_prefill_suffix_fallback_state.request.request_id;
    mixed_fallback_suffix_chunk.sequence_id = mixed_prefill_suffix_fallback_sequence_id;
    mixed_fallback_suffix_chunk.chunk_start = 0;
    mixed_fallback_suffix_chunk.chunk_end = 4;
    mixed_prefill_mode_plan.prefill_chunks.push_back(mixed_fallback_suffix_chunk);
    AddSinglePackedPrefillGroup(
        mixed_prefill_mode_plan,
        mixed_packed_prefix_chunk);
    mixed_prefill_mode_plan.total_token_count = 7;

    BatchMetadata mixed_prefill_mode_metadata;
    mixed_prefill_mode_metadata.Build(
        mixed_prefill_mode_plan,
        {&mixed_prefill_prefix_packed_state, &mixed_prefill_suffix_fallback_state},
        BuildBlockTables(
            worker,
            {mixed_prefill_prefix_packed_sequence_id,
             mixed_prefill_suffix_fallback_sequence_id}));

    const BatchExecutionContext mixed_prefill_mode_context = BuildBatchExecutionContext(
        mixed_prefill_mode_plan,
        {&mixed_prefill_prefix_packed_state, &mixed_prefill_suffix_fallback_state},
        mixed_prefill_mode_metadata,
        empty_predicted_metadata);
    const IterationExecutionResult mixed_prefill_mode_result =
        worker.ExecuteIteration(mixed_prefill_mode_context);
    if (!mixed_prefill_mode_result.used_packed_prefill_execution ||
        mixed_prefill_mode_result.packed_prefill_group_execution_count != 1) {
      throw std::runtime_error(
          "prefix-packed plus suffix-fallback iteration should report one packed group execution");
    }
    if (mixed_prefill_mode_result.prefill_results.size() != 2) {
      throw std::runtime_error(
          "prefix-packed plus suffix-fallback iteration should return both prefill results");
    }
    AssertPrefillIdentity(
        mixed_prefill_mode_result.prefill_results[0],
        mixed_prefill_mode_context.prefill_entries[0],
        "prefix-packed-plus-fallback-first");
    AssertPrefillIdentity(
        mixed_prefill_mode_result.prefill_results[1],
        mixed_prefill_mode_context.prefill_entries[1],
        "prefix-packed-plus-fallback-second");
    AssertPrefillDispatchBehavior(
        mixed_prefill_mode_result.prefill_results[0],
        "paged_prefill",
        3,
        "prefix-packed-plus-fallback-first");
    AssertPrefillDispatchBehavior(
        mixed_prefill_mode_result.prefill_results[1],
        "dense",
        4,
        "prefix-packed-plus-fallback-second");
    assert_transfer_stats(
        "prefix-packed-plus-fallback",
        mixed_prefill_mode_context,
        mixed_prefill_mode_result);

    CorruptingPackedPrefillGPUWorker corrupting_worker;
    corrupting_worker.LoadModel("mytrue_vllm/tests/fixtures/toy_qwen");
    corrupting_worker.Prepare(256, KVCacheBackendType::kPaged);

    const std::int32_t corrupt_sequence_id = corrupting_worker.CreateSequence();
    RequestState corrupt_state =
        MakeRequestState("req-packed-corrupt", {54, 55, 56}, 2, 11, 0, corrupt_sequence_id);

    IterationPlan corrupt_plan;
    PrefillChunk corrupt_chunk;
    corrupt_chunk.request_id = corrupt_state.request.request_id;
    corrupt_chunk.sequence_id = corrupt_sequence_id;
    corrupt_chunk.chunk_start = 0;
    corrupt_chunk.chunk_end = 3;
    corrupt_plan.prefill_chunks.push_back(corrupt_chunk);
    AddSinglePackedPrefillGroup(corrupt_plan, corrupt_chunk);
    corrupt_plan.total_token_count = 3;

    BatchMetadata corrupt_metadata;
    corrupt_metadata.Build(
        corrupt_plan,
        {&corrupt_state},
        BuildBlockTables(corrupting_worker, {corrupt_sequence_id}));

    const BatchExecutionContext corrupt_context = BuildBatchExecutionContext(
        corrupt_plan,
        {&corrupt_state},
        corrupt_metadata,
        empty_predicted_metadata);
    corrupting_worker.SetCorruptionMode(
        CorruptingPackedPrefillGPUWorker::CorruptionMode::kTokenId);
    threw = false;
    mismatch_error.clear();
    try {
      static_cast<void>(corrupting_worker.ExecuteIteration(corrupt_context));
    } catch (const std::runtime_error& ex) {
      threw = true;
      mismatch_error = ex.what();
    }
    if (!threw) {
      throw std::runtime_error(
          "packed prefill execution should reject staged packed token_ids that do not match the source prompt span");
    }
    if (mismatch_error.find("token ids") == std::string::npos) {
      throw std::runtime_error(
          "packed prefill token id corruption should fail specifically on packed token id integrity");
    }

    corrupting_worker.SetCorruptionMode(
        CorruptingPackedPrefillGPUWorker::CorruptionMode::kTokenPosition);
    threw = false;
    mismatch_error.clear();
    try {
      static_cast<void>(corrupting_worker.ExecuteIteration(corrupt_context));
    } catch (const std::runtime_error& ex) {
      threw = true;
      mismatch_error = ex.what();
    }
    if (!threw) {
      throw std::runtime_error(
          "packed prefill execution should reject staged packed token_positions that do not match the source prompt span");
    }
    if (mismatch_error.find("token position") == std::string::npos &&
        mismatch_error.find("token positions") == std::string::npos) {
      throw std::runtime_error(
          "packed prefill token position corruption should fail specifically on packed token position integrity");
    }

    GPUWorker cuda_worker;
    cuda_worker.LoadModel("mytrue_vllm/tests/fixtures/toy_qwen");
    cuda_worker.Prepare(256, KVCacheBackendType::kPaged);
    cuda_worker.SetPackedPrefillExecutionMode(
        mytrue_vllm::PackedPrefillExecutionMode::kGroupCudaBaseline);

    const std::int32_t cuda_sequence_id = cuda_worker.CreateSequence();
    RequestState cuda_state =
        MakeRequestState("req-cuda", {57, 58, 59, 60}, 2, 12, 0, cuda_sequence_id);

    IterationPlan cuda_plan;
    PrefillChunk cuda_chunk;
    cuda_chunk.request_id = cuda_state.request.request_id;
    cuda_chunk.sequence_id = cuda_sequence_id;
    cuda_chunk.chunk_start = 0;
    cuda_chunk.chunk_end = 4;
    cuda_plan.prefill_chunks.push_back(cuda_chunk);
    AddSinglePackedPrefillGroup(cuda_plan, cuda_chunk);
    cuda_plan.total_token_count = 4;

    BatchMetadata cuda_metadata;
    cuda_metadata.Build(
        cuda_plan,
        {&cuda_state},
        BuildBlockTables(cuda_worker, {cuda_sequence_id}));

    const BatchExecutionContext cuda_context = BuildBatchExecutionContext(
        cuda_plan,
        {&cuda_state},
        cuda_metadata,
        empty_predicted_metadata);
    const IterationExecutionResult cuda_result = cuda_worker.ExecuteIteration(cuda_context);
    if (!cuda_result.used_packed_prefill_execution ||
        cuda_result.packed_prefill_group_execution_count != 1) {
      throw std::runtime_error(
          "cuda packed prefill iteration should report one packed group execution");
    }
    if (cuda_result.packed_prefill_execution_mode !=
        mytrue_vllm::PackedPrefillExecutionMode::kGroupCudaBaseline) {
      throw std::runtime_error(
          "cuda packed prefill iteration should expose the cuda baseline execution mode");
    }
    if (!cuda_result.packed_prefill_device_path_enabled) {
      throw std::runtime_error(
          "cuda packed prefill iteration should expose the device-backed execution path");
    }
    if (!cuda_result.kv_cache_device_mirror_used) {
      throw std::runtime_error(
          "cuda packed prefill iteration should report paged kv device-mirror usage");
    }
    if (cuda_result.device_bytes_h2d == 0 || cuda_result.device_bytes_d2h == 0) {
      throw std::runtime_error(
          "cuda packed prefill iteration should report positive device transfer bytes");
    }
    if (!cuda_result.device_transfer_bytes_are_lower_bounds) {
      throw std::runtime_error(
          "cuda packed prefill iteration should mark device transfer bytes as lower-bound estimates");
    }
    if (cuda_result.prefill_results.size() != 1) {
      throw std::runtime_error(
          "cuda packed prefill iteration should return exactly one prefill result");
    }
    AssertPrefillIdentity(
        cuda_result.prefill_results[0],
        cuda_context.prefill_entries[0],
        "cuda-prefill");
    AssertPrefillDispatchBehavior(
        cuda_result.prefill_results[0],
        "paged_prefill",
        4,
        "cuda-prefill");
    cuda_worker.ReleaseSequence(cuda_sequence_id);

    const std::int32_t cuda_packed_prefix_sequence_id = cuda_worker.CreateSequence();
    const std::int32_t cuda_fallback_suffix_sequence_id = cuda_worker.CreateSequence();
    RequestState cuda_packed_prefix_state = MakeRequestState(
        "req-cuda-packed-prefix",
        {20, 21, 22},
        2,
        13,
        0,
        cuda_packed_prefix_sequence_id);
    RequestState cuda_fallback_suffix_state = MakeRequestState(
        "req-cuda-fallback-suffix",
        {30, 31, 32, 33},
        2,
        14,
        0,
        cuda_fallback_suffix_sequence_id);

    IterationPlan cuda_mixed_prefill_mode_plan;
    PrefillChunk cuda_mixed_packed_prefix_chunk;
    cuda_mixed_packed_prefix_chunk.request_id =
        cuda_packed_prefix_state.request.request_id;
    cuda_mixed_packed_prefix_chunk.sequence_id = cuda_packed_prefix_sequence_id;
    cuda_mixed_packed_prefix_chunk.chunk_start = 0;
    cuda_mixed_packed_prefix_chunk.chunk_end = 3;
    cuda_mixed_prefill_mode_plan.prefill_chunks.push_back(
        cuda_mixed_packed_prefix_chunk);
    PrefillChunk cuda_mixed_fallback_suffix_chunk;
    cuda_mixed_fallback_suffix_chunk.request_id =
        cuda_fallback_suffix_state.request.request_id;
    cuda_mixed_fallback_suffix_chunk.sequence_id = cuda_fallback_suffix_sequence_id;
    cuda_mixed_fallback_suffix_chunk.chunk_start = 0;
    cuda_mixed_fallback_suffix_chunk.chunk_end = 4;
    cuda_mixed_prefill_mode_plan.prefill_chunks.push_back(
        cuda_mixed_fallback_suffix_chunk);
    AddSinglePackedPrefillGroup(
        cuda_mixed_prefill_mode_plan,
        cuda_mixed_packed_prefix_chunk);
    cuda_mixed_prefill_mode_plan.total_token_count = 7;

    BatchMetadata cuda_mixed_prefill_mode_metadata;
    cuda_mixed_prefill_mode_metadata.Build(
        cuda_mixed_prefill_mode_plan,
        {&cuda_packed_prefix_state, &cuda_fallback_suffix_state},
        BuildBlockTables(
            cuda_worker,
            {cuda_packed_prefix_sequence_id, cuda_fallback_suffix_sequence_id}));

    const BatchExecutionContext cuda_mixed_prefill_mode_context =
        BuildBatchExecutionContext(
            cuda_mixed_prefill_mode_plan,
            {&cuda_packed_prefix_state, &cuda_fallback_suffix_state},
            cuda_mixed_prefill_mode_metadata,
            empty_predicted_metadata);
    const IterationExecutionResult cuda_mixed_prefill_mode_result =
        cuda_worker.ExecuteIteration(cuda_mixed_prefill_mode_context);
    if (!cuda_mixed_prefill_mode_result.used_packed_prefill_execution ||
        cuda_mixed_prefill_mode_result.packed_prefill_group_execution_count != 1) {
      throw std::runtime_error(
          "cuda prefix-packed plus suffix-fallback iteration should report one packed group execution");
    }
    if (!cuda_mixed_prefill_mode_result.packed_prefill_device_path_enabled ||
        !cuda_mixed_prefill_mode_result.kv_cache_device_mirror_used ||
        cuda_mixed_prefill_mode_result.device_bytes_h2d == 0 ||
        cuda_mixed_prefill_mode_result.device_bytes_d2h == 0 ||
        !cuda_mixed_prefill_mode_result.device_transfer_bytes_are_lower_bounds) {
      throw std::runtime_error(
          "cuda prefix-packed plus suffix-fallback iteration should expose active device-path stats");
    }
    if (cuda_mixed_prefill_mode_result.prefill_results.size() != 2) {
      throw std::runtime_error(
          "cuda prefix-packed plus suffix-fallback iteration should return both prefill results");
    }
    AssertPrefillIdentity(
        cuda_mixed_prefill_mode_result.prefill_results[0],
        cuda_mixed_prefill_mode_context.prefill_entries[0],
        "cuda-prefix-packed-plus-fallback-first");
    AssertPrefillIdentity(
        cuda_mixed_prefill_mode_result.prefill_results[1],
        cuda_mixed_prefill_mode_context.prefill_entries[1],
        "cuda-prefix-packed-plus-fallback-second");
    AssertPrefillDispatchBehavior(
        cuda_mixed_prefill_mode_result.prefill_results[0],
        "paged_prefill",
        3,
        "cuda-prefix-packed-plus-fallback-first");
    AssertPrefillDispatchBehavior(
        cuda_mixed_prefill_mode_result.prefill_results[1],
        "dense",
        4,
        "cuda-prefix-packed-plus-fallback-second");
    cuda_worker.ReleaseSequence(cuda_packed_prefix_sequence_id);
    cuda_worker.ReleaseSequence(cuda_fallback_suffix_sequence_id);

    const std::int32_t fallback_sequence_id = worker.CreateSequence();
    RequestState fallback_state =
        MakeRequestState("req-fallback", {40, 41, 42}, 2, 8, 0, fallback_sequence_id);

    IterationPlan fallback_plan;
    PrefillChunk fallback_chunk;
    fallback_chunk.request_id = fallback_state.request.request_id;
    fallback_chunk.sequence_id = fallback_sequence_id;
    fallback_chunk.chunk_start = 0;
    fallback_chunk.chunk_end = 3;
    fallback_plan.prefill_chunks.push_back(fallback_chunk);
    fallback_plan.total_token_count = 3;

    BatchMetadata fallback_metadata;
    fallback_metadata.Build(
        fallback_plan,
        {&fallback_state},
        BuildBlockTables(worker, {fallback_sequence_id}));

    const BatchExecutionContext fallback_context = BuildBatchExecutionContext(
        fallback_plan,
        {&fallback_state},
        fallback_metadata,
        empty_predicted_metadata);
    const IterationExecutionResult fallback_result = worker.ExecuteIteration(fallback_context);
    if (fallback_result.used_packed_prefill_execution ||
        fallback_result.packed_prefill_group_execution_count != 0) {
      throw std::runtime_error(
          "legacy fallback iteration should not report packed prefill execution");
    }
    if (fallback_result.packed_prefill_execution_mode !=
        mytrue_vllm::PackedPrefillExecutionMode::kGroupPrefillMath) {
      throw std::runtime_error(
          "legacy fallback iteration should still expose the configured packed prefill execution mode");
    }
    if (fallback_result.prefill_results.size() != 1) {
      throw std::runtime_error("legacy fallback iteration should return one prefill result");
    }
    AssertPrefillIdentity(
        fallback_result.prefill_results[0],
        fallback_context.prefill_entries[0],
        "fallback-prefill");
    AssertPrefillDispatchBehavior(
        fallback_result.prefill_results[0],
        "dense",
        3,
        "fallback-prefill");
    assert_transfer_stats("fallback-prefill", fallback_context, fallback_result);

    GPUWorker prefill_graph_worker;
    prefill_graph_worker.LoadModel("mytrue_vllm/tests/fixtures/toy_qwen");
    prefill_graph_worker.Prepare(256, KVCacheBackendType::kPaged);
    prefill_graph_worker.SetPrefillCudaGraphMode(mytrue_vllm::PrefillCudaGraphMode::kAuto);

    const std::int32_t prefill_graph_warmup_sequence_id =
        prefill_graph_worker.CreateSequence();
    RequestState prefill_graph_warmup_state = MakeRequestState(
        "req-prefill-graph-warmup",
        {50, 51, 52, 53},
        1,
        9,
        0,
        prefill_graph_warmup_sequence_id);

    IterationPlan prefill_graph_warmup_plan;
    PrefillChunk prefill_graph_warmup_chunk;
    prefill_graph_warmup_chunk.request_id =
        prefill_graph_warmup_state.request.request_id;
    prefill_graph_warmup_chunk.sequence_id = prefill_graph_warmup_sequence_id;
    prefill_graph_warmup_chunk.chunk_start = 0;
    prefill_graph_warmup_chunk.chunk_end = 4;
    prefill_graph_warmup_plan.prefill_chunks.push_back(prefill_graph_warmup_chunk);
    prefill_graph_warmup_plan.total_token_count = 4;

    BatchMetadata prefill_graph_warmup_metadata;
    prefill_graph_warmup_metadata.Build(
        prefill_graph_warmup_plan,
        {&prefill_graph_warmup_state},
        BuildBlockTables(prefill_graph_worker, {prefill_graph_warmup_sequence_id}));

    const BatchExecutionContext prefill_graph_warmup_context =
        BuildBatchExecutionContext(
            prefill_graph_warmup_plan,
            {&prefill_graph_warmup_state},
            prefill_graph_warmup_metadata,
            empty_predicted_metadata);
    const IterationExecutionResult prefill_graph_warmup_result =
        prefill_graph_worker.ExecuteIteration(prefill_graph_warmup_context);
    if (prefill_graph_warmup_result.prefill_results.size() != 1) {
      throw std::runtime_error(
          "prefill graph warmup iteration should produce exactly one prefill result");
    }
    if (prefill_graph_warmup_result.used_packed_prefill_execution ||
        prefill_graph_warmup_result.packed_prefill_group_execution_count != 0) {
      throw std::runtime_error(
          "prefill graph warmup iteration should stay off the packed prefill path");
    }
    if (prefill_graph_warmup_result.prefill_cuda_graph.used ||
        prefill_graph_warmup_result.prefill_cuda_graph.cache_hit ||
        prefill_graph_warmup_result.prefill_cuda_graph.captured ||
        prefill_graph_warmup_result.prefill_cuda_graph.fallback_reason != "warmup" ||
        prefill_graph_warmup_result.prefill_cuda_graph.key_repr.empty()) {
      throw std::runtime_error(
          "first graphable prefill-only iteration should warm up and expose a graph key");
    }
    AssertPrefillIdentity(
        prefill_graph_warmup_result.prefill_results[0],
        prefill_graph_warmup_context.prefill_entries[0],
        "prefill-graph-warmup");
    AssertPrefillDispatchBehavior(
        prefill_graph_warmup_result.prefill_results[0],
        "dense",
        4,
        "prefill-graph-warmup");

    const std::int32_t prefill_graph_capture_sequence_id =
        prefill_graph_worker.CreateSequence();
    RequestState prefill_graph_capture_state = MakeRequestState(
        "req-prefill-graph-capture",
        {60, 61, 62, 63},
        1,
        10,
        0,
        prefill_graph_capture_sequence_id);

    IterationPlan prefill_graph_capture_plan;
    PrefillChunk prefill_graph_capture_chunk;
    prefill_graph_capture_chunk.request_id =
        prefill_graph_capture_state.request.request_id;
    prefill_graph_capture_chunk.sequence_id = prefill_graph_capture_sequence_id;
    prefill_graph_capture_chunk.chunk_start = 0;
    prefill_graph_capture_chunk.chunk_end = 4;
    prefill_graph_capture_plan.prefill_chunks.push_back(prefill_graph_capture_chunk);
    prefill_graph_capture_plan.total_token_count = 4;

    BatchMetadata prefill_graph_capture_metadata;
    prefill_graph_capture_metadata.Build(
        prefill_graph_capture_plan,
        {&prefill_graph_capture_state},
        BuildBlockTables(prefill_graph_worker, {prefill_graph_capture_sequence_id}));

    const BatchExecutionContext prefill_graph_capture_context =
        BuildBatchExecutionContext(
            prefill_graph_capture_plan,
            {&prefill_graph_capture_state},
            prefill_graph_capture_metadata,
            empty_predicted_metadata);
    const IterationExecutionResult prefill_graph_capture_result =
        prefill_graph_worker.ExecuteIteration(prefill_graph_capture_context);
    if (prefill_graph_capture_result.prefill_results.size() != 1) {
      throw std::runtime_error(
          "prefill graph capture iteration should produce exactly one prefill result");
    }
    if (!prefill_graph_capture_result.prefill_cuda_graph.used ||
        prefill_graph_capture_result.prefill_cuda_graph.cache_hit ||
        !prefill_graph_capture_result.prefill_cuda_graph.captured ||
        !prefill_graph_capture_result.prefill_cuda_graph.fallback_reason.empty() ||
        prefill_graph_capture_result.prefill_cuda_graph.key_repr.empty()) {
      throw std::runtime_error(
          "second graphable prefill-only iteration should capture the graph path");
    }
    AssertPrefillIdentity(
        prefill_graph_capture_result.prefill_results[0],
        prefill_graph_capture_context.prefill_entries[0],
        "prefill-graph-capture");
    AssertPrefillDispatchBehavior(
        prefill_graph_capture_result.prefill_results[0],
        "paged_prefill",
        4,
        "prefill-graph-capture");
    if (prefill_graph_capture_result.prefill_results[0].physical_blocks.empty()) {
      throw std::runtime_error(
          "prefill graph capture iteration should preserve physical block output");
    }

    GPUWorker packed_prefill_graph_worker;
    packed_prefill_graph_worker.LoadModel("mytrue_vllm/tests/fixtures/toy_qwen");
    packed_prefill_graph_worker.Prepare(256, KVCacheBackendType::kPaged);
    packed_prefill_graph_worker.SetPackedPrefillExecutionMode(
        mytrue_vllm::PackedPrefillExecutionMode::kGroupCudaBaseline);
    packed_prefill_graph_worker.SetPackedPrefillCudaGraphMode(
        mytrue_vllm::PackedPrefillCudaGraphMode::kAuto);

    auto make_packed_graph_iteration_inputs =
        [&](const std::string& left_request_id,
            const std::string& right_request_id,
            const std::vector<std::int32_t>& left_tokens,
            const std::vector<std::int32_t>& right_tokens,
            std::int32_t left_arrival_order,
            std::int32_t right_arrival_order,
            std::int32_t left_sequence_id,
            std::int32_t right_sequence_id) {
          RequestState left_state = MakeRequestState(
              left_request_id,
              left_tokens,
              1,
              left_arrival_order,
              0,
              left_sequence_id);
          RequestState right_state = MakeRequestState(
              right_request_id,
              right_tokens,
              1,
              right_arrival_order,
              0,
              right_sequence_id);

          IterationPlan packed_plan;
          PrefillChunk left_chunk;
          left_chunk.request_id = left_state.request.request_id;
          left_chunk.sequence_id = left_sequence_id;
          left_chunk.chunk_start = 0;
          left_chunk.chunk_end = 4;
          packed_plan.prefill_chunks.push_back(left_chunk);

          PrefillChunk right_chunk;
          right_chunk.request_id = right_state.request.request_id;
          right_chunk.sequence_id = right_sequence_id;
          right_chunk.chunk_start = 0;
          right_chunk.chunk_end = 4;
          packed_plan.prefill_chunks.push_back(right_chunk);

          AddPackedPrefillGroup(packed_plan, {left_chunk, right_chunk});
          packed_plan.total_token_count = 8;

          BatchMetadata packed_metadata;
          packed_metadata.Build(
              packed_plan,
              {&left_state, &right_state},
              BuildBlockTables(
                  packed_prefill_graph_worker,
                  {left_sequence_id, right_sequence_id}));

          return std::make_tuple(
              std::vector<RequestState>{std::move(left_state), std::move(right_state)},
              std::move(packed_plan),
              std::move(packed_metadata));
        };

    const std::int32_t packed_graph_warmup_left_sequence_id =
        packed_prefill_graph_worker.CreateSequence();
    const std::int32_t packed_graph_warmup_right_sequence_id =
        packed_prefill_graph_worker.CreateSequence();
    auto [packed_graph_warmup_states, packed_graph_warmup_plan, packed_graph_warmup_metadata] =
        make_packed_graph_iteration_inputs(
            "req-packed-graph-warmup-left",
            "req-packed-graph-warmup-right",
            {1, 2, 3, 4},
            {2, 3, 4, 5},
            11,
            12,
            packed_graph_warmup_left_sequence_id,
            packed_graph_warmup_right_sequence_id);
    const BatchExecutionContext packed_graph_warmup_context =
        BuildBatchExecutionContext(
            packed_graph_warmup_plan,
            {&packed_graph_warmup_states[0], &packed_graph_warmup_states[1]},
            packed_graph_warmup_metadata,
            empty_predicted_metadata);
    const IterationExecutionResult packed_graph_warmup_result =
        packed_prefill_graph_worker.ExecuteIteration(packed_graph_warmup_context);
    if (packed_graph_warmup_result.prefill_results.size() != 2) {
      throw std::runtime_error(
          "packed prefill graph warmup iteration should produce two prefill results");
    }
    if (!packed_graph_warmup_result.used_packed_prefill_execution ||
        packed_graph_warmup_result.packed_prefill_group_execution_count != 1 ||
        packed_graph_warmup_result.packed_prefill_execution_mode !=
            mytrue_vllm::PackedPrefillExecutionMode::kGroupCudaBaseline ||
        !packed_graph_warmup_result.packed_prefill_device_path_enabled) {
      throw std::runtime_error(
          "packed prefill graph warmup iteration should still execute the cuda baseline packed path");
    }
    if (packed_graph_warmup_result.packed_prefill_cuda_graph.mode !=
            mytrue_vllm::PackedPrefillCudaGraphMode::kAuto ||
        packed_graph_warmup_result.packed_prefill_cuda_graph.used ||
        packed_graph_warmup_result.packed_prefill_cuda_graph.cache_hit ||
        packed_graph_warmup_result.packed_prefill_cuda_graph.captured ||
        packed_graph_warmup_result.packed_prefill_cuda_graph.fallback_reason != "warmup" ||
        packed_graph_warmup_result.packed_prefill_cuda_graph.key_repr.empty()) {
      throw std::runtime_error(
          "first graphable packed-prefill iteration should stay in warmup and expose a graph key");
    }

    const std::int32_t packed_graph_capture_left_sequence_id =
        packed_prefill_graph_worker.CreateSequence();
    const std::int32_t packed_graph_capture_right_sequence_id =
        packed_prefill_graph_worker.CreateSequence();
    auto [packed_graph_capture_states, packed_graph_capture_plan, packed_graph_capture_metadata] =
        make_packed_graph_iteration_inputs(
            "req-packed-graph-capture-left",
            "req-packed-graph-capture-right",
            {1, 2, 3, 4},
            {2, 3, 4, 5},
            13,
            14,
            packed_graph_capture_left_sequence_id,
            packed_graph_capture_right_sequence_id);
    const BatchExecutionContext packed_graph_capture_context =
        BuildBatchExecutionContext(
            packed_graph_capture_plan,
            {&packed_graph_capture_states[0], &packed_graph_capture_states[1]},
            packed_graph_capture_metadata,
            empty_predicted_metadata);
    const IterationExecutionResult packed_graph_capture_result =
        packed_prefill_graph_worker.ExecuteIteration(packed_graph_capture_context);
    if (packed_graph_capture_result.prefill_results.size() != 2) {
      throw std::runtime_error(
          "packed prefill graph capture iteration should produce two prefill results");
    }
    if (!packed_graph_capture_result.used_packed_prefill_execution ||
        !packed_graph_capture_result.packed_prefill_device_path_enabled ||
        !packed_graph_capture_result.packed_prefill_cuda_graph.used ||
        packed_graph_capture_result.packed_prefill_cuda_graph.cache_hit ||
        !packed_graph_capture_result.packed_prefill_cuda_graph.captured ||
        !packed_graph_capture_result.packed_prefill_cuda_graph.fallback_reason.empty() ||
        packed_graph_capture_result.packed_prefill_cuda_graph.key_repr !=
            packed_graph_warmup_result.packed_prefill_cuda_graph.key_repr) {
      throw std::runtime_error(
          "second identical packed-prefill iteration should capture and execute the packed graph path");
    }

    const std::int32_t packed_graph_replay_left_sequence_id =
        packed_prefill_graph_worker.CreateSequence();
    const std::int32_t packed_graph_replay_right_sequence_id =
        packed_prefill_graph_worker.CreateSequence();
    auto [packed_graph_replay_states, packed_graph_replay_plan, packed_graph_replay_metadata] =
        make_packed_graph_iteration_inputs(
            "req-packed-graph-replay-left",
            "req-packed-graph-replay-right",
            {1, 2, 3, 4},
            {2, 3, 4, 5},
            15,
            16,
            packed_graph_replay_left_sequence_id,
            packed_graph_replay_right_sequence_id);
    const BatchExecutionContext packed_graph_replay_context =
        BuildBatchExecutionContext(
            packed_graph_replay_plan,
            {&packed_graph_replay_states[0], &packed_graph_replay_states[1]},
            packed_graph_replay_metadata,
            empty_predicted_metadata);
    const IterationExecutionResult packed_graph_replay_result =
        packed_prefill_graph_worker.ExecuteIteration(packed_graph_replay_context);
    if (packed_graph_replay_result.prefill_results.size() != 2) {
      throw std::runtime_error(
          "packed prefill graph replay iteration should produce two prefill results");
    }
    if (!packed_graph_replay_result.used_packed_prefill_execution ||
        !packed_graph_replay_result.packed_prefill_device_path_enabled ||
        !packed_graph_replay_result.packed_prefill_cuda_graph.used ||
        !packed_graph_replay_result.packed_prefill_cuda_graph.cache_hit ||
        packed_graph_replay_result.packed_prefill_cuda_graph.captured ||
        !packed_graph_replay_result.packed_prefill_cuda_graph.fallback_reason.empty() ||
        packed_graph_replay_result.packed_prefill_cuda_graph.key_repr !=
            packed_graph_warmup_result.packed_prefill_cuda_graph.key_repr) {
      throw std::runtime_error(
          "later identical packed-prefill iteration should replay the packed graph path");
    }

    worker.ReleaseSequence(sequence_id);
    worker.ReleaseSequence(continued_sequence_id);
    worker.ReleaseSequence(corrupted_prefill_request_slot_sequence_id);
    worker.ReleaseSequence(corrupted_prefill_chunk_span_sequence_id);
    worker.ReleaseSequence(staged_query_sequence_id);
    worker.ReleaseSequence(mismatch_sequence_id);
    worker.ReleaseSequence(mixed_prefill_sequence_id);
    worker.ReleaseSequence(packed_group_first_sequence_id);
    worker.ReleaseSequence(packed_group_second_sequence_id);
    worker.ReleaseSequence(mixed_prefill_prefix_packed_sequence_id);
    worker.ReleaseSequence(mixed_prefill_suffix_fallback_sequence_id);
    corrupting_worker.ReleaseSequence(corrupt_sequence_id);
    worker.ReleaseSequence(fallback_sequence_id);
    prefill_graph_worker.ReleaseSequence(prefill_graph_warmup_sequence_id);
    prefill_graph_worker.ReleaseSequence(prefill_graph_capture_sequence_id);
    packed_prefill_graph_worker.ReleaseSequence(packed_graph_warmup_left_sequence_id);
    packed_prefill_graph_worker.ReleaseSequence(packed_graph_warmup_right_sequence_id);
    packed_prefill_graph_worker.ReleaseSequence(packed_graph_capture_left_sequence_id);
    packed_prefill_graph_worker.ReleaseSequence(packed_graph_capture_right_sequence_id);
    packed_prefill_graph_worker.ReleaseSequence(packed_graph_replay_left_sequence_id);
    packed_prefill_graph_worker.ReleaseSequence(packed_graph_replay_right_sequence_id);
    return 0;
  } catch (const std::exception& ex) {
    std::cerr << ex.what() << '\n';
    return 1;
  }
}
