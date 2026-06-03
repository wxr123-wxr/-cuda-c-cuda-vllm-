#include <algorithm>
#include <cstdint>
#include <exception>
#include <iostream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include <cuda_runtime.h>

#include "common/cuda_utils.h"
#include "engine/request.h"
#include "engine/request_state.h"
#include "engine/scheduler.h"
#include "memory/paged_kv_cache.h"
#include "model/model_config.h"
#include "runtime/batch_execution_context.h"
#include "runtime/batch_metadata.h"
#include "runtime/device_buffer.h"
#include "runtime/execution_metadata_arena.h"
#include "runtime/predicted_decode_metadata.h"
#include "runtime/staged_decode_metadata.h"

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

mytrue_vllm::BatchExecutionContext MakeDecodeOnlyContext() {
  using mytrue_vllm::BatchMetadata;
  using mytrue_vllm::BuildBatchExecutionContext;
  using mytrue_vllm::IterationPlan;
  using mytrue_vllm::PagedKVCache;
  using mytrue_vllm::PredictedDecodeBatchMetadata;
  using mytrue_vllm::RequestState;
  using mytrue_vllm::SchedulerState;

  PagedKVCache cache;
  cache.Allocate(MakeModelConfig(), 16, 4);

  const std::int32_t first_sequence_id = cache.CreateSequence();
  const std::int32_t second_sequence_id = cache.CreateSequence();
  for (std::int32_t idx = 0; idx < 4; ++idx) {
    cache.AppendTokenSlot(first_sequence_id);
  }
  for (std::int32_t idx = 0; idx < 8; ++idx) {
    cache.AppendTokenSlot(second_sequence_id);
  }

  RequestState first_decode_state =
      MakeRequestState("decode-a", {10, 11, 12}, 3, 0, 0, first_sequence_id);
  first_decode_state.scheduler_state = SchedulerState::kReadyDecode;
  first_decode_state.request.generated_token_ids.push_back(70);
  first_decode_state.request.all_token_ids.push_back(70);
  first_decode_state.request.num_generated_tokens = 1;
  first_decode_state.request.cur_seq_len = 4;

  RequestState second_decode_state =
      MakeRequestState("decode-b", {20, 21, 22, 23, 24, 25, 26}, 2, 1, 0, second_sequence_id);
  second_decode_state.scheduler_state = SchedulerState::kReadyDecode;
  second_decode_state.request.generated_token_ids.push_back(80);
  second_decode_state.request.all_token_ids.push_back(80);
  second_decode_state.request.num_generated_tokens = 1;
  second_decode_state.request.cur_seq_len = 8;

  IterationPlan plan;
  plan.decode_request_ids = {"decode-a", "decode-b"};
  plan.total_token_count = 2;

  BatchMetadata batch_metadata;
  batch_metadata.Build(
      plan,
      {&first_decode_state, &second_decode_state},
      BuildBlockTables(cache, {first_sequence_id, second_sequence_id}));

  PredictedDecodeBatchMetadata predicted_metadata;
  predicted_metadata.Build(
      batch_metadata,
      {{first_sequence_id, cache.PredictAppendTokenSlot(first_sequence_id)},
       {second_sequence_id, cache.PredictAppendTokenSlot(second_sequence_id)}});

  return BuildBatchExecutionContext(
      plan,
      {&first_decode_state, &second_decode_state},
      batch_metadata,
      predicted_metadata);
}

std::vector<std::int32_t> ExpectedBlockTableForEntry(
    const mytrue_vllm::BatchExecutionContext& context,
    std::size_t decode_entry_idx) {
  const mytrue_vllm::DecodeExecutionEntry& entry = context.decode_entries.at(decode_entry_idx);
  return std::vector<std::int32_t>(
      context.decode_host.block_tables.begin() + entry.block_table_begin,
      context.decode_host.block_tables.begin() + entry.block_table_end);
}

void AssertMaterializedMatches(
    const mytrue_vllm::StagedDecodeExecutionMetadataBatch& batch,
    const mytrue_vllm::BatchExecutionContext& context,
    const std::vector<std::vector<std::int32_t>>& expected_block_tables,
    const std::vector<std::int32_t>& expected_query_positions) {
  if (batch.entries.size() != context.decode_entries.size()) {
    throw std::runtime_error("materialized decode entry count should match context decode entries");
  }

  for (std::size_t idx = 0; idx < batch.entries.size(); ++idx) {
    const mytrue_vllm::StagedDecodeExecutionMetadataEntry& actual = batch.entries[idx];
    const mytrue_vllm::DecodeExecutionEntry& expected = context.decode_entries[idx];
    if (actual.block_table != expected_block_tables[idx]) {
      throw std::runtime_error("materialized block table should match the original decode entry");
    }
    if (actual.query_position != expected_query_positions[idx]) {
      throw std::runtime_error("materialized query position should match the original decode entry");
    }
    if (actual.kv_seq_len != expected.kv_seq_len) {
      throw std::runtime_error("materialized kv seq len should match the original decode entry");
    }
    if (actual.sequence_id != expected.sequence_id) {
      throw std::runtime_error("materialized sequence id should match the original decode entry");
    }
    if (actual.request_slot != expected.request_slot) {
      throw std::runtime_error("materialized request slot should match the original decode entry");
    }
  }
}

struct DecodeViewFixture {
  mytrue_vllm::DeviceBuffer block_tables;
  mytrue_vllm::DeviceBuffer block_table_indptr;
  mytrue_vllm::DeviceBuffer query_positions;
  mytrue_vllm::DeviceBuffer kv_seq_lens;
  mytrue_vllm::DeviceBuffer sequence_ids;
  mytrue_vllm::DeviceBuffer request_slots;

  mytrue_vllm::DecodeDeviceMetadataView view() const {
    mytrue_vllm::DecodeDeviceMetadataView view;
    view.block_tables =
        static_cast<const std::int32_t*>(block_tables.data());
    view.block_table_indptr =
        static_cast<const std::int32_t*>(block_table_indptr.data());
    view.query_positions =
        static_cast<const std::int32_t*>(query_positions.data());
    view.kv_seq_lens =
        static_cast<const std::int32_t*>(kv_seq_lens.data());
    view.sequence_ids =
        static_cast<const std::int32_t*>(sequence_ids.data());
    view.request_slots =
        static_cast<const std::int32_t*>(request_slots.data());
    return view;
  }
};

void UploadValues(
    mytrue_vllm::DeviceBuffer& buffer,
    const std::vector<std::int32_t>& values) {
  if (values.empty()) {
    return;
  }
  const std::size_t bytes = values.size() * sizeof(std::int32_t);
  buffer.AllocateBytes(bytes);
  buffer.CopyFromHost(values.data(), bytes);
}

DecodeViewFixture MakeDecodeViewFixture(
    const std::vector<std::int32_t>& block_tables,
    const std::vector<std::int32_t>& block_table_indptr,
    const std::vector<std::int32_t>& query_positions,
    const std::vector<std::int32_t>& kv_seq_lens,
    const std::vector<std::int32_t>& sequence_ids,
    const std::vector<std::int32_t>& request_slots) {
  DecodeViewFixture fixture;
  UploadValues(fixture.block_tables, block_tables);
  UploadValues(fixture.block_table_indptr, block_table_indptr);
  UploadValues(fixture.query_positions, query_positions);
  UploadValues(fixture.kv_seq_lens, kv_seq_lens);
  UploadValues(fixture.sequence_ids, sequence_ids);
  UploadValues(fixture.request_slots, request_slots);
  return fixture;
}

}  // namespace

int main() {
  try {
    mytrue_vllm::BatchExecutionContext context = MakeDecodeOnlyContext();

    cudaStream_t metadata_stream = nullptr;
    cudaStream_t compute_stream = nullptr;
    cudaEvent_t metadata_ready = nullptr;
    MYTRUE_CUDA_CHECK(cudaStreamCreate(&metadata_stream));
    MYTRUE_CUDA_CHECK(cudaStreamCreate(&compute_stream));
    MYTRUE_CUDA_CHECK(
        cudaEventCreateWithFlags(&metadata_ready, cudaEventDisableTiming));

    mytrue_vllm::ExecutionMetadataArena arena;
    arena.Stage(context, metadata_stream);
    MYTRUE_CUDA_CHECK(cudaEventRecord(metadata_ready, metadata_stream));
    MYTRUE_CUDA_CHECK(cudaStreamWaitEvent(compute_stream, metadata_ready, 0));

    std::vector<std::vector<std::int32_t>> expected_block_tables;
    expected_block_tables.reserve(context.decode_entries.size());
    for (std::size_t idx = 0; idx < context.decode_entries.size(); ++idx) {
      expected_block_tables.push_back(ExpectedBlockTableForEntry(context, idx));
    }
    const std::vector<std::int32_t> expected_query_positions = context.decode_host.query_positions;

    const mytrue_vllm::StagedDecodeExecutionMetadataBatch first_batch =
        mytrue_vllm::MaterializeStagedDecodeMetadata(
            arena.decode_view(),
            static_cast<std::int32_t>(context.decode_entries.size()),
            compute_stream);
    AssertMaterializedMatches(first_batch, context, expected_block_tables, expected_query_positions);

    std::fill(context.decode_host.block_tables.begin(), context.decode_host.block_tables.end(), -1);
    std::fill(
        context.decode_host.query_positions.begin(),
        context.decode_host.query_positions.end(),
        -1);

    const mytrue_vllm::StagedDecodeExecutionMetadataBatch second_batch =
        mytrue_vllm::MaterializeStagedDecodeMetadata(
            arena.decode_view(),
            static_cast<std::int32_t>(context.decode_entries.size()),
            compute_stream);
    AssertMaterializedMatches(second_batch, context, expected_block_tables, expected_query_positions);

    bool threw = false;
    try {
      static_cast<void>(
          mytrue_vllm::MaterializeStagedDecodeMetadata(
              arena.decode_view(),
              -1,
              compute_stream));
    } catch (const std::runtime_error&) {
      threw = true;
    }
    if (!threw) {
      throw std::runtime_error("negative decode entry count should throw");
    }

    threw = false;
    try {
      DecodeViewFixture malformed_fixture = MakeDecodeViewFixture(
          {},
          {0, 0},
          {3},
          {4},
          {9},
          {1});
      static_cast<void>(mytrue_vllm::MaterializeStagedDecodeMetadata(
          malformed_fixture.view(),
          1,
          compute_stream));
    } catch (const std::runtime_error&) {
      threw = true;
    }
    if (!threw) {
      throw std::runtime_error("empty decode block table spans should throw");
    }

    threw = false;
    try {
      DecodeViewFixture malformed_fixture = MakeDecodeViewFixture(
          {5, 6},
          {0, 2, 1},
          {3, 7},
          {4, 8},
          {9, 10},
          {1, 2});
      static_cast<void>(mytrue_vllm::MaterializeStagedDecodeMetadata(
          malformed_fixture.view(),
          2,
          compute_stream));
    } catch (const std::runtime_error&) {
      threw = true;
    }
    if (!threw) {
      throw std::runtime_error("non-monotonic decode block_table_indptr should throw");
    }

    MYTRUE_CUDA_CHECK(cudaEventDestroy(metadata_ready));
    MYTRUE_CUDA_CHECK(cudaStreamDestroy(compute_stream));
    MYTRUE_CUDA_CHECK(cudaStreamDestroy(metadata_stream));

    return 0;
  } catch (const std::exception& ex) {
    std::cerr << ex.what() << '\n';
    return 1;
  }
}
