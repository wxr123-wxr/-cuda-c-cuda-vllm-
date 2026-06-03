#include <algorithm>
#include <cstdint>
#include <exception>
#include <iostream>
#include <stdexcept>
#include <vector>

#include <cuda_runtime.h>

#include "common/cuda_utils.h"
#include "runtime/batch_execution_context.h"
#include "runtime/device_buffer.h"
#include "runtime/execution_metadata_arena.h"
#include "runtime/staged_prefill_metadata.h"

namespace {

mytrue_vllm::BatchExecutionContext MakePrefillOnlyContext() {
  mytrue_vllm::BatchExecutionContext context;
  context.batch_kind = mytrue_vllm::BatchKind::kPrefillOnly;
  context.total_token_count = 5;

  mytrue_vllm::PrefillExecutionEntry first_entry;
  first_entry.request_id = "prefill-a";
  first_entry.request_slot = 3;
  first_entry.sequence_id = 41;
  first_entry.chunk_start = 0;
  first_entry.chunk_end = 2;
  first_entry.prompt_token_ids = {11, 12, 13, 14};
  context.prefill_entries.push_back(first_entry);

  mytrue_vllm::PrefillExecutionEntry second_entry;
  second_entry.request_id = "prefill-b";
  second_entry.request_slot = 4;
  second_entry.sequence_id = 77;
  second_entry.chunk_start = 2;
  second_entry.chunk_end = 5;
  second_entry.prompt_token_ids = {21, 22, 23, 24, 25};
  context.prefill_entries.push_back(second_entry);

  context.prefill_host.sequence_ids = {41, 77};
  context.prefill_host.chunk_starts = {0, 2};
  context.prefill_host.chunk_ends = {2, 5};
  context.prefill_host.request_slots = {3, 4};
  context.decode_host.block_table_indptr = {0};
  context.packed_prefill_groups = {{0, 2, 0, 5}};
  context.packed_prefill_host.group_indptr = {0, 2};
  context.packed_prefill_host.packed_token_indptr = {0, 5};
  context.packed_prefill_host.token_ids = {11, 12, 23, 24, 25};
  context.packed_prefill_host.token_positions = {0, 1, 2, 3, 4};
  context.packed_prefill_host.segment_request_slots = {3, 4};
  context.packed_prefill_host.segment_sequence_ids = {41, 77};
  context.packed_prefill_host.segment_chunk_starts = {0, 2};
  context.packed_prefill_host.segment_chunk_ends = {2, 5};

  context.Validate();
  return context;
}

void AssertMaterializedMatches(
    const mytrue_vllm::StagedPrefillExecutionMetadataBatch& batch,
    const std::vector<std::int32_t>& expected_sequence_ids,
    const std::vector<std::int32_t>& expected_chunk_starts,
    const std::vector<std::int32_t>& expected_chunk_ends,
    const std::vector<std::int32_t>& expected_request_slots) {
  if (batch.entries.size() != expected_sequence_ids.size()) {
    throw std::runtime_error("materialized prefill entry count should match expectations");
  }

  for (std::size_t idx = 0; idx < batch.entries.size(); ++idx) {
    const mytrue_vllm::StagedPrefillExecutionMetadataEntry& entry = batch.entries[idx];
    if (entry.sequence_id != expected_sequence_ids[idx]) {
      throw std::runtime_error("materialized prefill sequence id should match");
    }
    if (entry.chunk_start != expected_chunk_starts[idx]) {
      throw std::runtime_error("materialized prefill chunk_start should match");
    }
    if (entry.chunk_end != expected_chunk_ends[idx]) {
      throw std::runtime_error("materialized prefill chunk_end should match");
    }
    if (entry.request_slot != expected_request_slots[idx]) {
      throw std::runtime_error("materialized prefill request_slot should match");
    }
  }
}

void AssertPackedGroupsMatch(
    const mytrue_vllm::StagedPrefillExecutionMetadataBatch& batch,
    const std::vector<std::vector<std::int32_t>>& expected_token_ids,
    const std::vector<std::vector<std::int32_t>>& expected_token_positions,
    const std::vector<std::vector<std::int32_t>>& expected_request_slots,
    const std::vector<std::vector<std::int32_t>>& expected_sequence_ids,
    const std::vector<std::vector<std::int32_t>>& expected_chunk_starts,
    const std::vector<std::vector<std::int32_t>>& expected_chunk_ends) {
  if (batch.packed_groups.size() != expected_token_ids.size()) {
    throw std::runtime_error("materialized packed group count should match expectations");
  }

  for (std::size_t idx = 0; idx < batch.packed_groups.size(); ++idx) {
    const mytrue_vllm::StagedPackedPrefillGroup& group = batch.packed_groups[idx];
    if (group.token_ids != expected_token_ids[idx] ||
        group.token_positions != expected_token_positions[idx] ||
        group.request_slots != expected_request_slots[idx] ||
        group.sequence_ids != expected_sequence_ids[idx] ||
        group.chunk_starts != expected_chunk_starts[idx] ||
        group.chunk_ends != expected_chunk_ends[idx]) {
      throw std::runtime_error("materialized packed prefill group should match expectations");
    }
  }
}

struct PrefillViewFixture {
  mytrue_vllm::DeviceBuffer sequence_ids;
  mytrue_vllm::DeviceBuffer chunk_starts;
  mytrue_vllm::DeviceBuffer chunk_ends;
  mytrue_vllm::DeviceBuffer request_slots;
  mytrue_vllm::DeviceBuffer packed_group_indptr;
  mytrue_vllm::DeviceBuffer packed_token_indptr;
  mytrue_vllm::DeviceBuffer packed_token_ids;
  mytrue_vllm::DeviceBuffer packed_token_positions;
  mytrue_vllm::DeviceBuffer packed_segment_request_slots;
  mytrue_vllm::DeviceBuffer packed_segment_sequence_ids;
  mytrue_vllm::DeviceBuffer packed_segment_chunk_starts;
  mytrue_vllm::DeviceBuffer packed_segment_chunk_ends;

  mytrue_vllm::PrefillDeviceMetadataView view() const {
    mytrue_vllm::PrefillDeviceMetadataView view;
    view.sequence_ids = static_cast<const std::int32_t*>(sequence_ids.data());
    view.chunk_starts = static_cast<const std::int32_t*>(chunk_starts.data());
    view.chunk_ends = static_cast<const std::int32_t*>(chunk_ends.data());
    view.request_slots = static_cast<const std::int32_t*>(request_slots.data());
    return view;
  }

  mytrue_vllm::PackedPrefillDeviceMetadataView packed_view(
      std::int32_t packed_group_count,
      std::int32_t packed_token_count,
      std::int32_t packed_segment_count) const {
    mytrue_vllm::PackedPrefillDeviceMetadataView view;
    view.group_indptr = static_cast<const std::int32_t*>(packed_group_indptr.data());
    view.packed_token_indptr =
        static_cast<const std::int32_t*>(packed_token_indptr.data());
    view.token_ids = static_cast<const std::int32_t*>(packed_token_ids.data());
    view.token_positions =
        static_cast<const std::int32_t*>(packed_token_positions.data());
    view.segment_request_slots =
        static_cast<const std::int32_t*>(packed_segment_request_slots.data());
    view.segment_sequence_ids =
        static_cast<const std::int32_t*>(packed_segment_sequence_ids.data());
    view.segment_chunk_starts =
        static_cast<const std::int32_t*>(packed_segment_chunk_starts.data());
    view.segment_chunk_ends =
        static_cast<const std::int32_t*>(packed_segment_chunk_ends.data());
    view.packed_group_count = packed_group_count;
    view.packed_token_count = packed_token_count;
    view.packed_segment_count = packed_segment_count;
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

PrefillViewFixture MakePrefillViewFixture(
    const std::vector<std::int32_t>& sequence_ids,
    const std::vector<std::int32_t>& chunk_starts,
    const std::vector<std::int32_t>& chunk_ends,
    const std::vector<std::int32_t>& request_slots,
    const std::vector<std::int32_t>& packed_group_indptr = {},
    const std::vector<std::int32_t>& packed_token_indptr = {},
    const std::vector<std::int32_t>& packed_token_ids = {},
    const std::vector<std::int32_t>& packed_token_positions = {},
    const std::vector<std::int32_t>& packed_segment_request_slots = {},
    const std::vector<std::int32_t>& packed_segment_sequence_ids = {},
    const std::vector<std::int32_t>& packed_segment_chunk_starts = {},
    const std::vector<std::int32_t>& packed_segment_chunk_ends = {}) {
  PrefillViewFixture fixture;
  UploadValues(fixture.sequence_ids, sequence_ids);
  UploadValues(fixture.chunk_starts, chunk_starts);
  UploadValues(fixture.chunk_ends, chunk_ends);
  UploadValues(fixture.request_slots, request_slots);
  UploadValues(fixture.packed_group_indptr, packed_group_indptr);
  UploadValues(fixture.packed_token_indptr, packed_token_indptr);
  UploadValues(fixture.packed_token_ids, packed_token_ids);
  UploadValues(fixture.packed_token_positions, packed_token_positions);
  UploadValues(fixture.packed_segment_request_slots, packed_segment_request_slots);
  UploadValues(fixture.packed_segment_sequence_ids, packed_segment_sequence_ids);
  UploadValues(fixture.packed_segment_chunk_starts, packed_segment_chunk_starts);
  UploadValues(fixture.packed_segment_chunk_ends, packed_segment_chunk_ends);
  return fixture;
}

}  // namespace

int main() {
  try {
    mytrue_vllm::BatchExecutionContext context = MakePrefillOnlyContext();
    const std::vector<std::int32_t> expected_sequence_ids = context.prefill_host.sequence_ids;
    const std::vector<std::int32_t> expected_chunk_starts = context.prefill_host.chunk_starts;
    const std::vector<std::int32_t> expected_chunk_ends = context.prefill_host.chunk_ends;
    const std::vector<std::int32_t> expected_request_slots = context.prefill_host.request_slots;
    const std::vector<std::vector<std::int32_t>> expected_packed_token_ids = {
        context.packed_prefill_host.token_ids};
    const std::vector<std::vector<std::int32_t>> expected_packed_token_positions = {
        context.packed_prefill_host.token_positions};
    const std::vector<std::vector<std::int32_t>> expected_packed_request_slots = {
        context.packed_prefill_host.segment_request_slots};
    const std::vector<std::vector<std::int32_t>> expected_packed_sequence_ids = {
        context.packed_prefill_host.segment_sequence_ids};
    const std::vector<std::vector<std::int32_t>> expected_packed_chunk_starts = {
        context.packed_prefill_host.segment_chunk_starts};
    const std::vector<std::vector<std::int32_t>> expected_packed_chunk_ends = {
        context.packed_prefill_host.segment_chunk_ends};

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

    const mytrue_vllm::StagedPrefillExecutionMetadataBatch first_batch =
        mytrue_vllm::MaterializeStagedPrefillMetadata(
            arena.prefill_view(),
            static_cast<std::int32_t>(context.prefill_entries.size()),
            arena.packed_prefill_view(),
            static_cast<std::int32_t>(context.packed_prefill_groups.size()),
            compute_stream);
    AssertMaterializedMatches(
        first_batch,
        expected_sequence_ids,
        expected_chunk_starts,
        expected_chunk_ends,
        expected_request_slots);
    AssertPackedGroupsMatch(
        first_batch,
        expected_packed_token_ids,
        expected_packed_token_positions,
        expected_packed_request_slots,
        expected_packed_sequence_ids,
        expected_packed_chunk_starts,
        expected_packed_chunk_ends);

    std::fill(context.prefill_host.sequence_ids.begin(), context.prefill_host.sequence_ids.end(), -1);
    std::fill(context.prefill_host.chunk_starts.begin(), context.prefill_host.chunk_starts.end(), -1);
    std::fill(context.prefill_host.chunk_ends.begin(), context.prefill_host.chunk_ends.end(), -1);
    std::fill(context.prefill_host.request_slots.begin(), context.prefill_host.request_slots.end(), -1);
    std::fill(context.packed_prefill_host.token_ids.begin(), context.packed_prefill_host.token_ids.end(), -1);
    std::fill(
        context.packed_prefill_host.token_positions.begin(),
        context.packed_prefill_host.token_positions.end(),
        -1);
    std::fill(
        context.packed_prefill_host.segment_request_slots.begin(),
        context.packed_prefill_host.segment_request_slots.end(),
        -1);
    std::fill(
        context.packed_prefill_host.segment_sequence_ids.begin(),
        context.packed_prefill_host.segment_sequence_ids.end(),
        -1);
    std::fill(
        context.packed_prefill_host.segment_chunk_starts.begin(),
        context.packed_prefill_host.segment_chunk_starts.end(),
        -1);
    std::fill(
        context.packed_prefill_host.segment_chunk_ends.begin(),
        context.packed_prefill_host.segment_chunk_ends.end(),
        -1);

    const mytrue_vllm::StagedPrefillExecutionMetadataBatch second_batch =
        mytrue_vllm::MaterializeStagedPrefillMetadata(
            arena.prefill_view(),
            static_cast<std::int32_t>(context.prefill_entries.size()),
            arena.packed_prefill_view(),
            static_cast<std::int32_t>(context.packed_prefill_groups.size()),
            compute_stream);
    AssertMaterializedMatches(
        second_batch,
        expected_sequence_ids,
        expected_chunk_starts,
        expected_chunk_ends,
        expected_request_slots);
    AssertPackedGroupsMatch(
        second_batch,
        expected_packed_token_ids,
        expected_packed_token_positions,
        expected_packed_request_slots,
        expected_packed_sequence_ids,
        expected_packed_chunk_starts,
        expected_packed_chunk_ends);

    const mytrue_vllm::StagedPrefillExecutionMetadataBatch empty_batch =
        mytrue_vllm::MaterializeStagedPrefillMetadata(
            arena.prefill_view(),
            0,
            arena.packed_prefill_view(),
            0,
            compute_stream);
    if (!empty_batch.entries.empty() || !empty_batch.packed_groups.empty()) {
      throw std::runtime_error("zero staged prefill entries should materialize to an empty batch");
    }

    bool threw = false;
    try {
      static_cast<void>(mytrue_vllm::MaterializeStagedPrefillMetadata(
          arena.prefill_view(),
          -1,
          arena.packed_prefill_view(),
          static_cast<std::int32_t>(context.packed_prefill_groups.size()),
          compute_stream));
    } catch (const std::runtime_error&) {
      threw = true;
    }
    if (!threw) {
      throw std::runtime_error("negative prefill entry count should throw");
    }

    threw = false;
    try {
      PrefillViewFixture malformed_fixture = MakePrefillViewFixture(
          {13},
          {4},
          {4},
          {6},
          {0, 1},
          {0, 1},
          {13},
          {4},
          {6},
          {13},
          {4},
          {4});
      static_cast<void>(mytrue_vllm::MaterializeStagedPrefillMetadata(
          malformed_fixture.view(),
          1,
          malformed_fixture.packed_view(1, 1, 1),
          1,
          compute_stream));
    } catch (const std::runtime_error&) {
      threw = true;
    }
    if (!threw) {
      throw std::runtime_error("non-positive prefill chunk spans should throw");
    }

    threw = false;
    try {
      PrefillViewFixture malformed_packed_fixture = MakePrefillViewFixture(
          {41, 77},
          {0, 2},
          {2, 5},
          {3, 4},
          {0, 2},
          {0, 4},
          {11, 12, 23},
          {0, 1, 2},
          {3, 4},
          {41, 77},
          {0, 2},
          {2, 5});
      static_cast<void>(mytrue_vllm::MaterializeStagedPrefillMetadata(
          malformed_packed_fixture.view(),
          2,
          malformed_packed_fixture.packed_view(1, 3, 2),
          1,
          compute_stream));
    } catch (const std::runtime_error&) {
      threw = true;
    }
    if (!threw) {
      throw std::runtime_error("packed prefill token indptr mismatches should throw");
    }

    threw = false;
    try {
      PrefillViewFixture mismatched_snapshot_fixture = MakePrefillViewFixture(
          {41, 77},
          {0, 2},
          {2, 5},
          {3, 4},
          {0, 1},
          {0, 2},
          {11, 12},
          {0, 1},
          {3},
          {41},
          {0},
          {2});
      static_cast<void>(mytrue_vllm::MaterializeStagedPrefillMetadata(
          mismatched_snapshot_fixture.view(),
          2,
          mismatched_snapshot_fixture.packed_view(1, 2, 1),
          1,
          compute_stream));
    } catch (const std::runtime_error&) {
      threw = true;
    }
    if (!threw) {
      throw std::runtime_error(
          "packed prefill materialization should reject mismatched prefill and packed snapshots");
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
