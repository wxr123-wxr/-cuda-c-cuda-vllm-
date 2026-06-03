#include <cstdint>
#include <exception>
#include <iostream>
#include <stdexcept>
#include <vector>

#include <cuda_runtime.h>

#include "common/cuda_utils.h"
#include "runtime/batch_execution_context.h"
#include "runtime/execution_metadata_arena.h"
#include "runtime/full_prefill_execution_context.h"

namespace {

void PopulatePackedPrefillMetadata(mytrue_vllm::BatchExecutionContext& context) {
  context.packed_prefill_groups.clear();
  context.packed_prefill_host.group_indptr = {0};
  context.packed_prefill_host.packed_token_indptr = {0};
  context.packed_prefill_host.token_ids.clear();
  context.packed_prefill_host.token_positions.clear();
  context.packed_prefill_host.segment_request_slots.clear();
  context.packed_prefill_host.segment_sequence_ids.clear();
  context.packed_prefill_host.segment_chunk_starts.clear();
  context.packed_prefill_host.segment_chunk_ends.clear();

  std::int32_t packed_token_count = 0;
  for (std::size_t idx = 0; idx < context.prefill_entries.size(); ++idx) {
    const mytrue_vllm::PrefillExecutionEntry& entry = context.prefill_entries[idx];
    mytrue_vllm::PackedPrefillExecutionGroup group;
    group.entry_begin = static_cast<std::int32_t>(idx);
    group.entry_end = static_cast<std::int32_t>(idx + 1);
    group.packed_token_begin = packed_token_count;
    packed_token_count += entry.chunk_end - entry.chunk_start;
    group.packed_token_end = packed_token_count;
    context.packed_prefill_groups.push_back(group);
    context.packed_prefill_host.group_indptr.push_back(group.entry_end);
    context.packed_prefill_host.packed_token_indptr.push_back(group.packed_token_end);
    context.packed_prefill_host.segment_request_slots.push_back(entry.request_slot);
    context.packed_prefill_host.segment_sequence_ids.push_back(entry.sequence_id);
    context.packed_prefill_host.segment_chunk_starts.push_back(entry.chunk_start);
    context.packed_prefill_host.segment_chunk_ends.push_back(entry.chunk_end);
    for (std::int32_t token_position = entry.chunk_start;
         token_position < entry.chunk_end;
         ++token_position) {
      context.packed_prefill_host.token_ids.push_back(
          entry.prompt_token_ids[static_cast<std::size_t>(token_position)]);
      context.packed_prefill_host.token_positions.push_back(token_position);
    }
  }
}

mytrue_vllm::BatchExecutionContext MakeMixedContext() {
  mytrue_vllm::BatchExecutionContext context;
  context.batch_kind = mytrue_vllm::BatchKind::kMixed;
  context.total_token_count = 3;

  mytrue_vllm::DecodeExecutionEntry decode_entry;
  decode_entry.request_id = "decode";
  decode_entry.request_slot = 2;
  decode_entry.sequence_id = 42;
  decode_entry.input_token_id = 99;
  decode_entry.query_position = 7;
  decode_entry.kv_seq_len = 8;
  decode_entry.block_table_begin = 0;
  decode_entry.block_table_end = 3;
  context.decode_entries.push_back(decode_entry);

  mytrue_vllm::PrefillExecutionEntry prefill_entry;
  prefill_entry.request_id = "prefill";
  prefill_entry.request_slot = 5;
  prefill_entry.sequence_id = 84;
  prefill_entry.chunk_start = 1;
  prefill_entry.chunk_end = 4;
  prefill_entry.prompt_token_ids = {11, 12, 13, 14};
  context.prefill_entries.push_back(prefill_entry);

  context.decode_host.block_tables = {3, 4, 9};
  context.decode_host.block_table_indptr = {0, 3};
  context.decode_host.query_positions = {7};
  context.decode_host.kv_seq_lens = {8};
  context.decode_host.sequence_ids = {42};
  context.decode_host.request_slots = {2};

  context.prefill_host.sequence_ids = {84};
  context.prefill_host.chunk_starts = {1};
  context.prefill_host.chunk_ends = {4};
  context.prefill_host.request_slots = {5};
  PopulatePackedPrefillMetadata(context);

  context.Validate();
  return context;
}

mytrue_vllm::BatchExecutionContext MakePartiallyEmptyContext() {
  mytrue_vllm::BatchExecutionContext context;
  context.batch_kind = mytrue_vllm::BatchKind::kPrefillOnly;
  context.total_token_count = 4;

  mytrue_vllm::PrefillExecutionEntry prefill_entry;
  prefill_entry.request_id = "prefill-only";
  prefill_entry.request_slot = 7;
  prefill_entry.sequence_id = 91;
  prefill_entry.chunk_start = 0;
  prefill_entry.chunk_end = 4;
  prefill_entry.prompt_token_ids = {21, 22, 23, 24};
  prefill_entry.prefill_mode = mytrue_vllm::PrefillExecutionMode::kFullPrompt;
  context.prefill_entries.push_back(prefill_entry);

  context.prefill_host.sequence_ids = {91};
  context.prefill_host.chunk_starts = {0};
  context.prefill_host.chunk_ends = {4};
  context.prefill_host.request_slots = {7};
  context.decode_host.block_table_indptr = {0};
  PopulatePackedPrefillMetadata(context);

  context.Validate();
  return context;
}

mytrue_vllm::BatchExecutionContext MakeInvalidContext() {
  mytrue_vllm::BatchExecutionContext context = MakeMixedContext();
  context.decode_host.request_slots.clear();
  return context;
}

mytrue_vllm::SingleFullPrefillExecutionContext MakeSinglePrefillContext() {
  return mytrue_vllm::BuildSingleFullPrefillExecutionContext(
      {31, 32, 33, 34},
      123,
      0);
}

void AssertClearedState(const mytrue_vllm::ExecutionMetadataArena& arena) {
  if (arena.stats().metadata_bytes != 0 ||
      arena.stats().metadata_copy_count != 0 ||
      arena.stats().device_buffer_resized) {
    throw std::runtime_error("arena stats should be cleared");
  }
  if (arena.decode_view().block_tables != nullptr ||
      arena.decode_view().block_table_indptr != nullptr ||
      arena.decode_view().query_positions != nullptr ||
      arena.decode_view().kv_seq_lens != nullptr ||
      arena.decode_view().sequence_ids != nullptr ||
      arena.decode_view().request_slots != nullptr) {
    throw std::runtime_error("decode view should be cleared");
  }
  if (arena.prefill_view().sequence_ids != nullptr ||
      arena.prefill_view().chunk_starts != nullptr ||
      arena.prefill_view().chunk_ends != nullptr ||
      arena.prefill_view().request_slots != nullptr) {
    throw std::runtime_error("prefill view should be cleared");
  }
  if (arena.packed_prefill_view().group_indptr != nullptr ||
      arena.packed_prefill_view().packed_token_indptr != nullptr ||
      arena.packed_prefill_view().token_ids != nullptr ||
      arena.packed_prefill_view().token_positions != nullptr ||
      arena.packed_prefill_view().segment_request_slots != nullptr ||
      arena.packed_prefill_view().segment_sequence_ids != nullptr ||
      arena.packed_prefill_view().segment_chunk_starts != nullptr ||
      arena.packed_prefill_view().segment_chunk_ends != nullptr) {
    throw std::runtime_error("packed prefill view should be cleared");
  }
}

}  // namespace

int main() {
  cudaStream_t stream = nullptr;
  try {
    mytrue_vllm::BatchExecutionContext context = MakeMixedContext();

    MYTRUE_CUDA_CHECK(cudaStreamCreate(&stream));

    mytrue_vllm::ExecutionMetadataArena arena;
    const mytrue_vllm::MetadataTransferStats& first_stats = arena.Stage(context, stream);
    MYTRUE_CUDA_CHECK(cudaStreamSynchronize(stream));

    if (first_stats.metadata_bytes != context.SerializedMetadataBytes()) {
      throw std::runtime_error("metadata bytes should match serialized metadata size");
    }
    if (first_stats.metadata_copy_count != 18) {
      throw std::runtime_error("mixed context should copy all staged metadata arrays");
    }
    if (!first_stats.device_buffer_resized) {
      throw std::runtime_error("first staging call should grow device buffers");
    }
    if (arena.packed_prefill_view().group_indptr == nullptr ||
        arena.packed_prefill_view().packed_token_indptr == nullptr ||
        arena.packed_prefill_view().token_ids == nullptr ||
        arena.packed_prefill_view().token_positions == nullptr ||
        arena.packed_prefill_view().segment_request_slots == nullptr ||
        arena.packed_prefill_view().segment_sequence_ids == nullptr ||
        arena.packed_prefill_view().segment_chunk_starts == nullptr ||
        arena.packed_prefill_view().segment_chunk_ends == nullptr) {
      throw std::runtime_error(
          "packed prefill staging should publish all packed metadata pointers");
    }

    std::vector<std::int32_t> roundtrip(context.decode_host.block_tables.size(), -1);
    arena.decode_block_tables_buffer().CopyToHostAsync(
        roundtrip.data(),
        roundtrip.size() * sizeof(std::int32_t),
        stream);
    MYTRUE_CUDA_CHECK(cudaStreamSynchronize(stream));
    if (roundtrip != context.decode_host.block_tables) {
      throw std::runtime_error("decode block tables should roundtrip through device memory");
    }

    std::vector<std::int32_t> packed_token_ids(
        context.packed_prefill_host.token_ids.size(),
        -1);
    MYTRUE_CUDA_CHECK(cudaMemcpyAsync(
        packed_token_ids.data(),
        arena.packed_prefill_view().token_ids,
        packed_token_ids.size() * sizeof(std::int32_t),
        cudaMemcpyDeviceToHost,
        stream));
    MYTRUE_CUDA_CHECK(cudaStreamSynchronize(stream));
    if (packed_token_ids != context.packed_prefill_host.token_ids) {
      throw std::runtime_error("packed prefill token ids should roundtrip through device memory");
    }

    const mytrue_vllm::MetadataTransferStats& second_stats = arena.Stage(context, stream);
    MYTRUE_CUDA_CHECK(cudaStreamSynchronize(stream));
    if (second_stats.device_buffer_resized) {
      throw std::runtime_error("staging the same context twice should reuse buffer capacity");
    }

    mytrue_vllm::BatchExecutionContext partially_empty_context = MakePartiallyEmptyContext();
    const mytrue_vllm::MetadataTransferStats& partial_stats =
        arena.Stage(partially_empty_context, stream);
    MYTRUE_CUDA_CHECK(cudaStreamSynchronize(stream));
    if (partial_stats.metadata_copy_count != 13) {
      throw std::runtime_error("partially empty context should only copy staged non-empty arrays");
    }
    if (arena.decode_view().block_tables != nullptr ||
        arena.decode_view().query_positions != nullptr ||
        arena.decode_view().kv_seq_lens != nullptr ||
        arena.decode_view().sequence_ids != nullptr ||
        arena.decode_view().request_slots != nullptr) {
      throw std::runtime_error("empty host vectors should publish null device pointers");
    }
    if (arena.decode_view().block_table_indptr == nullptr ||
        arena.prefill_view().sequence_ids == nullptr ||
        arena.prefill_view().chunk_starts == nullptr ||
        arena.prefill_view().chunk_ends == nullptr ||
        arena.prefill_view().request_slots == nullptr) {
      throw std::runtime_error("non-empty host vectors should publish device pointers");
    }
    if (arena.packed_prefill_view().group_indptr == nullptr ||
        arena.packed_prefill_view().packed_token_indptr == nullptr ||
        arena.packed_prefill_view().token_ids == nullptr ||
        arena.packed_prefill_view().token_positions == nullptr ||
        arena.packed_prefill_view().segment_request_slots == nullptr ||
        arena.packed_prefill_view().segment_sequence_ids == nullptr ||
        arena.packed_prefill_view().segment_chunk_starts == nullptr ||
        arena.packed_prefill_view().segment_chunk_ends == nullptr) {
      throw std::runtime_error("packed prefill metadata should publish device pointers");
    }

    const mytrue_vllm::SingleFullPrefillExecutionContext single_prefill_context =
        MakeSinglePrefillContext();
    const mytrue_vllm::MetadataTransferStats& single_prefill_stats =
        arena.Stage(single_prefill_context, stream);
    MYTRUE_CUDA_CHECK(cudaStreamSynchronize(stream));

    if (single_prefill_stats.metadata_bytes !=
        single_prefill_context.SerializedMetadataBytes()) {
      throw std::runtime_error(
          "single full-prefill metadata bytes should match serialized size");
    }
    if (single_prefill_stats.metadata_copy_count != 4) {
      throw std::runtime_error(
          "single full-prefill staging should copy four metadata arrays");
    }
    if (arena.decode_view().block_tables != nullptr ||
        arena.decode_view().block_table_indptr != nullptr ||
        arena.decode_view().query_positions != nullptr ||
        arena.decode_view().kv_seq_lens != nullptr ||
        arena.decode_view().sequence_ids != nullptr ||
        arena.decode_view().request_slots != nullptr) {
      throw std::runtime_error(
          "single full-prefill staging should leave decode view cleared");
    }
    if (arena.prefill_view().sequence_ids == nullptr ||
        arena.prefill_view().chunk_starts == nullptr ||
        arena.prefill_view().chunk_ends == nullptr ||
        arena.prefill_view().request_slots == nullptr) {
      throw std::runtime_error(
          "single full-prefill staging should publish all prefill pointers");
    }
    if (arena.packed_prefill_view().group_indptr != nullptr ||
        arena.packed_prefill_view().packed_token_indptr != nullptr ||
        arena.packed_prefill_view().token_ids != nullptr ||
        arena.packed_prefill_view().token_positions != nullptr ||
        arena.packed_prefill_view().segment_request_slots != nullptr ||
        arena.packed_prefill_view().segment_sequence_ids != nullptr ||
        arena.packed_prefill_view().segment_chunk_starts != nullptr ||
        arena.packed_prefill_view().segment_chunk_ends != nullptr) {
      throw std::runtime_error(
          "single full-prefill staging should leave packed prefill view cleared");
    }

    std::vector<std::int32_t> single_sequence_ids(
        single_prefill_context.prefill_host.sequence_ids.size(),
        -1);
    std::vector<std::int32_t> single_chunk_starts(
        single_prefill_context.prefill_host.chunk_starts.size(),
        -1);
    std::vector<std::int32_t> single_chunk_ends(
        single_prefill_context.prefill_host.chunk_ends.size(),
        -1);
    std::vector<std::int32_t> single_request_slots(
        single_prefill_context.prefill_host.request_slots.size(),
        -1);
    MYTRUE_CUDA_CHECK(cudaMemcpyAsync(
        single_sequence_ids.data(),
        arena.prefill_view().sequence_ids,
        single_sequence_ids.size() * sizeof(std::int32_t),
        cudaMemcpyDeviceToHost,
        stream));
    MYTRUE_CUDA_CHECK(cudaMemcpyAsync(
        single_chunk_starts.data(),
        arena.prefill_view().chunk_starts,
        single_chunk_starts.size() * sizeof(std::int32_t),
        cudaMemcpyDeviceToHost,
        stream));
    MYTRUE_CUDA_CHECK(cudaMemcpyAsync(
        single_chunk_ends.data(),
        arena.prefill_view().chunk_ends,
        single_chunk_ends.size() * sizeof(std::int32_t),
        cudaMemcpyDeviceToHost,
        stream));
    MYTRUE_CUDA_CHECK(cudaMemcpyAsync(
        single_request_slots.data(),
        arena.prefill_view().request_slots,
        single_request_slots.size() * sizeof(std::int32_t),
        cudaMemcpyDeviceToHost,
        stream));
    MYTRUE_CUDA_CHECK(cudaStreamSynchronize(stream));
    if (single_sequence_ids != single_prefill_context.prefill_host.sequence_ids) {
      throw std::runtime_error(
          "single full-prefill sequence ids should roundtrip through device memory");
    }
    if (single_chunk_starts != single_prefill_context.prefill_host.chunk_starts) {
      throw std::runtime_error(
          "single full-prefill chunk starts should roundtrip through device memory");
    }
    if (single_chunk_ends != single_prefill_context.prefill_host.chunk_ends) {
      throw std::runtime_error(
          "single full-prefill chunk ends should roundtrip through device memory");
    }
    if (single_request_slots !=
        single_prefill_context.prefill_host.request_slots) {
      throw std::runtime_error(
          "single full-prefill request slots should roundtrip through device memory");
    }

    bool threw = false;
    try {
      arena.Stage(MakeInvalidContext(), stream);
    } catch (const std::runtime_error&) {
      threw = true;
    }
    if (!threw) {
      throw std::runtime_error("invalid context should make Stage throw");
    }
    AssertClearedState(arena);

    MYTRUE_CUDA_CHECK(cudaStreamDestroy(stream));
    return 0;
  } catch (const std::exception& ex) {
    if (stream != nullptr) {
      cudaStreamDestroy(stream);
    }
    std::cerr << ex.what() << '\n';
    return 1;
  }
}
