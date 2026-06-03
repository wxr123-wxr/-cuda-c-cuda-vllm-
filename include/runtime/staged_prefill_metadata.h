#pragma once

#include <cstdint>
#include <vector>

#include <cuda_runtime.h>

#include "runtime/execution_metadata_arena.h"

namespace mytrue_vllm {

struct StagedPrefillExecutionMetadataEntry {
  std::int32_t sequence_id = -1;
  std::int32_t chunk_start = 0;
  std::int32_t chunk_end = 0;
  std::int32_t request_slot = -1;
};

struct StagedPackedPrefillGroup {
  std::vector<std::int32_t> token_ids;
  std::vector<std::int32_t> token_positions;
  std::vector<std::int32_t> request_slots;
  std::vector<std::int32_t> sequence_ids;
  std::vector<std::int32_t> chunk_starts;
  std::vector<std::int32_t> chunk_ends;
};

struct StagedPrefillExecutionMetadataBatch {
  std::vector<StagedPrefillExecutionMetadataEntry> entries;
  std::vector<StagedPackedPrefillGroup> packed_groups;
};

// Materializes host-owned prefill metadata from a staged device view.
// Contract:
// - prefill_entry_count must exactly match the number of staged prefill
//   entries represented by prefill_view.
// - prefill_view must refer to a fully synchronized staged snapshot whose
//   device pointers remain valid for the duration of this call.
StagedPrefillExecutionMetadataBatch MaterializeStagedPrefillMetadata(
    const PrefillDeviceMetadataView& prefill_view,
    std::int32_t prefill_entry_count);
StagedPrefillExecutionMetadataBatch MaterializeStagedPrefillMetadata(
    const PrefillDeviceMetadataView& prefill_view,
    std::int32_t prefill_entry_count,
    cudaStream_t stream);
StagedPrefillExecutionMetadataBatch MaterializeStagedPrefillMetadata(
    const PrefillDeviceMetadataView& prefill_view,
    std::int32_t prefill_entry_count,
    const PackedPrefillDeviceMetadataView& packed_prefill_view,
    std::int32_t packed_group_count);
StagedPrefillExecutionMetadataBatch MaterializeStagedPrefillMetadata(
    const PrefillDeviceMetadataView& prefill_view,
    std::int32_t prefill_entry_count,
    const PackedPrefillDeviceMetadataView& packed_prefill_view,
    std::int32_t packed_group_count,
    cudaStream_t stream);

}  // namespace mytrue_vllm
