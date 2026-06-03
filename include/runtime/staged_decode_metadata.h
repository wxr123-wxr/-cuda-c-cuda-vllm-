#pragma once

#include <cstdint>
#include <vector>

#include <cuda_runtime.h>

#include "runtime/execution_metadata_arena.h"

namespace mytrue_vllm {

struct StagedDecodeExecutionMetadataEntry {
  std::vector<std::int32_t> block_table;
  std::int32_t query_position = -1;
  std::int32_t kv_seq_len = 0;
  std::int32_t sequence_id = -1;
  std::int32_t request_slot = -1;
};

struct StagedDecodeExecutionMetadataBatch {
  std::vector<StagedDecodeExecutionMetadataEntry> entries;
};

// Materializes host-owned decode metadata from a staged device view.
// Contract:
// - decode_entry_count must exactly match the number of staged decode entries
//   represented by decode_view.
// - decode_view must refer to a fully synchronized staged snapshot whose device
//   pointers remain valid for the duration of this call.
StagedDecodeExecutionMetadataBatch MaterializeStagedDecodeMetadata(
    const DecodeDeviceMetadataView& decode_view,
    std::int32_t decode_entry_count);
StagedDecodeExecutionMetadataBatch MaterializeStagedDecodeMetadata(
    const DecodeDeviceMetadataView& decode_view,
    std::int32_t decode_entry_count,
    cudaStream_t stream);

}  // namespace mytrue_vllm
