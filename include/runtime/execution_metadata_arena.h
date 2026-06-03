#pragma once

#include <cstddef>
#include <cstdint>

#include <cuda_runtime.h>

#include "runtime/batch_execution_context.h"
#include "runtime/device_buffer.h"
#include "runtime/full_prefill_execution_context.h"

namespace mytrue_vllm {

struct MetadataTransferStats {
  std::size_t metadata_bytes = 0;
  std::int32_t metadata_copy_count = 0;
  bool device_buffer_resized = false;
};

struct DecodeDeviceMetadataView {
  const std::int32_t* block_tables = nullptr;
  const std::int32_t* block_table_indptr = nullptr;
  const std::int32_t* query_positions = nullptr;
  const std::int32_t* kv_seq_lens = nullptr;
  const std::int32_t* sequence_ids = nullptr;
  const std::int32_t* request_slots = nullptr;
};

struct PrefillDeviceMetadataView {
  const std::int32_t* sequence_ids = nullptr;
  const std::int32_t* chunk_starts = nullptr;
  const std::int32_t* chunk_ends = nullptr;
  const std::int32_t* request_slots = nullptr;
};

struct PackedPrefillDeviceMetadataView {
  const std::int32_t* group_indptr = nullptr;
  const std::int32_t* packed_token_indptr = nullptr;
  const std::int32_t* token_ids = nullptr;
  const std::int32_t* token_positions = nullptr;
  const std::int32_t* segment_request_slots = nullptr;
  const std::int32_t* segment_sequence_ids = nullptr;
  const std::int32_t* segment_chunk_starts = nullptr;
  const std::int32_t* segment_chunk_ends = nullptr;
  std::int32_t packed_group_count = 0;
  std::int32_t packed_token_count = 0;
  std::int32_t packed_segment_count = 0;
};

class ExecutionMetadataArena {
 public:
  const MetadataTransferStats& Stage(
      const BatchExecutionContext& context,
      cudaStream_t stream);
  const MetadataTransferStats& Stage(
      const SingleFullPrefillExecutionContext& context,
      cudaStream_t stream);

  const DecodeDeviceMetadataView& decode_view() const;
  const PrefillDeviceMetadataView& prefill_view() const;
  const PackedPrefillDeviceMetadataView& packed_prefill_view() const;
  const MetadataTransferStats& stats() const;
  const DeviceBuffer& decode_block_tables_buffer() const;

 private:
  void ClearPublishedState();

  DecodeDeviceMetadataView decode_view_;
  PrefillDeviceMetadataView prefill_view_;
  PackedPrefillDeviceMetadataView packed_prefill_view_;
  MetadataTransferStats stats_;

  DeviceBuffer decode_block_tables_buffer_;
  DeviceBuffer decode_block_table_indptr_buffer_;
  DeviceBuffer decode_query_positions_buffer_;
  DeviceBuffer decode_kv_seq_lens_buffer_;
  DeviceBuffer decode_sequence_ids_buffer_;
  DeviceBuffer decode_request_slots_buffer_;
  DeviceBuffer prefill_sequence_ids_buffer_;
  DeviceBuffer prefill_chunk_starts_buffer_;
  DeviceBuffer prefill_chunk_ends_buffer_;
  DeviceBuffer prefill_request_slots_buffer_;
  DeviceBuffer packed_prefill_group_indptr_buffer_;
  DeviceBuffer packed_prefill_packed_token_indptr_buffer_;
  DeviceBuffer packed_prefill_token_ids_buffer_;
  DeviceBuffer packed_prefill_token_positions_buffer_;
  DeviceBuffer packed_prefill_segment_request_slots_buffer_;
  DeviceBuffer packed_prefill_segment_sequence_ids_buffer_;
  DeviceBuffer packed_prefill_segment_chunk_starts_buffer_;
  DeviceBuffer packed_prefill_segment_chunk_ends_buffer_;
};

}  // namespace mytrue_vllm
