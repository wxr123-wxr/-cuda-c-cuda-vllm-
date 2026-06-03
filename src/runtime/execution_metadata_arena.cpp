#include "runtime/execution_metadata_arena.h"

#include <cstdint>
#include <vector>

namespace mytrue_vllm {

namespace {

const std::int32_t* StageVector(
    const std::vector<std::int32_t>& host_values,
    DeviceBuffer& buffer,
    MetadataTransferStats& stats,
    cudaStream_t stream) {
  if (host_values.empty()) {
    return nullptr;
  }

  const std::size_t bytes = host_values.size() * sizeof(std::int32_t);
  const std::size_t previous_capacity = buffer.size_bytes();
  buffer.ReserveBytes(bytes);
  if (buffer.size_bytes() > previous_capacity) {
    stats.device_buffer_resized = true;
  }
  buffer.CopyFromHostAsync(host_values.data(), bytes, stream);

  stats.metadata_bytes += bytes;
  ++stats.metadata_copy_count;
  return static_cast<const std::int32_t*>(buffer.data());
}

}  // namespace

const MetadataTransferStats& ExecutionMetadataArena::Stage(
    const BatchExecutionContext& context,
    cudaStream_t stream) {
  ClearPublishedState();
  context.Validate();

  DecodeDeviceMetadataView decode_view;
  PrefillDeviceMetadataView prefill_view;
  PackedPrefillDeviceMetadataView packed_prefill_view;
  MetadataTransferStats stats;

  decode_view.block_tables = StageVector(
      context.decode_host.block_tables,
      decode_block_tables_buffer_,
      stats,
      stream);
  decode_view.block_table_indptr = StageVector(
      context.decode_host.block_table_indptr,
      decode_block_table_indptr_buffer_,
      stats,
      stream);
  decode_view.query_positions = StageVector(
      context.decode_host.query_positions,
      decode_query_positions_buffer_,
      stats,
      stream);
  decode_view.kv_seq_lens = StageVector(
      context.decode_host.kv_seq_lens,
      decode_kv_seq_lens_buffer_,
      stats,
      stream);
  decode_view.sequence_ids = StageVector(
      context.decode_host.sequence_ids,
      decode_sequence_ids_buffer_,
      stats,
      stream);
  decode_view.request_slots = StageVector(
      context.decode_host.request_slots,
      decode_request_slots_buffer_,
      stats,
      stream);

  prefill_view.sequence_ids = StageVector(
      context.prefill_host.sequence_ids,
      prefill_sequence_ids_buffer_,
      stats,
      stream);
  prefill_view.chunk_starts = StageVector(
      context.prefill_host.chunk_starts,
      prefill_chunk_starts_buffer_,
      stats,
      stream);
  prefill_view.chunk_ends = StageVector(
      context.prefill_host.chunk_ends,
      prefill_chunk_ends_buffer_,
      stats,
      stream);
  prefill_view.request_slots = StageVector(
      context.prefill_host.request_slots,
      prefill_request_slots_buffer_,
      stats,
      stream);

  packed_prefill_view.group_indptr = StageVector(
      context.packed_prefill_host.group_indptr,
      packed_prefill_group_indptr_buffer_,
      stats,
      stream);
  packed_prefill_view.packed_token_indptr = StageVector(
      context.packed_prefill_host.packed_token_indptr,
      packed_prefill_packed_token_indptr_buffer_,
      stats,
      stream);
  packed_prefill_view.token_ids = StageVector(
      context.packed_prefill_host.token_ids,
      packed_prefill_token_ids_buffer_,
      stats,
      stream);
  packed_prefill_view.token_positions = StageVector(
      context.packed_prefill_host.token_positions,
      packed_prefill_token_positions_buffer_,
      stats,
      stream);
  packed_prefill_view.segment_request_slots = StageVector(
      context.packed_prefill_host.segment_request_slots,
      packed_prefill_segment_request_slots_buffer_,
      stats,
      stream);
  packed_prefill_view.segment_sequence_ids = StageVector(
      context.packed_prefill_host.segment_sequence_ids,
      packed_prefill_segment_sequence_ids_buffer_,
      stats,
      stream);
  packed_prefill_view.segment_chunk_starts = StageVector(
      context.packed_prefill_host.segment_chunk_starts,
      packed_prefill_segment_chunk_starts_buffer_,
      stats,
      stream);
  packed_prefill_view.segment_chunk_ends = StageVector(
      context.packed_prefill_host.segment_chunk_ends,
      packed_prefill_segment_chunk_ends_buffer_,
      stats,
      stream);
  packed_prefill_view.packed_group_count =
      static_cast<std::int32_t>(context.packed_prefill_groups.size());
  packed_prefill_view.packed_token_count =
      static_cast<std::int32_t>(context.packed_prefill_host.token_ids.size());
  packed_prefill_view.packed_segment_count =
      static_cast<std::int32_t>(context.packed_prefill_host.segment_request_slots.size());

  decode_view_ = decode_view;
  prefill_view_ = prefill_view;
  packed_prefill_view_ = packed_prefill_view;
  stats_ = stats;
  return stats_;
}

const MetadataTransferStats& ExecutionMetadataArena::Stage(
    const SingleFullPrefillExecutionContext& context,
    cudaStream_t stream) {
  ClearPublishedState();
  context.Validate();

  PrefillDeviceMetadataView prefill_view;
  MetadataTransferStats stats;

  prefill_view.sequence_ids = StageVector(
      context.prefill_host.sequence_ids,
      prefill_sequence_ids_buffer_,
      stats,
      stream);
  prefill_view.chunk_starts = StageVector(
      context.prefill_host.chunk_starts,
      prefill_chunk_starts_buffer_,
      stats,
      stream);
  prefill_view.chunk_ends = StageVector(
      context.prefill_host.chunk_ends,
      prefill_chunk_ends_buffer_,
      stats,
      stream);
  prefill_view.request_slots = StageVector(
      context.prefill_host.request_slots,
      prefill_request_slots_buffer_,
      stats,
      stream);

  prefill_view_ = prefill_view;
  stats_ = stats;
  return stats_;
}

void ExecutionMetadataArena::ClearPublishedState() {
  decode_view_ = {};
  prefill_view_ = {};
  packed_prefill_view_ = {};
  stats_ = {};
}

const DecodeDeviceMetadataView& ExecutionMetadataArena::decode_view() const {
  return decode_view_;
}

const PrefillDeviceMetadataView& ExecutionMetadataArena::prefill_view() const {
  return prefill_view_;
}

const PackedPrefillDeviceMetadataView& ExecutionMetadataArena::packed_prefill_view() const {
  return packed_prefill_view_;
}

const MetadataTransferStats& ExecutionMetadataArena::stats() const {
  return stats_;
}

const DeviceBuffer& ExecutionMetadataArena::decode_block_tables_buffer() const {
  return decode_block_tables_buffer_;
}

}  // namespace mytrue_vllm
