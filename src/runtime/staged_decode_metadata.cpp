#include "runtime/staged_decode_metadata.h"

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

#include <cuda_runtime.h>

#include "common/cuda_utils.h"

namespace mytrue_vllm {

namespace {

std::vector<std::int32_t> CopyDeviceArrayToHost(
    const std::int32_t* device_values,
    std::size_t value_count,
    cudaStream_t stream,
    const char* field_name) {
  if (value_count == 0) {
    return {};
  }
  if (device_values == nullptr) {
    throw std::runtime_error(std::string(field_name) + " device pointer is null");
  }

  std::vector<std::int32_t> host_values(value_count, 0);
  if (stream == nullptr) {
    MYTRUE_CUDA_CHECK(cudaMemcpy(
        host_values.data(),
        device_values,
        value_count * sizeof(std::int32_t),
        cudaMemcpyDeviceToHost));
  } else {
    MYTRUE_CUDA_CHECK(cudaMemcpyAsync(
        host_values.data(),
        device_values,
        value_count * sizeof(std::int32_t),
        cudaMemcpyDeviceToHost,
        stream));
  }
  return host_values;
}

void ValidateRequiredEntryPointers(const DecodeDeviceMetadataView& decode_view) {
  if (decode_view.block_table_indptr == nullptr) {
    throw std::runtime_error("block_table_indptr device pointer is null");
  }
  if (decode_view.query_positions == nullptr) {
    throw std::runtime_error("query_positions device pointer is null");
  }
  if (decode_view.kv_seq_lens == nullptr) {
    throw std::runtime_error("kv_seq_lens device pointer is null");
  }
  if (decode_view.sequence_ids == nullptr) {
    throw std::runtime_error("sequence_ids device pointer is null");
  }
  if (decode_view.request_slots == nullptr) {
    throw std::runtime_error("request_slots device pointer is null");
  }
}

}  // namespace

StagedDecodeExecutionMetadataBatch MaterializeStagedDecodeMetadata(
    const DecodeDeviceMetadataView& decode_view,
    std::int32_t decode_entry_count) {
  return MaterializeStagedDecodeMetadata(
      decode_view,
      decode_entry_count,
      nullptr);
}

StagedDecodeExecutionMetadataBatch MaterializeStagedDecodeMetadata(
    const DecodeDeviceMetadataView& decode_view,
    std::int32_t decode_entry_count,
    cudaStream_t stream) {
  if (decode_entry_count < 0) {
    throw std::runtime_error("decode entry count must be non-negative");
  }
  if (decode_entry_count == 0) {
    return {};
  }

  ValidateRequiredEntryPointers(decode_view);

  const std::size_t entry_count = static_cast<std::size_t>(decode_entry_count);
  const std::vector<std::int32_t> block_table_indptr = CopyDeviceArrayToHost(
      decode_view.block_table_indptr,
      entry_count + 1,
      stream,
      "block_table_indptr");
  if (stream != nullptr) {
    MYTRUE_CUDA_CHECK(cudaStreamSynchronize(stream));
  }
  if (block_table_indptr.size() != entry_count + 1) {
    throw std::runtime_error("decode block_table_indptr size must equal decode entries plus one");
  }
  if (block_table_indptr.front() != 0) {
    throw std::runtime_error("decode block_table_indptr must start at zero");
  }
  for (std::size_t idx = 1; idx < block_table_indptr.size(); ++idx) {
    if (block_table_indptr[idx - 1] > block_table_indptr[idx]) {
      throw std::runtime_error("decode block_table_indptr must be non-decreasing");
    }
  }

  const std::size_t block_table_value_count =
      static_cast<std::size_t>(block_table_indptr.back());
  const std::vector<std::int32_t> block_tables = CopyDeviceArrayToHost(
      decode_view.block_tables,
      block_table_value_count,
      stream,
      "block_tables");
  const std::vector<std::int32_t> query_positions = CopyDeviceArrayToHost(
      decode_view.query_positions,
      entry_count,
      stream,
      "query_positions");
  const std::vector<std::int32_t> kv_seq_lens = CopyDeviceArrayToHost(
      decode_view.kv_seq_lens,
      entry_count,
      stream,
      "kv_seq_lens");
  const std::vector<std::int32_t> sequence_ids = CopyDeviceArrayToHost(
      decode_view.sequence_ids,
      entry_count,
      stream,
      "sequence_ids");
  const std::vector<std::int32_t> request_slots = CopyDeviceArrayToHost(
      decode_view.request_slots,
      entry_count,
      stream,
      "request_slots");
  if (stream != nullptr) {
    MYTRUE_CUDA_CHECK(cudaStreamSynchronize(stream));
  }

  StagedDecodeExecutionMetadataBatch batch;
  batch.entries.reserve(entry_count);
  for (std::size_t idx = 0; idx < entry_count; ++idx) {
    const std::int32_t span_begin = block_table_indptr[idx];
    const std::int32_t span_end = block_table_indptr[idx + 1];
    if (span_begin < 0 || span_end < span_begin ||
        span_end > static_cast<std::int32_t>(block_tables.size())) {
      throw std::runtime_error("decode block table span is out of range");
    }
    if (span_begin == span_end) {
      throw std::runtime_error("decode block table span must not be empty");
    }
    if (kv_seq_lens[idx] <= 0) {
      throw std::runtime_error("decode attention metadata requires a positive kv seq len");
    }

    StagedDecodeExecutionMetadataEntry entry;
    entry.block_table.assign(
        block_tables.begin() + span_begin,
        block_tables.begin() + span_end);
    entry.query_position = query_positions[idx];
    entry.kv_seq_len = kv_seq_lens[idx];
    entry.sequence_id = sequence_ids[idx];
    entry.request_slot = request_slots[idx];
    batch.entries.push_back(std::move(entry));
  }

  return batch;
}

}  // namespace mytrue_vllm
