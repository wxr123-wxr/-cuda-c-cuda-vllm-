#include "runtime/staged_prefill_metadata.h"

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <utility>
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

void ValidateRequiredEntryPointers(const PrefillDeviceMetadataView& prefill_view) {
  if (prefill_view.sequence_ids == nullptr) {
    throw std::runtime_error("sequence_ids device pointer is null");
  }
  if (prefill_view.chunk_starts == nullptr) {
    throw std::runtime_error("chunk_starts device pointer is null");
  }
  if (prefill_view.chunk_ends == nullptr) {
    throw std::runtime_error("chunk_ends device pointer is null");
  }
  if (prefill_view.request_slots == nullptr) {
    throw std::runtime_error("request_slots device pointer is null");
  }
}

void ValidateRequiredPackedPointers(
    const PackedPrefillDeviceMetadataView& packed_prefill_view) {
  if (packed_prefill_view.group_indptr == nullptr) {
    throw std::runtime_error("packed prefill group_indptr device pointer is null");
  }
  if (packed_prefill_view.packed_token_indptr == nullptr) {
    throw std::runtime_error("packed prefill packed_token_indptr device pointer is null");
  }
  if (packed_prefill_view.token_ids == nullptr) {
    throw std::runtime_error("packed prefill token_ids device pointer is null");
  }
  if (packed_prefill_view.token_positions == nullptr) {
    throw std::runtime_error("packed prefill token_positions device pointer is null");
  }
  if (packed_prefill_view.segment_request_slots == nullptr) {
    throw std::runtime_error(
        "packed prefill segment_request_slots device pointer is null");
  }
  if (packed_prefill_view.segment_sequence_ids == nullptr) {
    throw std::runtime_error(
        "packed prefill segment_sequence_ids device pointer is null");
  }
  if (packed_prefill_view.segment_chunk_starts == nullptr) {
    throw std::runtime_error(
        "packed prefill segment_chunk_starts device pointer is null");
  }
  if (packed_prefill_view.segment_chunk_ends == nullptr) {
    throw std::runtime_error(
        "packed prefill segment_chunk_ends device pointer is null");
  }
}

StagedPrefillExecutionMetadataBatch MaterializePrefillEntries(
    const PrefillDeviceMetadataView& prefill_view,
    std::int32_t prefill_entry_count,
    cudaStream_t stream) {
  if (prefill_entry_count < 0) {
    throw std::runtime_error("prefill entry count must be non-negative");
  }

  StagedPrefillExecutionMetadataBatch batch;
  if (prefill_entry_count == 0) {
    return batch;
  }

  ValidateRequiredEntryPointers(prefill_view);

  const std::size_t entry_count = static_cast<std::size_t>(prefill_entry_count);
  const std::vector<std::int32_t> sequence_ids = CopyDeviceArrayToHost(
      prefill_view.sequence_ids,
      entry_count,
      stream,
      "sequence_ids");
  const std::vector<std::int32_t> chunk_starts = CopyDeviceArrayToHost(
      prefill_view.chunk_starts,
      entry_count,
      stream,
      "chunk_starts");
  const std::vector<std::int32_t> chunk_ends = CopyDeviceArrayToHost(
      prefill_view.chunk_ends,
      entry_count,
      stream,
      "chunk_ends");
  const std::vector<std::int32_t> request_slots = CopyDeviceArrayToHost(
      prefill_view.request_slots,
      entry_count,
      stream,
      "request_slots");
  if (stream != nullptr) {
    MYTRUE_CUDA_CHECK(cudaStreamSynchronize(stream));
  }

  batch.entries.reserve(entry_count);
  for (std::size_t idx = 0; idx < entry_count; ++idx) {
    if (chunk_starts[idx] < 0 || chunk_ends[idx] <= chunk_starts[idx]) {
      throw std::runtime_error("prefill chunk span must be positive and non-empty");
    }

    StagedPrefillExecutionMetadataEntry entry;
    entry.sequence_id = sequence_ids[idx];
    entry.chunk_start = chunk_starts[idx];
    entry.chunk_end = chunk_ends[idx];
    entry.request_slot = request_slots[idx];
    batch.entries.push_back(entry);
  }

  return batch;
}

void MaterializePackedGroups(
    StagedPrefillExecutionMetadataBatch& batch,
    const PackedPrefillDeviceMetadataView& packed_prefill_view,
    std::int32_t packed_group_count,
    cudaStream_t stream) {
  if (packed_group_count < 0) {
    throw std::runtime_error("packed group count must be non-negative");
  }
  if (packed_group_count == 0) {
    return;
  }
  if (packed_prefill_view.packed_group_count != packed_group_count) {
    throw std::runtime_error("packed group count does not match staged packed prefill view");
  }
  if (packed_prefill_view.packed_token_count < 0 ||
      packed_prefill_view.packed_segment_count < 0) {
    throw std::runtime_error("packed prefill view counts must be non-negative");
  }

  ValidateRequiredPackedPointers(packed_prefill_view);

  const std::size_t group_count = static_cast<std::size_t>(packed_group_count);
  const std::size_t token_count =
      static_cast<std::size_t>(packed_prefill_view.packed_token_count);
  const std::size_t segment_count =
      static_cast<std::size_t>(packed_prefill_view.packed_segment_count);
  if (segment_count > batch.entries.size()) {
    throw std::runtime_error(
        "packed prefill segment count must not exceed staged prefill entry count");
  }
  const std::vector<std::int32_t> group_indptr = CopyDeviceArrayToHost(
      packed_prefill_view.group_indptr,
      group_count + 1,
      stream,
      "packed prefill group_indptr");
  const std::vector<std::int32_t> packed_token_indptr = CopyDeviceArrayToHost(
      packed_prefill_view.packed_token_indptr,
      group_count + 1,
      stream,
      "packed prefill packed_token_indptr");
  const std::vector<std::int32_t> token_ids = CopyDeviceArrayToHost(
      packed_prefill_view.token_ids,
      token_count,
      stream,
      "packed prefill token_ids");
  const std::vector<std::int32_t> token_positions = CopyDeviceArrayToHost(
      packed_prefill_view.token_positions,
      token_count,
      stream,
      "packed prefill token_positions");
  const std::vector<std::int32_t> segment_request_slots = CopyDeviceArrayToHost(
      packed_prefill_view.segment_request_slots,
      segment_count,
      stream,
      "packed prefill segment_request_slots");
  const std::vector<std::int32_t> segment_sequence_ids = CopyDeviceArrayToHost(
      packed_prefill_view.segment_sequence_ids,
      segment_count,
      stream,
      "packed prefill segment_sequence_ids");
  const std::vector<std::int32_t> segment_chunk_starts = CopyDeviceArrayToHost(
      packed_prefill_view.segment_chunk_starts,
      segment_count,
      stream,
      "packed prefill segment_chunk_starts");
  const std::vector<std::int32_t> segment_chunk_ends = CopyDeviceArrayToHost(
      packed_prefill_view.segment_chunk_ends,
      segment_count,
      stream,
      "packed prefill segment_chunk_ends");
  if (stream != nullptr) {
    MYTRUE_CUDA_CHECK(cudaStreamSynchronize(stream));
  }

  if (group_indptr.front() != 0 || packed_token_indptr.front() != 0) {
    throw std::runtime_error("packed prefill indptr arrays must start at zero");
  }
  if (group_indptr.back() != static_cast<std::int32_t>(segment_count)) {
    throw std::runtime_error(
        "packed prefill group_indptr must terminate at packed segment count");
  }
  if (packed_token_indptr.back() != static_cast<std::int32_t>(token_count)) {
    throw std::runtime_error(
        "packed prefill packed_token_indptr must terminate at packed token count");
  }
  for (std::size_t idx = 1; idx < group_indptr.size(); ++idx) {
    if (group_indptr[idx - 1] > group_indptr[idx]) {
      throw std::runtime_error("packed prefill group_indptr must be non-decreasing");
    }
    if (packed_token_indptr[idx - 1] > packed_token_indptr[idx]) {
      throw std::runtime_error(
          "packed prefill packed_token_indptr must be non-decreasing");
    }
  }

  batch.packed_groups.reserve(group_count);
  for (std::size_t group_idx = 0; group_idx < group_count; ++group_idx) {
    const std::size_t segment_begin = static_cast<std::size_t>(group_indptr[group_idx]);
    const std::size_t segment_end = static_cast<std::size_t>(group_indptr[group_idx + 1]);
    const std::size_t token_begin =
        static_cast<std::size_t>(packed_token_indptr[group_idx]);
    const std::size_t token_end =
        static_cast<std::size_t>(packed_token_indptr[group_idx + 1]);
    if (segment_begin > segment_end || segment_end > segment_count) {
      throw std::runtime_error("packed prefill group segment span is out of bounds");
    }
    if (token_begin > token_end || token_end > token_count) {
      throw std::runtime_error("packed prefill group token span is out of bounds");
    }

    std::int32_t covered_chunk_tokens = 0;
    StagedPackedPrefillGroup group;
    group.token_ids.insert(
        group.token_ids.end(),
        token_ids.begin() + static_cast<std::ptrdiff_t>(token_begin),
        token_ids.begin() + static_cast<std::ptrdiff_t>(token_end));
    group.token_positions.insert(
        group.token_positions.end(),
        token_positions.begin() + static_cast<std::ptrdiff_t>(token_begin),
        token_positions.begin() + static_cast<std::ptrdiff_t>(token_end));
    group.request_slots.insert(
        group.request_slots.end(),
        segment_request_slots.begin() + static_cast<std::ptrdiff_t>(segment_begin),
        segment_request_slots.begin() + static_cast<std::ptrdiff_t>(segment_end));
    group.sequence_ids.insert(
        group.sequence_ids.end(),
        segment_sequence_ids.begin() + static_cast<std::ptrdiff_t>(segment_begin),
        segment_sequence_ids.begin() + static_cast<std::ptrdiff_t>(segment_end));
    group.chunk_starts.insert(
        group.chunk_starts.end(),
        segment_chunk_starts.begin() + static_cast<std::ptrdiff_t>(segment_begin),
        segment_chunk_starts.begin() + static_cast<std::ptrdiff_t>(segment_end));
    group.chunk_ends.insert(
        group.chunk_ends.end(),
        segment_chunk_ends.begin() + static_cast<std::ptrdiff_t>(segment_begin),
        segment_chunk_ends.begin() + static_cast<std::ptrdiff_t>(segment_end));

    for (std::size_t segment_idx = segment_begin; segment_idx < segment_end; ++segment_idx) {
      const StagedPrefillExecutionMetadataEntry& staged_entry = batch.entries[segment_idx];
      if (segment_request_slots[segment_idx] != staged_entry.request_slot ||
          segment_sequence_ids[segment_idx] != staged_entry.sequence_id ||
          segment_chunk_starts[segment_idx] != staged_entry.chunk_start ||
          segment_chunk_ends[segment_idx] != staged_entry.chunk_end) {
        throw std::runtime_error(
            "packed prefill segment metadata must match the staged prefill entry prefix");
      }
      if (segment_chunk_starts[segment_idx] < 0 ||
          segment_chunk_ends[segment_idx] <= segment_chunk_starts[segment_idx]) {
        throw std::runtime_error(
            "packed prefill segment chunk span must be positive and non-empty");
      }
      covered_chunk_tokens +=
          segment_chunk_ends[segment_idx] - segment_chunk_starts[segment_idx];
    }
    if (covered_chunk_tokens != static_cast<std::int32_t>(token_end - token_begin)) {
      throw std::runtime_error(
          "packed prefill group token span must match covered segment tokens");
    }

    batch.packed_groups.push_back(std::move(group));
  }
}

}  // namespace

StagedPrefillExecutionMetadataBatch MaterializeStagedPrefillMetadata(
    const PrefillDeviceMetadataView& prefill_view,
    std::int32_t prefill_entry_count) {
  return MaterializeStagedPrefillMetadata(
      prefill_view,
      prefill_entry_count,
      nullptr);
}

StagedPrefillExecutionMetadataBatch MaterializeStagedPrefillMetadata(
    const PrefillDeviceMetadataView& prefill_view,
    std::int32_t prefill_entry_count,
    cudaStream_t stream) {
  StagedPrefillExecutionMetadataBatch batch = MaterializePrefillEntries(
      prefill_view,
      prefill_entry_count,
      stream);
  if (stream != nullptr) {
    MYTRUE_CUDA_CHECK(cudaStreamSynchronize(stream));
  }
  return batch;
}

StagedPrefillExecutionMetadataBatch MaterializeStagedPrefillMetadata(
    const PrefillDeviceMetadataView& prefill_view,
    std::int32_t prefill_entry_count,
    const PackedPrefillDeviceMetadataView& packed_prefill_view,
    std::int32_t packed_group_count) {
  return MaterializeStagedPrefillMetadata(
      prefill_view,
      prefill_entry_count,
      packed_prefill_view,
      packed_group_count,
      nullptr);
}

StagedPrefillExecutionMetadataBatch MaterializeStagedPrefillMetadata(
    const PrefillDeviceMetadataView& prefill_view,
    std::int32_t prefill_entry_count,
    const PackedPrefillDeviceMetadataView& packed_prefill_view,
    std::int32_t packed_group_count,
    cudaStream_t stream) {
  StagedPrefillExecutionMetadataBatch batch = MaterializePrefillEntries(
      prefill_view,
      prefill_entry_count,
      stream);
  MaterializePackedGroups(
      batch,
      packed_prefill_view,
      packed_group_count,
      stream);
  if (stream != nullptr) {
    MYTRUE_CUDA_CHECK(cudaStreamSynchronize(stream));
  }
  return batch;
}

}  // namespace mytrue_vllm
