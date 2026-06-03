#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <stdexcept>
#include <vector>

#include "memory/paged_kv_cache.h"
#include "runtime/batch_metadata.h"

namespace mytrue_vllm {

struct DecodeAttentionMetadata {
  const std::int32_t* block_table = nullptr;
  std::int32_t num_blocks = 0;
  std::int32_t query_position = -1;
  std::int32_t kv_seq_len = 0;
};

struct OwnedDecodeAttentionMetadata {
  std::vector<std::int32_t> block_table_storage;
  std::int32_t query_position = -1;
  std::int32_t kv_seq_len = 0;

  DecodeAttentionMetadata view() const {
    DecodeAttentionMetadata metadata;
    metadata.block_table = block_table_storage.data();
    metadata.num_blocks = static_cast<std::int32_t>(block_table_storage.size());
    metadata.query_position = query_position;
    metadata.kv_seq_len = kv_seq_len;
    return metadata;
  }
};

struct PackedPrefillAttentionMetadata {
  const std::int32_t* query_segment_ids = nullptr;
  const std::int32_t* query_positions = nullptr;
  const std::int32_t* segment_block_tables = nullptr;
  const std::int32_t* segment_block_table_indptr = nullptr;
  std::int32_t packed_token_count = 0;
  std::int32_t num_segments = 0;
};

enum class PackedPrefillCudaKernelMode {
  kBaseline,
  kAuto,
  kSpecialized,
};

inline const char* PackedPrefillCudaKernelModeName(
    PackedPrefillCudaKernelMode mode) {
  switch (mode) {
    case PackedPrefillCudaKernelMode::kBaseline:
      return "baseline";
    case PackedPrefillCudaKernelMode::kAuto:
      return "auto";
    case PackedPrefillCudaKernelMode::kSpecialized:
      return "specialized";
  }
  return "unknown";
}

enum class PackedPrefillCudaKernelVariant {
  kNotApplicable,
  kBaseline,
  kSpecialized,
  kBaselineFallback,
};

inline const char* PackedPrefillCudaKernelVariantName(
    PackedPrefillCudaKernelVariant variant) {
  switch (variant) {
    case PackedPrefillCudaKernelVariant::kNotApplicable:
      return "not_applicable";
    case PackedPrefillCudaKernelVariant::kBaseline:
      return "baseline";
    case PackedPrefillCudaKernelVariant::kSpecialized:
      return "specialized";
    case PackedPrefillCudaKernelVariant::kBaselineFallback:
      return "baseline_fallback";
  }
  return "unknown";
}

struct PackedPrefillDeviceTransferStats {
  bool device_path_enabled = false;
  bool kv_cache_device_mirror_used = false;
  std::size_t h2d_bytes = 0;
  std::size_t d2h_bytes = 0;
  bool bytes_are_lower_bounds = false;
  PackedPrefillCudaKernelVariant packed_attention_cuda_kernel_variant =
      PackedPrefillCudaKernelVariant::kNotApplicable;
  std::string packed_attention_cuda_kernel_fallback_reason;
};

struct OwnedPackedPrefillAttentionMetadata {
  std::vector<std::int32_t> query_segment_ids;
  std::vector<std::int32_t> query_positions;
  std::vector<std::int32_t> segment_block_tables;
  std::vector<std::int32_t> segment_block_table_indptr;

  PackedPrefillAttentionMetadata view() const {
    PackedPrefillAttentionMetadata metadata;
    metadata.query_segment_ids = query_segment_ids.data();
    metadata.query_positions = query_positions.data();
    metadata.segment_block_tables = segment_block_tables.data();
    metadata.segment_block_table_indptr = segment_block_table_indptr.data();
    metadata.packed_token_count = static_cast<std::int32_t>(query_segment_ids.size());
    metadata.num_segments = segment_block_table_indptr.empty()
        ? 0
        : static_cast<std::int32_t>(segment_block_table_indptr.size()) - 1;
    return metadata;
  }
};

inline DecodeAttentionMetadata MakeDecodeAttentionMetadata(
    const BatchMetadata& batch_metadata,
    std::size_t decode_entry_idx) {
  const auto& decode_entries = batch_metadata.decode_entries();
  if (decode_entry_idx >= decode_entries.size()) {
    throw std::runtime_error("decode metadata index is out of range");
  }

  const auto& entry = decode_entries[decode_entry_idx];
  DecodeAttentionMetadata metadata;
  metadata.block_table =
      batch_metadata.block_tables().data() + entry.block_table_begin;
  metadata.num_blocks = entry.block_table_end - entry.block_table_begin;
  metadata.query_position = entry.query_position;
  metadata.kv_seq_len = entry.kv_seq_len;
  return metadata;
}

inline OwnedDecodeAttentionMetadata BuildOwnedDecodeAttentionMetadata(
    const PagedKVCache& kv_cache,
    std::int32_t sequence_id,
    std::int32_t query_position,
    std::int32_t kv_seq_len) {
  if (kv_seq_len <= 0) {
    throw std::runtime_error("decode attention metadata requires a positive kv seq len");
  }

  OwnedDecodeAttentionMetadata metadata;
  metadata.query_position = query_position;
  metadata.kv_seq_len = kv_seq_len;
  if (sequence_id >= 0) {
    metadata.block_table_storage = kv_cache.SequencePhysicalBlocks(sequence_id);
    return metadata;
  }

  metadata.block_table_storage.reserve(static_cast<std::size_t>(kv_cache.logical_block_count()));
  for (std::int32_t logical_block_idx = 0;
       logical_block_idx < kv_cache.logical_block_count();
       ++logical_block_idx) {
    metadata.block_table_storage.push_back(
        kv_cache.physical_block_for_logical_block(logical_block_idx));
  }
  return metadata;
}

inline OwnedDecodeAttentionMetadata BuildOwnedDecodeAttentionMetadataFromBlockTable(
    const std::vector<std::int32_t>& block_table,
    std::int32_t query_position,
    std::int32_t kv_seq_len) {
  if (block_table.empty()) {
    throw std::runtime_error("decode attention block table must not be empty");
  }
  if (kv_seq_len <= 0) {
    throw std::runtime_error("decode attention metadata requires a positive kv seq len");
  }

  OwnedDecodeAttentionMetadata metadata;
  metadata.block_table_storage = block_table;
  metadata.query_position = query_position;
  metadata.kv_seq_len = kv_seq_len;
  return metadata;
}

}  // namespace mytrue_vllm
