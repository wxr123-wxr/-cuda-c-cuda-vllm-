#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include <cuda_runtime.h>

#include "memory/continuous_kv_cache.h"
#include "memory/kv_cache_backend.h"
#include "memory/paged_kv_cache.h"
#include "model/causal_lm_model.h"
#include "runtime/attention_metadata.h"
#include "runtime/device_buffer.h"
#include "runtime/execution_metadata_arena.h"
#include "runtime/full_prefill_execution_context.h"

namespace mytrue_vllm {

enum class PackedPrefillExecutionMode : std::int32_t {
  kSerialChunkReuse = 0,
  kGroupPrefillMath = 1,
  // This selects the high-level device-backed execution path only. The actual
  // packed attention kernel result is reported in device_transfer telemetry.
  kGroupCudaBaseline = 2,
};

inline const char* PackedPrefillExecutionModeName(PackedPrefillExecutionMode mode) {
  switch (mode) {
    case PackedPrefillExecutionMode::kSerialChunkReuse:
      return "serial_chunk_reuse";
    case PackedPrefillExecutionMode::kGroupPrefillMath:
      return "group_prefill_math";
    case PackedPrefillExecutionMode::kGroupCudaBaseline:
      return "group_cuda_baseline";
  }
  return "unknown";
}

struct FullPrefillExecutionTrace {
  bool used_staged_prefill_metadata = false;
  MetadataTransferStats metadata_transfer;
  std::int32_t staged_entry_count = 0;
  std::int32_t request_slot = -1;
  std::int32_t sequence_id = -1;
  std::int32_t chunk_start = 0;
  std::int32_t chunk_end = 0;
};

struct PackedPrefillSegmentExecutionInput {
  std::int32_t request_slot = -1;
  std::int32_t sequence_id = -1;
  std::int32_t chunk_start = 0;
  std::int32_t chunk_end = 0;
};

struct PackedPrefillGroupExecutionInput {
  std::vector<PackedPrefillSegmentExecutionInput> segments;
  std::vector<std::int32_t> token_ids;
  std::vector<std::int32_t> token_positions;
};

struct PackedPrefillSegmentExecutionOutput {
  std::int32_t request_slot = -1;
  std::int32_t sequence_id = -1;
  std::int32_t chunk_start = 0;
  std::int32_t chunk_end = 0;
  ModelStepOutput model_output;
};

struct PackedPrefillGroupExecutionOutput {
  std::vector<PackedPrefillSegmentExecutionOutput> segment_outputs;
  std::int32_t executed_token_count = 0;
  PackedPrefillExecutionMode execution_mode =
      PackedPrefillExecutionMode::kGroupPrefillMath;
  PackedPrefillDeviceTransferStats device_transfer;
};

class ModelRunner {
 public:
  ModelRunner();
  ~ModelRunner();
  ModelRunner(const ModelRunner&) = delete;
  ModelRunner& operator=(const ModelRunner&) = delete;
  ModelRunner(ModelRunner&&) = delete;
  ModelRunner& operator=(ModelRunner&&) = delete;

  void Load(const std::string& model_dir);
  void Prepare(
      std::int32_t max_seq_len,
      KVCacheBackendType backend_type = KVCacheBackendType::kPaged);
  std::int32_t CreateSequence();
  void ReleaseSequence(std::int32_t sequence_id);
  ModelStepOutput RunPrefill(
      const std::vector<std::int32_t>& prompt_token_ids,
      cudaStream_t compute_stream,
      std::int32_t sequence_id = -1);
  ModelStepOutput RunPrefill(
      const std::vector<std::int32_t>& prompt_token_ids,
      std::int32_t sequence_id = -1);
  ModelStepOutput RunPrefillChunk(
      const std::vector<std::int32_t>& prompt_token_ids,
      std::int32_t start,
      std::int32_t end,
      cudaStream_t compute_stream,
      std::int32_t sequence_id = -1);
  ModelStepOutput RunPrefillChunk(
      const std::vector<std::int32_t>& prompt_token_ids,
      std::int32_t start,
      std::int32_t end,
      std::int32_t sequence_id = -1);
  std::vector<ModelStepOutput> RunPrefillGraphBatch(
      const PrefillGraphBatchHostInput& host_input,
      cudaStream_t compute_stream);
  PackedPrefillGroupExecutionOutput RunPackedPrefillGroup(
      const PackedPrefillGroupExecutionInput& group_input,
      cudaStream_t compute_stream);
  PackedPrefillGroupExecutionOutput RunPackedPrefillGroup(
      const PackedPrefillGroupExecutionInput& group_input);
  void SetPackedPrefillExecutionMode(PackedPrefillExecutionMode mode);
  void SetPackedPrefillCudaKernelMode(PackedPrefillCudaKernelMode mode);
  PackedPrefillExecutionMode packed_prefill_execution_mode() const {
    return packed_prefill_execution_mode_;
  }
  PackedPrefillCudaKernelMode packed_prefill_cuda_kernel_mode() const {
    return packed_prefill_cuda_kernel_mode_;
  }
  KVCacheBackendType backend_type() const {
    return current_backend_type_;
  }
  ModelStepOutput RunDecodeStep(
      std::int32_t token_id,
      std::int32_t position,
      const DecodeAttentionMetadata& attention_metadata,
      cudaStream_t compute_stream,
      std::int32_t sequence_id = -1);
  ModelStepOutput RunDecodeStep(
      std::int32_t token_id,
      std::int32_t position,
      const DecodeAttentionMetadata& attention_metadata,
      std::int32_t sequence_id = -1);
  ModelStepOutput RunDecodeStep(
      std::int32_t token_id,
      std::int32_t position,
      std::int32_t sequence_id = -1);
  std::vector<ModelStepOutput> RunDecodeGraphBatch(
      const DecodeGraphBatchHostInput& host_input,
      cudaStream_t compute_stream);
  PredictedAppendResult PredictAppendTokenSlot(std::int32_t sequence_id);
  std::int32_t paged_block_tokens() const;
  void RestorePagedSequenceState(
      std::int32_t sequence_id,
      std::int32_t seq_len,
      const std::vector<std::int32_t>& logical_to_physical_block);
  std::vector<std::int32_t> SequencePhysicalBlocks(std::int32_t sequence_id);
  std::vector<std::int32_t> PhysicalBlocksForTokenRange(
      std::int32_t sequence_id,
      std::int32_t start,
      std::int32_t end);
  PagedKVRuntimeStats PagedRuntimeStats() const;
  DecodeGraphEntryResult RunDecodeGraphEntryForTest(
      const DecodeGraphBatchHostInput& host_input,
      std::int32_t entry_idx);

  const ModelConfig& config() const { return GetModel().config(); }
  const FullPrefillExecutionTrace& last_full_prefill_trace() const {
    return last_full_prefill_trace_;
  }

 private:
  CausalLMModel& GetModel();
  const CausalLMModel& GetModel() const;
  KVCacheBackend& GetKVCacheBackend();
  const KVCacheBackend& GetKVCacheBackend() const;
  void ResetFullPrefillTrace();
  void RecoverOwnedPrefillFailureNoThrow() noexcept;
  ModelStepOutput RunPrefillDirect(
      const std::vector<std::int32_t>& prompt_token_ids,
      cudaStream_t compute_stream,
      std::int32_t sequence_id);
  ModelStepOutput RunPrefillChunkDirect(
      const std::vector<std::int32_t>& prompt_token_ids,
      std::int32_t start,
      std::int32_t end,
      cudaStream_t compute_stream,
      std::int32_t sequence_id);
  struct DecodeGraphTestBuffers {
    DecodeGraphBatchLayout layout;
    DecodeGraphBatchDeviceView device_view;
    DecodeGraphEntryResultView result_view;
    std::vector<std::int32_t> logical_block_counts_host;
    DeviceBuffer token_ids;
    DeviceBuffer positions;
    DeviceBuffer sequence_ids;
    DeviceBuffer kv_seq_lens;
    DeviceBuffer logical_block_counts;
    DeviceBuffer block_tables;
    DeviceBuffer argmax_token_ids;
    DeviceBuffer result_kv_cache_seq_lens;
    DeviceBuffer result_kv_cache_logical_block_counts;
  };
  void EnsureDecodeGraphTestBuffersCapacity(const DecodeGraphBatchHostInput& host_input);
  void StageDecodeGraphHostInput(
      const DecodeGraphBatchHostInput& host_input,
      DecodeGraphTestBuffers& buffers);
  DecodeGraphEntryResult ReadBackDecodeGraphEntryResult(
      const DecodeGraphBatchHostInput& host_input,
      const DecodeGraphTestBuffers& buffers,
      std::int32_t entry_idx);

  std::unique_ptr<CausalLMModel> model_;
  std::unique_ptr<KVCacheBackend> kv_cache_;
  ExecutionMetadataArena metadata_arena_;
  cudaStream_t metadata_stream_ = nullptr;
  cudaStream_t compute_stream_ = nullptr;
  cudaEvent_t metadata_ready_event_ = nullptr;
  PackedPrefillExecutionMode packed_prefill_execution_mode_ =
      PackedPrefillExecutionMode::kGroupPrefillMath;
  PackedPrefillCudaKernelMode packed_prefill_cuda_kernel_mode_ =
      PackedPrefillCudaKernelMode::kBaseline;
  KVCacheBackendType current_backend_type_ = KVCacheBackendType::kPaged;
  FullPrefillExecutionTrace last_full_prefill_trace_;
  DecodeGraphTestBuffers decode_graph_test_buffers_;
};

}  // namespace mytrue_vllm
