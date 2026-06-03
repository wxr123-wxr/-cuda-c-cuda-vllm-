#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include <cuda_runtime.h>

#include "memory/paged_kv_cache.h"
#include "runtime/batch_execution_context.h"
#include "runtime/cuda_graph_runner.h"
#include "runtime/execution_metadata_arena.h"
#include "runtime/model_runner.h"
#include "runtime/prefill_cuda_graph_runner.h"
#include "runtime/staged_prefill_metadata.h"

namespace mytrue_vllm {

struct DecodeExecutionOutput {
  std::string request_id;
  std::int32_t request_slot = -1;
  std::int32_t sequence_id = -1;
  bool reservation_added_block = false;
  ModelStepOutput model_output;
};

struct PrefillExecutionOutput {
  std::string request_id;
  std::int32_t request_slot = -1;
  std::int32_t sequence_id = -1;
  std::int32_t chunk_start = 0;
  std::int32_t chunk_end = 0;
  PrefillExecutionMode prefill_mode = PrefillExecutionMode::kChunked;
  std::vector<std::int32_t> physical_blocks;
  ModelStepOutput model_output;
};

struct IterationExecutionResult {
  BatchKind batch_kind = BatchKind::kEmpty;
  MetadataTransferStats metadata_transfer;
  bool used_packed_prefill_execution = false;
  std::int32_t packed_prefill_group_execution_count = 0;
  PackedPrefillExecutionMode packed_prefill_execution_mode =
      PackedPrefillExecutionMode::kGroupPrefillMath;
  bool packed_prefill_device_path_enabled = false;
  bool kv_cache_device_mirror_used = false;
  std::size_t device_bytes_h2d = 0;
  std::size_t device_bytes_d2h = 0;
  bool device_transfer_bytes_are_lower_bounds = false;
  PackedPrefillCudaKernelVariant packed_prefill_cuda_kernel_variant =
      PackedPrefillCudaKernelVariant::kNotApplicable;
  std::string packed_prefill_cuda_kernel_fallback_reason;
  DecodeCudaGraphTelemetry decode_cuda_graph;
  PrefillCudaGraphTelemetry prefill_cuda_graph;
  PackedPrefillCudaGraphTelemetry packed_prefill_cuda_graph;
  std::vector<DecodeExecutionOutput> decode_results;
  std::vector<PrefillExecutionOutput> prefill_results;
};

class GPUWorker {
 public:
  GPUWorker();
  ~GPUWorker();

  void LoadModel(const std::string& model_dir);
  void Prepare(std::int32_t max_seq_len, KVCacheBackendType backend_type);
  std::int32_t CreateSequence();
  void ReleaseSequence(std::int32_t sequence_id);
  PredictedAppendResult PredictAppendTokenSlot(std::int32_t sequence_id);
  std::vector<std::int32_t> SequencePhysicalBlocks(std::int32_t sequence_id);
  std::vector<std::int32_t> PhysicalBlocksForTokenRange(
      std::int32_t sequence_id,
      std::int32_t start,
      std::int32_t end);
  void SetPackedPrefillExecutionMode(PackedPrefillExecutionMode mode);
  void SetPackedPrefillCudaKernelMode(PackedPrefillCudaKernelMode mode);
  void SetPrefillCudaGraphMode(PrefillCudaGraphMode mode) {
    prefill_cuda_graph_mode_ = mode;
  }
  void SetPackedPrefillCudaGraphMode(PackedPrefillCudaGraphMode mode) {
    packed_prefill_cuda_graph_mode_ = mode;
  }
  void SetDecodeCudaGraphMode(DecodeCudaGraphMode mode);
  PackedPrefillExecutionMode packed_prefill_execution_mode() const {
    return model_runner_.packed_prefill_execution_mode();
  }
  PrefillCudaGraphMode prefill_cuda_graph_mode() const {
    return prefill_cuda_graph_mode_;
  }
  PackedPrefillCudaGraphMode packed_prefill_cuda_graph_mode() const {
    return packed_prefill_cuda_graph_mode_;
  }
  DecodeCudaGraphMode decode_cuda_graph_mode() const {
    return decode_cuda_graph_mode_;
  }
  PagedKVRuntimeStats PagedRuntimeStats() const;
  IterationExecutionResult ExecuteIteration(const BatchExecutionContext& context);
  const ModelConfig& config() const { return model_runner_.config(); }

 protected:
  virtual void OnStagedPrefillBatchMaterialized(
      StagedPrefillExecutionMetadataBatch& batch);

 private:
  void ExecuteDecodeEntriesEager(
      const BatchExecutionContext& context,
      const StagedDecodeExecutionMetadataBatch& staged_decode_batch,
      std::vector<DecodeExecutionOutput>* outputs);
  void ExecutePrefillEntriesEager(
      const BatchExecutionContext& context,
      const StagedPrefillExecutionMetadataBatch& staged_prefill_batch,
      std::vector<PrefillExecutionOutput>* outputs);

  ModelRunner model_runner_;
  ExecutionMetadataArena metadata_arena_;
  cudaStream_t metadata_stream_ = nullptr;
  cudaStream_t compute_stream_ = nullptr;
  cudaEvent_t metadata_ready_event_ = nullptr;
  cudaEvent_t packed_prefill_handoff_event_ = nullptr;
  CudaGraphRunner decode_graph_runner_;
  PrefillCudaGraphRunner prefill_graph_runner_;
  PackedPrefillCudaGraphRunner packed_prefill_graph_runner_;
  DecodeCudaGraphMode decode_cuda_graph_mode_ = DecodeCudaGraphMode::kAuto;
  PrefillCudaGraphMode prefill_cuda_graph_mode_ = PrefillCudaGraphMode::kAuto;
  PackedPrefillCudaGraphMode packed_prefill_cuda_graph_mode_ =
      PackedPrefillCudaGraphMode::kAuto;
};

}  // namespace mytrue_vllm
