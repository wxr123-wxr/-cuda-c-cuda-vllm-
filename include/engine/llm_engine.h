#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "memory/kv_cache_backend.h"
#include "model/model_config.h"
#include "runtime/cuda_graph_runner.h"
#include "runtime/gpu_worker.h"
#include "runtime/model_runner.h"
#include "runtime/prefill_cuda_graph_runner.h"

namespace mytrue_vllm {

struct GenerationConfig {
  std::int32_t max_new_tokens = 0;
  std::int32_t eos_token_id = -1;
  std::int32_t prefill_chunk_tokens = 0;
  KVCacheBackendType kv_cache_backend_type = KVCacheBackendType::kPaged;
  PackedPrefillExecutionMode packed_prefill_execution_mode =
      PackedPrefillExecutionMode::kGroupPrefillMath;
  PackedPrefillCudaKernelMode packed_prefill_cuda_kernel_mode =
      PackedPrefillCudaKernelMode::kBaseline;
  DecodeCudaGraphMode decode_cuda_graph_mode = DecodeCudaGraphMode::kAuto;
  PrefillCudaGraphMode prefill_cuda_graph_mode = PrefillCudaGraphMode::kAuto;
  PackedPrefillCudaGraphMode packed_prefill_cuda_graph_mode =
      PackedPrefillCudaGraphMode::kAuto;
};

struct GenerationStep {
  std::int32_t step = 0;
  std::string mode;
  std::int32_t argmax_token_id = -1;
  std::int32_t processed_tokens = 0;
  std::int32_t kv_cache_seq_len = 0;
  std::int32_t kv_cache_logical_block_count = 0;
  std::string attention_backend;
};

struct GenerationResult {
  std::vector<std::int32_t> generated_token_ids;
  std::vector<GenerationStep> steps;
};

struct BatchRequestInput {
  std::string request_id;
  std::vector<std::int32_t> prompt_token_ids;
  std::int32_t max_new_tokens = 0;
  std::int32_t arrival_iteration = 0;
};

struct RequestValidationTrace {
  bool admitted = false;
  std::int64_t admission_time_us = -1;
  std::int64_t first_token_time_us = -1;
  std::int64_t finish_time_us = -1;
  std::int64_t ttft_us = -1;
  std::int64_t tpot_us = 0;
  std::int32_t generated_token_count = 0;
};

struct BatchValidationSummary {
  std::int64_t batch_start_time_us = -1;
  std::int64_t batch_end_time_us = -1;
  std::int64_t batch_duration_us = 0;
  std::int32_t block_tokens = 0;
  std::int32_t total_block_count = 0;
  std::int32_t peak_active_physical_block_count = 0;
  std::int32_t peak_active_block_capacity_tokens = 0;
  std::int32_t peak_live_token_count = 0;
  std::int32_t peak_slack_token_count = 0;
  std::int32_t final_free_block_count = 0;
  std::int64_t runtime_block_allocation_count = 0;
};

struct RequestGenerationResult {
  std::string request_id;
  std::vector<std::int32_t> generated_token_ids;
  std::vector<GenerationStep> steps;
  RequestValidationTrace validation;
};

struct BatchIterationTrace {
  struct DecodeMetadataTrace {
    std::string request_id;
    std::int32_t predicted_query_position = -1;
    std::int32_t predicted_kv_seq_len = 0;
    std::vector<std::int32_t> predicted_block_table;
    std::int32_t actual_query_position = -1;
    std::int32_t actual_kv_seq_len = 0;
    std::vector<std::int32_t> actual_block_table;
    bool reservation_added_block = false;
    bool prediction_matches_actual = false;
  };

  struct PrefillChunkTrace {
    std::string request_id;
    std::int32_t chunk_start = 0;
    std::int32_t chunk_end = 0;
    std::string prefill_mode;
    std::vector<std::int32_t> physical_blocks;
  };

  struct PackedPrefillSegmentTrace {
    std::string request_id;
    std::int32_t chunk_start = 0;
    std::int32_t chunk_end = 0;
    std::int32_t packed_token_begin = 0;
    std::int32_t packed_token_end = 0;
  };

  struct PackedPrefillGroupTrace {
    std::int32_t packed_token_count = 0;
    std::vector<PackedPrefillSegmentTrace> segments;
  };

  struct ReleasedBlocksTrace {
    std::string request_id;
    std::vector<std::int32_t> physical_blocks;
  };

  std::int32_t iteration = 0;
  std::string batch_kind;
  std::vector<std::string> decode_request_ids;
  std::vector<DecodeMetadataTrace> decode_metadata_traces;
  std::vector<PrefillChunkTrace> prefill_chunks;
  std::vector<ReleasedBlocksTrace> released_blocks;
  std::int64_t iteration_execute_start_us = -1;
  std::int64_t iteration_execute_end_us = -1;
  std::int64_t iteration_execute_duration_us = 0;
  std::int32_t paged_kv_active_physical_block_count = 0;
  std::int32_t paged_kv_active_block_capacity_tokens = 0;
  std::int32_t paged_kv_live_token_count = 0;
  std::int32_t paged_kv_slack_token_count = 0;
  std::size_t metadata_bytes = 0;
  std::int32_t metadata_copy_count = 0;
  bool device_buffer_resized = false;
  std::int32_t decode_request_count = 0;
  std::int32_t prefill_chunk_count = 0;
  std::int32_t full_prefill_count = 0;
  std::int32_t chunked_prefill_count = 0;
  std::int32_t packed_prefill_group_count = 0;
  std::int32_t packed_prefill_segment_count = 0;
  bool packed_prefill_execution_used = false;
  std::int32_t packed_prefill_group_execution_count = 0;
  std::string packed_prefill_execution_backend;
  std::string packed_prefill_cuda_kernel_variant;
  std::string packed_prefill_cuda_kernel_fallback_reason;
  bool packed_prefill_device_path_enabled = false;
  bool kv_cache_device_mirror_used = false;
  std::size_t device_bytes_h2d = 0;
  std::size_t device_bytes_d2h = 0;
  bool device_transfer_bytes_are_lower_bounds = false;
  std::int32_t packed_prefill_token_count = 0;
  std::vector<PackedPrefillGroupTrace> packed_prefill_groups;
  std::string decode_cuda_graph_mode;
  bool decode_cuda_graph_used = false;
  bool decode_cuda_graph_cache_hit = false;
  bool decode_cuda_graph_captured = false;
  std::string decode_cuda_graph_fallback_reason;
  std::string decode_cuda_graph_key_repr;
  std::string prefill_cuda_graph_mode;
  bool prefill_cuda_graph_used = false;
  bool prefill_cuda_graph_cache_hit = false;
  bool prefill_cuda_graph_captured = false;
  std::string prefill_cuda_graph_fallback_reason;
  std::string prefill_cuda_graph_key_repr;
  std::string packed_prefill_cuda_graph_mode;
  bool packed_prefill_cuda_graph_used = false;
  bool packed_prefill_cuda_graph_cache_hit = false;
  bool packed_prefill_cuda_graph_captured = false;
  std::string packed_prefill_cuda_graph_fallback_reason;
  std::string packed_prefill_cuda_graph_key_repr;
  std::int32_t total_token_count = 0;
};

struct BatchGenerationResult {
  std::vector<RequestGenerationResult> requests;
  std::vector<BatchIterationTrace> iterations;
  BatchValidationSummary validation_summary;
};

struct BatchRequestEvent {
  std::string request_id;
  std::string phase;
  std::int32_t iteration = -1;
  std::int32_t emitted_token_id = -1;
  std::int32_t generated_token_count = 0;
  std::int32_t kv_cache_seq_len = 0;
  std::int64_t event_time_us = -1;
};

class BatchGenerationObserver {
 public:
  virtual ~BatchGenerationObserver() = default;
  virtual void OnRequestEvent(const BatchRequestEvent& event) = 0;
};

class LLMEngine {
 public:
  ~LLMEngine();

  void LoadModel(const std::string& model_dir);
  BatchGenerationResult GenerateBatch(
      const std::vector<BatchRequestInput>& requests,
      const GenerationConfig& cfg,
      std::int32_t max_running_requests,
      std::int32_t max_batch_tokens,
      BatchGenerationObserver* observer);
  BatchGenerationResult GenerateBatch(
      const std::vector<BatchRequestInput>& requests,
      const GenerationConfig& cfg,
      std::int32_t max_running_requests,
      std::int32_t max_batch_tokens);
  GenerationResult Generate(
      const std::vector<std::int32_t>& prompt_token_ids,
      const GenerationConfig& cfg);

 private:
  void EnsureGPUWorkerLoaded();
  void EnsureModelRunnerLoaded();

  std::string model_dir_;
  ModelConfig model_config_;
  std::unique_ptr<GPUWorker> gpu_worker_;
  std::unique_ptr<ModelRunner> model_runner_;
};

}  // namespace mytrue_vllm
