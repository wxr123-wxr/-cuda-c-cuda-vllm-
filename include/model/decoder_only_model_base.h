#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include <cuda_runtime.h>

#include "model/causal_lm_model.h"
#include "model/decoder_layer.h"
#include "runtime/gemm_runner.h"
#include "runtime/workspace_manager.h"

namespace mytrue_vllm {

class DecoderOnlyModelBase : public CausalLMModel {
 public:
  DecoderOnlyModelBase() = default;
  ~DecoderOnlyModelBase() override = default;

  ModelStepOutput ForwardPrefillArgmax(
      const std::vector<std::int32_t>& prompt_token_ids,
      KVCacheBackend& kv_cache,
      cudaStream_t compute_stream,
      std::int32_t sequence_id = -1) override;
  ModelStepOutput ForwardPrefillArgmax(
      const std::vector<std::int32_t>& prompt_token_ids,
      KVCacheBackend& kv_cache,
      std::int32_t sequence_id = -1) override;
  ModelStepOutput ForwardPrefillChunkArgmax(
      const std::vector<std::int32_t>& prompt_token_ids,
      std::int32_t start,
      std::int32_t end,
      KVCacheBackend& kv_cache,
      cudaStream_t compute_stream,
      std::int32_t sequence_id = -1) override;
  ModelStepOutput ForwardPrefillChunkArgmax(
      const std::vector<std::int32_t>& prompt_token_ids,
      std::int32_t start,
      std::int32_t end,
      KVCacheBackend& kv_cache,
      std::int32_t sequence_id = -1) override;
  ModelStepOutput ForwardPrefillChunkTokensArgmax(
      const std::vector<std::int32_t>& chunk_token_ids,
      std::int32_t chunk_start,
      KVCacheBackend& kv_cache,
      cudaStream_t compute_stream,
      std::int32_t sequence_id = -1) override;
  std::vector<ModelStepOutput> ForwardPrefillGraphBatchArgmax(
      const PrefillGraphBatchHostInput& host_input,
      PagedKVCache& kv_cache,
      cudaStream_t compute_stream) override;
  std::vector<ModelStepOutput> ForwardPackedPrefillGroupArgmax(
      const std::vector<PackedPrefillSegmentForwardInput>& segments,
      const std::vector<std::int32_t>& packed_token_ids,
      const std::vector<std::int32_t>& packed_token_positions,
      KVCacheBackend& kv_cache,
      cudaStream_t compute_stream) override;
  std::vector<ModelStepOutput> ForwardPackedPrefillGroupArgmaxDevice(
      const std::vector<PackedPrefillSegmentForwardInput>& segments,
      const std::vector<std::int32_t>& packed_token_ids,
      const std::vector<std::int32_t>& packed_token_positions,
      PagedKVCache& kv_cache,
      cudaStream_t compute_stream,
      PackedPrefillCudaKernelMode cuda_kernel_mode,
      PackedPrefillDeviceTransferStats* device_transfer) override;
  ModelStepOutput ForwardDecodeArgmax(
      std::int32_t token_id,
      std::int32_t position,
      KVCacheBackend& kv_cache,
      cudaStream_t compute_stream,
      std::int32_t sequence_id = -1) override;
  ModelStepOutput ForwardDecodeArgmax(
      std::int32_t token_id,
      std::int32_t position,
      const DecodeAttentionMetadata& attention_metadata,
      KVCacheBackend& kv_cache,
      cudaStream_t compute_stream,
      std::int32_t sequence_id = -1) override;
  ModelStepOutput ForwardDecodeArgmax(
      std::int32_t token_id,
      std::int32_t position,
      const DecodeAttentionMetadata& attention_metadata,
      KVCacheBackend& kv_cache,
      std::int32_t sequence_id = -1) override;
  ModelStepOutput ForwardDecodeArgmax(
      std::int32_t token_id,
      std::int32_t position,
      KVCacheBackend& kv_cache,
      std::int32_t sequence_id = -1) override;
  void ForwardDecodeGraphEntry(
      const DecodeGraphBatchLayout& layout,
      const DecodeGraphBatchDeviceView& batch_view,
      std::int32_t entry_idx,
      PagedKVCache& kv_cache,
      cudaStream_t compute_stream,
      const DecodeGraphEntryResultView& result_view) override;

  const ModelConfig& config() const override { return cfg_; }

 protected:
  static void CopyVectorToDeviceBuffer(
      const std::vector<float>& values,
      DeviceBuffer& buffer);

  ModelConfig cfg_;
  std::vector<float> embedding_table_host_;
  DeviceBuffer embedding_table_device_;
  std::vector<float> final_norm_weight_;
  DeviceBuffer final_norm_weight_device_;
  DeviceLinear lm_head_;
  std::vector<DecoderLayer> layers_;
  GemmRunner gemm_;
  WorkspaceManager input_workspace_;
  WorkspaceManager output_workspace_;
  DeviceBuffer graph_hidden_state_device_;
  DeviceBuffer graph_final_hidden_device_;
  DeviceBuffer graph_logits_device_;
};

}  // namespace mytrue_vllm
