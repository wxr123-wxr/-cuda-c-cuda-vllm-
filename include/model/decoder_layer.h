#pragma once

#include <cstdint>
#include <vector>

#include <cuda_runtime.h>

#include "memory/continuous_kv_cache.h"
#include "memory/paged_kv_cache.h"
#include "model/model_config.h"
#include "runtime/attention_metadata.h"
#include "model/weight_loader.h"
#include "runtime/device_buffer.h"
#include "runtime/gemm_runner.h"
#include "runtime/workspace_manager.h"

namespace mytrue_vllm {

struct PackedPrefillAttentionLaunchStats;

struct DeviceLinear {
  std::int32_t in_features = 0;
  std::int32_t out_features = 0;
  DeviceBuffer weight_t;
  std::vector<float> bias;
  DeviceBuffer bias_device;

  void LoadFromHost(const HostTensor& weight, const HostTensor* bias_tensor = nullptr);
  void LoadFromFloatMatrix(
      const std::vector<float>& weight_matrix,
      std::int32_t rows,
      std::int32_t cols);
};

class DecoderLayer {
 public:
  explicit DecoderLayer(const ModelConfig& cfg);

  void Load(const DecoderLayerWeights& weights);
  void ForwardPrefill(
      std::vector<float>& hidden_states,
      const std::vector<std::int32_t>& positions,
      LayerKVCache& layer_kv_cache,
      GemmRunner& gemm,
      WorkspaceManager& input_workspace,
      WorkspaceManager& output_workspace) const;
  void ForwardDecode(
      std::vector<float>& hidden_state,
      std::int32_t position,
      LayerKVCache& layer_kv_cache,
      GemmRunner& gemm,
      WorkspaceManager& input_workspace,
      WorkspaceManager& output_workspace) const;
  void ForwardPrefillPaged(
      std::vector<float>& hidden_states,
      const std::vector<std::int32_t>& positions,
      const std::vector<TokenBlockLocation>& token_locations,
      PagedKVCache& kv_cache,
      std::int32_t layer_idx,
      GemmRunner& gemm,
      WorkspaceManager& input_workspace,
      WorkspaceManager& output_workspace,
      cudaStream_t compute_stream) const;
  void ForwardPrefillPaged(
      std::vector<float>& hidden_states,
      const std::vector<std::int32_t>& positions,
      const std::vector<TokenBlockLocation>& token_locations,
      PagedKVCache& kv_cache,
      std::int32_t layer_idx,
      GemmRunner& gemm,
      WorkspaceManager& input_workspace,
      WorkspaceManager& output_workspace) const;
  void ForwardPrefillPagedChunk(
      std::vector<float>& hidden_states,
      const std::vector<std::int32_t>& positions,
      const std::vector<TokenBlockLocation>& token_locations,
      const DecodeAttentionMetadata& attention_metadata,
      std::int32_t chunk_start,
      PagedKVCache& kv_cache,
      std::int32_t layer_idx,
      GemmRunner& gemm,
      WorkspaceManager& input_workspace,
      WorkspaceManager& output_workspace,
      cudaStream_t compute_stream) const;
  void ForwardPrefillPagedChunk(
      std::vector<float>& hidden_states,
      const std::vector<std::int32_t>& positions,
      const std::vector<TokenBlockLocation>& token_locations,
      const DecodeAttentionMetadata& attention_metadata,
      std::int32_t chunk_start,
      PagedKVCache& kv_cache,
      std::int32_t layer_idx,
      GemmRunner& gemm,
      WorkspaceManager& input_workspace,
      WorkspaceManager& output_workspace) const;
  void ForwardPrefillPagedPackedGroup(
      std::vector<float>& hidden_states,
      const std::vector<std::int32_t>& positions,
      const std::vector<TokenBlockLocation>& token_locations,
      const PackedPrefillAttentionMetadata& attention_metadata,
      PagedKVCache& kv_cache,
      std::int32_t layer_idx,
      GemmRunner& gemm,
      WorkspaceManager& input_workspace,
      WorkspaceManager& output_workspace,
      cudaStream_t compute_stream) const;
  void ForwardPrefillPagedPackedGroup(
      std::vector<float>& hidden_states,
      const std::vector<std::int32_t>& positions,
      const std::vector<TokenBlockLocation>& token_locations,
      const PackedPrefillAttentionMetadata& attention_metadata,
      PagedKVCache& kv_cache,
      std::int32_t layer_idx,
      GemmRunner& gemm,
      WorkspaceManager& input_workspace,
      WorkspaceManager& output_workspace) const;
  void ForwardPrefillPagedPackedGroupDevice(
      float* hidden_states_device,
      const std::vector<std::int32_t>& positions,
      const std::vector<TokenBlockLocation>& token_locations,
      const PackedPrefillAttentionMetadata& attention_metadata,
      PackedPrefillCudaKernelMode cuda_kernel_mode,
      PackedPrefillAttentionLaunchStats* launch_stats,
      PagedKVCache& kv_cache,
      std::int32_t layer_idx,
      GemmRunner& gemm,
      WorkspaceManager& input_workspace,
      WorkspaceManager& output_workspace,
      cudaStream_t compute_stream) const;
  void ForwardPrefillPagedPackedGroupDevice(
      float* hidden_states_device,
      const std::vector<std::int32_t>& positions,
      const std::vector<TokenBlockLocation>& token_locations,
      const PackedPrefillAttentionMetadata& attention_metadata,
      PackedPrefillCudaKernelMode cuda_kernel_mode,
      PackedPrefillAttentionLaunchStats* launch_stats,
      PagedKVCache& kv_cache,
      std::int32_t layer_idx,
      GemmRunner& gemm,
      WorkspaceManager& input_workspace,
      WorkspaceManager& output_workspace) const;
  void ForwardDecodePaged(
      std::vector<float>& hidden_state,
      std::int32_t position,
      const TokenBlockLocation& token_location,
      const DecodeAttentionMetadata& attention_metadata,
      PagedKVCache& kv_cache,
      std::int32_t layer_idx,
      GemmRunner& gemm,
      WorkspaceManager& input_workspace,
      WorkspaceManager& output_workspace,
      cudaStream_t compute_stream) const;
  void ForwardDecodePaged(
      std::vector<float>& hidden_state,
      std::int32_t position,
      const TokenBlockLocation& token_location,
      const DecodeAttentionMetadata& attention_metadata,
      PagedKVCache& kv_cache,
      std::int32_t layer_idx,
      GemmRunner& gemm,
      WorkspaceManager& input_workspace,
      WorkspaceManager& output_workspace) const;
  void ForwardDecodePagedDevice(
      float* hidden_state_device,
      const std::int32_t* device_position,
      const std::int32_t* device_kv_seq_len,
      const std::int32_t* device_block_table,
      std::int32_t num_blocks,
      PagedKVCache& kv_cache,
      std::int32_t layer_idx,
      GemmRunner& gemm,
      cudaStream_t compute_stream) const;

 private:
  ModelConfig cfg_;
  std::vector<float> input_norm_weight_;
  DeviceBuffer input_norm_weight_device_;
  DeviceLinear q_proj_;
  DeviceLinear k_proj_;
  DeviceLinear v_proj_;
  DeviceLinear o_proj_;
  std::vector<float> post_attention_norm_weight_;
  DeviceBuffer post_attention_norm_weight_device_;
  DeviceLinear gate_proj_;
  DeviceLinear up_proj_;
  DeviceLinear down_proj_;
  mutable DeviceBuffer decode_normed_device_;
  mutable DeviceBuffer decode_q_device_;
  mutable DeviceBuffer decode_k_device_;
  mutable DeviceBuffer decode_v_device_;
  mutable DeviceBuffer decode_attn_context_device_;
  mutable DeviceBuffer decode_attn_output_device_;
  mutable DeviceBuffer decode_post_attn_norm_device_;
  mutable DeviceBuffer decode_gate_device_;
  mutable DeviceBuffer decode_up_device_;
  mutable DeviceBuffer decode_activated_device_;
  mutable DeviceBuffer decode_mlp_output_device_;
};

}  // namespace mytrue_vllm
