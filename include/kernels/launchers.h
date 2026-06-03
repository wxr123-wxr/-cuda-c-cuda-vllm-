#pragma once

#include <cstdint>

#include <cuda_runtime.h>

#include "runtime/attention_metadata.h"
#include "runtime/tensor.h"

namespace mytrue_vllm {

struct DecodeAttentionMetadata;

struct PackedPrefillAttentionLaunchOptions {
  PackedPrefillCudaKernelMode cuda_kernel_mode =
      PackedPrefillCudaKernelMode::kBaseline;
};

struct PackedPrefillAttentionLaunchStats {
  PackedPrefillCudaKernelVariant cuda_kernel_variant =
      PackedPrefillCudaKernelVariant::kNotApplicable;
  const char* fallback_reason = "";
};

bool PackedPrefillSpecializedKernelSupported(
    std::int32_t head_dim,
    DeviceType device);

// token_ids is interpreted as a host-resident metadata pointer; CUDA paths
// stage it to device memory internally.
void LaunchEmbeddingGather(
    const TensorView& embedding_table,
    const std::int32_t* token_ids,
    std::int32_t num_tokens,
    TensorView output);
void LaunchEmbeddingGather(
    const TensorView& embedding_table,
    const std::int32_t* token_ids,
    std::int32_t num_tokens,
    TensorView output,
    cudaStream_t stream);
void LaunchEmbeddingGatherDeviceIds(
    const TensorView& embedding_table,
    const std::int32_t* device_token_ids,
    std::int32_t num_tokens,
    TensorView output);
void LaunchEmbeddingGatherDeviceIds(
    const TensorView& embedding_table,
    const std::int32_t* device_token_ids,
    std::int32_t num_tokens,
    TensorView output,
    cudaStream_t stream);

void LaunchRmsNorm(
    const TensorView& input,
    const TensorView& weight,
    float eps,
    TensorView output);
void LaunchRmsNorm(
    const TensorView& input,
    const TensorView& weight,
    float eps,
    TensorView output,
    cudaStream_t stream);

// positions is interpreted as a host-resident metadata pointer; CUDA paths
// stage it to device memory internally.
void LaunchRoPE(
    TensorView q,
    TensorView k,
    const std::int32_t* positions,
    float rope_theta);
void LaunchRoPE(
    TensorView q,
    TensorView k,
    const std::int32_t* positions,
    float rope_theta,
    cudaStream_t stream);
void LaunchRoPEDevicePositions(
    TensorView q,
    TensorView k,
    const std::int32_t* device_positions,
    float rope_theta);
void LaunchRoPEDevicePositions(
    TensorView q,
    TensorView k,
    const std::int32_t* device_positions,
    float rope_theta,
    cudaStream_t stream);

void LaunchAddBias(TensorView matrix, const TensorView& bias);
void LaunchAddBias(TensorView matrix, const TensorView& bias, cudaStream_t stream);

void LaunchResidualAdd(TensorView target, const TensorView& update);
void LaunchResidualAdd(TensorView target, const TensorView& update, cudaStream_t stream);

void LaunchSiluMul(const TensorView& gate, const TensorView& up, TensorView output);
void LaunchSiluMul(
    const TensorView& gate,
    const TensorView& up,
    TensorView output,
    cudaStream_t stream);

void LaunchDenseAttentionPrefill(
    const TensorView& q,
    const TensorView& k,
    const TensorView& v,
    TensorView output);

void LaunchDenseAttentionDecode(
    const TensorView& q,
    const TensorView& k,
    const TensorView& v,
    TensorView output);

void LaunchPagedAttentionDecode(
    const TensorView& q,
    const TensorView& key_cache,
    const TensorView& value_cache,
    const DecodeAttentionMetadata& attention_metadata,
    TensorView output);
void LaunchPagedKVWriteTokenDevice(
    const TensorView& key_cache,
    const TensorView& value_cache,
    const std::int32_t* device_block_table,
    std::int32_t num_blocks,
    const std::int32_t* device_kv_seq_len,
    const float* key_token_device,
    const float* value_token_device);
void LaunchPagedKVWriteTokenDevice(
    const TensorView& key_cache,
    const TensorView& value_cache,
    const std::int32_t* device_block_table,
    std::int32_t num_blocks,
    const std::int32_t* device_kv_seq_len,
    const float* key_token_device,
    const float* value_token_device,
    cudaStream_t stream);
void LaunchPagedAttentionDecodeDevice(
    const TensorView& q,
    const TensorView& key_cache,
    const TensorView& value_cache,
    const std::int32_t* device_block_table,
    std::int32_t num_blocks,
    const std::int32_t* device_kv_seq_len,
    TensorView output);
void LaunchPagedAttentionDecodeDevice(
    const TensorView& q,
    const TensorView& key_cache,
    const TensorView& value_cache,
    const std::int32_t* device_block_table,
    std::int32_t num_blocks,
    const std::int32_t* device_kv_seq_len,
    TensorView output,
    cudaStream_t stream);

void LaunchPagedAttentionPrefill(
    const TensorView& q,
    const TensorView& key_cache,
    const TensorView& value_cache,
    const DecodeAttentionMetadata& attention_metadata,
    std::int32_t chunk_start,
    TensorView output);

void LaunchPagedAttentionPackedPrefill(
    const TensorView& q,
    const TensorView& key_cache,
    const TensorView& value_cache,
    // Packed metadata pointers remain host-resident for this phase; CUDA
    // paths stage them to device memory internally.
    const PackedPrefillAttentionMetadata& attention_metadata,
    TensorView output);
void LaunchPagedAttentionPackedPrefill(
    const TensorView& q,
    const TensorView& key_cache,
    const TensorView& value_cache,
    const PackedPrefillAttentionMetadata& attention_metadata,
    TensorView output,
    cudaStream_t stream);

void LaunchPagedAttentionPackedPrefill(
    const TensorView& q,
    const TensorView& key_cache,
    const TensorView& value_cache,
    const PackedPrefillAttentionMetadata& attention_metadata,
    const PackedPrefillAttentionLaunchOptions& options,
    PackedPrefillAttentionLaunchStats* stats,
    TensorView output);
void LaunchPagedAttentionPackedPrefill(
    const TensorView& q,
    const TensorView& key_cache,
    const TensorView& value_cache,
    const PackedPrefillAttentionMetadata& attention_metadata,
    const PackedPrefillAttentionLaunchOptions& options,
    PackedPrefillAttentionLaunchStats* stats,
    TensorView output,
    cudaStream_t stream);

void LaunchGreedyArgmax(
    const float* logits_device,
    std::int32_t vocab_size,
    cudaStream_t stream,
    std::int32_t* output_token_device);
int LaunchGreedySampleForTest(const float* logits, std::int32_t vocab_size);

}  // namespace mytrue_vllm
