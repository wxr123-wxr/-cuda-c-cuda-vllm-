#include "kernels/launchers.h"

#include <cstddef>
#include <cstring>
#include <stdexcept>

#include <cuda_runtime.h>

#include "common/cuda_utils.h"
#include "runtime/device_buffer.h"

namespace mytrue_vllm {
namespace {

__global__ void EmbeddingGatherKernel(
    const float* table,
    const std::int32_t* token_ids,
    std::int32_t hidden_size,
    std::size_t total_elements,
    float* output) {
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total_elements) {
    return;
  }
  const std::size_t token_idx = idx / static_cast<std::size_t>(hidden_size);
  const std::size_t hidden_idx = idx % static_cast<std::size_t>(hidden_size);
  const std::int32_t token_id = token_ids[token_idx];
  output[idx] =
      table[static_cast<std::size_t>(token_id) * hidden_size + hidden_idx];
}

void ValidateTokenIds(
    const std::int32_t* token_ids,
    std::int32_t num_tokens,
    std::int32_t vocab_size) {
  if (num_tokens < 0) {
    throw std::runtime_error("num_tokens must be non-negative");
  }
  if (num_tokens > 0 && token_ids == nullptr) {
    throw std::runtime_error("token ids pointer is null");
  }
  for (std::int32_t token_idx = 0; token_idx < num_tokens; ++token_idx) {
    const std::int32_t token_id = token_ids[token_idx];
    if (token_id < 0 || token_id >= vocab_size) {
      throw std::runtime_error("token id out of range");
    }
  }
}

}  // namespace

void LaunchEmbeddingGather(
    const TensorView& embedding_table,
    const std::int32_t* token_ids,
    std::int32_t num_tokens,
    TensorView output) {
  LaunchEmbeddingGather(
      embedding_table,
      token_ids,
      num_tokens,
      output,
      nullptr);
}

void LaunchEmbeddingGather(
    const TensorView& embedding_table,
    const std::int32_t* token_ids,
    std::int32_t num_tokens,
    TensorView output,
    cudaStream_t stream) {
  if (embedding_table.dtype != DType::kFloat32 || output.dtype != DType::kFloat32) {
    throw std::runtime_error("LaunchEmbeddingGather only supports float32");
  }
  if (embedding_table.shape.size() != 2 || output.shape.size() != 2) {
    throw std::runtime_error("LaunchEmbeddingGather expects rank-2 tensors");
  }

  const std::int32_t vocab_size = static_cast<std::int32_t>(embedding_table.shape[0]);
  const std::int32_t hidden_size = static_cast<std::int32_t>(embedding_table.shape[1]);
  if (output.shape[0] != num_tokens || output.shape[1] != hidden_size) {
    throw std::runtime_error("LaunchEmbeddingGather received incompatible shapes");
  }

  ValidateTokenIds(token_ids, num_tokens, vocab_size);
  if (num_tokens == 0) {
    return;
  }

  if (embedding_table.device == DeviceType::kCPU && output.device == DeviceType::kCPU) {
    const auto* table = static_cast<const float*>(embedding_table.data);
    auto* out = static_cast<float*>(output.data);
    for (std::int32_t token_idx = 0; token_idx < num_tokens; ++token_idx) {
      const std::int32_t token_id = token_ids[token_idx];
      std::memcpy(
          out + static_cast<std::size_t>(token_idx) * hidden_size,
          table + static_cast<std::size_t>(token_id) * hidden_size,
          static_cast<std::size_t>(hidden_size) * sizeof(float));
    }
    return;
  }
  if (embedding_table.device != DeviceType::kCUDA || output.device != DeviceType::kCUDA) {
    throw std::runtime_error("LaunchEmbeddingGather requires tensors on the same device");
  }

  DeviceBuffer token_id_buffer;
  // token_ids remains a host pointer for this phase; stage a small device copy here.
  token_id_buffer.AllocateBytes(static_cast<std::size_t>(num_tokens) * sizeof(std::int32_t));
  if (stream == nullptr) {
    token_id_buffer.CopyFromHost(
        token_ids,
        static_cast<std::size_t>(num_tokens) * sizeof(std::int32_t));
  } else {
    token_id_buffer.CopyFromHostAsync(
        token_ids,
        static_cast<std::size_t>(num_tokens) * sizeof(std::int32_t),
        stream);
  }

  const std::size_t total_elements =
      static_cast<std::size_t>(num_tokens) * static_cast<std::size_t>(hidden_size);
  constexpr int threads = 256;
  const int blocks = static_cast<int>((total_elements + threads - 1) / threads);
  EmbeddingGatherKernel<<<blocks, threads, 0, stream>>>(
      static_cast<const float*>(embedding_table.data),
      static_cast<const std::int32_t*>(token_id_buffer.data()),
      hidden_size,
      total_elements,
      static_cast<float*>(output.data));
  MYTRUE_CUDA_CHECK(cudaGetLastError());
}

void LaunchEmbeddingGatherDeviceIds(
    const TensorView& embedding_table,
    const std::int32_t* device_token_ids,
    std::int32_t num_tokens,
    TensorView output) {
  LaunchEmbeddingGatherDeviceIds(
      embedding_table,
      device_token_ids,
      num_tokens,
      output,
      nullptr);
}

void LaunchEmbeddingGatherDeviceIds(
    const TensorView& embedding_table,
    const std::int32_t* device_token_ids,
    std::int32_t num_tokens,
    TensorView output,
    cudaStream_t stream) {
  if (embedding_table.dtype != DType::kFloat32 || output.dtype != DType::kFloat32) {
    throw std::runtime_error("LaunchEmbeddingGatherDeviceIds only supports float32");
  }
  if (embedding_table.shape.size() != 2 || output.shape.size() != 2) {
    throw std::runtime_error("LaunchEmbeddingGatherDeviceIds expects rank-2 tensors");
  }

  const std::int32_t hidden_size = static_cast<std::int32_t>(embedding_table.shape[1]);
  if (output.shape[0] != num_tokens || output.shape[1] != hidden_size) {
    throw std::runtime_error("LaunchEmbeddingGatherDeviceIds received incompatible shapes");
  }
  if (num_tokens == 0) {
    return;
  }
  if (embedding_table.device != DeviceType::kCUDA || output.device != DeviceType::kCUDA) {
    throw std::runtime_error("LaunchEmbeddingGatherDeviceIds requires CUDA tensors");
  }
  if (device_token_ids == nullptr) {
    throw std::runtime_error("LaunchEmbeddingGatherDeviceIds received a null token pointer");
  }

  const std::size_t total_elements =
      static_cast<std::size_t>(num_tokens) * static_cast<std::size_t>(hidden_size);
  constexpr int threads = 256;
  const int blocks = static_cast<int>((total_elements + threads - 1) / threads);
  EmbeddingGatherKernel<<<blocks, threads, 0, stream>>>(
      static_cast<const float*>(embedding_table.data),
      device_token_ids,
      hidden_size,
      total_elements,
      static_cast<float*>(output.data));
  MYTRUE_CUDA_CHECK(cudaGetLastError());
}

}  // namespace mytrue_vllm
