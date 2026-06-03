#include "kernels/launchers.h"

#include <cmath>
#include <cstddef>
#include <stdexcept>

#include <cuda_runtime.h>

#include "common/cuda_utils.h"
#include "runtime/device_buffer.h"

namespace mytrue_vllm {
namespace {

template <typename ApplyFn>
void ApplyRotaryHost(
    float* data,
    std::int32_t seq_len,
    std::int32_t num_heads,
    std::int32_t head_dim,
    const std::int32_t* positions,
    float rope_theta,
    ApplyFn&& apply_pair) {
  const std::int32_t half_dim = head_dim / 2;
  for (std::int32_t pos = 0; pos < seq_len; ++pos) {
    for (std::int32_t head = 0; head < num_heads; ++head) {
      float* base = data + (static_cast<std::size_t>(pos) * num_heads + head) * head_dim;
      for (std::int32_t idx = 0; idx < half_dim; ++idx) {
        const float freq =
            static_cast<float>(positions[pos]) /
            std::pow(rope_theta, (2.0f * static_cast<float>(idx)) / head_dim);
        const float c = std::cos(freq);
        const float s = std::sin(freq);
        apply_pair(base, idx, half_dim, c, s);
      }
    }
  }
}

__global__ void RotaryKernel(
    float* data,
    std::int32_t seq_len,
    std::int32_t num_heads,
    std::int32_t head_dim,
    const std::int32_t* positions,
    float rope_theta) {
  const std::int32_t half_dim = head_dim / 2;
  const std::size_t total =
      static_cast<std::size_t>(seq_len) * num_heads * half_dim;
  const std::size_t linear_idx =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (linear_idx >= total) {
    return;
  }

  const std::int32_t idx = static_cast<std::int32_t>(linear_idx % half_dim);
  const std::size_t token_head_idx = linear_idx / static_cast<std::size_t>(half_dim);
  const std::int32_t pos = static_cast<std::int32_t>(token_head_idx / num_heads);

  float* base = data + (token_head_idx * head_dim);
  const float freq =
      static_cast<float>(positions[pos]) /
      powf(rope_theta, (2.0f * static_cast<float>(idx)) / head_dim);
  const float c = cosf(freq);
  const float s = sinf(freq);
  const float x1 = base[idx];
  const float x2 = base[idx + half_dim];
  base[idx] = x1 * c - x2 * s;
  base[idx + half_dim] = x2 * c + x1 * s;
}

void ValidateRoPETensors(
    const TensorView& q,
    const TensorView& k,
    const std::int32_t* positions) {
  if (q.dtype != DType::kFloat32 || k.dtype != DType::kFloat32) {
    throw std::runtime_error("LaunchRoPE only supports float32");
  }
  if (q.shape.size() != 3 || k.shape.size() != 3) {
    throw std::runtime_error("LaunchRoPE expects rank-3 tensors");
  }
  if (q.shape[0] != k.shape[0]) {
    throw std::runtime_error("LaunchRoPE expects q and k to share seq_len");
  }
  if (q.shape[2] != k.shape[2] || (q.shape[2] % 2) != 0) {
    throw std::runtime_error("LaunchRoPE received incompatible head dimensions");
  }
  if (q.shape[0] > 0 && positions == nullptr) {
    throw std::runtime_error("LaunchRoPE positions pointer is null");
  }
}

}  // namespace

void LaunchRoPE(
    TensorView q,
    TensorView k,
    const std::int32_t* positions,
    float rope_theta) {
  LaunchRoPE(q, k, positions, rope_theta, nullptr);
}

void LaunchRoPE(
    TensorView q,
    TensorView k,
    const std::int32_t* positions,
    float rope_theta,
    cudaStream_t stream) {
  ValidateRoPETensors(q, k, positions);

  const std::int32_t seq_len = static_cast<std::int32_t>(q.shape[0]);
  const std::int32_t q_heads = static_cast<std::int32_t>(q.shape[1]);
  const std::int32_t k_heads = static_cast<std::int32_t>(k.shape[1]);
  const std::int32_t head_dim = static_cast<std::int32_t>(q.shape[2]);
  if (seq_len == 0 || head_dim == 0) {
    return;
  }

  if (q.device == DeviceType::kCPU && k.device == DeviceType::kCPU) {
    auto apply_pair = [](float* base, std::int32_t idx, std::int32_t half_dim, float c, float s) {
      const float x1 = base[idx];
      const float x2 = base[idx + half_dim];
      base[idx] = x1 * c - x2 * s;
      base[idx + half_dim] = x2 * c + x1 * s;
    };
    ApplyRotaryHost(
        static_cast<float*>(q.data), seq_len, q_heads, head_dim, positions, rope_theta, apply_pair);
    ApplyRotaryHost(
        static_cast<float*>(k.data), seq_len, k_heads, head_dim, positions, rope_theta, apply_pair);
    return;
  }
  if (q.device != DeviceType::kCUDA || k.device != DeviceType::kCUDA) {
    throw std::runtime_error("LaunchRoPE requires q and k on the same device");
  }

  DeviceBuffer positions_buffer;
  // positions remains a host pointer for this phase; stage a small device copy here.
  positions_buffer.AllocateBytes(static_cast<std::size_t>(seq_len) * sizeof(std::int32_t));
  if (stream == nullptr) {
    positions_buffer.CopyFromHost(
        positions,
        static_cast<std::size_t>(seq_len) * sizeof(std::int32_t));
  } else {
    positions_buffer.CopyFromHostAsync(
        positions,
        static_cast<std::size_t>(seq_len) * sizeof(std::int32_t),
        stream);
  }

  constexpr int threads = 256;
  const std::size_t q_total =
      static_cast<std::size_t>(seq_len) * static_cast<std::size_t>(q_heads) *
      static_cast<std::size_t>(head_dim / 2);
  const std::size_t k_total =
      static_cast<std::size_t>(seq_len) * static_cast<std::size_t>(k_heads) *
      static_cast<std::size_t>(head_dim / 2);
  const int q_blocks = static_cast<int>((q_total + threads - 1) / threads);
  const int k_blocks = static_cast<int>((k_total + threads - 1) / threads);

  RotaryKernel<<<q_blocks, threads, 0, stream>>>(
      static_cast<float*>(q.data),
      seq_len,
      q_heads,
      head_dim,
      static_cast<const std::int32_t*>(positions_buffer.data()),
      rope_theta);
  RotaryKernel<<<k_blocks, threads, 0, stream>>>(
      static_cast<float*>(k.data),
      seq_len,
      k_heads,
      head_dim,
      static_cast<const std::int32_t*>(positions_buffer.data()),
      rope_theta);
  MYTRUE_CUDA_CHECK(cudaGetLastError());
}

void LaunchRoPEDevicePositions(
    TensorView q,
    TensorView k,
    const std::int32_t* device_positions,
    float rope_theta) {
  LaunchRoPEDevicePositions(q, k, device_positions, rope_theta, nullptr);
}

void LaunchRoPEDevicePositions(
    TensorView q,
    TensorView k,
    const std::int32_t* device_positions,
    float rope_theta,
    cudaStream_t stream) {
  ValidateRoPETensors(q, k, device_positions);

  const std::int32_t seq_len = static_cast<std::int32_t>(q.shape[0]);
  const std::int32_t q_heads = static_cast<std::int32_t>(q.shape[1]);
  const std::int32_t k_heads = static_cast<std::int32_t>(k.shape[1]);
  const std::int32_t head_dim = static_cast<std::int32_t>(q.shape[2]);
  if (seq_len == 0 || head_dim == 0) {
    return;
  }
  if (q.device != DeviceType::kCUDA || k.device != DeviceType::kCUDA) {
    throw std::runtime_error("LaunchRoPEDevicePositions requires CUDA tensors");
  }

  constexpr int threads = 256;
  const std::size_t q_total =
      static_cast<std::size_t>(seq_len) * static_cast<std::size_t>(q_heads) *
      static_cast<std::size_t>(head_dim / 2);
  const std::size_t k_total =
      static_cast<std::size_t>(seq_len) * static_cast<std::size_t>(k_heads) *
      static_cast<std::size_t>(head_dim / 2);
  const int q_blocks = static_cast<int>((q_total + threads - 1) / threads);
  const int k_blocks = static_cast<int>((k_total + threads - 1) / threads);

  RotaryKernel<<<q_blocks, threads, 0, stream>>>(
      static_cast<float*>(q.data),
      seq_len,
      q_heads,
      head_dim,
      device_positions,
      rope_theta);
  RotaryKernel<<<k_blocks, threads, 0, stream>>>(
      static_cast<float*>(k.data),
      seq_len,
      k_heads,
      head_dim,
      device_positions,
      rope_theta);
  MYTRUE_CUDA_CHECK(cudaGetLastError());
}

}  // namespace mytrue_vllm
