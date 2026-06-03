#include "kernels/launchers.h"

#include <cmath>
#include <cstddef>
#include <stdexcept>

#include <cuda_runtime.h>

#include "common/cuda_utils.h"

namespace mytrue_vllm {
namespace {

std::size_t RowCount(const TensorView& tensor) {
  std::size_t rows = 1;
  for (std::size_t idx = 0; idx + 1 < tensor.shape.size(); ++idx) {
    rows *= static_cast<std::size_t>(tensor.shape[idx]);
  }
  return rows;
}

__global__ void RmsNormKernel(
    const float* input,
    const float* weight,
    float eps,
    std::int32_t hidden_size,
    std::size_t rows,
    float* output) {
  __shared__ float partial_sums[256];
  __shared__ float inv_rms;

  const std::size_t row = static_cast<std::size_t>(blockIdx.x);
  if (row >= rows) {
    return;
  }

  const float* input_row = input + row * static_cast<std::size_t>(hidden_size);
  float* output_row = output + row * static_cast<std::size_t>(hidden_size);

  float thread_sum = 0.0f;
  for (std::int32_t col = threadIdx.x; col < hidden_size; col += blockDim.x) {
    const float value = input_row[col];
    thread_sum += value * value;
  }
  partial_sums[threadIdx.x] = thread_sum;
  __syncthreads();

  for (unsigned int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
    if (threadIdx.x < stride) {
      partial_sums[threadIdx.x] += partial_sums[threadIdx.x + stride];
    }
    __syncthreads();
  }

  if (threadIdx.x == 0) {
    inv_rms = rsqrtf(partial_sums[0] / static_cast<float>(hidden_size) + eps);
  }
  __syncthreads();

  for (std::int32_t col = threadIdx.x; col < hidden_size; col += blockDim.x) {
    output_row[col] = input_row[col] * inv_rms * weight[col];
  }
}

}  // namespace

void LaunchRmsNorm(
    const TensorView& input,
    const TensorView& weight,
    float eps,
    TensorView output) {
  LaunchRmsNorm(input, weight, eps, output, nullptr);
}

void LaunchRmsNorm(
    const TensorView& input,
    const TensorView& weight,
    float eps,
    TensorView output,
    cudaStream_t stream) {
  if (input.dtype != DType::kFloat32 || weight.dtype != DType::kFloat32 ||
      output.dtype != DType::kFloat32) {
    throw std::runtime_error("LaunchRmsNorm only supports float32");
  }
  if (input.shape.empty() || weight.shape.size() != 1 || output.shape != input.shape) {
    throw std::runtime_error("LaunchRmsNorm received invalid shapes");
  }

  const std::int32_t hidden_size = static_cast<std::int32_t>(input.shape.back());
  if (weight.shape[0] != hidden_size) {
    throw std::runtime_error("LaunchRmsNorm weight shape must match hidden size");
  }
  const std::size_t rows = RowCount(input);

  if (input.device == DeviceType::kCPU && weight.device == DeviceType::kCPU &&
      output.device == DeviceType::kCPU) {
    const auto* x = static_cast<const float*>(input.data);
    const auto* gamma = static_cast<const float*>(weight.data);
    auto* y = static_cast<float*>(output.data);

    for (std::size_t row = 0; row < rows; ++row) {
      const float* x_row = x + row * hidden_size;
      float* y_row = y + row * hidden_size;

      float sum_sq = 0.0f;
      for (std::int32_t col = 0; col < hidden_size; ++col) {
        sum_sq += x_row[col] * x_row[col];
      }
      const float inv_rms = 1.0f / std::sqrt(sum_sq / hidden_size + eps);
      for (std::int32_t col = 0; col < hidden_size; ++col) {
        y_row[col] = x_row[col] * inv_rms * gamma[col];
      }
    }
    return;
  }
  if (input.device != DeviceType::kCUDA || weight.device != DeviceType::kCUDA ||
      output.device != DeviceType::kCUDA) {
    throw std::runtime_error("LaunchRmsNorm requires all tensors on the same device");
  }
  if (rows == 0 || hidden_size == 0) {
    return;
  }

  constexpr int threads = 256;
  RmsNormKernel<<<static_cast<unsigned int>(rows), threads, 0, stream>>>(
      static_cast<const float*>(input.data),
      static_cast<const float*>(weight.data),
      eps,
      hidden_size,
      rows,
      static_cast<float*>(output.data));
  MYTRUE_CUDA_CHECK(cudaGetLastError());
}

}  // namespace mytrue_vllm
