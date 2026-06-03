#include "kernels/launchers.h"

#include <cmath>
#include <cstddef>
#include <stdexcept>

#include <cuda_runtime.h>

#include "common/cuda_utils.h"

namespace mytrue_vllm {
namespace {

std::size_t NumElements(const TensorView& tensor) {
  std::size_t count = 1;
  for (const std::int64_t dim : tensor.shape) {
    if (dim < 0) {
      throw std::runtime_error("tensor shape must be non-negative");
    }
    count *= static_cast<std::size_t>(dim);
  }
  return count;
}

std::size_t RowCount(const TensorView& tensor) {
  if (tensor.shape.size() < 2) {
    throw std::runtime_error("tensor must be rank-2 or higher");
  }
  std::size_t rows = 1;
  for (std::size_t idx = 0; idx + 1 < tensor.shape.size(); ++idx) {
    rows *= static_cast<std::size_t>(tensor.shape[idx]);
  }
  return rows;
}

__global__ void AddBiasKernel(float* matrix, const float* bias, std::size_t rows, std::size_t cols) {
  const std::size_t linear_idx =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t total = rows * cols;
  if (linear_idx >= total) {
    return;
  }
  const std::size_t col = linear_idx % cols;
  matrix[linear_idx] += bias[col];
}

__global__ void ResidualAddKernel(
    float* target,
    const float* update,
    std::size_t total) {
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) {
    return;
  }
  target[idx] += update[idx];
}

__global__ void SiluMulKernel(
    const float* gate,
    const float* up,
    float* output,
    std::size_t total) {
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) {
    return;
  }
  const float gate_value = gate[idx];
  const float sigmoid = 1.0f / (1.0f + expf(-gate_value));
  output[idx] = gate_value * sigmoid * up[idx];
}

}  // namespace

void LaunchAddBias(TensorView matrix, const TensorView& bias) {
  LaunchAddBias(matrix, bias, nullptr);
}

void LaunchAddBias(TensorView matrix, const TensorView& bias, cudaStream_t stream) {
  if (matrix.dtype != DType::kFloat32 || bias.dtype != DType::kFloat32) {
    throw std::runtime_error("LaunchAddBias only supports float32");
  }
  if (matrix.shape.size() < 2 || bias.shape.size() != 1) {
    throw std::runtime_error("LaunchAddBias expects a matrix and rank-1 bias");
  }
  const std::size_t cols = static_cast<std::size_t>(matrix.shape.back());
  if (cols != static_cast<std::size_t>(bias.shape[0])) {
    throw std::runtime_error("LaunchAddBias received incompatible shapes");
  }

  const std::size_t rows = RowCount(matrix);
  if (matrix.device == DeviceType::kCPU && bias.device == DeviceType::kCPU) {
    auto* matrix_ptr = static_cast<float*>(matrix.data);
    const auto* bias_ptr = static_cast<const float*>(bias.data);
    for (std::size_t row = 0; row < rows; ++row) {
      float* row_ptr = matrix_ptr + row * cols;
      for (std::size_t col = 0; col < cols; ++col) {
        row_ptr[col] += bias_ptr[col];
      }
    }
    return;
  }
  if (matrix.device != DeviceType::kCUDA || bias.device != DeviceType::kCUDA) {
    throw std::runtime_error("LaunchAddBias requires all tensors on the same device");
  }

  const std::size_t total = rows * cols;
  if (total == 0) {
    return;
  }

  constexpr int threads = 256;
  const int blocks = static_cast<int>((total + threads - 1) / threads);
  AddBiasKernel<<<blocks, threads, 0, stream>>>(
      static_cast<float*>(matrix.data),
      static_cast<const float*>(bias.data),
      rows,
      cols);
  MYTRUE_CUDA_CHECK(cudaGetLastError());
}

void LaunchResidualAdd(TensorView target, const TensorView& update) {
  LaunchResidualAdd(target, update, nullptr);
}

void LaunchResidualAdd(TensorView target, const TensorView& update, cudaStream_t stream) {
  if (target.dtype != DType::kFloat32 || update.dtype != DType::kFloat32) {
    throw std::runtime_error("LaunchResidualAdd only supports float32");
  }
  if (target.shape != update.shape) {
    throw std::runtime_error("LaunchResidualAdd requires matching shapes");
  }

  const std::size_t total = NumElements(target);
  if (target.device == DeviceType::kCPU && update.device == DeviceType::kCPU) {
    auto* target_ptr = static_cast<float*>(target.data);
    const auto* update_ptr = static_cast<const float*>(update.data);
    for (std::size_t idx = 0; idx < total; ++idx) {
      target_ptr[idx] += update_ptr[idx];
    }
    return;
  }
  if (target.device != DeviceType::kCUDA || update.device != DeviceType::kCUDA) {
    throw std::runtime_error("LaunchResidualAdd requires all tensors on the same device");
  }
  if (total == 0) {
    return;
  }

  constexpr int threads = 256;
  const int blocks = static_cast<int>((total + threads - 1) / threads);
  ResidualAddKernel<<<blocks, threads, 0, stream>>>(
      static_cast<float*>(target.data),
      static_cast<const float*>(update.data),
      total);
  MYTRUE_CUDA_CHECK(cudaGetLastError());
}

void LaunchSiluMul(const TensorView& gate, const TensorView& up, TensorView output) {
  LaunchSiluMul(gate, up, output, nullptr);
}

void LaunchSiluMul(
    const TensorView& gate,
    const TensorView& up,
    TensorView output,
    cudaStream_t stream) {
  if (gate.dtype != DType::kFloat32 || up.dtype != DType::kFloat32 ||
      output.dtype != DType::kFloat32) {
    throw std::runtime_error("LaunchSiluMul only supports float32");
  }
  if (gate.shape != up.shape || gate.shape != output.shape) {
    throw std::runtime_error("LaunchSiluMul requires matching shapes");
  }

  const std::size_t total = NumElements(gate);
  if (gate.device == DeviceType::kCPU && up.device == DeviceType::kCPU &&
      output.device == DeviceType::kCPU) {
    const auto* gate_ptr = static_cast<const float*>(gate.data);
    const auto* up_ptr = static_cast<const float*>(up.data);
    auto* output_ptr = static_cast<float*>(output.data);
    for (std::size_t idx = 0; idx < total; ++idx) {
      const float gate_value = gate_ptr[idx];
      const float sigmoid = 1.0f / (1.0f + std::exp(-gate_value));
      output_ptr[idx] = gate_value * sigmoid * up_ptr[idx];
    }
    return;
  }
  if (gate.device != DeviceType::kCUDA || up.device != DeviceType::kCUDA ||
      output.device != DeviceType::kCUDA) {
    throw std::runtime_error("LaunchSiluMul requires all tensors on the same device");
  }
  if (total == 0) {
    return;
  }

  constexpr int threads = 256;
  const int blocks = static_cast<int>((total + threads - 1) / threads);
  SiluMulKernel<<<blocks, threads, 0, stream>>>(
      static_cast<const float*>(gate.data),
      static_cast<const float*>(up.data),
      static_cast<float*>(output.data),
      total);
  MYTRUE_CUDA_CHECK(cudaGetLastError());
}

}  // namespace mytrue_vllm
