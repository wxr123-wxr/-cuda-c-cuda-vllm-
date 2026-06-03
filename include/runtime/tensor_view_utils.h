#pragma once

#include <cstdint>
#include <initializer_list>

#include "runtime/tensor.h"

namespace mytrue_vllm {

inline TensorView MakeCpuTensor(
    float* data,
    std::initializer_list<std::int64_t> shape) {
  TensorView tensor;
  tensor.data = data;
  tensor.dtype = DType::kFloat32;
  tensor.device = DeviceType::kCPU;
  tensor.shape.assign(shape.begin(), shape.end());
  return tensor;
}

inline TensorView MakeCpuTensor(
    const float* data,
    std::initializer_list<std::int64_t> shape) {
  return MakeCpuTensor(const_cast<float*>(data), shape);
}

inline TensorView MakeCudaTensor(
    float* data,
    std::initializer_list<std::int64_t> shape) {
  TensorView tensor;
  tensor.data = data;
  tensor.dtype = DType::kFloat32;
  tensor.device = DeviceType::kCUDA;
  tensor.shape.assign(shape.begin(), shape.end());
  return tensor;
}

inline TensorView MakeCudaTensor(
    const float* data,
    std::initializer_list<std::int64_t> shape) {
  return MakeCudaTensor(const_cast<float*>(data), shape);
}

}  // namespace mytrue_vllm
