#pragma once

#include <cstdint>
#include <vector>

#include "common/types.h"

namespace mytrue_vllm {

struct TensorView {
  void* data = nullptr;
  DType dtype = DType::kFloat16;
  DeviceType device = DeviceType::kCUDA;
  std::vector<std::int64_t> shape;
  std::vector<std::int64_t> stride;
};

}  // namespace mytrue_vllm
