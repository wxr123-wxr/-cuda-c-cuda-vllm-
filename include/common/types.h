#pragma once

#include <cstdint>

namespace mytrue_vllm {

enum class DType : std::int32_t {
  kFloat16 = 0,
  kFloat32 = 1,
  kInt32 = 2,
};

enum class DeviceType : std::int32_t {
  kCPU = 0,
  kCUDA = 1,
};

}  // namespace mytrue_vllm
