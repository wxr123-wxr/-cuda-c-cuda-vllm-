#include <stdexcept>

#include "common/types.h"

int main() {
  if (static_cast<int>(mytrue_vllm::DType::kFloat16) != 0) {
    throw std::runtime_error("unexpected dtype enum value");
  }
  if (static_cast<int>(mytrue_vllm::DeviceType::kCUDA) != 1) {
    throw std::runtime_error("unexpected device enum value");
  }
  return 0;
}
