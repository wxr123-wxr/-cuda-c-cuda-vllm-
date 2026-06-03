#pragma once

#include <cstddef>

#include "runtime/device_buffer.h"

namespace mytrue_vllm {

class WorkspaceManager {
 public:
  void* Request(std::size_t bytes);

 private:
  DeviceBuffer buffer_;
};

}  // namespace mytrue_vllm
