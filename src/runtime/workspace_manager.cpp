#include "runtime/workspace_manager.h"

namespace mytrue_vllm {

void* WorkspaceManager::Request(std::size_t bytes) {
  if (buffer_.size_bytes() < bytes) {
    buffer_.AllocateBytes(bytes);
  }
  return buffer_.data();
}

}  // namespace mytrue_vllm
