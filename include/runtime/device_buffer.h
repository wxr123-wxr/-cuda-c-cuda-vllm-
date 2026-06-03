#pragma once

#include <cstddef>

#include <cuda_runtime.h>

namespace mytrue_vllm {

class DeviceBuffer {
 public:
  DeviceBuffer() = default;
  ~DeviceBuffer();

  DeviceBuffer(const DeviceBuffer&) = delete;
  DeviceBuffer& operator=(const DeviceBuffer&) = delete;

  DeviceBuffer(DeviceBuffer&& other) noexcept;
  DeviceBuffer& operator=(DeviceBuffer&& other) noexcept;

  void AllocateBytes(std::size_t bytes);
  void ReserveBytes(std::size_t bytes);
  void CopyFromHost(const void* src, std::size_t bytes);
  void CopyFromHostAsync(const void* src, std::size_t bytes, cudaStream_t stream);
  void CopyToHost(void* dst, std::size_t bytes) const;
  void CopyToHostAsync(void* dst, std::size_t bytes, cudaStream_t stream) const;
  void* data();
  const void* data() const;
  std::size_t size_bytes() const;

 private:
  void Release();

  void* ptr_ = nullptr;
  std::size_t size_bytes_ = 0;
};

}  // namespace mytrue_vllm
