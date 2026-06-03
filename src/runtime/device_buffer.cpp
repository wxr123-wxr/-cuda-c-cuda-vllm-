#include "runtime/device_buffer.h"

#include "common/cuda_utils.h"

namespace mytrue_vllm {

namespace {

void ValidateCopyArguments(const void* ptr, const void* other_ptr, std::size_t capacity, std::size_t bytes) {
  if (bytes == 0) {
    return;
  }
  if (ptr == nullptr) {
    throw std::runtime_error("device buffer is not allocated");
  }
  if (other_ptr == nullptr) {
    throw std::runtime_error("copy source or destination is null");
  }
  if (bytes > capacity) {
    throw std::runtime_error("copy size exceeds device buffer capacity");
  }
}

}  // namespace

DeviceBuffer::~DeviceBuffer() {
  Release();
}

DeviceBuffer::DeviceBuffer(DeviceBuffer&& other) noexcept
    : ptr_(other.ptr_), size_bytes_(other.size_bytes_) {
  other.ptr_ = nullptr;
  other.size_bytes_ = 0;
}

DeviceBuffer& DeviceBuffer::operator=(DeviceBuffer&& other) noexcept {
  if (this != &other) {
    Release();
    ptr_ = other.ptr_;
    size_bytes_ = other.size_bytes_;
    other.ptr_ = nullptr;
    other.size_bytes_ = 0;
  }
  return *this;
}

void DeviceBuffer::AllocateBytes(std::size_t bytes) {
  if (bytes == 0) {
    Release();
    return;
  }
  if (ptr_ != nullptr && size_bytes_ == bytes) {
    return;
  }

  Release();
  MYTRUE_CUDA_CHECK(cudaMalloc(&ptr_, bytes));
  size_bytes_ = bytes;
}

void DeviceBuffer::ReserveBytes(std::size_t bytes) {
  if (bytes <= size_bytes_) {
    return;
  }
  AllocateBytes(bytes);
}

void DeviceBuffer::CopyFromHost(const void* src, std::size_t bytes) {
  ValidateCopyArguments(ptr_, src, size_bytes_, bytes);
  MYTRUE_CUDA_CHECK(cudaMemcpy(ptr_, src, bytes, cudaMemcpyHostToDevice));
}

void DeviceBuffer::CopyFromHostAsync(const void* src, std::size_t bytes, cudaStream_t stream) {
  ValidateCopyArguments(ptr_, src, size_bytes_, bytes);
  MYTRUE_CUDA_CHECK(cudaMemcpyAsync(ptr_, src, bytes, cudaMemcpyHostToDevice, stream));
}

void DeviceBuffer::CopyToHost(void* dst, std::size_t bytes) const {
  ValidateCopyArguments(ptr_, dst, size_bytes_, bytes);
  MYTRUE_CUDA_CHECK(cudaMemcpy(dst, ptr_, bytes, cudaMemcpyDeviceToHost));
}

void DeviceBuffer::CopyToHostAsync(void* dst, std::size_t bytes, cudaStream_t stream) const {
  ValidateCopyArguments(ptr_, dst, size_bytes_, bytes);
  MYTRUE_CUDA_CHECK(cudaMemcpyAsync(dst, ptr_, bytes, cudaMemcpyDeviceToHost, stream));
}

void* DeviceBuffer::data() {
  return ptr_;
}

const void* DeviceBuffer::data() const {
  return ptr_;
}

std::size_t DeviceBuffer::size_bytes() const {
  return size_bytes_;
}

void DeviceBuffer::Release() {
  if (ptr_ != nullptr) {
    cudaFree(ptr_);
    ptr_ = nullptr;
    size_bytes_ = 0;
  }
}

}  // namespace mytrue_vllm
