#include <cmath>
#include <stdexcept>
#include <vector>

#include <cuda_runtime.h>

#include "common/cuda_utils.h"
#include "runtime/device_buffer.h"
#include "runtime/gemm_runner.h"

int main() {
  mytrue_vllm::DeviceBuffer a;
  mytrue_vllm::DeviceBuffer b;
  mytrue_vllm::DeviceBuffer c;

  a.AllocateBytes(4 * sizeof(float));
  b.AllocateBytes(4 * sizeof(float));
  c.AllocateBytes(4 * sizeof(float));

  std::vector<float> host_a{1.0f, 2.0f, 3.0f, 4.0f};
  std::vector<float> host_b{5.0f, 6.0f, 7.0f, 8.0f};
  a.CopyFromHost(host_a.data(), a.size_bytes());
  b.CopyFromHost(host_b.data(), b.size_bytes());

  mytrue_vllm::GemmRunner gemm;
  gemm.MatMulFp32(
      static_cast<const float*>(a.data()),
      static_cast<const float*>(b.data()),
      static_cast<float*>(c.data()),
      2,
      2,
      2);

  std::vector<float> host_c(4, 0.0f);
  c.CopyToHost(host_c.data(), c.size_bytes());
  if (std::fabs(host_c[0] - 19.0f) > 1e-4f ||
      std::fabs(host_c[3] - 50.0f) > 1e-4f) {
    throw std::runtime_error("default-stream gemm output mismatch");
  }

  cudaStream_t stream = nullptr;
  MYTRUE_CUDA_CHECK(cudaStreamCreate(&stream));
  gemm.MatMulFp32(
      static_cast<const float*>(a.data()),
      static_cast<const float*>(b.data()),
      static_cast<float*>(c.data()),
      2,
      2,
      2,
      stream);

  std::vector<float> host_c_stream(4, 0.0f);
  c.CopyToHostAsync(host_c_stream.data(), c.size_bytes(), stream);
  MYTRUE_CUDA_CHECK(cudaStreamSynchronize(stream));
  MYTRUE_CUDA_CHECK(cudaStreamDestroy(stream));

  if (std::fabs(host_c_stream[0] - 19.0f) > 1e-4f ||
      std::fabs(host_c_stream[3] - 50.0f) > 1e-4f) {
    throw std::runtime_error("explicit-stream gemm output mismatch");
  }

  return 0;
}
