#include "kernels/launchers.h"

#include <stdexcept>

#include "common/cuda_utils.h"

namespace mytrue_vllm {

__global__ void GreedyArgmaxKernel(const float* logits, int vocab_size, int* out) {
  int best_idx = 0;
  float best_val = logits[0];
  for (int i = 1; i < vocab_size; ++i) {
    if (logits[i] > best_val) {
      best_val = logits[i];
      best_idx = i;
    }
  }
  out[0] = best_idx;
}

void LaunchGreedyArgmax(
    const float* logits_device,
    std::int32_t vocab_size,
    cudaStream_t stream,
    std::int32_t* output_token_device) {
  if (logits_device == nullptr || output_token_device == nullptr) {
    throw std::runtime_error("LaunchGreedyArgmax received a null device pointer");
  }
  if (vocab_size <= 0) {
    throw std::runtime_error("LaunchGreedyArgmax requires a positive vocab size");
  }

  GreedyArgmaxKernel<<<1, 1, 0, stream>>>(
      logits_device,
      static_cast<int>(vocab_size),
      reinterpret_cast<int*>(output_token_device));
  MYTRUE_CUDA_CHECK(cudaGetLastError());
}

int LaunchGreedySampleForTest(const float* logits, std::int32_t vocab_size) {
  int* d_out = nullptr;
  MYTRUE_CUDA_CHECK(cudaMalloc(&d_out, sizeof(int)));
  LaunchGreedyArgmax(logits, vocab_size, nullptr, d_out);
  MYTRUE_CUDA_CHECK(cudaDeviceSynchronize());

  int out = -1;
  MYTRUE_CUDA_CHECK(cudaMemcpy(&out, d_out, sizeof(int), cudaMemcpyDeviceToHost));
  MYTRUE_CUDA_CHECK(cudaFree(d_out));
  return out;
}

}  // namespace mytrue_vllm
