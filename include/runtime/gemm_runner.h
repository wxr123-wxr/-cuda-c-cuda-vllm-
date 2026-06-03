#pragma once

#include <cublas_v2.h>
#include <cuda_runtime.h>

namespace mytrue_vllm {

class GemmRunner {
 public:
  GemmRunner();
  ~GemmRunner();

  GemmRunner(const GemmRunner&) = delete;
  GemmRunner& operator=(const GemmRunner&) = delete;

  void MatMulFp32(const float* a, const float* b, float* c, int m, int n, int k);
  void MatMulFp32(
      const float* a,
      const float* b,
      float* c,
      int m,
      int n,
      int k,
      cudaStream_t stream);

 private:
  cublasHandle_t handle_{};
};

}  // namespace mytrue_vllm
