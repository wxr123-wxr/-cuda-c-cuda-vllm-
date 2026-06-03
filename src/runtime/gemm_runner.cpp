#include "runtime/gemm_runner.h"

#include <stdexcept>

namespace mytrue_vllm {

GemmRunner::GemmRunner() {
  if (cublasCreate(&handle_) != CUBLAS_STATUS_SUCCESS) {
    throw std::runtime_error("failed to create cuBLAS handle");
  }
}

GemmRunner::~GemmRunner() {
  if (handle_ != nullptr) {
    cublasDestroy(handle_);
  }
}

void GemmRunner::MatMulFp32(
    const float* a,
    const float* b,
    float* c,
    int m,
    int n,
    int k) {
  MatMulFp32(a, b, c, m, n, k, nullptr);
}

void GemmRunner::MatMulFp32(
    const float* a,
    const float* b,
    float* c,
    int m,
    int n,
    int k,
    cudaStream_t stream) {
  if (cublasSetStream(handle_, stream) != CUBLAS_STATUS_SUCCESS) {
    throw std::runtime_error("failed to bind cuBLAS handle to stream");
  }

  const float alpha = 1.0f;
  const float beta = 0.0f;
  const cublasStatus_t status = cublasSgemm(
      handle_,
      CUBLAS_OP_N,
      CUBLAS_OP_N,
      n,
      m,
      k,
      &alpha,
      b,
      n,
      a,
      k,
      &beta,
      c,
      n);
  if (status != CUBLAS_STATUS_SUCCESS) {
    throw std::runtime_error("cublasSgemm failed");
  }
}

}  // namespace mytrue_vllm
