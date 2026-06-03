#pragma once

#include <stdexcept>

#include <cuda_runtime.h>

#define MYTRUE_CUDA_CHECK(expr)                                             \
  do {                                                                      \
    cudaError_t status__ = (expr);                                          \
    if (status__ != cudaSuccess) {                                          \
      throw std::runtime_error(cudaGetErrorString(status__));               \
    }                                                                       \
  } while (0)
