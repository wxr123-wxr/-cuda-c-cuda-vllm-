#include <cmath>
#include <cstdint>
#include <exception>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include <cuda_runtime.h>

#include "kernels/launchers.h"
#include "runtime/device_buffer.h"

namespace {

using mytrue_vllm::DType;
using mytrue_vllm::DeviceBuffer;
using mytrue_vllm::DeviceType;
using mytrue_vllm::TensorView;

TensorView MakeCpuTensor(
    std::vector<float>& data,
    std::initializer_list<std::int64_t> shape) {
  TensorView tensor;
  tensor.data = data.data();
  tensor.dtype = DType::kFloat32;
  tensor.device = DeviceType::kCPU;
  tensor.shape.assign(shape.begin(), shape.end());
  return tensor;
}

struct DeviceTensor {
  DeviceBuffer buffer;
  TensorView view;

  DeviceTensor(
      const std::vector<float>& host,
      std::initializer_list<std::int64_t> shape) {
    buffer.AllocateBytes(host.size() * sizeof(float));
    if (!host.empty()) {
      buffer.CopyFromHost(host.data(), host.size() * sizeof(float));
    }
    view.data = buffer.data();
    view.dtype = DType::kFloat32;
    view.device = DeviceType::kCUDA;
    view.shape.assign(shape.begin(), shape.end());
  }

  explicit DeviceTensor(std::size_t element_count, std::initializer_list<std::int64_t> shape) {
    buffer.AllocateBytes(element_count * sizeof(float));
    view.data = buffer.data();
    view.dtype = DType::kFloat32;
    view.device = DeviceType::kCUDA;
    view.shape.assign(shape.begin(), shape.end());
  }

  std::vector<float> CopyToHost(std::size_t element_count) const {
    std::vector<float> host(element_count, 0.0f);
    if (element_count > 0) {
      buffer.CopyToHost(host.data(), element_count * sizeof(float));
    }
    return host;
  }
};

bool CanRunCudaPrimitiveTests() {
  int device_count = 0;
  const cudaError_t status = cudaGetDeviceCount(&device_count);
  if (status != cudaSuccess) {
    std::cerr << "Skipping CUDA primitive tests: "
              << cudaGetErrorString(status) << '\n';
    static_cast<void>(cudaGetLastError());
    return false;
  }
  if (device_count <= 0) {
    std::cerr << "Skipping CUDA primitive tests: no CUDA device available\n";
    return false;
  }
  return true;
}

void ExpectVectorEquals(
    const std::vector<float>& actual,
    const std::vector<float>& expected,
    const std::string& context) {
  if (actual != expected) {
    throw std::runtime_error(context);
  }
}

void ExpectAllClose(
    const std::vector<float>& actual,
    const std::vector<float>& expected,
    float tolerance,
    const std::string& context) {
  if (actual.size() != expected.size()) {
    throw std::runtime_error(
        context + " size mismatch: actual=" + std::to_string(actual.size()) +
        " expected=" + std::to_string(expected.size()));
  }

  for (std::size_t idx = 0; idx < actual.size(); ++idx) {
    if (std::fabs(actual[idx] - expected[idx]) > tolerance) {
      throw std::runtime_error(
          context + " mismatch at index " + std::to_string(idx) +
          ": actual=" + std::to_string(actual[idx]) +
          " expected=" + std::to_string(expected[idx]));
    }
  }
}

void TestGreedySamplerSmoke() {
  std::vector<float> logits{1.0f, 4.0f, 2.0f, 3.0f};
  DeviceBuffer d_logits;
  d_logits.AllocateBytes(logits.size() * sizeof(float));
  d_logits.CopyFromHost(logits.data(), logits.size() * sizeof(float));

  const int token = mytrue_vllm::LaunchGreedySampleForTest(
      static_cast<const float*>(d_logits.data()),
      4);
  if (token != 1) {
    throw std::runtime_error("greedy sampler mismatch");
  }
}

void TestEmbeddingGatherCpuMatchesCuda() {
  constexpr std::int32_t num_tokens = 4;
  constexpr std::int32_t hidden_size = 4;
  std::vector<float> embedding_table{
      0.0f, 1.0f, 2.0f, 3.0f,
      10.0f, 11.0f, 12.0f, 13.0f,
      20.0f, 21.0f, 22.0f, 23.0f,
      30.0f, 31.0f, 32.0f, 33.0f,
      40.0f, 41.0f, 42.0f, 43.0f,
  };
  std::vector<std::int32_t> token_ids{3, 1, 4, 0};
  std::vector<float> cpu_output(num_tokens * hidden_size, 0.0f);

  mytrue_vllm::LaunchEmbeddingGather(
      MakeCpuTensor(embedding_table, {5, hidden_size}),
      token_ids.data(),
      num_tokens,
      MakeCpuTensor(cpu_output, {num_tokens, hidden_size}));

  DeviceTensor device_table(embedding_table, {5, hidden_size});
  DeviceTensor device_output(cpu_output.size(), {num_tokens, hidden_size});
  mytrue_vllm::LaunchEmbeddingGather(
      device_table.view,
      token_ids.data(),
      num_tokens,
      device_output.view);

  ExpectAllClose(
      device_output.CopyToHost(cpu_output.size()),
      cpu_output,
      1e-6f,
      "LaunchEmbeddingGather CPU/CUDA mismatch");
}

void TestRmsNormCpuMatchesCuda() {
  constexpr std::int32_t rows = 3;
  constexpr std::int32_t hidden_size = 4;
  std::vector<float> input{
      0.5f, -1.0f, 1.5f, -2.0f,
      2.0f, -0.5f, 0.25f, 1.25f,
      -1.5f, 2.5f, -3.0f, 0.75f,
  };
  std::vector<float> weight{1.0f, 0.5f, 1.5f, 2.0f};
  std::vector<float> cpu_output(input.size(), 0.0f);

  mytrue_vllm::LaunchRmsNorm(
      MakeCpuTensor(input, {rows, hidden_size}),
      MakeCpuTensor(weight, {hidden_size}),
      1e-5f,
      MakeCpuTensor(cpu_output, {rows, hidden_size}));

  DeviceTensor device_input(input, {rows, hidden_size});
  DeviceTensor device_weight(weight, {hidden_size});
  DeviceTensor device_output(cpu_output.size(), {rows, hidden_size});
  mytrue_vllm::LaunchRmsNorm(
      device_input.view,
      device_weight.view,
      1e-5f,
      device_output.view);

  ExpectAllClose(
      device_output.CopyToHost(cpu_output.size()),
      cpu_output,
      1e-5f,
      "LaunchRmsNorm CPU/CUDA mismatch");
}

void TestRoPECpuMatchesCuda() {
  constexpr std::int32_t seq_len = 3;
  constexpr std::int32_t q_heads = 2;
  constexpr std::int32_t k_heads = 1;
  constexpr std::int32_t head_dim = 4;
  std::vector<float> cpu_q{
      0.2f, 0.4f, -0.6f, 0.8f,
      -1.0f, 1.2f, -1.4f, 1.6f,
      1.1f, -1.3f, 1.5f, -1.7f,
      0.9f, -0.7f, 0.5f, -0.3f,
      -0.2f, 0.6f, -1.0f, 1.4f,
      1.8f, -2.2f, 2.6f, -3.0f,
  };
  std::vector<float> cpu_k{
      -0.5f, 0.75f, -1.0f, 1.25f,
      1.5f, -1.75f, 2.0f, -2.25f,
      -2.5f, 2.75f, -3.0f, 3.25f,
  };
  std::vector<std::int32_t> positions{0, 2, 5};
  const std::vector<float> q_input = cpu_q;
  const std::vector<float> k_input = cpu_k;

  mytrue_vllm::LaunchRoPE(
      MakeCpuTensor(cpu_q, {seq_len, q_heads, head_dim}),
      MakeCpuTensor(cpu_k, {seq_len, k_heads, head_dim}),
      positions.data(),
      10000.0f);

  DeviceTensor device_q(q_input, {seq_len, q_heads, head_dim});
  DeviceTensor device_k(k_input, {seq_len, k_heads, head_dim});
  mytrue_vllm::LaunchRoPE(
      device_q.view,
      device_k.view,
      positions.data(),
      10000.0f);

  ExpectAllClose(
      device_q.CopyToHost(cpu_q.size()),
      cpu_q,
      1e-5f,
      "LaunchRoPE q CPU/CUDA mismatch");
  ExpectAllClose(
      device_k.CopyToHost(cpu_k.size()),
      cpu_k,
      1e-5f,
      "LaunchRoPE k CPU/CUDA mismatch");
}

void TestElementwiseCpuMatchesCuda() {
  constexpr std::int32_t rows = 3;
  constexpr std::int32_t cols = 4;
  std::vector<float> add_bias_cpu{
      0.1f, 0.2f, 0.3f, 0.4f,
      -0.5f, -0.6f, -0.7f, -0.8f,
      1.0f, 1.1f, 1.2f, 1.3f,
  };
  std::vector<float> residual_target_cpu{
      0.5f, -1.0f, 1.5f, -2.0f,
      2.5f, -3.0f, 3.5f, -4.0f,
      4.5f, -5.0f, 5.5f, -6.0f,
  };
  std::vector<float> residual_update{
      -0.1f, 0.2f, -0.3f, 0.4f,
      0.5f, -0.6f, 0.7f, -0.8f,
      -0.9f, 1.0f, -1.1f, 1.2f,
  };
  std::vector<float> gate{
      -1.0f, -0.5f, 0.0f, 0.5f,
      1.0f, 1.5f, 2.0f, 2.5f,
      -2.0f, -1.5f, 3.0f, 3.5f,
  };
  std::vector<float> up{
      0.25f, 0.5f, 0.75f, 1.0f,
      -1.25f, -1.5f, -1.75f, -2.0f,
      2.25f, 2.5f, 2.75f, 3.0f,
  };
  std::vector<float> bias{0.01f, -0.02f, 0.03f, -0.04f};
  std::vector<float> silu_cpu(gate.size(), 0.0f);

  mytrue_vllm::LaunchAddBias(
      MakeCpuTensor(add_bias_cpu, {rows, cols}),
      MakeCpuTensor(bias, {cols}));
  mytrue_vllm::LaunchResidualAdd(
      MakeCpuTensor(residual_target_cpu, {rows, cols}),
      MakeCpuTensor(residual_update, {rows, cols}));
  mytrue_vllm::LaunchSiluMul(
      MakeCpuTensor(gate, {rows, cols}),
      MakeCpuTensor(up, {rows, cols}),
      MakeCpuTensor(silu_cpu, {rows, cols}));

  DeviceTensor add_bias_cuda{
      std::vector<float>{
          0.1f, 0.2f, 0.3f, 0.4f,
          -0.5f, -0.6f, -0.7f, -0.8f,
          1.0f, 1.1f, 1.2f, 1.3f,
      },
      {rows, cols}};
  DeviceTensor residual_target_cuda{
      std::vector<float>{
          0.5f, -1.0f, 1.5f, -2.0f,
          2.5f, -3.0f, 3.5f, -4.0f,
          4.5f, -5.0f, 5.5f, -6.0f,
      },
      {rows, cols}};
  DeviceTensor residual_update_cuda(residual_update, {rows, cols});
  DeviceTensor gate_cuda(gate, {rows, cols});
  DeviceTensor up_cuda(up, {rows, cols});
  DeviceTensor bias_cuda(bias, {cols});
  DeviceTensor silu_cuda(gate.size(), {rows, cols});

  mytrue_vllm::LaunchAddBias(add_bias_cuda.view, bias_cuda.view);
  mytrue_vllm::LaunchResidualAdd(
      residual_target_cuda.view,
      residual_update_cuda.view);
  mytrue_vllm::LaunchSiluMul(gate_cuda.view, up_cuda.view, silu_cuda.view);

  ExpectAllClose(
      add_bias_cuda.CopyToHost(add_bias_cpu.size()),
      add_bias_cpu,
      1e-6f,
      "LaunchAddBias CPU/CUDA mismatch");
  ExpectAllClose(
      residual_target_cuda.CopyToHost(residual_target_cpu.size()),
      residual_target_cpu,
      1e-6f,
      "LaunchResidualAdd CPU/CUDA mismatch");
  ExpectAllClose(
      silu_cuda.CopyToHost(silu_cpu.size()),
      silu_cpu,
      1e-5f,
      "LaunchSiluMul CPU/CUDA mismatch");
}

void TestEmptyElementwiseNoOpOnCpuAndCuda() {
  constexpr std::int32_t rows = 0;
  constexpr std::int32_t cols = 4;
  std::vector<float> empty_matrix;
  std::vector<float> empty_update;
  std::vector<float> empty_gate;
  std::vector<float> empty_up;
  std::vector<float> empty_output;
  std::vector<float> bias{0.1f, -0.2f, 0.3f, -0.4f};

  mytrue_vllm::LaunchAddBias(
      MakeCpuTensor(empty_matrix, {rows, cols}),
      MakeCpuTensor(bias, {cols}));
  mytrue_vllm::LaunchResidualAdd(
      MakeCpuTensor(empty_matrix, {rows, cols}),
      MakeCpuTensor(empty_update, {rows, cols}));
  mytrue_vllm::LaunchSiluMul(
      MakeCpuTensor(empty_gate, {rows, cols}),
      MakeCpuTensor(empty_up, {rows, cols}),
      MakeCpuTensor(empty_output, {rows, cols}));

  ExpectVectorEquals(empty_matrix, {}, "empty CPU AddBias/ResidualAdd should be no-op");
  ExpectVectorEquals(empty_output, {}, "empty CPU SiluMul should be no-op");

  DeviceTensor empty_matrix_cuda(std::size_t{0}, {rows, cols});
  DeviceTensor empty_update_cuda(std::size_t{0}, {rows, cols});
  DeviceTensor empty_gate_cuda(std::size_t{0}, {rows, cols});
  DeviceTensor empty_up_cuda(std::size_t{0}, {rows, cols});
  DeviceTensor empty_output_cuda(std::size_t{0}, {rows, cols});
  DeviceTensor bias_cuda(bias, {cols});

  mytrue_vllm::LaunchAddBias(empty_matrix_cuda.view, bias_cuda.view);
  mytrue_vllm::LaunchResidualAdd(empty_matrix_cuda.view, empty_update_cuda.view);
  mytrue_vllm::LaunchSiluMul(
      empty_gate_cuda.view,
      empty_up_cuda.view,
      empty_output_cuda.view);

  ExpectVectorEquals(
      empty_matrix_cuda.CopyToHost(0),
      {},
      "empty CUDA AddBias/ResidualAdd should be no-op");
  ExpectVectorEquals(
      empty_output_cuda.CopyToHost(0),
      {},
      "empty CUDA SiluMul should be no-op");
}

}  // namespace

int main() {
  try {
    if (!CanRunCudaPrimitiveTests()) {
      return 0;
    }
    TestGreedySamplerSmoke();
    TestEmbeddingGatherCpuMatchesCuda();
    TestRmsNormCpuMatchesCuda();
    TestRoPECpuMatchesCuda();
    TestElementwiseCpuMatchesCuda();
    TestEmptyElementwiseNoOpOnCpuAndCuda();
    return 0;
  } catch (const std::exception& ex) {
    std::cerr << ex.what() << '\n';
    return 1;
  }
}
