# Phase 5C Decode-Only Internal Stream-Aware Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 在不改变 `LLMEngine` 外部语义、且不扩展到 prefill 路径的前提下，让 decode-only 路径内部真正显式归属 `compute_stream_`，使 staged decode metadata 的 D2H materialization 与 decode 中的 cuBLAS GEMM 都绑定到 `compute_stream_`，并移除 `GPUWorker` 中的 `cudaStreamSynchronize(metadata_stream_)`。

**Architecture:** 采用已经批准的 leaf-first 显式传流方案。先给 `GemmRunner` 增加显式 `cudaStream_t` 重载，再为 `ModelRunner -> QwenModel -> DecoderLayer` 增加 decode-only internal stream-aware 重载，最后让 `GPUWorker` 使用 `metadata_ready_event_` 串起 `metadata_stream_` 和 `compute_stream_`，通过 stream-aware `MaterializeStagedDecodeMetadata(...)` 和 stream-aware decode 调用链消费 staged metadata。`LLMEngine`、prefill 路径、`embedding/rmsnorm/rope/paged_attention` 的 CPU-tensor 语义，以及 `PagedKVCache::WriteToken(...)` 的 host-side 语义继续保持不变。

**Tech Stack:** `C++17`, `CUDA Runtime`, `cuBLAS`, `CMake`, `ctest`, existing `GPUWorker`, `ExecutionMetadataArena`, `staged_decode_metadata`, `ModelRunner`, `QwenModel`, `DecoderLayer`

---

> 约束说明 1：当前工作区没有 `.git/`。如果执行时 `Test-Path .git` 仍然返回 `False`，则跳过每个 Task 里的 Commit 步骤，直接进入下一个 Task。
>
> 约束说明 2：Phase 5C 只覆盖 decode-only internal stream-aware，不把 prefill 纳入本阶段实现范围。
>
> 约束说明 3：Phase 5C 不是“让 decode 全链路 device-native”。`embedding.cu`、`rmsnorm.cu`、`rope.cu`、`paged_attention.cu` 以及 `PagedKVCache::WriteToken(...)` 继续保留当前 host-owned / CPU-tensor 语义。

## File Map

### Create

- `mytrue_vllm/tests/cpp/test_model_runner_decode_stream.cpp`
  - 为 `ModelRunner` 新增一个 focused C++ 测试，直接覆盖 decode-only internal stream-aware 调用链。

### Modify

- `mytrue_vllm/include/runtime/gemm_runner.h`
  - 为 `GemmRunner` 增加显式 `cudaStream_t` 重载声明。
- `mytrue_vllm/src/runtime/gemm_runner.cpp`
  - 把 cuBLAS handle 在每次 GEMM 调用前显式绑定到目标 stream。
- `mytrue_vllm/tests/cpp/test_runtime_base.cpp`
  - 给 `GemmRunner` 增加 explicit-stream 覆盖。
- `mytrue_vllm/include/runtime/model_runner.h`
  - 增加 decode-only internal stream-aware 重载声明。
- `mytrue_vllm/src/runtime/model_runner.cpp`
  - 把 `compute_stream` 继续向 `QwenModel` 透传。
- `mytrue_vllm/include/model/qwen_model.h`
  - 为 decode-only 路径增加 stream-aware 重载声明。
- `mytrue_vllm/src/model/qwen_model.cpp`
  - 增加 stream-aware `RunLinearHost(...)` helper，并在 paged decode 路径上使用它。
- `mytrue_vllm/include/model/decoder_layer.h`
  - 为 `ForwardDecodePaged(...)` 增加 stream-aware 重载声明。
- `mytrue_vllm/src/model/decoder_layer.cpp`
  - 增加 stream-aware `RunLinearHost(...)` helper，并在 paged decode 路径的 `q/k/v/o/gate/up/down` 线性层上使用它。
- `mytrue_vllm/include/runtime/staged_decode_metadata.h`
  - 为 staged decode metadata materializer 增加显式 stream 重载声明。
- `mytrue_vllm/src/runtime/staged_decode_metadata.cpp`
  - 把 D2H materialization 改为 `cudaMemcpyAsync(..., stream)`，并把同步边界收敛到 materializer 内部。
- `mytrue_vllm/src/runtime/gpu_worker.cpp`
  - 去掉 `cudaStreamSynchronize(metadata_stream_)`，改为 `compute_stream_` 等待 event 后执行 stream-aware materialization 与 stream-aware decode。
- `mytrue_vllm/tests/cpp/test_staged_decode_metadata.cpp`
  - 覆盖显式 stream 的 staged decode metadata materialization。
- `mytrue_vllm/CMakeLists.txt`
  - 注册新的 `test_model_runner_decode_stream` 测试目标。
- `mytrue_vllm/README.md`
  - 更新 Phase 5C 边界说明与新增测试说明。

### Explicitly Do Not Modify

- `mytrue_vllm/src/engine/llm_engine.cpp`
- `mytrue_vllm/src/runtime/execution_metadata_arena.cpp`
- `mytrue_vllm/src/kernels/embedding.cu`
- `mytrue_vllm/src/kernels/rmsnorm.cu`
- `mytrue_vllm/src/kernels/rope.cu`
- `mytrue_vllm/src/kernels/paged_attention.cu`
- `mytrue_vllm/src/memory/paged_kv_cache.cpp`
- prefill 主路径

## Task 1: Make `GemmRunner` Explicitly Stream-Aware

**Files:**
- Modify: `mytrue_vllm/include/runtime/gemm_runner.h`
- Modify: `mytrue_vllm/src/runtime/gemm_runner.cpp`
- Modify: `mytrue_vllm/tests/cpp/test_runtime_base.cpp`

- [ ] **Step 1: 先写 `GemmRunner` 的 failing test**

把 `mytrue_vllm/tests/cpp/test_runtime_base.cpp` 改成下面这版：

```cpp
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
```

- [ ] **Step 2: 运行测试，确认它先失败**

Run:

```powershell
uv tool run --from cmake cmake --build mytrue_vllm/build --config Release --target test_runtime_base
```

Expected:

```text
编译失败，并提示 `GemmRunner::MatMulFp32(...)` 没有接受 `cudaStream_t` 的重载
```

- [ ] **Step 3: 写最小实现，让 `GemmRunner` 支持显式 stream**

把 `mytrue_vllm/include/runtime/gemm_runner.h` 改成：

```cpp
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
```

把 `mytrue_vllm/src/runtime/gemm_runner.cpp` 改成：

```cpp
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
```

- [ ] **Step 4: 重新运行测试，确认显式 stream 工作正常**

Run:

```powershell
uv tool run --from cmake cmake --build mytrue_vllm/build --config Release --target test_runtime_base
uv tool run --from cmake ctest --test-dir mytrue_vllm/build -C Release -R runtime_base -V
```

Expected:

```text
1/1 Test #runtime_base ... Passed
```

- [ ] **Step 5: 记录任务完成状态**

Run:

```powershell
Test-Path .git
```

Expected:

```text
False
```

如果返回 `True`，再执行：

```powershell
git add mytrue_vllm/include/runtime/gemm_runner.h mytrue_vllm/src/runtime/gemm_runner.cpp mytrue_vllm/tests/cpp/test_runtime_base.cpp
git commit -m "feat: make gemm runner stream-aware"
```

## Task 2: Propagate Decode-Only Stream-Aware Overloads Through `ModelRunner -> QwenModel -> DecoderLayer`

**Files:**
- Create: `mytrue_vllm/tests/cpp/test_model_runner_decode_stream.cpp`
- Modify: `mytrue_vllm/CMakeLists.txt`
- Modify: `mytrue_vllm/include/runtime/model_runner.h`
- Modify: `mytrue_vllm/src/runtime/model_runner.cpp`
- Modify: `mytrue_vllm/include/model/qwen_model.h`
- Modify: `mytrue_vllm/src/model/qwen_model.cpp`
- Modify: `mytrue_vllm/include/model/decoder_layer.h`
- Modify: `mytrue_vllm/src/model/decoder_layer.cpp`

- [ ] **Step 1: 先写 focused failing test，并把它注册到 CMake**

新建 `mytrue_vllm/tests/cpp/test_model_runner_decode_stream.cpp`：

```cpp
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <vector>

#include <cuda_runtime.h>

#include "common/cuda_utils.h"
#include "memory/kv_cache_backend.h"
#include "runtime/attention_metadata.h"
#include "runtime/model_runner.h"

int main() {
  try {
    mytrue_vllm::ModelRunner runner;
    runner.Load("mytrue_vllm/tests/fixtures/toy_qwen");
    runner.Prepare(128, mytrue_vllm::KVCacheBackendType::kPaged);

    const std::int32_t sequence_id = runner.CreateSequence();
    const mytrue_vllm::ModelStepOutput prefill_output =
        runner.RunPrefill({1, 2, 3}, sequence_id);
    const mytrue_vllm::PredictedAppendResult prediction =
        runner.PredictAppendTokenSlot(sequence_id);
    const mytrue_vllm::OwnedDecodeAttentionMetadata attention_metadata =
        mytrue_vllm::BuildOwnedDecodeAttentionMetadataFromBlockTable(
            prediction.predicted_block_table,
            prediction.query_position,
            prediction.kv_seq_len);

    cudaStream_t compute_stream = nullptr;
    MYTRUE_CUDA_CHECK(cudaStreamCreate(&compute_stream));
    const mytrue_vllm::ModelStepOutput decode_output = runner.RunDecodeStep(
        prefill_output.argmax_token_id,
        prediction.query_position,
        attention_metadata.view(),
        compute_stream,
        sequence_id);
    MYTRUE_CUDA_CHECK(cudaStreamSynchronize(compute_stream));
    MYTRUE_CUDA_CHECK(cudaStreamDestroy(compute_stream));

    if (!decode_output.has_actual_decode_metadata) {
      throw std::runtime_error("stream-aware decode should still return actual decode metadata");
    }
    if (decode_output.actual_decode_query_position != prediction.query_position) {
      throw std::runtime_error("stream-aware decode should preserve query position");
    }
    if (decode_output.actual_decode_kv_seq_len != prediction.kv_seq_len) {
      throw std::runtime_error("stream-aware decode should preserve kv seq len");
    }
    if (decode_output.actual_decode_block_table != prediction.predicted_block_table) {
      throw std::runtime_error("stream-aware decode should preserve paged block table");
    }

    runner.ReleaseSequence(sequence_id);
    return 0;
  } catch (const std::exception& ex) {
    std::cerr << ex.what() << '\n';
    return 1;
  }
}
```

在 `mytrue_vllm/CMakeLists.txt` 里新增：

```cmake
add_executable(
  test_model_runner_decode_stream
  tests/cpp/test_model_runner_decode_stream.cpp
  src/model/model_config.cpp
  src/model/safetensors_reader.cpp
  src/model/weight_loader.cpp
  src/model/decoder_layer.cpp
  src/model/qwen_model.cpp
  src/memory/continuous_kv_cache.cpp
  src/memory/paged_kv_cache.cpp
  src/runtime/device_buffer.cpp
  src/runtime/workspace_manager.cpp
  src/runtime/gemm_runner.cpp
  src/runtime/model_runner.cpp
  src/kernels/embedding.cu
  src/kernels/rmsnorm.cu
  src/kernels/rope.cu
  src/kernels/dense_attention.cu
  src/kernels/paged_attention.cu
  src/kernels/sampler.cu)
target_link_libraries(
  test_model_runner_decode_stream
  PRIVATE mytrue_vllm_common CUDA::cudart CUDA::cublas)
add_test(NAME model_runner_decode_stream COMMAND test_model_runner_decode_stream)
set_tests_properties(
  model_runner_decode_stream
  PROPERTIES WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/..)
```

- [ ] **Step 2: 运行新测试，确认它先失败**

Run:

```powershell
uv tool run --from cmake cmake -S mytrue_vllm -B mytrue_vllm/build
uv tool run --from cmake cmake --build mytrue_vllm/build --config Release --target test_model_runner_decode_stream
```

Expected:

```text
编译失败，并提示 `ModelRunner::RunDecodeStep(...)` / `QwenModel::ForwardDecodeArgmax(...)` / `DecoderLayer::ForwardDecodePaged(...)` 缺少接受 `cudaStream_t` 的 decode-only 重载
```

- [ ] **Step 3: 写最小实现，把 `compute_stream` 逐层显式下传**

把 `mytrue_vllm/include/runtime/model_runner.h` 改成：

```cpp
#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include <cuda_runtime.h>

#include "memory/continuous_kv_cache.h"
#include "memory/kv_cache_backend.h"
#include "model/qwen_model.h"
#include "runtime/attention_metadata.h"

namespace mytrue_vllm {

class ModelRunner {
 public:
  void Load(const std::string& model_dir);
  void Prepare(
      std::int32_t max_seq_len,
      KVCacheBackendType backend_type = KVCacheBackendType::kPaged);
  std::int32_t CreateSequence();
  void ReleaseSequence(std::int32_t sequence_id);
  ModelStepOutput RunPrefill(
      const std::vector<std::int32_t>& prompt_token_ids,
      std::int32_t sequence_id = -1);
  ModelStepOutput RunPrefillChunk(
      const std::vector<std::int32_t>& prompt_token_ids,
      std::int32_t start,
      std::int32_t end,
      std::int32_t sequence_id = -1);
  ModelStepOutput RunDecodeStep(
      std::int32_t token_id,
      std::int32_t position,
      const DecodeAttentionMetadata& attention_metadata,
      std::int32_t sequence_id = -1);
  ModelStepOutput RunDecodeStep(
      std::int32_t token_id,
      std::int32_t position,
      const DecodeAttentionMetadata& attention_metadata,
      cudaStream_t compute_stream,
      std::int32_t sequence_id = -1);
  ModelStepOutput RunDecodeStep(
      std::int32_t token_id,
      std::int32_t position,
      std::int32_t sequence_id = -1);
  PredictedAppendResult PredictAppendTokenSlot(std::int32_t sequence_id);
  std::vector<std::int32_t> SequencePhysicalBlocks(std::int32_t sequence_id);
  std::vector<std::int32_t> PhysicalBlocksForTokenRange(
      std::int32_t sequence_id,
      std::int32_t start,
      std::int32_t end);

  const ModelConfig& config() const { return model_.config(); }

 private:
  KVCacheBackend& GetKVCacheBackend();

  QwenModel model_;
  std::unique_ptr<KVCacheBackend> kv_cache_;
};

}  // namespace mytrue_vllm
```

把 `mytrue_vllm/src/runtime/model_runner.cpp` 增加这个重载：

```cpp
ModelStepOutput ModelRunner::RunDecodeStep(
    std::int32_t token_id,
    std::int32_t position,
    const DecodeAttentionMetadata& attention_metadata,
    cudaStream_t compute_stream,
    std::int32_t sequence_id) {
  return model_.ForwardDecodeArgmax(
      token_id,
      position,
      attention_metadata,
      GetKVCacheBackend(),
      compute_stream,
      sequence_id);
}
```

把 `mytrue_vllm/include/model/qwen_model.h` 改成：

```cpp
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include <cuda_runtime.h>

#include "memory/kv_cache_backend.h"
#include "model/decoder_layer.h"
#include "model/model_config.h"
#include "runtime/attention_metadata.h"
#include "runtime/gemm_runner.h"
#include "runtime/workspace_manager.h"

namespace mytrue_vllm {

struct ModelStepOutput {
  std::int32_t argmax_token_id = -1;
  std::int32_t processed_tokens = 0;
  std::int32_t kv_cache_seq_len = 0;
  std::int32_t kv_cache_logical_block_count = 0;
  std::string attention_backend;
  std::vector<std::int32_t> actual_decode_block_table;
  std::int32_t actual_decode_query_position = -1;
  std::int32_t actual_decode_kv_seq_len = 0;
  bool has_actual_decode_metadata = false;
};

class QwenModel {
 public:
  void Load(const std::string& model_dir);
  ModelStepOutput ForwardPrefillArgmax(
      const std::vector<std::int32_t>& prompt_token_ids,
      KVCacheBackend& kv_cache,
      std::int32_t sequence_id = -1);
  ModelStepOutput ForwardPrefillChunkArgmax(
      const std::vector<std::int32_t>& prompt_token_ids,
      std::int32_t start,
      std::int32_t end,
      KVCacheBackend& kv_cache,
      std::int32_t sequence_id = -1);
  ModelStepOutput ForwardDecodeArgmax(
      std::int32_t token_id,
      std::int32_t position,
      const DecodeAttentionMetadata& attention_metadata,
      KVCacheBackend& kv_cache,
      std::int32_t sequence_id = -1);
  ModelStepOutput ForwardDecodeArgmax(
      std::int32_t token_id,
      std::int32_t position,
      const DecodeAttentionMetadata& attention_metadata,
      KVCacheBackend& kv_cache,
      cudaStream_t compute_stream,
      std::int32_t sequence_id = -1);
  ModelStepOutput ForwardDecodeArgmax(
      std::int32_t token_id,
      std::int32_t position,
      KVCacheBackend& kv_cache,
      std::int32_t sequence_id = -1);

  const ModelConfig& config() const { return cfg_; }

 private:
  ModelConfig cfg_;
  std::vector<float> embedding_table_host_;
  std::vector<float> final_norm_weight_;
  DeviceLinear lm_head_;
  std::vector<DecoderLayer> layers_;
  GemmRunner gemm_;
  WorkspaceManager input_workspace_;
  WorkspaceManager output_workspace_;
};

}  // namespace mytrue_vllm
```

把 `mytrue_vllm/include/model/decoder_layer.h` 的 paged decode 声明改成：

```cpp
  void ForwardDecodePaged(
      std::vector<float>& hidden_state,
      std::int32_t position,
      const TokenBlockLocation& token_location,
      const DecodeAttentionMetadata& attention_metadata,
      PagedKVCache& kv_cache,
      std::int32_t layer_idx,
      GemmRunner& gemm,
      WorkspaceManager& input_workspace,
      WorkspaceManager& output_workspace,
      cudaStream_t compute_stream) const;
```

在 `mytrue_vllm/src/model/qwen_model.cpp` 的匿名命名空间里新增 stream-aware helper：

```cpp
std::vector<float> RunLinearHost(
    const std::vector<float>& input,
    std::int32_t rows,
    const DeviceLinear& linear,
    GemmRunner& gemm,
    WorkspaceManager& input_workspace,
    WorkspaceManager& output_workspace,
    cudaStream_t stream) {
  if (rows <= 0) {
    return {};
  }

  const std::size_t input_bytes = input.size() * sizeof(float);
  const std::size_t output_bytes =
      static_cast<std::size_t>(rows) * linear.out_features * sizeof(float);
  void* d_input = input_workspace.Request(input_bytes);
  void* d_output = output_workspace.Request(output_bytes);

  MYTRUE_CUDA_CHECK(
      cudaMemcpyAsync(d_input, input.data(), input_bytes, cudaMemcpyHostToDevice, stream));
  gemm.MatMulFp32(
      static_cast<const float*>(d_input),
      static_cast<const float*>(linear.weight_t.data()),
      static_cast<float*>(d_output),
      rows,
      linear.out_features,
      linear.in_features,
      stream);

  std::vector<float> output(static_cast<std::size_t>(rows) * linear.out_features, 0.0f);
  MYTRUE_CUDA_CHECK(
      cudaMemcpyAsync(output.data(), d_output, output_bytes, cudaMemcpyDeviceToHost, stream));
  MYTRUE_CUDA_CHECK(cudaStreamSynchronize(stream));

  if (!linear.bias.empty()) {
    for (std::int32_t row = 0; row < rows; ++row) {
      float* row_ptr = output.data() + static_cast<std::size_t>(row) * linear.out_features;
      for (std::int32_t col = 0; col < linear.out_features; ++col) {
        row_ptr[col] += linear.bias[col];
      }
    }
  }

  return output;
}
```

在 `mytrue_vllm/src/model/qwen_model.cpp` 里新增这个 decode-only 重载：

```cpp
ModelStepOutput QwenModel::ForwardDecodeArgmax(
    std::int32_t token_id,
    std::int32_t position,
    const DecodeAttentionMetadata& attention_metadata,
    KVCacheBackend& kv_cache,
    cudaStream_t compute_stream,
    std::int32_t sequence_id) {
  if (dynamic_cast<ContinuousKVCache*>(&kv_cache) != nullptr) {
    return ForwardDecodeArgmax(
        token_id,
        position,
        attention_metadata,
        kv_cache,
        sequence_id);
  }

  if (position < 0) {
    throw std::runtime_error("decode position must be non-negative");
  }

  const std::int32_t hidden_size = cfg_.hidden_size;
  std::vector<float> hidden_state(hidden_size, 0.0f);
  LaunchEmbeddingGather(
      MakeCpuTensor(embedding_table_host_.data(), {cfg_.vocab_size, hidden_size}),
      &token_id,
      1,
      MakeCpuTensor(hidden_state.data(), {1, hidden_size}));

  auto* paged_cache = dynamic_cast<PagedKVCache*>(&kv_cache);
  if (paged_cache == nullptr) {
    throw std::runtime_error("stream-aware decode overload currently expects paged kv cache");
  }

  const std::int32_t paged_seq_len =
      sequence_id < 0 ? paged_cache->seq_len() : paged_cache->SequenceSeqLen(sequence_id);
  if (paged_cache->num_layers() != cfg_.num_hidden_layers ||
      paged_cache->max_seq_len() < position + 1 || paged_seq_len != position) {
    throw std::runtime_error("kv cache is not ready for decode");
  }
  if (attention_metadata.block_table == nullptr || attention_metadata.num_blocks <= 0 ||
      attention_metadata.query_position < 0 || attention_metadata.kv_seq_len <= 0) {
    throw std::runtime_error("paged decode requires valid attention metadata");
  }

  const TokenBlockLocation token_location =
      sequence_id < 0 ? paged_cache->AppendTokenSlot()
                      : paged_cache->AppendTokenSlot(sequence_id);
  for (std::size_t layer_idx = 0; layer_idx < layers_.size(); ++layer_idx) {
    const auto& layer = layers_[layer_idx];
    layer.ForwardDecodePaged(
        hidden_state,
        position,
        token_location,
        attention_metadata,
        *paged_cache,
        static_cast<std::int32_t>(layer_idx),
        gemm_,
        input_workspace_,
        output_workspace_,
        compute_stream);
  }

  std::int32_t logical_block_count =
      sequence_id < 0 ? paged_cache->logical_block_count()
                      : paged_cache->LogicalBlockCount(sequence_id);
  std::int32_t kv_cache_seq_len =
      sequence_id < 0 ? paged_cache->seq_len()
                      : paged_cache->SequenceSeqLen(sequence_id);

  ModelStepOutput output;
  const OwnedDecodeAttentionMetadata actual_metadata =
      BuildOwnedDecodeAttentionMetadata(*paged_cache, sequence_id, position, position + 1);
  output.actual_decode_block_table = actual_metadata.block_table_storage;
  output.actual_decode_query_position = actual_metadata.query_position;
  output.actual_decode_kv_seq_len = actual_metadata.kv_seq_len;
  output.has_actual_decode_metadata = true;

  std::vector<float> final_hidden(hidden_size, 0.0f);
  LaunchRmsNorm(
      MakeCpuTensor(hidden_state.data(), {1, hidden_size}),
      MakeCpuTensor(final_norm_weight_.data(), {hidden_size}),
      cfg_.rms_norm_eps,
      MakeCpuTensor(final_hidden.data(), {1, hidden_size}));

  const std::vector<float> logits = RunLinearHost(
      final_hidden,
      1,
      lm_head_,
      gemm_,
      input_workspace_,
      output_workspace_,
      compute_stream);

  const auto best_it = std::max_element(logits.begin(), logits.end());
  output.argmax_token_id = static_cast<std::int32_t>(std::distance(logits.begin(), best_it));
  output.processed_tokens = position + 1;
  output.kv_cache_seq_len = kv_cache_seq_len;
  output.kv_cache_logical_block_count = logical_block_count;
  output.attention_backend = "paged";
  return output;
}
```

在 `mytrue_vllm/src/model/decoder_layer.cpp` 的匿名命名空间里新增这个 helper：

```cpp
std::vector<float> RunLinearHost(
    const std::vector<float>& input,
    std::int32_t rows,
    const DeviceLinear& linear,
    GemmRunner& gemm,
    WorkspaceManager& input_workspace,
    WorkspaceManager& output_workspace,
    cudaStream_t stream) {
  if (rows <= 0) {
    return {};
  }
  if (static_cast<std::size_t>(rows) * linear.in_features != input.size()) {
    throw std::runtime_error("RunLinearHost received mismatched input shape");
  }

  const std::size_t input_bytes = input.size() * sizeof(float);
  const std::size_t output_bytes =
      static_cast<std::size_t>(rows) * linear.out_features * sizeof(float);
  void* d_input = input_workspace.Request(input_bytes);
  void* d_output = output_workspace.Request(output_bytes);

  MYTRUE_CUDA_CHECK(
      cudaMemcpyAsync(d_input, input.data(), input_bytes, cudaMemcpyHostToDevice, stream));
  gemm.MatMulFp32(
      static_cast<const float*>(d_input),
      static_cast<const float*>(linear.weight_t.data()),
      static_cast<float*>(d_output),
      rows,
      linear.out_features,
      linear.in_features,
      stream);

  std::vector<float> output(static_cast<std::size_t>(rows) * linear.out_features, 0.0f);
  MYTRUE_CUDA_CHECK(
      cudaMemcpyAsync(output.data(), d_output, output_bytes, cudaMemcpyDeviceToHost, stream));
  MYTRUE_CUDA_CHECK(cudaStreamSynchronize(stream));

  if (!linear.bias.empty()) {
    for (std::int32_t row = 0; row < rows; ++row) {
      float* row_ptr = output.data() + static_cast<std::size_t>(row) * linear.out_features;
      for (std::int32_t col = 0; col < linear.out_features; ++col) {
        row_ptr[col] += linear.bias[col];
      }
    }
  }

  return output;
}
```

把 `mytrue_vllm/src/model/decoder_layer.cpp` 的 `ForwardDecodePaged(...)` 改成：

```cpp
void DecoderLayer::ForwardDecodePaged(
    std::vector<float>& hidden_state,
    std::int32_t position,
    const TokenBlockLocation& token_location,
    const DecodeAttentionMetadata& attention_metadata,
    PagedKVCache& kv_cache,
    std::int32_t layer_idx,
    GemmRunner& gemm,
    WorkspaceManager& input_workspace,
    WorkspaceManager& output_workspace,
    cudaStream_t compute_stream) const {
  const std::int32_t hidden_size = cfg_.hidden_size;
  const std::int32_t num_attention_heads = cfg_.num_attention_heads;
  const std::int32_t num_key_value_heads = cfg_.num_key_value_heads;
  const std::int32_t head_dim = hidden_size / num_attention_heads;
  const std::int32_t intermediate_size = cfg_.intermediate_size;

  if (position < 0) {
    throw std::runtime_error("decode position must be non-negative");
  }
  if (static_cast<std::int32_t>(hidden_state.size()) != hidden_size) {
    throw std::runtime_error("decode hidden state size mismatch");
  }

  std::vector<float> normed(hidden_size, 0.0f);
  LaunchRmsNorm(
      MakeCpuTensor(hidden_state.data(), {1, hidden_size}),
      MakeCpuTensor(input_norm_weight_.data(), {hidden_size}),
      cfg_.rms_norm_eps,
      MakeCpuTensor(normed.data(), {1, hidden_size}));

  std::vector<float> q = RunLinearHost(
      normed, 1, q_proj_, gemm, input_workspace, output_workspace, compute_stream);
  std::vector<float> k = RunLinearHost(
      normed, 1, k_proj_, gemm, input_workspace, output_workspace, compute_stream);
  std::vector<float> v = RunLinearHost(
      normed, 1, v_proj_, gemm, input_workspace, output_workspace, compute_stream);

  const std::int32_t positions[1] = {position};
  LaunchRoPE(
      MakeCpuTensor(q.data(), {1, num_attention_heads, head_dim}),
      MakeCpuTensor(k.data(), {1, num_key_value_heads, head_dim}),
      positions,
      cfg_.rope_theta);

  kv_cache.WriteToken(layer_idx, token_location, k, v);
  const auto& layer_cache = kv_cache.Layer(layer_idx);

  std::vector<float> attn_context(hidden_size, 0.0f);
  LaunchPagedAttentionDecode(
      MakeCpuTensor(q.data(), {1, num_attention_heads, head_dim}),
      MakeCpuTensor(
          layer_cache.key_pool.data(),
          {kv_cache.total_block_count(), num_key_value_heads, kv_cache.block_tokens(), head_dim}),
      MakeCpuTensor(
          layer_cache.value_pool.data(),
          {kv_cache.total_block_count(), num_key_value_heads, kv_cache.block_tokens(), head_dim}),
      attention_metadata,
      MakeCpuTensor(attn_context.data(), {1, num_attention_heads, head_dim}));

  std::vector<float> attn_output = RunLinearHost(
      attn_context, 1, o_proj_, gemm, input_workspace, output_workspace, compute_stream);
  for (std::int32_t idx = 0; idx < hidden_size; ++idx) {
    hidden_state[idx] += attn_output[idx];
  }

  std::vector<float> post_attn_norm(hidden_size, 0.0f);
  LaunchRmsNorm(
      MakeCpuTensor(hidden_state.data(), {1, hidden_size}),
      MakeCpuTensor(post_attention_norm_weight_.data(), {hidden_size}),
      cfg_.rms_norm_eps,
      MakeCpuTensor(post_attn_norm.data(), {1, hidden_size}));

  std::vector<float> gate = RunLinearHost(
      post_attn_norm, 1, gate_proj_, gemm, input_workspace, output_workspace, compute_stream);
  std::vector<float> up = RunLinearHost(
      post_attn_norm, 1, up_proj_, gemm, input_workspace, output_workspace, compute_stream);

  std::vector<float> activated(intermediate_size, 0.0f);
  for (std::int32_t idx = 0; idx < intermediate_size; ++idx) {
    const float gate_value = gate[idx];
    const float silu = gate_value / (1.0f + std::exp(-gate_value));
    activated[idx] = silu * up[idx];
  }

  std::vector<float> mlp_output = RunLinearHost(
      activated, 1, down_proj_, gemm, input_workspace, output_workspace, compute_stream);
  for (std::int32_t idx = 0; idx < hidden_size; ++idx) {
    hidden_state[idx] += mlp_output[idx];
  }
}
```

- [ ] **Step 4: 重新构建并确认 decode-only internal stream-aware 调用链可用**

Run:

```powershell
uv tool run --from cmake cmake -S mytrue_vllm -B mytrue_vllm/build
uv tool run --from cmake cmake --build mytrue_vllm/build --config Release --target test_model_runner_decode_stream
uv tool run --from cmake ctest --test-dir mytrue_vllm/build -C Release -R model_runner_decode_stream -V
uv tool run --from cmake cmake --build mytrue_vllm/build --config Release --target test_gpu_worker
uv tool run --from cmake ctest --test-dir mytrue_vllm/build -C Release -R gpu_worker -V
```

Expected:

```text
1/1 Test #model_runner_decode_stream ... Passed
1/1 Test #gpu_worker ... Passed
```

- [ ] **Step 5: 记录任务完成状态**

Run:

```powershell
Test-Path .git
```

Expected:

```text
False
```

如果返回 `True`，再执行：

```powershell
git add mytrue_vllm/CMakeLists.txt mytrue_vllm/tests/cpp/test_model_runner_decode_stream.cpp mytrue_vllm/include/runtime/model_runner.h mytrue_vllm/src/runtime/model_runner.cpp mytrue_vllm/include/model/qwen_model.h mytrue_vllm/src/model/qwen_model.cpp mytrue_vllm/include/model/decoder_layer.h mytrue_vllm/src/model/decoder_layer.cpp
git commit -m "feat: thread decode compute stream through model runner"
```

## Task 3: Rewire `staged_decode_metadata` and `GPUWorker` to `compute_stream_`

**Files:**
- Modify: `mytrue_vllm/include/runtime/staged_decode_metadata.h`
- Modify: `mytrue_vllm/src/runtime/staged_decode_metadata.cpp`
- Modify: `mytrue_vllm/tests/cpp/test_staged_decode_metadata.cpp`
- Modify: `mytrue_vllm/src/runtime/gpu_worker.cpp`

- [ ] **Step 1: 先把 staged decode materializer 的显式 stream 覆盖写出来**

把 `mytrue_vllm/tests/cpp/test_staged_decode_metadata.cpp` 中的 staging/materialization 逻辑替换成下面这段：

```cpp
    cudaStream_t metadata_stream = nullptr;
    cudaStream_t compute_stream = nullptr;
    cudaEvent_t metadata_ready = nullptr;
    MYTRUE_CUDA_CHECK(cudaStreamCreate(&metadata_stream));
    MYTRUE_CUDA_CHECK(cudaStreamCreate(&compute_stream));
    MYTRUE_CUDA_CHECK(
        cudaEventCreateWithFlags(&metadata_ready, cudaEventDisableTiming));

    mytrue_vllm::ExecutionMetadataArena arena;
    arena.Stage(context, metadata_stream);
    MYTRUE_CUDA_CHECK(cudaEventRecord(metadata_ready, metadata_stream));
    MYTRUE_CUDA_CHECK(cudaStreamWaitEvent(compute_stream, metadata_ready, 0));

    const auto materialized =
        mytrue_vllm::MaterializeStagedDecodeMetadata(
            arena.decode_view(),
            static_cast<std::int32_t>(context.decode_entries.size()),
            compute_stream);
```

把同一个测试文件里后续的第二次 materialize 和 negative-count 校验也改成显式传入 `compute_stream`：

```cpp
    const auto second_pass =
        mytrue_vllm::MaterializeStagedDecodeMetadata(
            arena.decode_view(),
            static_cast<std::int32_t>(context.decode_entries.size()),
            compute_stream);

    bool threw = false;
    try {
      mytrue_vllm::MaterializeStagedDecodeMetadata(
          arena.decode_view(),
          -1,
          compute_stream);
    } catch (const std::runtime_error&) {
      threw = true;
    }
```

在 `main()` 返回前补上资源释放：

```cpp
    MYTRUE_CUDA_CHECK(cudaEventDestroy(metadata_ready));
    MYTRUE_CUDA_CHECK(cudaStreamDestroy(compute_stream));
    MYTRUE_CUDA_CHECK(cudaStreamDestroy(metadata_stream));
```

- [ ] **Step 2: 运行测试，确认它先失败**

Run:

```powershell
uv tool run --from cmake cmake --build mytrue_vllm/build --config Release --target test_staged_decode_metadata
```

Expected:

```text
编译失败，并提示 `MaterializeStagedDecodeMetadata(...)` 缺少接受 `cudaStream_t` 的重载
```

- [ ] **Step 3: 写最小实现，让 staged metadata materialization 与 `GPUWorker` decode 真正绑定到 `compute_stream_`**

把 `mytrue_vllm/include/runtime/staged_decode_metadata.h` 改成：

```cpp
#pragma once

#include <cstdint>
#include <vector>

#include <cuda_runtime.h>

#include "runtime/execution_metadata_arena.h"

namespace mytrue_vllm {

struct StagedDecodeExecutionMetadataEntry {
  std::vector<std::int32_t> block_table;
  std::int32_t query_position = -1;
  std::int32_t kv_seq_len = 0;
  std::int32_t sequence_id = -1;
  std::int32_t request_slot = -1;
};

struct StagedDecodeExecutionMetadataBatch {
  std::vector<StagedDecodeExecutionMetadataEntry> entries;
};

StagedDecodeExecutionMetadataBatch MaterializeStagedDecodeMetadata(
    const DecodeDeviceMetadataView& decode_view,
    std::int32_t decode_entry_count);

StagedDecodeExecutionMetadataBatch MaterializeStagedDecodeMetadata(
    const DecodeDeviceMetadataView& decode_view,
    std::int32_t decode_entry_count,
    cudaStream_t stream);

}  // namespace mytrue_vllm
```

把 `mytrue_vllm/src/runtime/staged_decode_metadata.cpp` 改成：

```cpp
#include "runtime/staged_decode_metadata.h"

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

#include <cuda_runtime.h>

#include "common/cuda_utils.h"

namespace mytrue_vllm {

namespace {

std::vector<std::int32_t> CopyDeviceArrayToHostAsync(
    const std::int32_t* device_values,
    std::size_t value_count,
    cudaStream_t stream,
    const char* field_name) {
  if (value_count == 0) {
    return {};
  }
  if (device_values == nullptr) {
    throw std::runtime_error(std::string(field_name) + " device pointer is null");
  }

  std::vector<std::int32_t> host_values(value_count, 0);
  MYTRUE_CUDA_CHECK(cudaMemcpyAsync(
      host_values.data(),
      device_values,
      value_count * sizeof(std::int32_t),
      cudaMemcpyDeviceToHost,
      stream));
  return host_values;
}

void ValidateRequiredEntryPointers(const DecodeDeviceMetadataView& decode_view) {
  if (decode_view.block_table_indptr == nullptr) {
    throw std::runtime_error("block_table_indptr device pointer is null");
  }
  if (decode_view.query_positions == nullptr) {
    throw std::runtime_error("query_positions device pointer is null");
  }
  if (decode_view.kv_seq_lens == nullptr) {
    throw std::runtime_error("kv_seq_lens device pointer is null");
  }
  if (decode_view.sequence_ids == nullptr) {
    throw std::runtime_error("sequence_ids device pointer is null");
  }
  if (decode_view.request_slots == nullptr) {
    throw std::runtime_error("request_slots device pointer is null");
  }
}

}  // namespace

StagedDecodeExecutionMetadataBatch MaterializeStagedDecodeMetadata(
    const DecodeDeviceMetadataView& decode_view,
    std::int32_t decode_entry_count) {
  return MaterializeStagedDecodeMetadata(decode_view, decode_entry_count, nullptr);
}

StagedDecodeExecutionMetadataBatch MaterializeStagedDecodeMetadata(
    const DecodeDeviceMetadataView& decode_view,
    std::int32_t decode_entry_count,
    cudaStream_t stream) {
  if (decode_entry_count < 0) {
    throw std::runtime_error("decode entry count must be non-negative");
  }
  if (decode_entry_count == 0) {
    return {};
  }

  ValidateRequiredEntryPointers(decode_view);

  const std::size_t entry_count = static_cast<std::size_t>(decode_entry_count);
  const std::vector<std::int32_t> block_table_indptr = CopyDeviceArrayToHostAsync(
      decode_view.block_table_indptr,
      entry_count + 1,
      stream,
      "block_table_indptr");
  MYTRUE_CUDA_CHECK(cudaStreamSynchronize(stream));

  if (block_table_indptr.size() != entry_count + 1) {
    throw std::runtime_error("decode block_table_indptr size must equal decode entries plus one");
  }
  if (block_table_indptr.front() != 0) {
    throw std::runtime_error("decode block_table_indptr must start at zero");
  }
  for (std::size_t idx = 1; idx < block_table_indptr.size(); ++idx) {
    if (block_table_indptr[idx - 1] > block_table_indptr[idx]) {
      throw std::runtime_error("decode block_table_indptr must be non-decreasing");
    }
  }

  const std::size_t block_table_value_count =
      static_cast<std::size_t>(block_table_indptr.back());
  const std::vector<std::int32_t> block_tables = CopyDeviceArrayToHostAsync(
      decode_view.block_tables,
      block_table_value_count,
      stream,
      "block_tables");
  const std::vector<std::int32_t> query_positions = CopyDeviceArrayToHostAsync(
      decode_view.query_positions,
      entry_count,
      stream,
      "query_positions");
  const std::vector<std::int32_t> kv_seq_lens = CopyDeviceArrayToHostAsync(
      decode_view.kv_seq_lens,
      entry_count,
      stream,
      "kv_seq_lens");
  const std::vector<std::int32_t> sequence_ids = CopyDeviceArrayToHostAsync(
      decode_view.sequence_ids,
      entry_count,
      stream,
      "sequence_ids");
  const std::vector<std::int32_t> request_slots = CopyDeviceArrayToHostAsync(
      decode_view.request_slots,
      entry_count,
      stream,
      "request_slots");
  MYTRUE_CUDA_CHECK(cudaStreamSynchronize(stream));

  StagedDecodeExecutionMetadataBatch batch;
  batch.entries.reserve(entry_count);
  for (std::size_t idx = 0; idx < entry_count; ++idx) {
    const std::int32_t span_begin = block_table_indptr[idx];
    const std::int32_t span_end = block_table_indptr[idx + 1];
    if (span_begin < 0 || span_end < span_begin ||
        span_end > static_cast<std::int32_t>(block_tables.size())) {
      throw std::runtime_error("decode block table span is out of range");
    }
    if (span_begin == span_end) {
      throw std::runtime_error("decode block table span must not be empty");
    }
    if (kv_seq_lens[idx] <= 0) {
      throw std::runtime_error("decode attention metadata requires a positive kv seq len");
    }

    StagedDecodeExecutionMetadataEntry entry;
    entry.block_table.assign(
        block_tables.begin() + span_begin,
        block_tables.begin() + span_end);
    entry.query_position = query_positions[idx];
    entry.kv_seq_len = kv_seq_lens[idx];
    entry.sequence_id = sequence_ids[idx];
    entry.request_slot = request_slots[idx];
    batch.entries.push_back(std::move(entry));
  }

  return batch;
}

}  // namespace mytrue_vllm
```

把 `mytrue_vllm/src/runtime/gpu_worker.cpp` 的 decode 前半段改成：

```cpp
  result.metadata_transfer = metadata_arena_.Stage(context, metadata_stream_);

  MYTRUE_CUDA_CHECK(cudaEventRecord(metadata_ready_event_, metadata_stream_));
  MYTRUE_CUDA_CHECK(cudaStreamWaitEvent(compute_stream_, metadata_ready_event_, 0));

  const StagedDecodeExecutionMetadataBatch staged_decode_batch =
      MaterializeStagedDecodeMetadata(
          metadata_arena_.decode_view(),
          static_cast<std::int32_t>(context.decode_entries.size()),
          compute_stream_);
```

把同一个文件里 decode 调用改成：

```cpp
    decode_output.model_output = model_runner_.RunDecodeStep(
        entry.input_token_id,
        staged.query_position,
        attention_metadata,
        compute_stream_,
        staged.sequence_id);
```

这一步完成后，[gpu_worker.cpp](/E:/VLLM_program/vllm/vllm-main/mytrue_vllm/src/runtime/gpu_worker.cpp) 中不应再出现：

```cpp
cudaStreamSynchronize(metadata_stream_)
```

- [ ] **Step 4: 验证粗粒度同步已经消失，且 worker 行为未回归**

Run:

```powershell
rg "cudaStreamSynchronize\\(metadata_stream_\\)" mytrue_vllm/src/runtime/gpu_worker.cpp
uv tool run --from cmake cmake --build mytrue_vllm/build --config Release --target test_staged_decode_metadata
uv tool run --from cmake ctest --test-dir mytrue_vllm/build -C Release -R staged_decode_metadata -V
uv tool run --from cmake cmake --build mytrue_vllm/build --config Release --target test_model_runner_decode_stream
uv tool run --from cmake ctest --test-dir mytrue_vllm/build -C Release -R model_runner_decode_stream -V
uv tool run --from cmake cmake --build mytrue_vllm/build --config Release --target test_gpu_worker
uv tool run --from cmake ctest --test-dir mytrue_vllm/build -C Release -R gpu_worker -V
```

Expected:

```text
`rg` 没有任何输出
1/1 Test #staged_decode_metadata ... Passed
1/1 Test #model_runner_decode_stream ... Passed
1/1 Test #gpu_worker ... Passed
```

- [ ] **Step 5: 记录任务完成状态**

Run:

```powershell
Test-Path .git
```

Expected:

```text
False
```

如果返回 `True`，再执行：

```powershell
git add mytrue_vllm/include/runtime/staged_decode_metadata.h mytrue_vllm/src/runtime/staged_decode_metadata.cpp mytrue_vllm/tests/cpp/test_staged_decode_metadata.cpp mytrue_vllm/src/runtime/gpu_worker.cpp
git commit -m "feat: make gpu worker decode path compute-stream-aware"
```

## Task 4: Document Phase 5C Boundary and Run the Verification Matrix

**Files:**
- Modify: `mytrue_vllm/README.md`

- [ ] **Step 1: 更新 README，把 Phase 5C 的真实边界写清楚**

把 README 里当前的 “Phase 5B boundary” 小节替换成下面这段：

```md
Phase 5C boundary:

- `GPUWorker` 继续使用 `metadata_stream_` 负责 decode metadata staging，并通过 `metadata_ready_event_` 让 `compute_stream_` 接手后续 decode-side materialization 和 decode-side cuBLAS work。
- `ModelRunner -> QwenModel -> DecoderLayer` 现在有 decode-only internal stream-aware 重载，但 `LLMEngine` 的外部调用语义保持不变。
- 本阶段的 stream-aware 仅覆盖 decode 内部的 staged metadata D2H materialization 与 CUDA-backed linear/GEMM 子链路。
- 这仍然不是 full device-native decode：`embedding.cu`、`rmsnorm.cu`、`rope.cu`、`paged_attention.cu` 以及 `PagedKVCache::WriteToken(...)` 仍然保留当前 host-owned / CPU-tensor 语义。
```

并在 “C++ tests” 附近补上新增测试说明：

```md
Phase 5C focused C++ tests:

- `test_runtime_base`
- `test_model_runner_decode_stream`
- `test_staged_decode_metadata`
- `test_gpu_worker`
```

- [ ] **Step 2: 跑完整的 C++ 验证矩阵**

Run:

```powershell
uv tool run --from cmake cmake -S mytrue_vllm -B mytrue_vllm/build
uv tool run --from cmake cmake --build mytrue_vllm/build --config Release
uv tool run --from cmake ctest --test-dir mytrue_vllm/build -C Release -V
```

Expected:

```text
100% tests passed, 0 tests failed
```

- [ ] **Step 3: 跑与 Phase 5C 边界直接相关的 Python integration 回归**

Run:

```powershell
$env:UV_OFFLINE='1'
$env:MYTRUE_VLLM_HF_REFERENCE_DEVICE='cpu'
uv run --python 3.12 --no-project --with pytest pytest mytrue_vllm/tests/python/test_gpuworker_metadata_trace_integration.py -v -m integration
uv run --python 3.12 --no-project --with pytest pytest mytrue_vllm/tests/python/test_predicted_decode_trace_integration.py -v -m integration
uv run --python 3.12 --no-project --with pytest pytest mytrue_vllm/tests/python/test_continuous_batching_mixed_requests.py -v -m integration
uv run --python 3.12 --no-project --with pytest pytest mytrue_vllm/tests/python/test_request_block_reuse_integration.py -v -m integration
uv run --python 3.12 --no-project --with pytest pytest mytrue_vllm/tests/python/test_paged_block_boundary_integration.py -v -m integration
```

Expected:

```text
test_gpuworker_metadata_trace_integration.py::test_gpuworker_metadata_trace_exposes_transfer_stats PASSED
test_predicted_decode_trace_integration.py::test_predicted_decode_trace_matches_actual PASSED
test_continuous_batching_mixed_requests.py::test_continuous_batching_mixed_requests_match_independent_reference PASSED
test_request_block_reuse_integration.py::test_finished_request_releases_blocks_for_late_request_reuse PASSED
test_paged_block_boundary_integration.py::test_paged_block_boundary_growth PASSED
```

- [ ] **Step 4: 记录任务完成状态**

Run:

```powershell
Test-Path .git
```

Expected:

```text
False
```

如果返回 `True`，再执行：

```powershell
git add mytrue_vllm/README.md
git commit -m "docs: record phase 5c decode-only internal stream-aware boundary"
```

## Verification Matrix

按下面顺序做最终验收：

```powershell
uv tool run --from cmake cmake -S mytrue_vllm -B mytrue_vllm/build
uv tool run --from cmake cmake --build mytrue_vllm/build --config Release
uv tool run --from cmake ctest --test-dir mytrue_vllm/build -C Release -V
$env:UV_OFFLINE='1'
$env:MYTRUE_VLLM_HF_REFERENCE_DEVICE='cpu'
uv run --python 3.12 --no-project --with pytest pytest mytrue_vllm/tests/python/test_gpuworker_metadata_trace_integration.py -v -m integration
uv run --python 3.12 --no-project --with pytest pytest mytrue_vllm/tests/python/test_predicted_decode_trace_integration.py -v -m integration
uv run --python 3.12 --no-project --with pytest pytest mytrue_vllm/tests/python/test_continuous_batching_mixed_requests.py -v -m integration
uv run --python 3.12 --no-project --with pytest pytest mytrue_vllm/tests/python/test_request_block_reuse_integration.py -v -m integration
uv run --python 3.12 --no-project --with pytest pytest mytrue_vllm/tests/python/test_paged_block_boundary_integration.py -v -m integration
```

最终验收标准：

- `gpu_worker.cpp` 中不再出现 `cudaStreamSynchronize(metadata_stream_)`
- `GemmRunner` 支持显式 `cudaStream_t`
- `ModelRunner -> QwenModel -> DecoderLayer` 具备 decode-only internal stream-aware 重载链路
- staged decode metadata 的 D2H materialization 绑定到 `compute_stream_`
- `GPUWorker` decode 路径调用 stream-aware materializer 和 stream-aware `RunDecodeStep(...)`
- `LLMEngine` 外部调用语义不变
- prefill 路径不变
- `paged_attention.cu`、`embedding.cu`、`rmsnorm.cu`、`rope.cu`、`PagedKVCache::WriteToken(...)` 仍不属于本阶段 device-native 改造范围
- 全部 C++ 测试通过，关键 Python integration 回归通过

## Self-Review

**1. Spec coverage**

- 目标 “decode-only internal stream-aware”：
  - Task 1 解决 `GemmRunner` 显式 stream 绑定
  - Task 2 解决 `ModelRunner -> QwenModel -> DecoderLayer` 的 decode-only 显式传流
  - Task 3 解决 staged metadata materialization 与 `GPUWorker` 的 `compute_stream_` ownership，并移除粗粒度同步
  - Task 4 解决 README 边界说明与完整验证
- 目标 “不改 `LLMEngine` 外部语义”：
  - File Map 的 Explicitly Do Not Modify 已明确排除 [llm_engine.cpp](/E:/VLLM_program/vllm/vllm-main/mytrue_vllm/src/engine/llm_engine.cpp)
- 目标 “不做 prefill / kernel device-native”：
  - File Map 与 Task 4 README 边界都已明确排除

**2. Placeholder scan**

- 本计划不包含 `TODO`、`TBD`、`implement later`
- 每个 Task 都包含了具体文件路径、代码块、命令和预期结果
- 每个 Task 都明确了如果当前目录无 `.git/` 时如何跳过 Commit

**3. Type consistency**

- `GemmRunner` 使用统一签名：`MatMulFp32(..., cudaStream_t stream)`
- `ModelRunner` 使用统一签名：`RunDecodeStep(..., const DecodeAttentionMetadata&, cudaStream_t compute_stream, std::int32_t sequence_id)`
- `QwenModel` 使用统一签名：`ForwardDecodeArgmax(..., const DecodeAttentionMetadata&, KVCacheBackend&, cudaStream_t compute_stream, std::int32_t sequence_id)`
- `DecoderLayer` 使用统一签名：`ForwardDecodePaged(..., WorkspaceManager& output_workspace, cudaStream_t compute_stream) const`
- `staged_decode_metadata` 使用统一签名：`MaterializeStagedDecodeMetadata(..., cudaStream_t stream)`
