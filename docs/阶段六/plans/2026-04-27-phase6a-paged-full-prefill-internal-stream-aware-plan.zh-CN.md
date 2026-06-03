# Phase 6A Paged Full-Prefill Internal Stream-Aware Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 在不改变 `LLMEngine::Generate(...)` 外部调用语义的前提下，为 paged backend 的 single-request `full prefill` 主链补齐 internal stream-aware 能力，并让其 CUDA-backed `GEMM/linear` 子链路显式归属 `compute_stream`。

**Architecture:** 本阶段不把 `full prefill` 改写成 token-step decode 复用链，也不触碰 `GPUWorker` batch path，而是沿着现有 `ModelRunner -> QwenModel -> DecoderLayer::ForwardPrefillPaged(...)` 多 token 主链向下透传 `cudaStream_t`。`embedding/rmsnorm/rope/dense attention` 继续保持当前 CPU tensor 语义，只有 `RunLinearHost(...) + GemmRunner` 这条 CUDA-backed 子链路进入显式 stream ownership。

**Tech Stack:** `C++17`, `CUDA Runtime`, `cuBLAS`, `CMake`, `ctest`, `pytest`, `uv`, existing `ModelRunner`, `QwenModel`, `DecoderLayer`, `PagedKVCache`

---

> 约束说明 1：当前工作区没有 `.git`。如果执行时 `Test-Path .git` 仍返回 `False`，则跳过每个 Task 里的 Commit 步骤。  
> 约束说明 2：所有 Python 命令继续使用 `uv`，不要使用系统 `python` / `pip`。  
> 约束说明 3：本阶段只覆盖 `paged full-prefill internal stream-aware`，不扩展到 `ContinuousKVCache`、`token packing`、`CUDA Graph`、`fused multi-request kernel`、`device-native prefill`。  
> 约束说明 4：本阶段不修改 `GPUWorker` / `ExecutionMetadataArena` / kernel launcher 接口；`LaunchEmbeddingGather(...)`、`LaunchRmsNorm(...)`、`LaunchRoPE(...)`、`LaunchDenseAttentionPrefill(...)` 仍保持当前 CPU tensor 语义。

## File Map

### Create

- `mytrue_vllm/tests/cpp/test_model_runner_full_prefill_stream.cpp`
  - 为 paged backend 的 `RunPrefill(..., compute_stream, ...)` 建立聚焦 C++ 回归测试，验证 full-prefill 输出、paged block table、后续 decode 承接都与基线一致。
- `mytrue_vllm/tests/python/test_full_prefill_matches_chunked_prefill.py`
  - 从命令行集成层锁定 “full-prefill 与 chunked-prefill 在相同 prompt 上给出一致生成结果” 的行为。

### Modify

- `mytrue_vllm/CMakeLists.txt`
  - 注册新的 `test_model_runner_full_prefill_stream` 目标与 `ctest` 条目。
- `mytrue_vllm/include/runtime/model_runner.h`
  - 为 `RunPrefill(...)` 新增 internal stream-aware 重载，声明 `ModelRunner` 自己持有的 `compute_stream_` 与构造/析构函数。
- `mytrue_vllm/src/runtime/model_runner.cpp`
  - 创建/销毁 `compute_stream_`，把 public `RunPrefill(...)` 委派给新的 stream-aware 重载。
- `mytrue_vllm/include/model/qwen_model.h`
  - 为 `ForwardPrefillArgmax(...)` 新增接收 `cudaStream_t` 的重载声明。
- `mytrue_vllm/src/model/qwen_model.cpp`
  - 保留当前 batched full-prefill 语义，只在 paged 分支中向下透传 `compute_stream`。
- `mytrue_vllm/include/model/decoder_layer.h`
  - 为 `ForwardPrefillPaged(...)` 新增 `compute_stream` 重载。
- `mytrue_vllm/src/model/decoder_layer.cpp`
  - 让 paged full-prefill 内部的 `q/k/v/o/gate/up/down` 线性层调用显式走 `compute_stream`。
- `mytrue_vllm/README.md`
  - 记录 Phase 6A 的边界、关键验证项，以及 “这仍不是 full device-native prefill” 的结论。

### Explicitly Do Not Modify

- `mytrue_vllm/src/runtime/gpu_worker.cpp`
- `mytrue_vllm/src/runtime/execution_metadata_arena.cpp`
- `mytrue_vllm/src/runtime/staged_decode_metadata.cpp`
- `mytrue_vllm/src/runtime/staged_prefill_metadata.cpp`
- `mytrue_vllm/src/engine/llm_engine.cpp`
- `mytrue_vllm/src/memory/paged_kv_cache.cpp`
- `mytrue_vllm/src/kernels/embedding.cu`
- `mytrue_vllm/src/kernels/rmsnorm.cu`
- `mytrue_vllm/src/kernels/rope.cu`
- `mytrue_vllm/src/kernels/dense_attention.cu`
- `mytrue_vllm/src/kernels/paged_attention.cu`

## Task 1: Add a Failing C++ Regression Test for Paged Full-Prefill Stream Semantics

**Files:**
- Create: `mytrue_vllm/tests/cpp/test_model_runner_full_prefill_stream.cpp`
- Modify: `mytrue_vllm/CMakeLists.txt`

- [ ] **Step 1: 先写失败的 C++ 测试，并把目标注册到 CMake**

新建 `mytrue_vllm/tests/cpp/test_model_runner_full_prefill_stream.cpp`：

```cpp
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include <cuda_runtime.h>

#include "common/cuda_utils.h"
#include "memory/kv_cache_backend.h"
#include "runtime/attention_metadata.h"
#include "runtime/model_runner.h"

namespace {

void AssertStepEquivalent(
    const mytrue_vllm::ModelStepOutput& actual,
    const mytrue_vllm::ModelStepOutput& expected,
    const char* label) {
  if (actual.argmax_token_id != expected.argmax_token_id) {
    throw std::runtime_error(std::string(label) + " argmax token id should match");
  }
  if (actual.processed_tokens != expected.processed_tokens) {
    throw std::runtime_error(std::string(label) + " processed token count should match");
  }
  if (actual.kv_cache_seq_len != expected.kv_cache_seq_len) {
    throw std::runtime_error(std::string(label) + " kv cache seq len should match");
  }
  if (actual.kv_cache_logical_block_count != expected.kv_cache_logical_block_count) {
    throw std::runtime_error(std::string(label) + " logical block count should match");
  }
  if (actual.attention_backend != expected.attention_backend) {
    throw std::runtime_error(std::string(label) + " attention backend should match");
  }
  if (actual.has_actual_decode_metadata != expected.has_actual_decode_metadata) {
    throw std::runtime_error(std::string(label) + " actual metadata flag should match");
  }
}

void AssertPredictionEquivalent(
    const mytrue_vllm::PredictedAppendResult& actual,
    const mytrue_vllm::PredictedAppendResult& expected,
    const char* label) {
  if (actual.query_position != expected.query_position) {
    throw std::runtime_error(std::string(label) + " query position should match");
  }
  if (actual.kv_seq_len != expected.kv_seq_len) {
    throw std::runtime_error(std::string(label) + " kv seq len should match");
  }
  if (actual.reservation_added_block != expected.reservation_added_block) {
    throw std::runtime_error(std::string(label) + " reservation flag should match");
  }
  if (actual.current_block_table != expected.current_block_table) {
    throw std::runtime_error(std::string(label) + " current block table should match");
  }
  if (actual.predicted_block_table != expected.predicted_block_table) {
    throw std::runtime_error(std::string(label) + " predicted block table should match");
  }
}

}  // namespace

int main() {
  try {
    mytrue_vllm::ModelRunner baseline_runner;
    baseline_runner.Load("mytrue_vllm/tests/fixtures/toy_qwen");
    baseline_runner.Prepare(128, mytrue_vllm::KVCacheBackendType::kPaged);

    mytrue_vllm::ModelRunner stream_runner;
    stream_runner.Load("mytrue_vllm/tests/fixtures/toy_qwen");
    stream_runner.Prepare(128, mytrue_vllm::KVCacheBackendType::kPaged);

    const std::vector<std::int32_t> prompt_token_ids{1, 2, 3, 4, 5};
    const std::int32_t baseline_sequence_id = baseline_runner.CreateSequence();
    const std::int32_t stream_sequence_id = stream_runner.CreateSequence();

    const mytrue_vllm::ModelStepOutput baseline_prefill =
        baseline_runner.RunPrefill(prompt_token_ids, baseline_sequence_id);

    cudaStream_t compute_stream = nullptr;
    MYTRUE_CUDA_CHECK(cudaStreamCreate(&compute_stream));
    const mytrue_vllm::ModelStepOutput stream_prefill =
        stream_runner.RunPrefill(prompt_token_ids, compute_stream, stream_sequence_id);
    MYTRUE_CUDA_CHECK(cudaStreamSynchronize(compute_stream));

    AssertStepEquivalent(stream_prefill, baseline_prefill, "full prefill");
    if (stream_prefill.attention_backend != "dense") {
      throw std::runtime_error("full prefill should still report dense attention backend");
    }
    if (baseline_runner.SequencePhysicalBlocks(baseline_sequence_id) !=
        stream_runner.SequencePhysicalBlocks(stream_sequence_id)) {
      throw std::runtime_error("full prefill should preserve paged block layout");
    }

    const mytrue_vllm::PredictedAppendResult baseline_prediction =
        baseline_runner.PredictAppendTokenSlot(baseline_sequence_id);
    const mytrue_vllm::PredictedAppendResult stream_prediction =
        stream_runner.PredictAppendTokenSlot(stream_sequence_id);
    AssertPredictionEquivalent(stream_prediction, baseline_prediction, "post-prefill prediction");

    const mytrue_vllm::OwnedDecodeAttentionMetadata baseline_attention =
        mytrue_vllm::BuildOwnedDecodeAttentionMetadataFromBlockTable(
            baseline_prediction.predicted_block_table,
            baseline_prediction.query_position,
            baseline_prediction.kv_seq_len);
    const mytrue_vllm::OwnedDecodeAttentionMetadata stream_attention =
        mytrue_vllm::BuildOwnedDecodeAttentionMetadataFromBlockTable(
            stream_prediction.predicted_block_table,
            stream_prediction.query_position,
            stream_prediction.kv_seq_len);

    const mytrue_vllm::ModelStepOutput baseline_decode =
        baseline_runner.RunDecodeStep(
            baseline_prefill.argmax_token_id,
            baseline_prediction.query_position,
            baseline_attention.view(),
            baseline_sequence_id);
    const mytrue_vllm::ModelStepOutput stream_decode =
        stream_runner.RunDecodeStep(
            stream_prefill.argmax_token_id,
            stream_prediction.query_position,
            stream_attention.view(),
            compute_stream,
            stream_sequence_id);
    MYTRUE_CUDA_CHECK(cudaStreamSynchronize(compute_stream));
    MYTRUE_CUDA_CHECK(cudaStreamDestroy(compute_stream));

    AssertStepEquivalent(stream_decode, baseline_decode, "post-prefill decode");
    if (!stream_decode.has_actual_decode_metadata) {
      throw std::runtime_error("post-prefill decode should still expose actual metadata");
    }
    if (stream_decode.actual_decode_block_table !=
        stream_prediction.predicted_block_table) {
      throw std::runtime_error("post-prefill decode should preserve block table");
    }

    baseline_runner.ReleaseSequence(baseline_sequence_id);
    stream_runner.ReleaseSequence(stream_sequence_id);
    return 0;
  } catch (const std::exception& ex) {
    std::cerr << ex.what() << '\n';
    return 1;
  }
}
```

在 `mytrue_vllm/CMakeLists.txt` 中，紧跟在 `test_model_runner_prefill_chunk_stream` 之后加入：

```cmake
add_executable(
  test_model_runner_full_prefill_stream
  tests/cpp/test_model_runner_full_prefill_stream.cpp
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
  test_model_runner_full_prefill_stream
  PRIVATE mytrue_vllm_common CUDA::cudart CUDA::cublas)
add_test(NAME model_runner_full_prefill_stream COMMAND test_model_runner_full_prefill_stream)
set_tests_properties(
  model_runner_full_prefill_stream
  PROPERTIES WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/..)
```

- [ ] **Step 2: 配置并构建这个新测试，确认它先失败**

运行：

```powershell
uv tool run --from cmake cmake -S mytrue_vllm -B mytrue_vllm/build
uv tool run --from cmake cmake --build mytrue_vllm/build --config Release --target test_model_runner_full_prefill_stream
```

预期：

- CMake 配置成功
- 编译 `test_model_runner_full_prefill_stream` 失败
- 失败点应落在 `ModelRunner::RunPrefill(prompt_token_ids, compute_stream, sequence_id)` 不存在，或其后续依赖的 stream-aware 重载不存在

- [ ] **Step 3: 如果错误不是缺少 `RunPrefill(..., compute_stream, ...)`，先修正测试而不是开始实现**

检查编译错误是否真的指向本阶段缺失的接口。如果是测试写错了，就先把测试修到只依赖本阶段目标，不要带入无关失败。

本 Task 完成后的红灯标准应该是：

```text
no matching function for call to 'mytrue_vllm::ModelRunner::RunPrefill(...)'
```

- [ ] **Step 4: 记录本 Task 的红灯结果**

把失败命令与首条关键报错摘录到工作日志或执行记录中，后续每推进一层实现就重新运行同一个目标，直到它转绿。

- [ ] **Step 5: Commit**

```powershell
if (Test-Path .git) {
  git add mytrue_vllm/CMakeLists.txt mytrue_vllm/tests/cpp/test_model_runner_full_prefill_stream.cpp
  git commit -m "test: add full prefill stream regression target"
} else {
  Write-Host "Skip commit: .git not present"
}
```

## Task 2: Add a ModelRunner-Owned Full-Prefill Stream Entry Point

**Files:**
- Modify: `mytrue_vllm/include/runtime/model_runner.h`
- Modify: `mytrue_vllm/src/runtime/model_runner.cpp`

- [ ] **Step 1: 先重跑 Task 1 的目标，确认它仍然是红的**

运行：

```powershell
uv tool run --from cmake cmake --build mytrue_vllm/build --config Release --target test_model_runner_full_prefill_stream
```

预期：

- 仍然编译失败
- 错误继续指向 `RunPrefill(..., compute_stream, ...)` 缺失

- [ ] **Step 2: 在头文件里声明构造/析构函数、stream-aware 重载和私有 `compute_stream_`**

把 `mytrue_vllm/include/runtime/model_runner.h` 改成下面这组声明：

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
  ModelRunner();
  ~ModelRunner();

  void Load(const std::string& model_dir);
  void Prepare(
      std::int32_t max_seq_len,
      KVCacheBackendType backend_type = KVCacheBackendType::kPaged);
  std::int32_t CreateSequence();
  void ReleaseSequence(std::int32_t sequence_id);
  ModelStepOutput RunPrefill(
      const std::vector<std::int32_t>& prompt_token_ids,
      cudaStream_t compute_stream,
      std::int32_t sequence_id = -1);
  ModelStepOutput RunPrefill(
      const std::vector<std::int32_t>& prompt_token_ids,
      std::int32_t sequence_id = -1);
  ModelStepOutput RunPrefillChunk(
      const std::vector<std::int32_t>& prompt_token_ids,
      std::int32_t start,
      std::int32_t end,
      cudaStream_t compute_stream,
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
      cudaStream_t compute_stream,
      std::int32_t sequence_id = -1);
  ModelStepOutput RunDecodeStep(
      std::int32_t token_id,
      std::int32_t position,
      const DecodeAttentionMetadata& attention_metadata,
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
  cudaStream_t compute_stream_ = nullptr;
};

}  // namespace mytrue_vllm
```

- [ ] **Step 3: 在实现文件里真正创建/销毁 `compute_stream_`，并把 public `RunPrefill(...)` 委派给新重载**

把 `mytrue_vllm/src/runtime/model_runner.cpp` 按下面方式修改：

```cpp
#include "runtime/model_runner.h"

#include <memory>
#include <stdexcept>

#include "common/cuda_utils.h"
#include "memory/paged_kv_cache.h"

namespace mytrue_vllm {

ModelRunner::ModelRunner() {
  MYTRUE_CUDA_CHECK(cudaStreamCreate(&compute_stream_));
}

ModelRunner::~ModelRunner() {
  if (compute_stream_ != nullptr) {
    cudaStreamDestroy(compute_stream_);
  }
}

void ModelRunner::Load(const std::string& model_dir) {
  model_.Load(model_dir);
}

void ModelRunner::Prepare(
    std::int32_t max_seq_len,
    KVCacheBackendType backend_type) {
  if (backend_type == KVCacheBackendType::kContinuous) {
    auto continuous_cache = std::make_unique<ContinuousKVCache>();
    continuous_cache->Allocate(model_.config(), max_seq_len);
    kv_cache_ = std::move(continuous_cache);
    return;
  }

  if (backend_type == KVCacheBackendType::kPaged) {
    auto paged_cache = std::make_unique<PagedKVCache>();
    paged_cache->Allocate(model_.config(), max_seq_len);
    kv_cache_ = std::move(paged_cache);
    return;
  }

  throw std::runtime_error("unsupported kv cache backend type");
}

ModelStepOutput ModelRunner::RunPrefill(
    const std::vector<std::int32_t>& prompt_token_ids,
    std::int32_t sequence_id) {
  return RunPrefill(prompt_token_ids, compute_stream_, sequence_id);
}

ModelStepOutput ModelRunner::RunPrefill(
    const std::vector<std::int32_t>& prompt_token_ids,
    cudaStream_t compute_stream,
    std::int32_t sequence_id) {
  return model_.ForwardPrefillArgmax(
      prompt_token_ids,
      GetKVCacheBackend(),
      compute_stream,
      sequence_id);
}

ModelStepOutput ModelRunner::RunPrefillChunk(
    const std::vector<std::int32_t>& prompt_token_ids,
    std::int32_t start,
    std::int32_t end,
    std::int32_t sequence_id) {
  return RunPrefillChunk(
      prompt_token_ids,
      start,
      end,
      nullptr,
      sequence_id);
}

ModelStepOutput ModelRunner::RunPrefillChunk(
    const std::vector<std::int32_t>& prompt_token_ids,
    std::int32_t start,
    std::int32_t end,
    cudaStream_t compute_stream,
    std::int32_t sequence_id) {
  return model_.ForwardPrefillChunkArgmax(
      prompt_token_ids,
      start,
      end,
      GetKVCacheBackend(),
      compute_stream,
      sequence_id);
}
```

这个 Task 只负责把 stream 入口打通到 `QwenModel`。此时构建仍然应该失败，因为 `QwenModel::ForwardPrefillArgmax(..., compute_stream, ...)` 还不存在。

- [ ] **Step 4: 重新构建同一个测试目标，确认红灯前移到 `QwenModel`**

运行：

```powershell
uv tool run --from cmake cmake --build mytrue_vllm/build --config Release --target test_model_runner_full_prefill_stream
```

预期：

- 编译仍然失败
- 报错从 `ModelRunner::RunPrefill(...)` 缺失前移到 `QwenModel::ForwardPrefillArgmax(..., cudaStream_t, ...)` 缺失

- [ ] **Step 5: Commit**

```powershell
if (Test-Path .git) {
  git add mytrue_vllm/include/runtime/model_runner.h mytrue_vllm/src/runtime/model_runner.cpp
  git commit -m "feat: add model runner full prefill stream entrypoint"
} else {
  Write-Host "Skip commit: .git not present"
}
```

## Task 3: Thread the Stream Through QwenModel Full-Prefill

**Files:**
- Modify: `mytrue_vllm/include/model/qwen_model.h`
- Modify: `mytrue_vllm/src/model/qwen_model.cpp`

- [ ] **Step 1: 继续用同一个目标保持红灯，确认当前失败点已经移动到 `QwenModel`**

运行：

```powershell
uv tool run --from cmake cmake --build mytrue_vllm/build --config Release --target test_model_runner_full_prefill_stream
```

预期：

- 失败点落在 `ForwardPrefillArgmax(..., compute_stream, ...)` 缺失

- [ ] **Step 2: 在头文件里为 `ForwardPrefillArgmax(...)` 声明 stream-aware 重载**

把 `mytrue_vllm/include/model/qwen_model.h` 中 `ForwardPrefillArgmax(...)` 的声明改成下面这样：

```cpp
class QwenModel {
 public:
  void Load(const std::string& model_dir);
  ModelStepOutput ForwardPrefillArgmax(
      const std::vector<std::int32_t>& prompt_token_ids,
      KVCacheBackend& kv_cache,
      cudaStream_t compute_stream,
      std::int32_t sequence_id = -1);
  ModelStepOutput ForwardPrefillArgmax(
      const std::vector<std::int32_t>& prompt_token_ids,
      KVCacheBackend& kv_cache,
      std::int32_t sequence_id = -1);
  ModelStepOutput ForwardPrefillChunkArgmax(
      const std::vector<std::int32_t>& prompt_token_ids,
      std::int32_t start,
      std::int32_t end,
      KVCacheBackend& kv_cache,
      cudaStream_t compute_stream,
      std::int32_t sequence_id = -1);
  ModelStepOutput ForwardPrefillChunkArgmax(
      const std::vector<std::int32_t>& prompt_token_ids,
      std::int32_t start,
      std::int32_t end,
      KVCacheBackend& kv_cache,
      std::int32_t sequence_id = -1);
```

- [ ] **Step 3: 在 `qwen_model.cpp` 里保留 batched full-prefill 结构，只把 paged 分支改为透传 `compute_stream`**

用下面这两个定义替换当前 `ForwardPrefillArgmax(...)` 的实现：

```cpp
ModelStepOutput QwenModel::ForwardPrefillArgmax(
    const std::vector<std::int32_t>& prompt_token_ids,
    KVCacheBackend& kv_cache,
    std::int32_t sequence_id) {
  return ForwardPrefillArgmax(
      prompt_token_ids,
      kv_cache,
      nullptr,
      sequence_id);
}

ModelStepOutput QwenModel::ForwardPrefillArgmax(
    const std::vector<std::int32_t>& prompt_token_ids,
    KVCacheBackend& kv_cache,
    cudaStream_t compute_stream,
    std::int32_t sequence_id) {
  if (prompt_token_ids.empty()) {
    throw std::runtime_error("prompt token ids must not be empty");
  }

  const std::int32_t seq_len = static_cast<std::int32_t>(prompt_token_ids.size());
  const std::int32_t hidden_size = cfg_.hidden_size;
  std::vector<float> hidden_states(static_cast<std::size_t>(seq_len) * hidden_size, 0.0f);
  std::vector<std::int32_t> positions(seq_len, 0);
  for (std::int32_t idx = 0; idx < seq_len; ++idx) {
    positions[idx] = idx;
  }

  LaunchEmbeddingGather(
      MakeCpuTensor(embedding_table_host_.data(), {cfg_.vocab_size, hidden_size}),
      prompt_token_ids.data(),
      seq_len,
      MakeCpuTensor(hidden_states.data(), {seq_len, hidden_size}));

  std::int32_t logical_block_count = 0;
  std::int32_t kv_cache_seq_len = 0;
  if (auto* continuous_cache = dynamic_cast<ContinuousKVCache*>(&kv_cache)) {
    if (continuous_cache->num_layers() != cfg_.num_hidden_layers ||
        continuous_cache->max_seq_len() < seq_len) {
      throw std::runtime_error("kv cache is not prepared for prefill");
    }
    continuous_cache->Reset();
    for (std::size_t layer_idx = 0; layer_idx < layers_.size(); ++layer_idx) {
      const auto& layer = layers_[layer_idx];
      layer.ForwardPrefill(
          hidden_states,
          positions,
          continuous_cache->Layer(static_cast<std::int32_t>(layer_idx)),
          gemm_,
          input_workspace_,
          output_workspace_);
    }
    continuous_cache->SetSeqLen(seq_len);
    kv_cache_seq_len = continuous_cache->seq_len();
  } else if (auto* paged_cache = dynamic_cast<PagedKVCache*>(&kv_cache)) {
    if (paged_cache->num_layers() != cfg_.num_hidden_layers ||
        paged_cache->max_seq_len() < seq_len) {
      throw std::runtime_error("kv cache is not prepared for prefill");
    }
    if (sequence_id < 0) {
      paged_cache->Reset();
    } else if (paged_cache->SequenceSeqLen(sequence_id) != 0) {
      throw std::runtime_error("paged sequence is not empty for prefill");
    }

    std::vector<TokenBlockLocation> token_locations;
    token_locations.reserve(static_cast<std::size_t>(seq_len));
    for (std::int32_t idx = 0; idx < seq_len; ++idx) {
      token_locations.push_back(
          sequence_id < 0 ? paged_cache->AppendTokenSlot()
                          : paged_cache->AppendTokenSlot(sequence_id));
    }

    for (std::size_t layer_idx = 0; layer_idx < layers_.size(); ++layer_idx) {
      const auto& layer = layers_[layer_idx];
      layer.ForwardPrefillPaged(
          hidden_states,
          positions,
          token_locations,
          *paged_cache,
          static_cast<std::int32_t>(layer_idx),
          gemm_,
          input_workspace_,
          output_workspace_,
          compute_stream);
    }

    logical_block_count = sequence_id < 0 ? paged_cache->logical_block_count()
                                          : paged_cache->LogicalBlockCount(sequence_id);
    kv_cache_seq_len = sequence_id < 0 ? paged_cache->seq_len()
                                       : paged_cache->SequenceSeqLen(sequence_id);
  } else {
    throw std::runtime_error("unsupported kv cache backend for prefill");
  }

  std::vector<float> final_hidden(hidden_states.size(), 0.0f);
  LaunchRmsNorm(
      MakeCpuTensor(hidden_states.data(), {seq_len, hidden_size}),
      MakeCpuTensor(final_norm_weight_.data(), {hidden_size}),
      cfg_.rms_norm_eps,
      MakeCpuTensor(final_hidden.data(), {seq_len, hidden_size}));

  const auto last_begin =
      final_hidden.begin() + static_cast<std::ptrdiff_t>(seq_len - 1) * hidden_size;
  std::vector<float> last_token(last_begin, last_begin + hidden_size);
  const std::vector<float> logits = RunLinearHost(
      last_token,
      1,
      lm_head_,
      gemm_,
      input_workspace_,
      output_workspace_,
      compute_stream);

  const auto best_it = std::max_element(logits.begin(), logits.end());
  ModelStepOutput output;
  output.argmax_token_id = static_cast<std::int32_t>(
      std::distance(logits.begin(), best_it));
  output.processed_tokens = seq_len;
  output.kv_cache_seq_len = kv_cache_seq_len;
  output.kv_cache_logical_block_count = logical_block_count;
  output.attention_backend = "dense";
  return output;
}
```

这个 Task 结束时，`QwenModel` 已经能接收 stream，但真正的 paged full-prefill 线性层仍然还没透传到 `DecoderLayer::ForwardPrefillPaged(...)`，所以构建还应该继续失败。

- [ ] **Step 4: 再次构建目标，确认失败点前移到 `DecoderLayer::ForwardPrefillPaged(..., compute_stream)`**

运行：

```powershell
uv tool run --from cmake cmake --build mytrue_vllm/build --config Release --target test_model_runner_full_prefill_stream
```

预期：

- 失败点前移到 `DecoderLayer::ForwardPrefillPaged(...)` 缺少带 `cudaStream_t` 的重载

- [ ] **Step 5: Commit**

```powershell
if (Test-Path .git) {
  git add mytrue_vllm/include/model/qwen_model.h mytrue_vllm/src/model/qwen_model.cpp
  git commit -m "feat: thread full prefill stream through qwen model"
} else {
  Write-Host "Skip commit: .git not present"
}
```

## Task 4: Make `DecoderLayer::ForwardPrefillPaged(...)` Stream-Aware

**Files:**
- Modify: `mytrue_vllm/include/model/decoder_layer.h`
- Modify: `mytrue_vllm/src/model/decoder_layer.cpp`

- [ ] **Step 1: 重跑目标，确认最后一个红灯就在 `DecoderLayer`**

运行：

```powershell
uv tool run --from cmake cmake --build mytrue_vllm/build --config Release --target test_model_runner_full_prefill_stream
```

预期：

- 编译失败
- 报错落在 `ForwardPrefillPaged(..., compute_stream)` 缺失

- [ ] **Step 2: 在头文件里为 `ForwardPrefillPaged(...)` 增加 `compute_stream` 重载**

把 `mytrue_vllm/include/model/decoder_layer.h` 中 paged full-prefill 的声明改成：

```cpp
  void ForwardPrefillPaged(
      std::vector<float>& hidden_states,
      const std::vector<std::int32_t>& positions,
      const std::vector<TokenBlockLocation>& token_locations,
      PagedKVCache& kv_cache,
      std::int32_t layer_idx,
      GemmRunner& gemm,
      WorkspaceManager& input_workspace,
      WorkspaceManager& output_workspace,
      cudaStream_t compute_stream) const;
  void ForwardPrefillPaged(
      std::vector<float>& hidden_states,
      const std::vector<std::int32_t>& positions,
      const std::vector<TokenBlockLocation>& token_locations,
      PagedKVCache& kv_cache,
      std::int32_t layer_idx,
      GemmRunner& gemm,
      WorkspaceManager& input_workspace,
      WorkspaceManager& output_workspace) const;
```

- [ ] **Step 3: 在实现文件里保留现有数学语义，只把 CUDA-backed 线性层显式切到 `compute_stream`**

把 `mytrue_vllm/src/model/decoder_layer.cpp` 中当前的 `ForwardPrefillPaged(...)` 改成下面这两个函数：

```cpp
void DecoderLayer::ForwardPrefillPaged(
    std::vector<float>& hidden_states,
    const std::vector<std::int32_t>& positions,
    const std::vector<TokenBlockLocation>& token_locations,
    PagedKVCache& kv_cache,
    std::int32_t layer_idx,
    GemmRunner& gemm,
    WorkspaceManager& input_workspace,
    WorkspaceManager& output_workspace) const {
  ForwardPrefillPaged(
      hidden_states,
      positions,
      token_locations,
      kv_cache,
      layer_idx,
      gemm,
      input_workspace,
      output_workspace,
      nullptr);
}

void DecoderLayer::ForwardPrefillPaged(
    std::vector<float>& hidden_states,
    const std::vector<std::int32_t>& positions,
    const std::vector<TokenBlockLocation>& token_locations,
    PagedKVCache& kv_cache,
    std::int32_t layer_idx,
    GemmRunner& gemm,
    WorkspaceManager& input_workspace,
    WorkspaceManager& output_workspace,
    cudaStream_t compute_stream) const {
  const std::int32_t seq_len = static_cast<std::int32_t>(positions.size());
  const std::int32_t hidden_size = cfg_.hidden_size;
  const std::int32_t num_attention_heads = cfg_.num_attention_heads;
  const std::int32_t num_key_value_heads = cfg_.num_key_value_heads;
  const std::int32_t head_dim = hidden_size / num_attention_heads;
  const std::int32_t kv_hidden_size = num_key_value_heads * head_dim;
  const std::int32_t intermediate_size = cfg_.intermediate_size;

  if (static_cast<std::size_t>(seq_len) * hidden_size != hidden_states.size()) {
    throw std::runtime_error("hidden state size mismatch");
  }
  if (static_cast<std::int32_t>(token_locations.size()) != seq_len) {
    throw std::runtime_error("paged kv cache token location count mismatch");
  }

  std::vector<float> normed(hidden_states.size(), 0.0f);
  LaunchRmsNorm(
      MakeCpuTensor(hidden_states.data(), {seq_len, hidden_size}),
      MakeCpuTensor(input_norm_weight_.data(), {hidden_size}),
      cfg_.rms_norm_eps,
      MakeCpuTensor(normed.data(), {seq_len, hidden_size}));

  std::vector<float> q = RunLinearHost(
      normed, seq_len, q_proj_, gemm, input_workspace, output_workspace, compute_stream);
  std::vector<float> k = RunLinearHost(
      normed, seq_len, k_proj_, gemm, input_workspace, output_workspace, compute_stream);
  std::vector<float> v = RunLinearHost(
      normed, seq_len, v_proj_, gemm, input_workspace, output_workspace, compute_stream);

  LaunchRoPE(
      MakeCpuTensor(q.data(), {seq_len, num_attention_heads, head_dim}),
      MakeCpuTensor(k.data(), {seq_len, num_key_value_heads, head_dim}),
      positions.data(),
      cfg_.rope_theta);

  for (std::int32_t token_idx = 0; token_idx < seq_len; ++token_idx) {
    const auto token_begin = static_cast<std::size_t>(token_idx) * kv_hidden_size;
    std::vector<float> key_token(
        k.begin() + static_cast<std::ptrdiff_t>(token_begin),
        k.begin() + static_cast<std::ptrdiff_t>(token_begin + kv_hidden_size));
    std::vector<float> value_token(
        v.begin() + static_cast<std::ptrdiff_t>(token_begin),
        v.begin() + static_cast<std::ptrdiff_t>(token_begin + kv_hidden_size));
    kv_cache.WriteToken(
        layer_idx,
        token_locations[static_cast<std::size_t>(token_idx)],
        key_token,
        value_token);
  }

  std::vector<float> attn_context(
      static_cast<std::size_t>(seq_len) * hidden_size,
      0.0f);
  LaunchDenseAttentionPrefill(
      MakeCpuTensor(q.data(), {seq_len, num_attention_heads, head_dim}),
      MakeCpuTensor(k.data(), {seq_len, num_key_value_heads, head_dim}),
      MakeCpuTensor(v.data(), {seq_len, num_key_value_heads, head_dim}),
      MakeCpuTensor(attn_context.data(), {seq_len, num_attention_heads, head_dim}));

  std::vector<float> attn_output = RunLinearHost(
      attn_context, seq_len, o_proj_, gemm, input_workspace, output_workspace, compute_stream);
  for (std::size_t idx = 0; idx < hidden_states.size(); ++idx) {
    hidden_states[idx] += attn_output[idx];
  }

  std::vector<float> post_attn_norm(hidden_states.size(), 0.0f);
  LaunchRmsNorm(
      MakeCpuTensor(hidden_states.data(), {seq_len, hidden_size}),
      MakeCpuTensor(post_attention_norm_weight_.data(), {hidden_size}),
      cfg_.rms_norm_eps,
      MakeCpuTensor(post_attn_norm.data(), {seq_len, hidden_size}));

  std::vector<float> gate = RunLinearHost(
      post_attn_norm, seq_len, gate_proj_, gemm, input_workspace, output_workspace, compute_stream);
  std::vector<float> up = RunLinearHost(
      post_attn_norm, seq_len, up_proj_, gemm, input_workspace, output_workspace, compute_stream);

  std::vector<float> activated(static_cast<std::size_t>(seq_len) * intermediate_size, 0.0f);
  for (std::size_t idx = 0; idx < activated.size(); ++idx) {
    const float gate_value = gate[idx];
    const float silu = gate_value / (1.0f + std::exp(-gate_value));
    activated[idx] = silu * up[idx];
  }

  std::vector<float> mlp_output = RunLinearHost(
      activated, seq_len, down_proj_, gemm, input_workspace, output_workspace, compute_stream);
  for (std::size_t idx = 0; idx < hidden_states.size(); ++idx) {
    hidden_states[idx] += mlp_output[idx];
  }
}
```

注意这个 Task 明确不改：

- `LaunchRmsNorm(...)`
- `LaunchRoPE(...)`
- `LaunchDenseAttentionPrefill(...)`
- `kv_cache.WriteToken(...)`

它们继续保持当前语义，本阶段只扩大 `RunLinearHost(...)` 的 stream 覆盖面。

- [ ] **Step 4: 构建并运行聚焦 C++ 测试，确认 full-prefill stream 主链已经转绿**

运行：

```powershell
uv tool run --from cmake cmake --build mytrue_vllm/build --config Release --target test_model_runner_full_prefill_stream test_model_runner_prefill_chunk_stream test_model_runner_decode_stream
uv tool run --from cmake ctest --test-dir mytrue_vllm/build -C Release -V -R "model_runner_(decode_stream|prefill_chunk_stream|full_prefill_stream)"
```

预期：

- 三个测试目标都能成功编译
- `model_runner_decode_stream`
- `model_runner_prefill_chunk_stream`
- `model_runner_full_prefill_stream`

全部 PASS

- [ ] **Step 5: Commit**

```powershell
if (Test-Path .git) {
  git add mytrue_vllm/include/model/decoder_layer.h mytrue_vllm/src/model/decoder_layer.cpp
  git commit -m "feat: make paged full prefill stream aware"
} else {
  Write-Host "Skip commit: .git not present"
}
```

## Task 5: Add Integration Coverage, Update README, and Run the Final Verification Matrix

**Files:**
- Create: `mytrue_vllm/tests/python/test_full_prefill_matches_chunked_prefill.py`
- Modify: `mytrue_vllm/README.md`

- [ ] **Step 1: 新增 full-prefill vs chunked-prefill 的 Python 集成回归测试**

新建 `mytrue_vllm/tests/python/test_full_prefill_matches_chunked_prefill.py`：

```python
from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import pytest


DEFAULT_MODEL_DIR = (
    Path("mytrue_vllm/models/Qwen2.5-0.5B-Instruct").resolve()
)


@pytest.mark.integration
def test_full_prefill_matches_chunked_prefill(tmp_path: Path) -> None:
    model_dir = os.environ.get("MYTRUE_VLLM_MODEL_DIR")
    if not model_dir and DEFAULT_MODEL_DIR.exists():
        model_dir = str(DEFAULT_MODEL_DIR)
    if not model_dir:
        pytest.skip("MYTRUE_VLLM_MODEL_DIR not set")

    bin_path = os.environ.get("MYTRUE_VLLM_BIN", "mytrue_vllm/build/Release/qwen_infer.exe")
    max_new_tokens = 4
    prefill_chunk_tokens = 3

    tokens_json = tmp_path / "tokens.json"
    full_json = tmp_path / "full.json"
    chunked_json = tmp_path / "chunked.json"

    subprocess.run(
        [
            "uv",
            "run",
            "--no-project",
            "--with",
            "transformers",
            "python",
            "mytrue_vllm/scripts/tokenize_qwen.py",
            "--model-dir",
            model_dir,
            "--prompt-file",
            "mytrue_vllm/tests/fixtures/prompts/block_boundary.txt",
            "--output-json",
            str(tokens_json),
        ],
        check=True,
    )

    subprocess.run(
        [
            bin_path,
            "--model-dir",
            model_dir,
            "--tokens-json",
            str(tokens_json),
            "--max-new-tokens",
            str(max_new_tokens),
            "--kv-cache-backend",
            "paged",
            "--dump-steps-json",
            str(full_json),
        ],
        check=True,
    )

    subprocess.run(
        [
            bin_path,
            "--model-dir",
            model_dir,
            "--tokens-json",
            str(tokens_json),
            "--max-new-tokens",
            str(max_new_tokens),
            "--kv-cache-backend",
            "paged",
            "--prefill-chunk-tokens",
            str(prefill_chunk_tokens),
            "--dump-steps-json",
            str(chunked_json),
        ],
        check=True,
    )

    token_payload = json.loads(tokens_json.read_text(encoding="utf-8"))
    full_actual = json.loads(full_json.read_text(encoding="utf-8"))
    chunked_actual = json.loads(chunked_json.read_text(encoding="utf-8"))

    assert full_actual["generated_token_ids"] == chunked_actual["generated_token_ids"]

    full_prefill_steps = [step for step in full_actual["steps"] if step["mode"] == "prefill"]
    chunked_prefill_steps = [step for step in chunked_actual["steps"] if step["mode"] == "prefill"]

    assert len(full_prefill_steps) == 1
    assert len(chunked_prefill_steps) >= 2
    assert full_prefill_steps[0]["processed_tokens"] == len(token_payload["token_ids"])
    assert chunked_prefill_steps[-1]["processed_tokens"] == len(token_payload["token_ids"])
    assert full_prefill_steps[0]["argmax_token_id"] == chunked_prefill_steps[-1]["argmax_token_id"]
    assert full_prefill_steps[0]["attention_backend"] == "dense"
```

- [ ] **Step 2: 先运行这个新测试和默认 paged backend 测试，确认单请求 full-prefill 行为没有回退**

运行：

```powershell
$env:UV_OFFLINE='1'
$env:MYTRUE_VLLM_HF_REFERENCE_DEVICE='cpu'
uv run --python 3.12 --no-project --with pytest pytest mytrue_vllm/tests/python/test_full_prefill_matches_chunked_prefill.py -v -m integration
uv run --python 3.12 --no-project --with pytest pytest mytrue_vllm/tests/python/test_default_paged_backend.py -v -m integration
```

预期：

- `test_full_prefill_matches_chunked_prefill.py` PASS
- `test_default_paged_backend.py` PASS
- 默认 paged 路径的第一个 step 仍然是 `"dense"`

- [ ] **Step 3: 更新 README，把 Phase 6A 的边界和验证项写清楚**

在 `mytrue_vllm/README.md` 的 “Current runtime snapshot” 区域补充一条能力说明：

```md
- single-request paged full-prefill now routes CUDA-backed linear/GEMM work through a dedicated `ModelRunner` compute stream
```

在 “Phase 5D boundary” 之后新增一个 “Phase 6A boundary” 小节：

```md
Phase 6A boundary:

- `ModelRunner` now owns a dedicated internal compute stream for paged full-prefill
- `RunPrefill(...) -> ForwardPrefillArgmax(...) -> ForwardPrefillPaged(...)` threads `cudaStream_t` through the paged full-prefill path
- stream ownership in this phase only covers CUDA-backed `RunLinearHost(...) + GEMM` work
- this is still not full device-native prefill; `embedding`, `rmsnorm`, `rope`, `dense attention`, and `PagedKVCache::WriteToken(...)` remain outside stream-native scope
```

在测试章节补充 Phase 6A 的聚焦验证命令：

```md
Phase 6A focused checks:

    ```powershell
    uv tool run --from cmake ctest --test-dir mytrue_vllm/build -V -C Release -R "model_runner_(decode_stream|prefill_chunk_stream|full_prefill_stream)"
    $env:UV_OFFLINE='1'
    $env:MYTRUE_VLLM_HF_REFERENCE_DEVICE='cpu'
    uv run --python 3.12 --no-project --with pytest pytest mytrue_vllm/tests/python/test_default_paged_backend.py -v -m integration
    uv run --python 3.12 --no-project --with pytest pytest mytrue_vllm/tests/python/test_full_prefill_matches_chunked_prefill.py -v -m integration
    ```
```

- [ ] **Step 4: 运行最终验证矩阵，确认本阶段收口**

运行：

```powershell
uv tool run --from cmake cmake -S mytrue_vllm -B mytrue_vllm/build
uv tool run --from cmake cmake --build mytrue_vllm/build --config Release
uv tool run --from cmake ctest --test-dir mytrue_vllm/build -C Release -V
$env:UV_OFFLINE='1'
$env:MYTRUE_VLLM_HF_REFERENCE_DEVICE='cpu'
uv run --python 3.12 --no-project --with pytest pytest mytrue_vllm/tests/python/test_default_paged_backend.py -v -m integration
uv run --python 3.12 --no-project --with pytest pytest mytrue_vllm/tests/python/test_chunked_prefill_integration.py -v -m integration
uv run --python 3.12 --no-project --with pytest pytest mytrue_vllm/tests/python/test_paged_decode_step.py -v -m integration
uv run --python 3.12 --no-project --with pytest pytest mytrue_vllm/tests/python/test_full_prefill_matches_chunked_prefill.py -v -m integration
```

预期：

- C++ 全量 `ctest` 全部 PASS
- 默认 paged backend、chunked-prefill、paged decode、新增 full-vs-chunked 这 4 个关键 Python 集成测试全部 PASS

- [ ] **Step 5: Commit**

```powershell
if (Test-Path .git) {
  git add mytrue_vllm/tests/python/test_full_prefill_matches_chunked_prefill.py mytrue_vllm/README.md
  git commit -m "test: cover full prefill stream parity"
} else {
  Write-Host "Skip commit: .git not present"
}
```

## Spec Coverage Check

- 设计文档里的核心目标 “paged full-prefill internal stream-aware” 由 Task 2、Task 3、Task 4 直接实现。

- “不改外部调用语义” 通过只改 `ModelRunner` 内部重载、明确不改 [llm_engine.cpp](E:/VLLM_program/vllm/vllm-main/mytrue_vllm/src/engine/llm_engine.cpp) 来满足。

- “只扩大 CUDA-backed `RunLinearHost + GEMM` 的 stream 覆盖，而不是宣称 full device-native prefill” 由 Task 4 的实现边界和 Task 5 的 README 更新共同覆盖。

- “补充聚焦 C++ 验证与 Python 集成验证” 由 Task 1 和 Task 5 覆盖。
