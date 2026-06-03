# Phase 11B Decode CUDA Graph Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 为 `mytrue_vllm/` 的 `GPUWorker decode-only batch iteration` 落地 `CUDA Graph` capture / replay，补齐 exact-shape graph cache、graph-ready decode device subchain、CLI/trace telemetry 与 focused regression coverage，同时保持 `Phase 11A` 的 `Qwen + Llama` 兼容主线和现有 prefill / packed-prefill 语义不回退。

**Architecture:** 先在控制面引入 `DecodeCudaGraphMode` 与 batch trace telemetry，再新增 `runtime/cuda_graph_runner` 承载 exact-shape key、warmup/capture/replay 和 fallback 策略。随后在共享的 `DecoderOnlyModelBase` / `ModelRunner` 上补一条 graph-ready decode entry 设备子链，让 `GPUWorker` 可以只对 decode-only iteration 进行 graph 捕获，而不把 prefill 或 packed-prefill 带入本阶段。

**Tech Stack:** C++17、CUDA、cuBLAS、现有 `GPUWorker` / `ModelRunner` / `DecoderOnlyModelBase` / `PagedKVCache` runtime、PowerShell、`uv`、CMake、ctest、pytest。

---

执行注记：

- 当前工作区没有 `.git`；本计划中的“提交”统一替换为“写入阶段检查点日志”。
- 检查点日志统一写入 `mytrue_vllm/tmp_phase11b_execution_checkpoints.log`。
- 除非任务中另有说明，C++ 构建与验证统一使用：
  - `uv tool run --from cmake cmake --build mytrue_vllm/build --config Release --target <target>`
  - `uv tool run --from cmake ctest --test-dir mytrue_vllm/build -V -C Release -R "<regex>"`
- 本阶段不实现 prefill graph、packed-prefill graph、quantization、multi-GPU、整层 fused；如果执行时出现这些方向的扩展需求，应视为越界并停止。

## Scope Check

这份 spec 只覆盖一个子系统：`decode-only batch iteration` 的 `CUDA Graph` 主线。它不与 `Phase 11A` 的模型族兼容、也不与 prefill / packed-prefill 继续深挖混在一起，因此可以由一份计划完整落地。

## File Map

### 控制面、配置与 telemetry

- Create: `mytrue_vllm/include/runtime/cuda_graph_runner.h`
  - 放置 `DecodeCudaGraphMode`、graph key、telemetry、graph runner 对外接口。
- Modify: `mytrue_vllm/include/engine/llm_engine.h`
  - 给 `GenerationConfig`、`BatchIterationTrace` 增加 decode cuda graph 配置与观测字段。
- Modify: `mytrue_vllm/src/engine/llm_engine.cpp`
  - 把 `decode cuda graph mode` 从配置线程化到 `GPUWorker`，并把 graph telemetry 落入 batch trace。
- Modify: `mytrue_vllm/src/main.cpp`
  - 增加 `--decode-cuda-graph-mode off|auto|force` 参数与 JSON 输出字段。

### graph cache 与运行时接线

- Create: `mytrue_vllm/src/runtime/cuda_graph_runner.cpp`
  - 实现 exact-shape key、warmup/capture/replay 状态机、LRU cache、pinned host / stable device buffer 管理。
- Modify: `mytrue_vllm/include/runtime/gpu_worker.h`
  - 给 `GPUWorker` 增加 decode graph runner、mode setter 和 iteration telemetry 通路。
- Modify: `mytrue_vllm/src/runtime/gpu_worker.cpp`
  - 识别 decode-only iteration，graphable 时走 graph path，否则走 eager path。

### 共享 decode graph-ready 子链

- Modify: `mytrue_vllm/include/model/causal_lm_model.h`
  - 声明 decode graph-ready entry 所需的 batch/device view 与结果 view。
- Modify: `mytrue_vllm/include/model/decoder_only_model_base.h`
  - 为共享 decoder-only 基类增加 graph-ready decode entry API。
- Modify: `mytrue_vllm/src/model/decoder_only_model_base.cpp`
  - 实现 graph-safe decode entry 提交逻辑，去掉 captured region 内的 host vector + sync 依赖。
- Modify: `mytrue_vllm/include/model/decoder_layer.h`
  - 增加 decode graph-ready entry helper 声明。
- Modify: `mytrue_vllm/src/model/decoder_layer.cpp`
  - 实现 graph-ready decode entry 内部层执行 helper。
- Modify: `mytrue_vllm/include/kernels/launchers.h`
  - 为 graph-ready decode 子链声明 device-metadata 友好的 embedding / rope / paged-decode / argmax launcher。
- Modify: `mytrue_vllm/src/kernels/embedding.cu`
  - 新增直接消费 device token-id 指针的 gather launcher，capture 内禁止再做 host staging。
- Modify: `mytrue_vllm/src/kernels/rope.cu`
  - 新增直接消费 device position 指针的 RoPE launcher，capture 内禁止再做 host staging。
- Modify: `mytrue_vllm/src/kernels/paged_attention.cu`
  - 新增真正的 CUDA decode attention 路径与 decode token KV 写入 helper；当前 `LaunchPagedAttentionDecode(...)` 只支持 CPU tensor，不能直接用于 graph capture。
- Modify: `mytrue_vllm/include/runtime/model_runner.h`
  - 暴露 graph-ready decode entry wrapper 与 graph 友好 batch input/output 适配接口。
- Modify: `mytrue_vllm/src/runtime/model_runner.cpp`
  - 把 graph-ready decode entry 委托到共享模型基类，并保留现有 eager API。

### 构建与回归测试

- Modify: `mytrue_vllm/CMakeLists.txt`
  - 将 `cuda_graph_runner.cpp` 挂入 `qwen_infer`、`test_gpu_worker`、`test_llm_engine_batch` 等 target，并新增 `test_cuda_graph_runner`。
- Create: `mytrue_vllm/tests/cpp/test_cuda_graph_runner.cpp`
  - 覆盖 exact-shape key、warmup/capture/replay/fallback 状态机。
- Modify: `mytrue_vllm/tests/cpp/test_model_runner_decode_stream.cpp`
  - 覆盖 graph-ready decode entry 与 eager decode 一致性。
- Modify: `mytrue_vllm/tests/cpp/test_gpu_worker.cpp`
  - 覆盖 `GPUWorker` decode-only iteration graph hit / miss / fallback。
- Modify: `mytrue_vllm/tests/cpp/test_llm_engine_batch.cpp`
  - 覆盖 batch trace 中的 decode cuda graph telemetry。
- Create: `mytrue_vllm/tests/python/test_decode_cuda_graph_integration.py`
  - 通过 `qwen_infer.exe` 验证 `--decode-cuda-graph-mode off|auto|force` 的 CLI 行为与 JSON 输出。

### 文档与阶段收口

- Modify: `mytrue_vllm/README.md`
  - 补充 decode cuda graph 用法与本阶段边界。
- Modify: `mytrue_vllm/docs/README.md`
  - 把 `Phase 11B` design / plan / summary 加入阶段入口。
- Create: `mytrue_vllm/docs/阶段十一/summaries/2026-05-08-phase11b-summary.zh-CN.md`
  - 记录 Phase 11B 的实现边界、验证矩阵、后续 Phase 11C 衔接点。

## Task 1: 建立 Decode CUDA Graph 控制面与 telemetry 骨架

**Files:**

- Create: `mytrue_vllm/include/runtime/cuda_graph_runner.h`
- Modify: `mytrue_vllm/include/engine/llm_engine.h`
- Modify: `mytrue_vllm/src/engine/llm_engine.cpp`
- Modify: `mytrue_vllm/src/main.cpp`
- Modify: `mytrue_vllm/include/runtime/gpu_worker.h`
- Modify: `mytrue_vllm/tests/cpp/test_llm_engine_batch.cpp`

- [ ] **Step 1: 先写会失败的 batch trace 回归测试**

在 `mytrue_vllm/tests/cpp/test_llm_engine_batch.cpp` 新增一个 decode-only trace 断言块，直接要求新字段存在并保持 eager 默认语义：

```cpp
    {
      mytrue_vllm::LLMEngine engine;
      engine.LoadModel("mytrue_vllm/tests/fixtures/toy_qwen");

      mytrue_vllm::BatchRequestInput short_request;
      short_request.request_id = "short";
      short_request.prompt_token_ids = {1, 2, 3, 4};
      short_request.max_new_tokens = 2;

      mytrue_vllm::BatchRequestInput long_request;
      long_request.request_id = "long";
      long_request.prompt_token_ids = {1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1};
      long_request.max_new_tokens = 2;

      mytrue_vllm::GenerationConfig cfg;
      cfg.kv_cache_backend_type = mytrue_vllm::KVCacheBackendType::kPaged;
      cfg.prefill_chunk_tokens = 8;
      cfg.decode_cuda_graph_mode = mytrue_vllm::DecodeCudaGraphMode::kOff;

      const mytrue_vllm::BatchGenerationResult result = engine.GenerateBatch(
          {short_request, long_request},
          cfg,
          2,
          16);

      bool saw_decode_only_iteration = false;
      for (const mytrue_vllm::BatchIterationTrace& iteration : result.iterations) {
        if (iteration.batch_kind == "decode-only") {
          saw_decode_only_iteration = true;
        }
        if (iteration.decode_cuda_graph_mode != "off") {
          throw std::runtime_error("trace should expose decode cuda graph mode");
        }
        if (iteration.decode_cuda_graph_used ||
            iteration.decode_cuda_graph_cache_hit ||
            iteration.decode_cuda_graph_captured) {
          throw std::runtime_error("graph-off trace should keep decode graph flags false");
        }
        if (!iteration.decode_cuda_graph_key_repr.empty()) {
          throw std::runtime_error("graph-off trace should not expose a graph key");
        }
      }
      if (!saw_decode_only_iteration) {
        throw std::runtime_error("expected at least one decode-only iteration");
      }
    }
```

- [ ] **Step 2: 运行测试，确认它先失败**

Run:

```powershell
uv tool run --from cmake cmake --build mytrue_vllm/build --config Release --target test_llm_engine_batch
```

Expected:

- 编译失败，提示 `DecodeCudaGraphMode`、`decode_cuda_graph_mode` 或新的 trace 字段尚未定义。

- [ ] **Step 3: 在 graph runner 头文件中定义 mode 和 telemetry 基础类型**

新建 `mytrue_vllm/include/runtime/cuda_graph_runner.h`，先放最小控制面声明：

```cpp
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace mytrue_vllm {

enum class DecodeCudaGraphMode : std::int32_t {
  kOff = 0,
  kAuto = 1,
  kForce = 2,
};

inline const char* DecodeCudaGraphModeName(DecodeCudaGraphMode mode) {
  switch (mode) {
    case DecodeCudaGraphMode::kOff:
      return "off";
    case DecodeCudaGraphMode::kAuto:
      return "auto";
    case DecodeCudaGraphMode::kForce:
      return "force";
  }
  return "unknown";
}

struct DecodeCudaGraphTelemetry {
  DecodeCudaGraphMode mode = DecodeCudaGraphMode::kAuto;
  bool used = false;
  bool cache_hit = false;
  bool captured = false;
  std::string fallback_reason;
  std::string key_repr;
};

}  // namespace mytrue_vllm
```

- [ ] **Step 4: 把 mode 和 telemetry 线程化到 engine / worker / CLI**

把 `mytrue_vllm/include/engine/llm_engine.h`、`mytrue_vllm/include/runtime/gpu_worker.h` 和 `mytrue_vllm/src/main.cpp` 改成下面这个方向：

```cpp
// include/engine/llm_engine.h
#include "runtime/cuda_graph_runner.h"

struct GenerationConfig {
  std::int32_t max_new_tokens = 0;
  std::int32_t eos_token_id = -1;
  std::int32_t prefill_chunk_tokens = 0;
  KVCacheBackendType kv_cache_backend_type = KVCacheBackendType::kPaged;
  PackedPrefillExecutionMode packed_prefill_execution_mode =
      PackedPrefillExecutionMode::kGroupPrefillMath;
  PackedPrefillCudaKernelMode packed_prefill_cuda_kernel_mode =
      PackedPrefillCudaKernelMode::kBaseline;
  DecodeCudaGraphMode decode_cuda_graph_mode = DecodeCudaGraphMode::kAuto;
};

struct BatchIterationTrace {
  std::int32_t iteration = 0;
  std::string batch_kind;
  std::vector<std::string> decode_request_ids;
  std::vector<DecodeMetadataTrace> decode_metadata_traces;
  std::vector<PrefillChunkTrace> prefill_chunks;
  std::vector<ReleasedBlocksTrace> released_blocks;
  std::size_t metadata_bytes = 0;
  std::int32_t metadata_copy_count = 0;
  bool device_buffer_resized = false;
  std::int32_t decode_request_count = 0;
  std::int32_t prefill_chunk_count = 0;
  std::int32_t full_prefill_count = 0;
  std::int32_t chunked_prefill_count = 0;
  std::int32_t packed_prefill_group_count = 0;
  std::int32_t packed_prefill_segment_count = 0;
  bool packed_prefill_execution_used = false;
  std::int32_t packed_prefill_group_execution_count = 0;
  std::string packed_prefill_execution_backend;
  std::string packed_prefill_cuda_kernel_variant;
  std::string packed_prefill_cuda_kernel_fallback_reason;
  bool packed_prefill_device_path_enabled = false;
  bool kv_cache_device_mirror_used = false;
  std::size_t device_bytes_h2d = 0;
  std::size_t device_bytes_d2h = 0;
  bool device_transfer_bytes_are_lower_bounds = false;
  std::int32_t packed_prefill_token_count = 0;
  std::vector<PackedPrefillGroupTrace> packed_prefill_groups;
  std::int32_t total_token_count = 0;
  std::string decode_cuda_graph_mode;
  bool decode_cuda_graph_used = false;
  bool decode_cuda_graph_cache_hit = false;
  bool decode_cuda_graph_captured = false;
  std::string decode_cuda_graph_fallback_reason;
  std::string decode_cuda_graph_key_repr;
};
```

```cpp
// include/runtime/gpu_worker.h
class GPUWorker {
 public:
  void SetDecodeCudaGraphMode(DecodeCudaGraphMode mode);
  DecodeCudaGraphMode decode_cuda_graph_mode() const {
    return decode_cuda_graph_mode_;
  }

 private:
  DecodeCudaGraphMode decode_cuda_graph_mode_ = DecodeCudaGraphMode::kAuto;
};
```

```cpp
// src/main.cpp
mytrue_vllm::DecodeCudaGraphMode ParseDecodeCudaGraphMode(const std::string& value) {
  if (value == "off") {
    return mytrue_vllm::DecodeCudaGraphMode::kOff;
  }
  if (value == "auto") {
    return mytrue_vllm::DecodeCudaGraphMode::kAuto;
  }
  if (value == "force") {
    return mytrue_vllm::DecodeCudaGraphMode::kForce;
  }
  throw std::runtime_error("unsupported decode cuda graph mode: " + value);
}
```

同时把 usage 和 JSON 写出补上：

```cpp
ofs << "      \"decode_cuda_graph_mode\": \"" << iteration.decode_cuda_graph_mode << "\",\n";
ofs << "      \"decode_cuda_graph_used\": "
    << (iteration.decode_cuda_graph_used ? "true" : "false") << ",\n";
ofs << "      \"decode_cuda_graph_cache_hit\": "
    << (iteration.decode_cuda_graph_cache_hit ? "true" : "false") << ",\n";
ofs << "      \"decode_cuda_graph_captured\": "
    << (iteration.decode_cuda_graph_captured ? "true" : "false") << ",\n";
ofs << "      \"decode_cuda_graph_fallback_reason\": \""
    << iteration.decode_cuda_graph_fallback_reason << "\",\n";
ofs << "      \"decode_cuda_graph_key_repr\": \""
    << iteration.decode_cuda_graph_key_repr << "\",\n";
```

- [ ] **Step 5: 在线程化路径里先保留 eager 默认行为**

在 `mytrue_vllm/src/engine/llm_engine.cpp` 里，先把 mode 传给 `GPUWorker`，但不改变运行逻辑，只给 trace 填默认值：

```cpp
  gpu_worker_->SetDecodeCudaGraphMode(cfg.decode_cuda_graph_mode);
```

```cpp
    iteration_trace.decode_cuda_graph_mode =
        DecodeCudaGraphModeName(execution_result.decode_cuda_graph.mode);
    iteration_trace.decode_cuda_graph_used =
        execution_result.decode_cuda_graph.used;
    iteration_trace.decode_cuda_graph_cache_hit =
        execution_result.decode_cuda_graph.cache_hit;
    iteration_trace.decode_cuda_graph_captured =
        execution_result.decode_cuda_graph.captured;
    iteration_trace.decode_cuda_graph_fallback_reason =
        execution_result.decode_cuda_graph.fallback_reason;
    iteration_trace.decode_cuda_graph_key_repr =
        execution_result.decode_cuda_graph.key_repr;
```

并在 `IterationExecutionResult` 中加一份默认 telemetry：

```cpp
  DecodeCudaGraphTelemetry decode_cuda_graph;
```

- [ ] **Step 6: 重新运行 batch trace 测试**

Run:

```powershell
uv tool run --from cmake cmake --build mytrue_vllm/build --config Release --target test_llm_engine_batch
uv tool run --from cmake ctest --test-dir mytrue_vllm/build -V -C Release -R "llm_engine_batch"
```

Expected:

- `test_llm_engine_batch` 编译通过。
- 现有 batch 回归与新增 decode graph 控制面断言通过。

- [ ] **Step 7: 记录 Task 1 检查点**

Run:

```powershell
Add-Content mytrue_vllm/tmp_phase11b_execution_checkpoints.log "Task 1 complete: decode graph control plane and trace skeleton passed on $(Get-Date -Format o)"
```

Expected:

- `mytrue_vllm/tmp_phase11b_execution_checkpoints.log` 新增一行 Task 1 记录。

## Task 2: 实现 exact-shape decode graph cache 与低层状态机

**Files:**

- Modify: `mytrue_vllm/include/runtime/cuda_graph_runner.h`
- Create: `mytrue_vllm/src/runtime/cuda_graph_runner.cpp`
- Create: `mytrue_vllm/tests/cpp/test_cuda_graph_runner.cpp`
- Modify: `mytrue_vllm/CMakeLists.txt`

- [ ] **Step 1: 先写 graph key / warmup / capture / replay 的低层回归测试**

新建 `mytrue_vllm/tests/cpp/test_cuda_graph_runner.cpp`，要求 exact-shape 逻辑清晰可测：

```cpp
#include <stdexcept>
#include <string>
#include <vector>

#include "runtime/cuda_graph_runner.h"

int main() {
  using mytrue_vllm::DecodeCudaGraphMode;
  using mytrue_vllm::DecodeGraphKey;
  using mytrue_vllm::DecodeGraphPlanDecision;
  using mytrue_vllm::DecodeGraphPlanner;

  DecodeGraphKey key_a;
  key_a.decode_batch_size = 2;
  key_a.block_table_indptr = {0, 2, 5};
  key_a.block_table_value_count = 5;

  DecodeGraphKey key_b = key_a;
  key_b.block_table_indptr = {0, 2, 6};
  key_b.block_table_value_count = 6;

  DecodeGraphPlanner planner(/*max_graph_entries=*/2);

  DecodeGraphPlanDecision first = planner.ObserveKey(key_a, DecodeCudaGraphMode::kAuto);
  if (first.cache_hit || first.should_capture || first.should_replay) {
    throw std::runtime_error("first sighting should be warmup-only");
  }
  if (first.fallback_reason != "warmup") {
    throw std::runtime_error("first sighting should report warmup fallback");
  }

  DecodeGraphPlanDecision second = planner.ObserveKey(key_a, DecodeCudaGraphMode::kAuto);
  if (!second.should_capture || second.cache_hit || second.should_replay) {
    throw std::runtime_error("second sighting should request capture");
  }

  planner.MarkCaptured(key_a);
  DecodeGraphPlanDecision third = planner.ObserveKey(key_a, DecodeCudaGraphMode::kAuto);
  if (!third.cache_hit || !third.should_replay || third.should_capture) {
    throw std::runtime_error("captured key should replay on later sightings");
  }

  DecodeGraphPlanDecision miss = planner.ObserveKey(key_b, DecodeCudaGraphMode::kAuto);
  if (miss.cache_hit || miss.should_capture || miss.should_replay) {
    throw std::runtime_error("different exact shape should not hit existing graph");
  }

  return 0;
}
```

- [ ] **Step 2: 运行测试，确认它先失败**

Run:

```powershell
uv tool run --from cmake cmake --build mytrue_vllm/build --config Release --target test_cuda_graph_runner
```

Expected:

- 编译失败，提示 `DecodeGraphKey`、`DecodeGraphPlanner` 或 `DecodeGraphPlanDecision` 尚未定义。

- [ ] **Step 3: 在头文件中补齐 exact-shape key 与 planner 接口**

把 `mytrue_vllm/include/runtime/cuda_graph_runner.h` 扩成下面的接口：

```cpp
struct DecodeGraphKey {
  std::int32_t decode_batch_size = 0;
  std::vector<std::int32_t> block_table_indptr;
  std::size_t block_table_value_count = 0;

  bool operator==(const DecodeGraphKey& other) const {
    return decode_batch_size == other.decode_batch_size &&
           block_table_value_count == other.block_table_value_count &&
           block_table_indptr == other.block_table_indptr;
  }
};

struct DecodeGraphPlanDecision {
  bool eligible = false;
  bool cache_hit = false;
  bool should_capture = false;
  bool should_replay = false;
  std::string fallback_reason;
  std::string key_repr;
};

struct DecodeGraphCacheEntry {
  bool captured = false;
  bool warmup_seen = false;
};

struct DecodeGraphKeyHasher {
  std::size_t operator()(const DecodeGraphKey& key) const noexcept;
};

class DecodeGraphPlanner {
 public:
  explicit DecodeGraphPlanner(std::size_t max_graph_entries);

  DecodeGraphPlanDecision ObserveKey(
      const DecodeGraphKey& key,
      DecodeCudaGraphMode mode);
  void MarkCaptured(const DecodeGraphKey& key);
  void Invalidate(const DecodeGraphKey& key);

 private:
  std::size_t max_graph_entries_ = 0;
  std::unordered_map<DecodeGraphKey, DecodeGraphCacheEntry, DecodeGraphKeyHasher> entries_;
  std::list<DecodeGraphKey> lru_keys_;
};
```

- [ ] **Step 4: 在实现文件中落地 warmup / capture / replay / invalidate 状态机**

在 `mytrue_vllm/src/runtime/cuda_graph_runner.cpp` 实现 planner，至少包含：

```cpp
DecodeGraphPlanDecision DecodeGraphPlanner::ObserveKey(
    const DecodeGraphKey& key,
    DecodeCudaGraphMode mode) {
  DecodeGraphPlanDecision decision;
  decision.eligible = (mode != DecodeCudaGraphMode::kOff);
  decision.key_repr = KeyToString(key);

  if (mode == DecodeCudaGraphMode::kOff) {
    decision.fallback_reason = "mode_off";
    return decision;
  }

  auto it = entries_.find(key);
  if (it == entries_.end()) {
    RememberWarmup(key);
    decision.fallback_reason = "warmup";
    return decision;
  }

  if (!it->second.captured) {
    decision.should_capture = true;
    decision.fallback_reason.clear();
    return decision;
  }

  decision.cache_hit = true;
  decision.should_replay = true;
  return decision;
}
```

要求：

- LRU 容量满时淘汰最旧 graph key。
- `MarkCaptured(...)` 之后，再观察同一个 key 必须返回 `cache_hit=true` 和 `should_replay=true`。
- `Invalidate(...)` 会移除已 capture key，后续重新进入 warmup。

- [ ] **Step 5: 在 CMake 中注册新源文件和新测试**

在 `mytrue_vllm/CMakeLists.txt` 加入：

```cmake
add_executable(
  test_cuda_graph_runner
  tests/cpp/test_cuda_graph_runner.cpp
  src/runtime/cuda_graph_runner.cpp)
target_link_libraries(test_cuda_graph_runner PRIVATE mytrue_vllm_common)
add_test(NAME cuda_graph_runner COMMAND test_cuda_graph_runner)
set_tests_properties(cuda_graph_runner PROPERTIES WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/..)
```

同时把 `src/runtime/cuda_graph_runner.cpp` 预挂到后续会用到的 target：

```cmake
  src/runtime/cuda_graph_runner.cpp
```

至少挂到：

- `qwen_infer`
- `test_gpu_worker`
- `test_llm_engine_batch`

- [ ] **Step 6: 重新运行 graph planner 测试**

Run:

```powershell
uv tool run --from cmake cmake --build mytrue_vllm/build --config Release --target test_cuda_graph_runner
uv tool run --from cmake ctest --test-dir mytrue_vllm/build -V -C Release -R "cuda_graph_runner"
```

Expected:

- `test_cuda_graph_runner` 编译通过。
- `cuda_graph_runner` 通过。

- [ ] **Step 7: 记录 Task 2 检查点**

Run:

```powershell
Add-Content mytrue_vllm/tmp_phase11b_execution_checkpoints.log "Task 2 complete: exact-shape decode graph planner and cache tests passed on $(Get-Date -Format o)"
```

Expected:

- 检查点日志新增 Task 2 记录。

## Task 3: 为共享 decoder-only 栈补 graph-ready decode entry 子链

**Files:**

- Modify: `mytrue_vllm/include/model/causal_lm_model.h`
- Modify: `mytrue_vllm/include/model/decoder_only_model_base.h`
- Modify: `mytrue_vllm/src/model/decoder_only_model_base.cpp`
- Modify: `mytrue_vllm/include/model/decoder_layer.h`
- Modify: `mytrue_vllm/src/model/decoder_layer.cpp`
- Modify: `mytrue_vllm/include/kernels/launchers.h`
- Modify: `mytrue_vllm/src/kernels/embedding.cu`
- Modify: `mytrue_vllm/src/kernels/rope.cu`
- Modify: `mytrue_vllm/src/kernels/paged_attention.cu`
- Modify: `mytrue_vllm/src/kernels/sampler.cu`
- Modify: `mytrue_vllm/include/runtime/model_runner.h`
- Modify: `mytrue_vllm/src/runtime/model_runner.cpp`
- Modify: `mytrue_vllm/tests/cpp/test_model_runner_decode_stream.cpp`

- [ ] **Step 1: 先写 graph-ready decode entry 与 eager decode 一致性的失败测试**

在 `mytrue_vllm/tests/cpp/test_model_runner_decode_stream.cpp` 增加一个单 entry 回归，要求 graph-ready API 与现有 eager decode 一致：

```cpp
    mytrue_vllm::ModelRunner runner;
    runner.Load("mytrue_vllm/tests/fixtures/toy_qwen");
    runner.Prepare(256, mytrue_vllm::KVCacheBackendType::kPaged);

    const std::int32_t sequence_id = runner.CreateSequence();
    const std::vector<std::int32_t> prompt = {1, 2, 3, 4};
    const mytrue_vllm::ModelStepOutput prefill_output =
        runner.RunPrefill(prompt, sequence_id);
    static_cast<void>(prefill_output);

    const mytrue_vllm::PredictedAppendResult prediction =
        runner.PredictAppendTokenSlot(sequence_id);

    mytrue_vllm::DecodeGraphBatchHostInput batch;
    batch.token_ids = {5};
    batch.positions = {prediction.query_position};
    batch.sequence_ids = {sequence_id};
    batch.kv_seq_lens = {prediction.kv_seq_len};
    batch.block_table_indptr = {0, static_cast<std::int32_t>(prediction.predicted_block_table.size())};
    batch.block_tables = prediction.predicted_block_table;

    const mytrue_vllm::ModelStepOutput eager_output = runner.RunDecodeStep(
        5,
        prediction.query_position,
        mytrue_vllm::BuildOwnedDecodeAttentionMetadataFromBlockTable(
            prediction.predicted_block_table,
            prediction.query_position,
            prediction.kv_seq_len).view(),
        sequence_id);

    const mytrue_vllm::DecodeGraphEntryResult graph_output =
        runner.RunDecodeGraphEntryForTest(batch, 0);

    if (graph_output.argmax_token_id != eager_output.argmax_token_id) {
      throw std::runtime_error("graph-ready decode entry should preserve eager argmax");
    }
    if (graph_output.kv_cache_seq_len != eager_output.kv_cache_seq_len) {
      throw std::runtime_error("graph-ready decode entry should preserve kv seq len");
    }
```

- [ ] **Step 2: 运行测试，确认它先失败**

Run:

```powershell
uv tool run --from cmake cmake --build mytrue_vllm/build --config Release --target test_model_runner_decode_stream
```

Expected:

- 编译失败，提示 `DecodeGraphBatchHostInput`、`DecodeGraphEntryResult` 或 `RunDecodeGraphEntryForTest(...)` 尚未定义。

- [ ] **Step 3: 在模型接口中声明 graph-ready decode entry 输入/输出**

把 `mytrue_vllm/include/model/causal_lm_model.h` 增加这些结构：

```cpp
struct DecodeGraphBatchHostInput {
  std::vector<std::int32_t> token_ids;
  std::vector<std::int32_t> positions;
  std::vector<std::int32_t> sequence_ids;
  std::vector<std::int32_t> kv_seq_lens;
  std::vector<std::int32_t> block_table_indptr;
  std::vector<std::int32_t> block_tables;
};

struct DecodeGraphBatchLayout {
  std::vector<std::int32_t> block_table_indptr;
  std::int32_t batch_size = 0;
};

struct DecodeGraphBatchDeviceView {
  const std::int32_t* token_ids = nullptr;
  const std::int32_t* positions = nullptr;
  const std::int32_t* sequence_ids = nullptr;
  const std::int32_t* kv_seq_lens = nullptr;
  const std::int32_t* block_tables = nullptr;
};

struct DecodeGraphEntryResult {
  std::int32_t argmax_token_id = -1;
  std::int32_t kv_cache_seq_len = 0;
  std::int32_t kv_cache_logical_block_count = 0;
};

struct DecodeGraphEntryResultView {
  std::int32_t* argmax_token_ids = nullptr;
  std::int32_t* kv_cache_seq_lens = nullptr;
  std::int32_t* kv_cache_logical_block_counts = nullptr;
};
```

并给统一模型接口加一个 graph-ready 入口：

```cpp
  virtual void ForwardDecodeGraphEntry(
      const DecodeGraphBatchLayout& layout,
      const DecodeGraphBatchDeviceView& batch_view,
      std::int32_t entry_idx,
      PagedKVCache& kv_cache,
      cudaStream_t compute_stream,
      const DecodeGraphEntryResultView& result_view) = 0;
```

- [ ] **Step 4: 在共享 decoder-only 基类和层实现里去掉 captured region 内的 host 依赖**

在 `mytrue_vllm/include/model/decoder_only_model_base.h` / `.cpp` 和 `decoder_layer.h` / `.cpp` 中新增 graph-ready helper，核心方向如下：

```cpp
// decoder_only_model_base.h
void ForwardDecodeGraphEntry(
    const DecodeGraphBatchLayout& layout,
    const DecodeGraphBatchDeviceView& batch_view,
    std::int32_t entry_idx,
    PagedKVCache& kv_cache,
    cudaStream_t compute_stream,
    const DecodeGraphEntryResultView& result_view) override;
```

```cpp
// model_runner.h
DecodeGraphEntryResult RunDecodeGraphEntryForTest(
    const DecodeGraphBatchHostInput& host_input,
    std::int32_t entry_idx);
```

graph-ready path 的实现要求：

- 用稳定 `DeviceBuffer` 或内部 workspace 承接 token / hidden / logits / result。
- captured region 内不再调用 `RunLinearHost(...)`。
- captured region 内不再出现 `cudaStreamSynchronize(...)`。
- 可以在 capture 时保留 host `for (layer_idx)` 和 `for (entry_idx)` 循环，但每一步发射的必须是 graph-safe device ops。
- 必须先补一组 graph-safe launcher，因为当前实现里：
  - `LaunchEmbeddingGather(...)` 会把 `token_ids` 当成 host pointer 并在 CUDA 路径里做 `CopyFromHost(...)`
  - `LaunchRoPE(...)` 会把 `positions` 当成 host pointer 并在 CUDA 路径里做 `CopyFromHost(...)`
  - `LaunchPagedAttentionDecode(...)` 目前只支持 CPU tensor
- 在 `mytrue_vllm/include/kernels/launchers.h` 中新增并统一命名：

```cpp
void LaunchEmbeddingGatherDeviceIds(
    const TensorView& embedding_table,
    const std::int32_t* device_token_ids,
    std::int32_t num_tokens,
    TensorView output);

void LaunchRoPEDevicePositions(
    TensorView q,
    TensorView k,
    const std::int32_t* device_positions,
    float rope_theta);

void LaunchPagedKVWriteTokenDevice(
    const TensorView& key_cache,
    const TensorView& value_cache,
    const std::int32_t* device_block_table,
    std::int32_t num_blocks,
    const std::int32_t* device_kv_seq_len,
    const float* key_token_device,
    const float* value_token_device,
    cudaStream_t stream);

void LaunchPagedAttentionDecodeDevice(
    const TensorView& q,
    const TensorView& key_cache,
    const TensorView& value_cache,
    const std::int32_t* device_block_table,
    std::int32_t num_blocks,
    const std::int32_t* device_kv_seq_len,
    TensorView output);

void LaunchGreedyArgmax(
    const float* logits_device,
    std::int32_t vocab_size,
    cudaStream_t stream,
    std::int32_t* output_token_device);
```

- `embedding.cu` / `rope.cu` 的新 device 版本不得再分配临时 `DeviceBuffer`，也不得再调用 `CopyFromHost(...)`。
- `paged_attention.cu` 里要同时补齐：
  - `LaunchPagedKVWriteTokenDevice(...)`，让 decode token 的 KV 写入从 `device_block_table + kv_seq_len` 推导目标物理块与 block offset，而不是把 host 侧 `TokenBlockLocation` 地址烘焙进 graph。
  - `LaunchPagedAttentionDecodeDevice(...)`，让 decode attention 从 device block table 直接读取分页映射，从而保持 graph key 只依赖 exact shape 而不依赖物理块值本身。
- graph-ready decode entry 至少按下面这条 device 子链执行：

```cpp
LaunchEmbeddingGatherDeviceIds(
    MakeCudaTensor(
        static_cast<const float*>(embedding_table_device_.data()),
        {cfg_.vocab_size, hidden_size}),
    batch_view.token_ids + entry_idx,
    1,
    MakeCudaTensor(static_cast<float*>(hidden_state_device.data()), {1, hidden_size}));

LaunchRmsNorm(
    MakeCudaTensor(static_cast<float*>(hidden_state_device.data()), {1, hidden_size}),
    MakeCudaTensor(
        static_cast<const float*>(input_norm_weight_device_.data()),
        {hidden_size}),
    cfg_.rms_norm_eps,
    MakeCudaTensor(static_cast<float*>(normed_device.data()), {1, hidden_size}));

RunLinearDevice(static_cast<const float*>(normed_device.data()), 1, q_proj_, gemm_, q_device, compute_stream);
RunLinearDevice(static_cast<const float*>(normed_device.data()), 1, k_proj_, gemm_, k_device, compute_stream);
RunLinearDevice(static_cast<const float*>(normed_device.data()), 1, v_proj_, gemm_, v_device, compute_stream);

LaunchRoPEDevicePositions(
    MakeCudaTensor(static_cast<float*>(q_device.data()), {1, num_attention_heads, head_dim}),
    MakeCudaTensor(static_cast<float*>(k_device.data()), {1, num_key_value_heads, head_dim}),
    batch_view.positions + entry_idx,
    cfg_.rope_theta);

LaunchPagedKVWriteTokenDevice(
    kv_cache.LayerKeyDeviceTensor(layer_idx),
    kv_cache.LayerValueDeviceTensor(layer_idx),
    batch_view.block_tables + layout.block_table_indptr[entry_idx],
    layout.block_table_indptr[entry_idx + 1] - layout.block_table_indptr[entry_idx],
    batch_view.kv_seq_lens + entry_idx,
    static_cast<const float*>(k_device.data()),
    static_cast<const float*>(v_device.data()),
    compute_stream);

LaunchPagedAttentionDecodeDevice(
    MakeCudaTensor(static_cast<const float*>(q_device.data()), {1, num_attention_heads, head_dim}),
    kv_cache.LayerKeyDeviceTensor(layer_idx),
    kv_cache.LayerValueDeviceTensor(layer_idx),
    batch_view.block_tables + layout.block_table_indptr[entry_idx],
    layout.block_table_indptr[entry_idx + 1] - layout.block_table_indptr[entry_idx],
    batch_view.kv_seq_lens + entry_idx,
    MakeCudaTensor(static_cast<float*>(attn_context_device.data()), {1, num_attention_heads, head_dim}));

RunLinearDevice(static_cast<const float*>(attn_context_device.data()), 1, o_proj_, gemm_, attn_output_device, compute_stream);
LaunchResidualAdd(
    MakeCudaTensor(static_cast<float*>(hidden_state_device.data()), {1, hidden_size}),
    MakeCudaTensor(static_cast<const float*>(attn_output_device.data()), {1, hidden_size}));
```

- [ ] **Step 5: 在 ModelRunner 中提供一个可测试包装器**

在 `mytrue_vllm/src/runtime/model_runner.cpp` 里增加一个专门给 regression 用的 host wrapper：

```cpp
DecodeGraphEntryResult ModelRunner::RunDecodeGraphEntryForTest(
    const DecodeGraphBatchHostInput& host_input,
    std::int32_t entry_idx) {
  auto* paged_cache = dynamic_cast<PagedKVCache*>(&GetKVCacheBackend());
  if (paged_cache == nullptr) {
    throw std::runtime_error("decode graph test wrapper requires paged kv cache backend");
  }

  EnsureDecodeGraphTestBuffersCapacity(host_input);
  StageDecodeGraphHostInput(host_input, decode_graph_test_buffers_, compute_stream_);
  GetModel().ForwardDecodeGraphEntry(
      decode_graph_test_buffers_.layout,
      decode_graph_test_buffers_.device_view,
      entry_idx,
      *paged_cache,
      compute_stream_,
      decode_graph_test_buffers_.result_view);
  return ReadBackDecodeGraphEntryResult(
      decode_graph_test_buffers_,
      entry_idx,
      compute_stream_);
}
```

要求：

- 在 `mytrue_vllm/include/runtime/model_runner.h` 里同步声明 `DecodeGraphTestBuffers`、`EnsureDecodeGraphTestBuffersCapacity(...)`、`StageDecodeGraphHostInput(...)`、`ReadBackDecodeGraphEntryResult(...)` 这些私有 helper；其中 `DecodeGraphTestBuffers` 同时持有 host-resident `DecodeGraphBatchLayout` 和 device-resident `DecodeGraphBatchDeviceView`，避免在 host loop 里错误读取 device 指针。
- 这个 wrapper 只用于直接回归测试和后续 graph runner 捕获前验证。
- 不改变现有 `RunDecodeStep(...)` eager API 的语义。

- [ ] **Step 6: 重新运行 decode stream 回归**

Run:

```powershell
uv tool run --from cmake cmake --build mytrue_vllm/build --config Release --target test_model_runner_decode_stream
uv tool run --from cmake ctest --test-dir mytrue_vllm/build -V -C Release -R "model_runner_decode_stream"
```

Expected:

- `test_model_runner_decode_stream` 编译通过。
- eager decode stream 回归继续通过。
- 新增 graph-ready decode entry 与 eager 一致性断言通过。

- [ ] **Step 7: 记录 Task 3 检查点**

Run:

```powershell
Add-Content mytrue_vllm/tmp_phase11b_execution_checkpoints.log "Task 3 complete: graph-ready decode entry path preserved eager decode regression on $(Get-Date -Format o)"
```

Expected:

- 检查点日志新增 Task 3 记录。

## Task 4: 集成 GPUWorker decode-only iteration graph path

**Files:**

- Modify: `mytrue_vllm/include/runtime/gpu_worker.h`
- Modify: `mytrue_vllm/src/runtime/gpu_worker.cpp`
- Modify: `mytrue_vllm/include/runtime/model_runner.h`
- Modify: `mytrue_vllm/src/runtime/model_runner.cpp`
- Modify: `mytrue_vllm/src/runtime/cuda_graph_runner.cpp`
- Modify: `mytrue_vllm/tests/cpp/test_gpu_worker.cpp`
- Modify: `mytrue_vllm/tests/cpp/test_llm_engine_batch.cpp`

- [ ] **Step 1: 先写 GPUWorker 的 graph hit / miss / fallback 失败测试**

在 `mytrue_vllm/tests/cpp/test_gpu_worker.cpp` 新增 decode-only iteration 回归：

```cpp
    GPUWorker worker;
    worker.LoadModel("mytrue_vllm/tests/fixtures/toy_qwen");
    worker.Prepare(256, KVCacheBackendType::kPaged);
    worker.SetDecodeCudaGraphMode(mytrue_vllm::DecodeCudaGraphMode::kAuto);

    // build a decode-only BatchExecutionContext, execute twice with same exact shape
    const IterationExecutionResult first = worker.ExecuteIteration(decode_only_context);
    if (first.decode_cuda_graph.used ||
        first.decode_cuda_graph.cache_hit ||
        first.decode_cuda_graph.captured) {
      throw std::runtime_error("first graphable decode iteration should still be warmup");
    }
    if (first.decode_cuda_graph.fallback_reason != "warmup") {
      throw std::runtime_error("first graphable decode iteration should report warmup");
    }

    const IterationExecutionResult second = worker.ExecuteIteration(decode_only_context);
    if (!second.decode_cuda_graph.used) {
      throw std::runtime_error("second identical decode-only iteration should use graph");
    }
    if (!second.decode_cuda_graph.cache_hit) {
      throw std::runtime_error("second identical decode-only iteration should hit graph cache");
    }
```

再在 `test_llm_engine_batch.cpp` 追加 trace 断言：

```cpp
      mytrue_vllm::GenerationConfig graph_cfg = cfg;
      graph_cfg.decode_cuda_graph_mode = mytrue_vllm::DecodeCudaGraphMode::kAuto;

      const mytrue_vllm::BatchGenerationResult graph_result = engine.GenerateBatch(
          {short_request, long_request},
          graph_cfg,
          2,
          16);

      bool saw_decode_graph_use = false;
      for (const auto& iteration : graph_result.iterations) {
        if (iteration.batch_kind == "decode-only" && iteration.decode_cuda_graph_used) {
          saw_decode_graph_use = true;
        }
      }
      if (!saw_decode_graph_use) {
        throw std::runtime_error("auto mode should eventually use decode cuda graph");
      }
```

- [ ] **Step 2: 运行测试，确认它们先失败**

Run:

```powershell
uv tool run --from cmake cmake --build mytrue_vllm/build --config Release --target test_gpu_worker test_llm_engine_batch
```

Expected:

- 编译通过但运行失败，或直接编译失败，原因是 `GPUWorker` 还没有真实 graph 集成。

- [ ] **Step 3: 在 GPUWorker 中识别 graphable decode-only iteration**

在 `mytrue_vllm/src/runtime/gpu_worker.cpp` 里，把 eager decode 段包一层 eligibility 判断：

```cpp
const bool graphable_decode_only_iteration =
    !context.decode_entries.empty() &&
    context.prefill_entries.empty() &&
    context.packed_prefill_groups.empty() &&
    model_runner_.backend_type() == mytrue_vllm::KVCacheBackendType::kPaged;
```

要求：

- `prefill_entries` 非空时不走 graph。
- `packed_prefill_groups` 非空时不走 graph。
- `DecodeCudaGraphMode::kOff` 时不走 graph。
- `DecodeCudaGraphMode::kForce` 且不满足条件时直接抛错。

同时在 `mytrue_vllm/include/runtime/model_runner.h` / `.cpp` 增加：

```cpp
KVCacheBackendType backend_type() const { return current_backend_type_; }
```

并在 `Prepare(...)` 中维护：

```cpp
current_backend_type_ = backend_type;
```

- [ ] **Step 4: 用 CudaGraphRunner 接管 decode-only iteration**

在 `mytrue_vllm/include/runtime/gpu_worker.h` 增加 runner 成员：

```cpp
#include "runtime/cuda_graph_runner.h"

class GPUWorker {
 private:
  void ExecuteDecodeEntriesEager(
      const BatchExecutionContext& context,
      const StagedDecodeExecutionMetadataBatch& staged_decode_batch,
      std::vector<DecodeExecutionOutput>* outputs);

  CudaGraphRunner decode_graph_runner_;
  DecodeCudaGraphMode decode_cuda_graph_mode_ = DecodeCudaGraphMode::kAuto;
};
```

在 `gpu_worker.cpp` 中，把原来的 decode loop 拆成两条：

```cpp
if (graphable_decode_only_iteration) {
  result.decode_cuda_graph = decode_graph_runner_.ExecuteOrFallback(
      context.decode_entries,
      staged_decode_batch,
      decode_cuda_graph_mode_,
      model_runner_,
      compute_stream_,
      &result.decode_results);
} else {
  result.decode_cuda_graph.mode = decode_cuda_graph_mode_;
  result.decode_cuda_graph.fallback_reason = "non_decode_only_iteration";
  ExecuteDecodeEntriesEager(
      context,
      staged_decode_batch,
      &result.decode_results);
}
```

`CudaGraphRunner::ExecuteOrFallback(...)` 要求：

- 直接消费已经 materialize 完成的 `staged_decode_batch`，不要在 graph runner 内部再次构造一套独立的 decode metadata 视图。
- 第一次 exact-shape：eager warmup，`used=false`，`fallback_reason="warmup"`
- 第二次 exact-shape：capture，并把 `captured=true`
- 后续 exact-shape：replay，`used=true`，`cache_hit=true`
- graph 内部只覆盖 decode entries，结果写入稳定 output buffers 后回填到 `DecodeExecutionOutput`

- [ ] **Step 5: 在 graph replay 后保留 decode metadata trace 语义**

在 graph path 下，回填 `DecodeExecutionOutput` 时不能丢掉这几个字段：

```cpp
decode_output.model_output.actual_decode_block_table =
    model_runner_.SequencePhysicalBlocks(staged.sequence_id);
decode_output.model_output.actual_decode_query_position = staged.query_position;
decode_output.model_output.actual_decode_kv_seq_len = staged.kv_seq_len + 1;
decode_output.model_output.has_actual_decode_metadata = true;
```

目标不是完全复用 eager 的内部写法，而是让 `LLMEngine` 最终仍能得到：

- `actual_decode_block_table`
- `actual_decode_query_position`
- `actual_decode_kv_seq_len`
- `prediction_matches_actual`

- [ ] **Step 6: 重新运行 GPUWorker 和 batch 回归**

Run:

```powershell
uv tool run --from cmake cmake --build mytrue_vllm/build --config Release --target test_gpu_worker test_llm_engine_batch
uv tool run --from cmake ctest --test-dir mytrue_vllm/build -V -C Release -R "test_gpu_worker|gpu_worker|llm_engine_batch"
```

Expected:

- `test_gpu_worker` 通过。
- `test_llm_engine_batch` 通过。
- decode-only iteration 至少出现一次 `decode_cuda_graph_used=true` 或 `decode_cuda_graph_captured=true`。

- [ ] **Step 7: 记录 Task 4 检查点**

Run:

```powershell
Add-Content mytrue_vllm/tmp_phase11b_execution_checkpoints.log "Task 4 complete: GPUWorker decode-only graph path and batch trace regression passed on $(Get-Date -Format o)"
```

Expected:

- 检查点日志新增 Task 4 记录。

## Task 5: 补齐 CLI / Python 集成验证与阶段文档

**Files:**

- Modify: `mytrue_vllm/src/main.cpp`
- Create: `mytrue_vllm/tests/python/test_decode_cuda_graph_integration.py`
- Modify: `mytrue_vllm/README.md`
- Modify: `mytrue_vllm/docs/README.md`
- Create: `mytrue_vllm/docs/阶段十一/summaries/2026-05-08-phase11b-summary.zh-CN.md`

- [ ] **Step 1: 先写 CLI integration 测试**

新建 `mytrue_vllm/tests/python/test_decode_cuda_graph_integration.py`：

```python
from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import pytest


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _bin_path() -> str:
    return os.environ.get(
        "MYTRUE_VLLM_BIN",
        str(_repo_root() / "build" / "Release" / "qwen_infer.exe"),
    )


@pytest.mark.integration
def test_decode_cuda_graph_cli_trace_fields(tmp_path: Path) -> None:
    requests_json = tmp_path / "requests.json"
    actual_json = tmp_path / "actual.json"
    requests_json.write_text(
        json.dumps(
            {
                "requests": [
                    {"request_id": "short", "token_ids": [1, 2, 3, 4], "max_new_tokens": 2},
                    {"request_id": "long", "token_ids": [1] * 12, "max_new_tokens": 2},
                ]
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    subprocess.run(
        [
            _bin_path(),
            "--model-dir",
            str(_repo_root() / "tests" / "fixtures" / "toy_qwen"),
            "--requests-json",
            str(requests_json),
            "--kv-cache-backend",
            "paged",
            "--max-running-requests",
            "2",
            "--max-batch-tokens",
            "16",
            "--prefill-chunk-tokens",
            "8",
            "--decode-cuda-graph-mode",
            "auto",
            "--dump-steps-json",
            str(actual_json),
        ],
        check=True,
        cwd=_repo_root(),
    )

    payload = json.loads(actual_json.read_text(encoding="utf-8"))
    assert payload["iterations"]
    assert all("decode_cuda_graph_mode" in item for item in payload["iterations"])
    assert all("decode_cuda_graph_used" in item for item in payload["iterations"])
    assert all("decode_cuda_graph_cache_hit" in item for item in payload["iterations"])
    assert all("decode_cuda_graph_captured" in item for item in payload["iterations"])
    assert any(item["batch_kind"] == "decode-only" for item in payload["iterations"])
```

- [ ] **Step 2: 运行测试，确认它先失败**

Run:

```powershell
$env:UV_OFFLINE='1'
uv run --python 3.12 --no-project --with pytest pytest mytrue_vllm/tests/python/test_decode_cuda_graph_integration.py -v -m integration
```

Expected:

- 失败，原因是 CLI 还没有接受 `--decode-cuda-graph-mode`，或 JSON 里没有对应字段。

- [ ] **Step 3: 在 CLI 中补齐参数、usage 与 JSON 输出**

把 `mytrue_vllm/src/main.cpp` 参数解析补成：

```cpp
    mytrue_vllm::DecodeCudaGraphMode decode_cuda_graph_mode =
        mytrue_vllm::DecodeCudaGraphMode::kAuto;
```

```cpp
      } else if (arg == "--decode-cuda-graph-mode") {
        decode_cuda_graph_mode = ParseDecodeCudaGraphMode(
            take_value("--decode-cuda-graph-mode"));
```

```cpp
    cfg.decode_cuda_graph_mode = decode_cuda_graph_mode;
```

并把 usage 文案补成：

```cpp
             "[--decode-cuda-graph-mode off|auto|force] "
```

- [ ] **Step 4: 更新 README、docs 索引和阶段总结**

更新 `mytrue_vllm/README.md` 的运行示例：

```powershell
mytrue_vllm/build/Release/qwen_infer.exe --model-dir mytrue_vllm/tests/fixtures/toy_qwen --requests-json mytrue_vllm/tmp_requests.json --kv-cache-backend paged --max-running-requests 2 --max-batch-tokens 16 --prefill-chunk-tokens 8 --decode-cuda-graph-mode auto --dump-steps-json mytrue_vllm/tmp_batch_graph.json
```

在 `mytrue_vllm/docs/README.md` 增加：

- `Phase 11B` design
- `Phase 11B` plan
- `Phase 11B` summary

新建 `mytrue_vllm/docs/阶段十一/summaries/2026-05-08-phase11b-summary.zh-CN.md`，至少写清楚：

- exact-shape decode graph 的边界
- graph-ready decode subchain 的范围
- focus verification 命令与结果
- 为什么本阶段没有把 prefill 带入 graph

- [ ] **Step 5: 跑完整的 focused verification 矩阵**

Run:

```powershell
uv tool run --from cmake cmake --build mytrue_vllm/build --config Release --target test_cuda_graph_runner test_model_runner_decode_stream test_gpu_worker test_llm_engine_batch qwen_infer
uv tool run --from cmake ctest --test-dir mytrue_vllm/build -V -C Release -R "cuda_graph_runner|model_runner_decode_stream|test_gpu_worker|gpu_worker|llm_engine_batch"
$env:UV_OFFLINE='1'
uv run --python 3.12 --no-project --with pytest pytest mytrue_vllm/tests/python/test_decode_cuda_graph_integration.py -v -m integration
```

Expected:

- 所有 C++ focused targets 构建通过。
- `cuda_graph_runner`、`model_runner_decode_stream`、`test_gpu_worker`、`gpu_worker`、`llm_engine_batch` 全部通过。
- `test_decode_cuda_graph_integration.py` 通过。

- [ ] **Step 6: 记录 Task 5 检查点**

Run:

```powershell
Add-Content mytrue_vllm/tmp_phase11b_execution_checkpoints.log "Task 5 complete: CLI integration, docs, summary, and focused verification finished on $(Get-Date -Format o)"
```

Expected:

- 检查点日志新增 Task 5 记录。

## Focused Verification Matrix

实施完成后，至少再手动复跑一次这组命令并核对输出：

```powershell
uv tool run --from cmake cmake --build mytrue_vllm/build --config Release --target test_cuda_graph_runner test_model_runner_decode_stream test_gpu_worker test_llm_engine_batch qwen_infer
uv tool run --from cmake ctest --test-dir mytrue_vllm/build -V -C Release -R "cuda_graph_runner|model_runner_decode_stream|test_gpu_worker|gpu_worker|llm_engine_batch"
$env:UV_OFFLINE='1'
uv run --python 3.12 --no-project --with pytest pytest mytrue_vllm/tests/python/test_decode_cuda_graph_integration.py -v -m integration
```

验证完成时应能明确回答：

- `decode-only` iteration 是否真的会在第二次相同 exact-shape 后出现 graph capture/replay
- prefill / packed-prefill iteration 是否仍然稳定回退 eager
- trace 中是否能区分 `off` / `warmup` / `capture` / `cache hit`
- `Qwen + Llama` 主线是否仍然共享同一条 runtime

## Risks To Watch During Execution

- 如果 graph-ready decode 子链里还残留 `RunLinearHost(...)` 或 `cudaStreamSynchronize(...)`，capture 很可能直接失败。
- 如果 graph key 把 `token_id`、`query_position` 或 `sequence_id` 也纳入，会导致 cache 命中率过低，等于没有 graph。
- 如果 graph path 不再回填 `actual_decode_block_table` 等 trace 字段，会破坏 `prediction_matches_actual` 这一条现有回归语义。
- 如果 `force` 模式在非 graphable iteration 下静默回退 eager，会让控制面失真；这一点必须 fail-closed。

## Self-Review Checklist

- 这份计划已经覆盖 spec 中的 5 个核心要求：decode-only 边界、exact-shape cache、graph-ready decode subchain、GPUWorker 集成、CLI/trace/验证收口。
- 计划中没有 `TODO`、`TBD`、`类似 Task N` 这类占位项。
- 关键命名保持一致：`DecodeCudaGraphMode`、`DecodeGraphKey`、`DecodeGraphPlanner`、`CudaGraphRunner`、`DecodeGraphBatchHostInput`、`DecodeGraphBatchLayout`、`DecodeGraphBatchDeviceView`、`DecodeGraphEntryResult`、`LaunchEmbeddingGatherDeviceIds`、`LaunchRoPEDevicePositions`、`LaunchPagedKVWriteTokenDevice`、`LaunchPagedAttentionDecodeDevice`、`LaunchGreedyArgmax`、`tmp_phase11b_execution_checkpoints.log`。
