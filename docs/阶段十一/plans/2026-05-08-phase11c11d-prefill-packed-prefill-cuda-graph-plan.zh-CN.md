# Phase 11C/11D Prefill CUDA Graph 与 Packed-Prefill CUDA Graph Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 在 `mytrue_vllm/` 的 `paged backend` 上补齐 `prefill-only iteration` 的 `Prefill CUDA Graph` 与 `Packed-Prefill CUDA Graph` 主线，覆盖 `full prefill + chunked prefill` 与 `PackedPrefillExecutionMode::kGroupCudaBaseline`，同时保持现有 `decode CUDA Graph`、`Qwen + Llama` 兼容与 batch trace 语义不回退。

**Architecture:** 延续 `Phase 11B decode CUDA Graph` 的 exact-shape graph cache 思路，但不继续硬塞进 `runtime/cuda_graph_runner.*`，而是新增专用的 `runtime/prefill_cuda_graph_runner.*`。`Phase 11C` 先把普通 prefill 统一成一条 graph-friendly batch 输入与 replay 路径；`Phase 11D` 再把 `group_cuda_baseline` 改造成 stream-capable / graph-safe 的 packed-prefill device path，并在 `GPUWorker::ExecuteIteration(...)` 接入第二条 graph 控制面。

**Tech Stack:** C++17、CUDA、cuBLAS、现有 `GPUWorker` / `ModelRunner` / `DecoderOnlyModelBase` / `PagedKVCache` runtime、PowerShell、`uv`、CMake、`ctest`、`pytest`。

---

执行注记：

- 当前工作区没有 `.git`；本计划中的“提交”统一替换为“写入阶段检查点日志”。
- 检查点日志统一写入 `mytrue_vllm/tmp_phase11c11d_execution_checkpoints.log`。
- 除非任务中另有说明，C++ 构建与验证统一使用：
  - `uv tool run --from cmake cmake --build mytrue_vllm/build --config Release --target <target>`
  - `uv tool run --from cmake ctest --test-dir mytrue_vllm/build -V -C Release -R "<regex>"`
- Python integration 统一使用：
  - `$env:UV_OFFLINE='1'`
  - `uv run --python 3.12 --no-project --with pytest pytest <test_path> -v`
- 不要并行重叠 build 与 test；每次先 build，再串行跑 `ctest` / `pytest`。
- 本阶段明确不实现：`continuous backend`、`mixed iteration graph`、`serial_chunk_reuse` graph、`group_prefill_math` graph、`quantization`、`multi-GPU`、整层 fused。

## Scope Check

这份 spec 已经被拆成两个顺序子阶段，但它们仍然属于同一条 `prefill graph` 主线：

- `Phase 11C`：普通 `prefill-only` iteration graph，覆盖 `full prefill + chunked prefill`
- `Phase 11D`：纯 `packed-prefill` iteration graph，只覆盖 `kGroupCudaBaseline`

二者共享同一层 `GPUWorker` runtime 接入点、同一组 CLI/trace 暴露方式、同一批 focused regression，因此适合写在同一份实现计划里顺序执行。

## File Map

### 新增

- `mytrue_vllm/include/runtime/prefill_cuda_graph_runner.h`
  - 定义 `PrefillCudaGraphMode`、`PackedPrefillCudaGraphMode`、两类 graph key、两类 telemetry、两类 planner / runner。
- `mytrue_vllm/src/runtime/prefill_cuda_graph_runner.cpp`
  - 实现普通 prefill 与 packed-prefill 的 exact-shape 规划、warmup / capture / replay / invalidate 状态机与 LRU cache。
- `mytrue_vllm/tests/cpp/test_prefill_cuda_graph_runner.cpp`
  - 覆盖两类 graph key 与 planner 的 warmup / capture / replay / eviction 语义。
- `mytrue_vllm/tests/python/test_prefill_cuda_graph_integration.py`
  - 覆盖 `--prefill-cuda-graph-mode` 的 CLI / JSON trace 行为。
- `mytrue_vllm/tests/python/test_packed_prefill_cuda_graph_integration.py`
  - 覆盖 `--packed-prefill-cuda-graph-mode` 的 CLI / JSON trace 行为。

### 修改

- `mytrue_vllm/include/engine/llm_engine.h`
  - 给 `GenerationConfig` 与 `BatchIterationTrace` 加入普通 prefill graph / packed-prefill graph 的 mode 与 telemetry 字段。
- `mytrue_vllm/src/engine/llm_engine.cpp`
  - 把两类 graph mode 传给 `GPUWorker`，并把 telemetry 写回 batch trace。
- `mytrue_vllm/src/main.cpp`
  - 暴露 `--prefill-cuda-graph-mode off|auto|force` 与 `--packed-prefill-cuda-graph-mode off|auto|force`，并输出对应 JSON 字段。
- `mytrue_vllm/include/runtime/gpu_worker.h`
  - 扩展 `IterationExecutionResult`，新增两类 graph runner、mode setter、prefill eager helper。
- `mytrue_vllm/src/runtime/gpu_worker.cpp`
  - 接入 `Phase 11C` 普通 prefill graph path 与 `Phase 11D` packed-prefill graph path，并保留 eager fallback。
- `mytrue_vllm/include/runtime/model_runner.h`
  - 暴露 `RunPrefillGraphBatch(...)`、`RunPackedPrefillGraphBatch(...)`，并增加相应的 staging buffer / readback helper。
- `mytrue_vllm/src/runtime/model_runner.cpp`
  - 实现普通 prefill graph batch staging 与 packed-prefill graph batch staging；让 `group_cuda_baseline` 支持非空 `compute_stream`。
- `mytrue_vllm/include/model/causal_lm_model.h`
  - 定义 `PrefillGraphBatchHostInput` / `PackedPrefillGraphBatchHostInput` 等 graph-friendly 输入输出 view。
- `mytrue_vllm/include/model/decoder_only_model_base.h`
  - 声明普通 prefill graph batch 与 packed-prefill graph batch 的共享 decoder-only 入口。
- `mytrue_vllm/src/model/decoder_only_model_base.cpp`
  - 把普通 prefill 与 packed-prefill 的 graph-ready 路径从 host-vector / `RunLinearHost(...)` 推到稳定 device buffer + stream-aware 子链。
- `mytrue_vllm/include/model/decoder_layer.h`
  - 为 graph-ready prefill / packed-prefill 子链暴露 batch helper。
- `mytrue_vllm/src/model/decoder_layer.cpp`
  - 消除 graph capture 区域中的 host 回传与默认流假设，支持传入 `compute_stream`。
- `mytrue_vllm/CMakeLists.txt`
  - 注册 `test_prefill_cuda_graph_runner` 与新的 Python integration 依赖。
- `mytrue_vllm/tests/cpp/test_model_runner_full_prefill_stream.cpp`
  - 覆盖 full prefill graph batch 与 eager 一致性。
- `mytrue_vllm/tests/cpp/test_model_runner_prefill_chunk_stream.cpp`
  - 覆盖 chunk prefill graph batch 与 `group_cuda_baseline` stream-capable 行为。
- `mytrue_vllm/tests/cpp/test_gpu_worker.cpp`
  - 覆盖 `GPUWorker` 在 Phase 11C / 11D 的 graph hit / miss / fallback。
- `mytrue_vllm/tests/cpp/test_llm_engine_batch.cpp`
  - 覆盖两类 graph 的 trace 字段、warmup / capture / cache-hit、eager fallback 语义。
- `mytrue_vllm/README.md`
  - 补充 CLI 使用方式与阶段边界。
- `mytrue_vllm/docs/README.md`
  - 索引 `Phase 11C/11D` 的 design / plan / summary。
- `mytrue_vllm/docs/阶段十一/summaries/2026-05-08-phase11c11d-summary.zh-CN.md`
  - 记录实现边界、验证矩阵、已完成能力与后续剩余项。

## Task 1: 建立 Prefill / Packed-Prefill CUDA Graph 控制面与 Trace 骨架

**Files:**

- Create: `mytrue_vllm/include/runtime/prefill_cuda_graph_runner.h`
- Modify: `mytrue_vllm/include/engine/llm_engine.h`
- Modify: `mytrue_vllm/src/engine/llm_engine.cpp`
- Modify: `mytrue_vllm/src/main.cpp`
- Modify: `mytrue_vllm/include/runtime/gpu_worker.h`
- Modify: `mytrue_vllm/tests/cpp/test_llm_engine_batch.cpp`

- [ ] **Step 1: 先写会失败的 batch trace 回归测试**

在 `mytrue_vllm/tests/cpp/test_llm_engine_batch.cpp` 追加一段普通 prefill + packed-prefill graph telemetry 断言，直接要求 trace 字段存在并维持 eager 默认行为：

```cpp
      mytrue_vllm::GenerationConfig graph_cfg = cfg;
      graph_cfg.prefill_cuda_graph_mode = mytrue_vllm::PrefillCudaGraphMode::kOff;
      graph_cfg.packed_prefill_cuda_graph_mode =
          mytrue_vllm::PackedPrefillCudaGraphMode::kOff;

      const mytrue_vllm::BatchGenerationResult graph_result = engine.GenerateBatch(
          {short_request, long_request},
          graph_cfg,
          2,
          16);

      for (const mytrue_vllm::BatchIterationTrace& iteration : graph_result.iterations) {
        if (iteration.prefill_cuda_graph_mode != "off" ||
            iteration.prefill_cuda_graph_used ||
            iteration.prefill_cuda_graph_cache_hit ||
            iteration.prefill_cuda_graph_captured ||
            !iteration.prefill_cuda_graph_fallback_reason.empty() ||
            !iteration.prefill_cuda_graph_key_repr.empty()) {
          throw std::runtime_error(
              "prefill graph off should expose eager telemetry");
        }
        if (iteration.packed_prefill_cuda_graph_mode != "off" ||
            iteration.packed_prefill_cuda_graph_used ||
            iteration.packed_prefill_cuda_graph_cache_hit ||
            iteration.packed_prefill_cuda_graph_captured ||
            !iteration.packed_prefill_cuda_graph_fallback_reason.empty() ||
            !iteration.packed_prefill_cuda_graph_key_repr.empty()) {
          throw std::runtime_error(
              "packed prefill graph off should expose eager telemetry");
        }
      }
```

- [ ] **Step 2: 运行测试，确认它先失败**

Run:

```powershell
uv tool run --from cmake cmake --build mytrue_vllm/build --config Release --target test_llm_engine_batch
```

Expected:

- 编译失败，提示 `PrefillCudaGraphMode`、`PackedPrefillCudaGraphMode` 或新的 trace 字段尚未定义。

- [ ] **Step 3: 在新头文件里定义两类 mode 与 telemetry 类型**

新建 `mytrue_vllm/include/runtime/prefill_cuda_graph_runner.h`，先放最小控制面声明：

```cpp
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace mytrue_vllm {

enum class PrefillCudaGraphMode : std::int32_t {
  kOff = 0,
  kAuto = 1,
  kForce = 2,
};

inline const char* PrefillCudaGraphModeName(PrefillCudaGraphMode mode) {
  switch (mode) {
    case PrefillCudaGraphMode::kOff:
      return "off";
    case PrefillCudaGraphMode::kAuto:
      return "auto";
    case PrefillCudaGraphMode::kForce:
      return "force";
  }
  return "unknown";
}

enum class PackedPrefillCudaGraphMode : std::int32_t {
  kOff = 0,
  kAuto = 1,
  kForce = 2,
};

inline const char* PackedPrefillCudaGraphModeName(PackedPrefillCudaGraphMode mode) {
  switch (mode) {
    case PackedPrefillCudaGraphMode::kOff:
      return "off";
    case PackedPrefillCudaGraphMode::kAuto:
      return "auto";
    case PackedPrefillCudaGraphMode::kForce:
      return "force";
  }
  return "unknown";
}

struct PrefillCudaGraphTelemetry {
  PrefillCudaGraphMode mode = PrefillCudaGraphMode::kAuto;
  bool used = false;
  bool cache_hit = false;
  bool captured = false;
  std::string fallback_reason;
  std::string key_repr;
};

struct PackedPrefillCudaGraphTelemetry {
  PackedPrefillCudaGraphMode mode = PackedPrefillCudaGraphMode::kAuto;
  bool used = false;
  bool cache_hit = false;
  bool captured = false;
  std::string fallback_reason;
  std::string key_repr;
};

}  // namespace mytrue_vllm
```

- [ ] **Step 4: 把 mode 与 telemetry 织到 engine / worker / CLI / trace**

在 `mytrue_vllm/include/engine/llm_engine.h` 与 `mytrue_vllm/include/runtime/gpu_worker.h` 增加字段：

```cpp
// include/engine/llm_engine.h
#include "runtime/prefill_cuda_graph_runner.h"

struct GenerationConfig {
  ...
  DecodeCudaGraphMode decode_cuda_graph_mode = DecodeCudaGraphMode::kAuto;
  PrefillCudaGraphMode prefill_cuda_graph_mode = PrefillCudaGraphMode::kAuto;
  PackedPrefillCudaGraphMode packed_prefill_cuda_graph_mode =
      PackedPrefillCudaGraphMode::kAuto;
};

struct BatchIterationTrace {
  ...
  std::string prefill_cuda_graph_mode;
  bool prefill_cuda_graph_used = false;
  bool prefill_cuda_graph_cache_hit = false;
  bool prefill_cuda_graph_captured = false;
  std::string prefill_cuda_graph_fallback_reason;
  std::string prefill_cuda_graph_key_repr;
  std::string packed_prefill_cuda_graph_mode;
  bool packed_prefill_cuda_graph_used = false;
  bool packed_prefill_cuda_graph_cache_hit = false;
  bool packed_prefill_cuda_graph_captured = false;
  std::string packed_prefill_cuda_graph_fallback_reason;
  std::string packed_prefill_cuda_graph_key_repr;
};
```

```cpp
// include/runtime/gpu_worker.h
#include "runtime/prefill_cuda_graph_runner.h"

struct IterationExecutionResult {
  ...
  PrefillCudaGraphTelemetry prefill_cuda_graph;
  PackedPrefillCudaGraphTelemetry packed_prefill_cuda_graph;
};

class GPUWorker {
 public:
  void SetPrefillCudaGraphMode(PrefillCudaGraphMode mode);
  void SetPackedPrefillCudaGraphMode(PackedPrefillCudaGraphMode mode);

 private:
  PrefillCudaGraphMode prefill_cuda_graph_mode_ = PrefillCudaGraphMode::kAuto;
  PackedPrefillCudaGraphMode packed_prefill_cuda_graph_mode_ =
      PackedPrefillCudaGraphMode::kAuto;
};
```

在 `mytrue_vllm/src/main.cpp` 增加解析函数：

```cpp
mytrue_vllm::PrefillCudaGraphMode ParsePrefillCudaGraphMode(const std::string& value) {
  if (value == "off") return mytrue_vllm::PrefillCudaGraphMode::kOff;
  if (value == "auto") return mytrue_vllm::PrefillCudaGraphMode::kAuto;
  if (value == "force") return mytrue_vllm::PrefillCudaGraphMode::kForce;
  throw std::runtime_error("unsupported prefill cuda graph mode: " + value);
}

mytrue_vllm::PackedPrefillCudaGraphMode ParsePackedPrefillCudaGraphMode(
    const std::string& value) {
  if (value == "off") return mytrue_vllm::PackedPrefillCudaGraphMode::kOff;
  if (value == "auto") return mytrue_vllm::PackedPrefillCudaGraphMode::kAuto;
  if (value == "force") return mytrue_vllm::PackedPrefillCudaGraphMode::kForce;
  throw std::runtime_error(
      "unsupported packed prefill cuda graph mode: " + value);
}
```

- [ ] **Step 5: 先只打通配置下发与 trace 回填，不改执行路径**

在 `mytrue_vllm/src/engine/llm_engine.cpp` 先保持 eager 行为，只做 mode 传递与 telemetry 出口：

```cpp
  gpu_worker_->SetDecodeCudaGraphMode(cfg.decode_cuda_graph_mode);
  gpu_worker_->SetPrefillCudaGraphMode(cfg.prefill_cuda_graph_mode);
  gpu_worker_->SetPackedPrefillCudaGraphMode(
      cfg.packed_prefill_cuda_graph_mode);
```

```cpp
    iteration_trace.prefill_cuda_graph_mode =
        PrefillCudaGraphModeName(execution_result.prefill_cuda_graph.mode);
    iteration_trace.prefill_cuda_graph_used =
        execution_result.prefill_cuda_graph.used;
    iteration_trace.prefill_cuda_graph_cache_hit =
        execution_result.prefill_cuda_graph.cache_hit;
    iteration_trace.prefill_cuda_graph_captured =
        execution_result.prefill_cuda_graph.captured;
    iteration_trace.prefill_cuda_graph_fallback_reason =
        execution_result.prefill_cuda_graph.fallback_reason;
    iteration_trace.prefill_cuda_graph_key_repr =
        execution_result.prefill_cuda_graph.key_repr;

    iteration_trace.packed_prefill_cuda_graph_mode =
        PackedPrefillCudaGraphModeName(
            execution_result.packed_prefill_cuda_graph.mode);
    iteration_trace.packed_prefill_cuda_graph_used =
        execution_result.packed_prefill_cuda_graph.used;
    iteration_trace.packed_prefill_cuda_graph_cache_hit =
        execution_result.packed_prefill_cuda_graph.cache_hit;
    iteration_trace.packed_prefill_cuda_graph_captured =
        execution_result.packed_prefill_cuda_graph.captured;
    iteration_trace.packed_prefill_cuda_graph_fallback_reason =
        execution_result.packed_prefill_cuda_graph.fallback_reason;
    iteration_trace.packed_prefill_cuda_graph_key_repr =
        execution_result.packed_prefill_cuda_graph.key_repr;
```

- [ ] **Step 6: 重新运行 trace 回归**

Run:

```powershell
uv tool run --from cmake cmake --build mytrue_vllm/build --config Release --target test_llm_engine_batch
uv tool run --from cmake ctest --test-dir mytrue_vllm/build -V -C Release -R "llm_engine_batch"
```

Expected:

- `test_llm_engine_batch` 编译通过。
- 新增的 prefill / packed-prefill graph 字段均存在，并在默认 `off` 路径下维持 eager 语义。

- [ ] **Step 7: 记录 Task 1 检查点**

Run:

```powershell
Add-Content mytrue_vllm/tmp_phase11c11d_execution_checkpoints.log "Task 1 complete: prefill graph control plane and trace skeleton passed on $(Get-Date -Format o)"
```

Expected:

- 检查点日志新增一条 Task 1 记录。

## Task 2: 实现两类 Exact-Shape Planner 与 Prefill Graph Runner 基础设施

**Files:**

- Modify: `mytrue_vllm/include/runtime/prefill_cuda_graph_runner.h`
- Create: `mytrue_vllm/src/runtime/prefill_cuda_graph_runner.cpp`
- Create: `mytrue_vllm/tests/cpp/test_prefill_cuda_graph_runner.cpp`
- Modify: `mytrue_vllm/CMakeLists.txt`

- [ ] **Step 1: 先写 planner 级别的失败测试**

新建 `mytrue_vllm/tests/cpp/test_prefill_cuda_graph_runner.cpp`，同时覆盖普通 prefill 与 packed-prefill 的 warmup / capture / replay：

```cpp
#include <stdexcept>
#include <string>
#include <vector>

#include "runtime/prefill_cuda_graph_runner.h"

int main() {
  using mytrue_vllm::PackedPrefillCudaGraphMode;
  using mytrue_vllm::PackedPrefillGraphKey;
  using mytrue_vllm::PackedPrefillGraphPlanner;
  using mytrue_vllm::PrefillCudaGraphMode;
  using mytrue_vllm::PrefillGraphKey;
  using mytrue_vllm::PrefillGraphPlanner;

  PrefillGraphKey prefill_key;
  prefill_key.prefill_batch_size = 2;
  prefill_key.entry_indptr = {0, 4, 8};
  prefill_key.total_token_count = 8;

  PrefillGraphPlanner prefill_planner(/*max_graph_entries=*/2);
  auto first_prefill = prefill_planner.ObserveKey(prefill_key, PrefillCudaGraphMode::kAuto);
  if (first_prefill.fallback_reason != "warmup") {
    throw std::runtime_error("prefill first sighting should warm up");
  }
  auto second_prefill = prefill_planner.ObserveKey(prefill_key, PrefillCudaGraphMode::kAuto);
  if (!second_prefill.should_capture || second_prefill.cache_hit) {
    throw std::runtime_error("prefill second sighting should capture");
  }
  prefill_planner.MarkCaptured(prefill_key);
  auto third_prefill = prefill_planner.ObserveKey(prefill_key, PrefillCudaGraphMode::kAuto);
  if (!third_prefill.should_replay || !third_prefill.cache_hit) {
    throw std::runtime_error("prefill captured key should replay");
  }

  PackedPrefillGraphKey packed_key;
  packed_key.packed_group_count = 1;
  packed_key.group_indptr = {0, 2};
  packed_key.packed_token_indptr = {0, 5, 8};
  packed_key.packed_token_count = 8;
  packed_key.packed_segment_count = 2;

  PackedPrefillGraphPlanner packed_planner(/*max_graph_entries=*/2);
  auto first_packed = packed_planner.ObserveKey(
      packed_key, PackedPrefillCudaGraphMode::kAuto);
  if (first_packed.fallback_reason != "warmup") {
    throw std::runtime_error("packed prefill first sighting should warm up");
  }
  auto second_packed = packed_planner.ObserveKey(
      packed_key, PackedPrefillCudaGraphMode::kAuto);
  if (!second_packed.should_capture || second_packed.cache_hit) {
    throw std::runtime_error("packed prefill second sighting should capture");
  }
  packed_planner.MarkCaptured(packed_key);
  auto third_packed = packed_planner.ObserveKey(
      packed_key, PackedPrefillCudaGraphMode::kAuto);
  if (!third_packed.should_replay || !third_packed.cache_hit) {
    throw std::runtime_error("packed prefill captured key should replay");
  }

  return 0;
}
```

- [ ] **Step 2: 运行测试，确认它先失败**

Run:

```powershell
uv tool run --from cmake cmake --build mytrue_vllm/build --config Release --target test_prefill_cuda_graph_runner
```

Expected:

- 编译失败，提示 `PrefillGraphKey`、`PackedPrefillGraphKey` 或对应 planner 尚未定义。

- [ ] **Step 3: 在头文件中补齐 key / decision / planner 接口**

把 `mytrue_vllm/include/runtime/prefill_cuda_graph_runner.h` 扩展成下面这个方向：

```cpp
struct PrefillGraphKey {
  std::int32_t prefill_batch_size = 0;
  std::vector<std::int32_t> entry_indptr;
  std::int32_t total_token_count = 0;

  bool operator==(const PrefillGraphKey& other) const {
    return prefill_batch_size == other.prefill_batch_size &&
           total_token_count == other.total_token_count &&
           entry_indptr == other.entry_indptr;
  }
};

struct PackedPrefillGraphKey {
  std::int32_t packed_group_count = 0;
  std::vector<std::int32_t> group_indptr;
  std::vector<std::int32_t> packed_token_indptr;
  std::int32_t packed_token_count = 0;
  std::int32_t packed_segment_count = 0;

  bool operator==(const PackedPrefillGraphKey& other) const {
    return packed_group_count == other.packed_group_count &&
           packed_token_count == other.packed_token_count &&
           packed_segment_count == other.packed_segment_count &&
           group_indptr == other.group_indptr &&
           packed_token_indptr == other.packed_token_indptr;
  }
};

struct GraphPlanDecision {
  bool eligible = false;
  bool cache_hit = false;
  bool should_capture = false;
  bool should_replay = false;
  std::string fallback_reason;
  std::string key_repr;
};
```

```cpp
class PrefillGraphPlanner {
 public:
  explicit PrefillGraphPlanner(std::size_t max_graph_entries);
  GraphPlanDecision ObserveKey(
      const PrefillGraphKey& key,
      PrefillCudaGraphMode mode);
  void MarkCaptured(const PrefillGraphKey& key);
  void Invalidate(const PrefillGraphKey& key);
};

class PackedPrefillGraphPlanner {
 public:
  explicit PackedPrefillGraphPlanner(std::size_t max_graph_entries);
  GraphPlanDecision ObserveKey(
      const PackedPrefillGraphKey& key,
      PackedPrefillCudaGraphMode mode);
  void MarkCaptured(const PackedPrefillGraphKey& key);
  void Invalidate(const PackedPrefillGraphKey& key);
};
```

- [ ] **Step 4: 在 `.cpp` 中实现 exact-shape 状态机与 key 文本化**

在 `mytrue_vllm/src/runtime/prefill_cuda_graph_runner.cpp` 里仿照 decode graph planner，实现：

```cpp
namespace {

template <typename KeyT, typename ModeT, typename HashT>
GraphPlanDecision ObserveExactShapeKey(
    const KeyT& key,
    ModeT mode,
    std::unordered_map<KeyT, GraphCacheEntry, HashT>* entries,
    std::list<KeyT>* lru_keys,
    std::size_t max_graph_entries,
    const std::string& key_repr) {
  GraphPlanDecision decision;
  decision.eligible = (mode != ModeT::kOff);
  decision.key_repr = key_repr;
  if (mode == ModeT::kOff) {
    return decision;
  }

  auto it = entries->find(key);
  if (it == entries->end()) {
    (*entries)[key] = GraphCacheEntry{.captured = false, .warmup_seen = true};
    lru_keys->push_front(key);
    while (entries->size() > max_graph_entries) {
      entries->erase(lru_keys->back());
      lru_keys->pop_back();
    }
    decision.fallback_reason = "warmup";
    return decision;
  }

  if (!it->second.captured) {
    decision.should_capture = true;
    return decision;
  }

  decision.cache_hit = true;
  decision.should_replay = true;
  return decision;
}

}  // namespace
```

- [ ] **Step 5: 把 runner 入口先搭起来，但暂时只做 Plan / MarkCaptured / Invalidate**

在头文件里再补两个 runner：

```cpp
struct PrefillGraphPlannedRun {
  PrefillGraphKey key;
  GraphPlanDecision decision;
};

struct PackedPrefillGraphPlannedRun {
  PackedPrefillGraphKey key;
  GraphPlanDecision decision;
};

class PrefillCudaGraphRunner {
 public:
  explicit PrefillCudaGraphRunner(std::size_t max_graph_entries = 16);
  PrefillGraphPlannedRun Plan(const PrefillGraphKey& key, PrefillCudaGraphMode mode);
  PackedPrefillGraphPlannedRun Plan(
      const PackedPrefillGraphKey& key,
      PackedPrefillCudaGraphMode mode);
  void MarkCaptured(const PrefillGraphKey& key);
  void MarkCaptured(const PackedPrefillGraphKey& key);
  void Invalidate(const PrefillGraphKey& key);
  void Invalidate(const PackedPrefillGraphKey& key);
};
```

此时先不把 CUDA capture 细节写进 runner；本任务只把规划器与接口做实，供后续 `GPUWorker` 接线。

- [ ] **Step 6: 重新运行 planner focused regression**

Run:

```powershell
uv tool run --from cmake cmake --build mytrue_vllm/build --config Release --target test_prefill_cuda_graph_runner
uv tool run --from cmake ctest --test-dir mytrue_vllm/build -V -C Release -R "prefill_cuda_graph_runner"
```

Expected:

- `test_prefill_cuda_graph_runner` 编译通过。
- 普通 prefill / packed-prefill planner 都能正确区分 warmup、capture 与 replay。

- [ ] **Step 7: 记录 Task 2 检查点**

Run:

```powershell
Add-Content mytrue_vllm/tmp_phase11c11d_execution_checkpoints.log "Task 2 complete: prefill graph planners and runner skeleton passed on $(Get-Date -Format o)"
```

Expected:

- 检查点日志新增一条 Task 2 记录。

## Task 3: 实现 Phase 11C 的 Graph-Ready 普通 Prefill Batch 路径

**Files:**

- Modify: `mytrue_vllm/include/model/causal_lm_model.h`
- Modify: `mytrue_vllm/include/model/decoder_only_model_base.h`
- Modify: `mytrue_vllm/src/model/decoder_only_model_base.cpp`
- Modify: `mytrue_vllm/include/model/decoder_layer.h`
- Modify: `mytrue_vllm/src/model/decoder_layer.cpp`
- Modify: `mytrue_vllm/include/runtime/model_runner.h`
- Modify: `mytrue_vllm/src/runtime/model_runner.cpp`
- Modify: `mytrue_vllm/tests/cpp/test_model_runner_full_prefill_stream.cpp`
- Modify: `mytrue_vllm/tests/cpp/test_model_runner_prefill_chunk_stream.cpp`

- [ ] **Step 1: 先写普通 prefill graph batch 的 RED tests**

在 `mytrue_vllm/tests/cpp/test_model_runner_full_prefill_stream.cpp` 追加 full-prefill batch case：

```cpp
    mytrue_vllm::PrefillGraphBatchHostInput full_host_input;
    full_host_input.token_ids = {1, 2, 3, 4, 6, 7, 8, 9};
    full_host_input.token_positions = {0, 1, 2, 3, 0, 1, 2, 3};
    full_host_input.entry_indptr = {0, 4, 8};
    full_host_input.request_slots = {0, 1};
    full_host_input.sequence_ids = {full_graph_seq_a, full_graph_seq_b};
    full_host_input.chunk_starts = {0, 0};
    full_host_input.chunk_ends = {4, 4};

    const auto graph_outputs =
        full_graph_runner.RunPrefillGraphBatch(full_host_input, full_graph_stream);
    MYTRUE_CUDA_CHECK(cudaStreamSynchronize(full_graph_stream));
    if (graph_outputs.size() != 2) {
      throw std::runtime_error("prefill graph batch should return one output per entry");
    }
```

在 `mytrue_vllm/tests/cpp/test_model_runner_prefill_chunk_stream.cpp` 追加 chunked-prefill batch case：

```cpp
    mytrue_vllm::PrefillGraphBatchHostInput chunk_host_input;
    chunk_host_input.token_ids = {3, 4, 5, 12, 13, 14};
    chunk_host_input.token_positions = {2, 3, 4, 1, 2, 3};
    chunk_host_input.entry_indptr = {0, 3, 6};
    chunk_host_input.request_slots = {10, 11};
    chunk_host_input.sequence_ids = {chunk_graph_seq_a, chunk_graph_seq_b};
    chunk_host_input.chunk_starts = {2, 1};
    chunk_host_input.chunk_ends = {5, 4};

    const auto graph_outputs =
        chunk_graph_runner.RunPrefillGraphBatch(chunk_host_input, chunk_graph_stream);
    MYTRUE_CUDA_CHECK(cudaStreamSynchronize(chunk_graph_stream));
    if (graph_outputs.size() != 2) {
      throw std::runtime_error("chunked prefill graph batch should preserve entry count");
    }
```

- [ ] **Step 2: 运行测试，确认它们先失败**

Run:

```powershell
uv tool run --from cmake cmake --build mytrue_vllm/build --config Release --target test_model_runner_full_prefill_stream test_model_runner_prefill_chunk_stream
```

Expected:

- 编译失败，提示 `PrefillGraphBatchHostInput` 或 `RunPrefillGraphBatch(...)` 不存在。

- [ ] **Step 3: 在模型接口层定义 graph-friendly 普通 prefill batch 输入输出**

在 `mytrue_vllm/include/model/causal_lm_model.h` 增加：

```cpp
struct PrefillGraphBatchHostInput {
  std::vector<std::int32_t> token_ids;
  std::vector<std::int32_t> token_positions;
  std::vector<std::int32_t> entry_indptr;
  std::vector<std::int32_t> request_slots;
  std::vector<std::int32_t> sequence_ids;
  std::vector<std::int32_t> chunk_starts;
  std::vector<std::int32_t> chunk_ends;
};

struct PrefillGraphBatchDeviceView {
  const std::int32_t* token_ids = nullptr;
  const std::int32_t* token_positions = nullptr;
  const std::int32_t* entry_indptr = nullptr;
  const std::int32_t* request_slots = nullptr;
  const std::int32_t* sequence_ids = nullptr;
  const std::int32_t* chunk_starts = nullptr;
  const std::int32_t* chunk_ends = nullptr;
};

struct PrefillGraphBatchResultView {
  std::int32_t* argmax_token_ids = nullptr;
  std::int32_t* processed_tokens = nullptr;
  std::int32_t* kv_cache_seq_lens = nullptr;
  std::int32_t* kv_cache_logical_block_counts = nullptr;
};
```

并在 `CausalLMModel` / `DecoderOnlyModelBase` 中声明：

```cpp
virtual std::vector<ModelStepOutput> ForwardPrefillGraphBatchArgmax(
    const PrefillGraphBatchHostInput& host_input,
    PagedKVCache& kv_cache,
    cudaStream_t compute_stream) = 0;
```

- [ ] **Step 4: 先在 DecoderOnlyModelBase 中实现最小可用的 graph-ready batch 路径**

在 `mytrue_vllm/src/model/decoder_only_model_base.cpp` 中实现：

```cpp
std::vector<ModelStepOutput> DecoderOnlyModelBase::ForwardPrefillGraphBatchArgmax(
    const PrefillGraphBatchHostInput& host_input,
    PagedKVCache& kv_cache,
    cudaStream_t compute_stream) {
  if (host_input.entry_indptr.size() < 2) {
    throw std::runtime_error("prefill graph batch must contain at least one entry");
  }

  std::vector<ModelStepOutput> outputs;
  outputs.reserve(host_input.sequence_ids.size());
  for (std::size_t entry_idx = 0; entry_idx + 1 < host_input.entry_indptr.size(); ++entry_idx) {
    const std::int32_t begin = host_input.entry_indptr[entry_idx];
    const std::int32_t end = host_input.entry_indptr[entry_idx + 1];
    const std::vector<std::int32_t> chunk_token_ids(
        host_input.token_ids.begin() + begin,
        host_input.token_ids.begin() + end);
    outputs.push_back(ForwardPrefillChunkTokensArgmax(
        chunk_token_ids,
        host_input.chunk_starts[entry_idx],
        kv_cache,
        compute_stream,
        host_input.sequence_ids[entry_idx]));
  }
  return outputs;
}
```

说明：

- 这一步先让 `RunPrefillGraphBatch(...)` 拥有稳定 API 与正确输出。
- 真正的 graph-safe device staging 在下一步移到 `ModelRunner`，再逐步收敛 `RunLinearHost(...)`。

- [ ] **Step 5: 在 ModelRunner 中补 staging buffer 与 batch 包装器**

在 `mytrue_vllm/include/runtime/model_runner.h` / `.cpp` 中新增：

```cpp
std::vector<ModelStepOutput> RunPrefillGraphBatch(
    const PrefillGraphBatchHostInput& host_input,
    cudaStream_t compute_stream);
```

```cpp
std::vector<ModelStepOutput> ModelRunner::RunPrefillGraphBatch(
    const PrefillGraphBatchHostInput& host_input,
    cudaStream_t compute_stream) {
  auto* paged_cache = dynamic_cast<PagedKVCache*>(&GetKVCacheBackend());
  if (paged_cache == nullptr) {
    throw std::runtime_error("prefill graph batch requires a paged kv cache backend");
  }
  return GetModel().ForwardPrefillGraphBatchArgmax(
      host_input,
      *paged_cache,
      compute_stream);
}
```

同时在普通 prefill batch 中强约束：

- `entry_indptr.front() == 0`
- `entry_indptr.back() == token_ids.size()`
- `token_ids.size() == token_positions.size()`
- `request_slots / sequence_ids / chunk_starts / chunk_ends` 必须 entry 对齐

- [ ] **Step 6: 让普通 prefill graph batch regression 先通过**

Run:

```powershell
uv tool run --from cmake cmake --build mytrue_vllm/build --config Release --target test_model_runner_full_prefill_stream test_model_runner_prefill_chunk_stream
uv tool run --from cmake ctest --test-dir mytrue_vllm/build -V -C Release -R "model_runner_full_prefill_stream|model_runner_prefill_chunk_stream"
```

Expected:

- `RunPrefillGraphBatch(...)` 能在 full/chunk 两类场景返回与 eager 对齐的输出。
- 现有普通 prefill / chunk stream regression 不回退。

- [ ] **Step 7: 记录 Task 3 检查点**

Run:

```powershell
Add-Content mytrue_vllm/tmp_phase11c11d_execution_checkpoints.log "Task 3 complete: phase11c graph-ready prefill batch path preserved full/chunk regression on $(Get-Date -Format o)"
```

Expected:

- 检查点日志新增一条 Task 3 记录。

## Task 4: 接入 Phase 11C 到 GPUWorker 与 CLI Integration

**Files:**

- Modify: `mytrue_vllm/include/runtime/gpu_worker.h`
- Modify: `mytrue_vllm/src/runtime/gpu_worker.cpp`
- Modify: `mytrue_vllm/include/runtime/prefill_cuda_graph_runner.h`
- Modify: `mytrue_vllm/src/runtime/prefill_cuda_graph_runner.cpp`
- Modify: `mytrue_vllm/tests/cpp/test_gpu_worker.cpp`
- Modify: `mytrue_vllm/tests/cpp/test_llm_engine_batch.cpp`
- Create: `mytrue_vllm/tests/python/test_prefill_cuda_graph_integration.py`
- Modify: `mytrue_vllm/src/main.cpp`

- [ ] **Step 1: 先写 GPUWorker 的普通 prefill graph hit / miss / fallback 测试**

在 `mytrue_vllm/tests/cpp/test_gpu_worker.cpp` 新增 pure prefill-only iteration case：

```cpp
    GPUWorker prefill_graph_worker;
    prefill_graph_worker.LoadModel("mytrue_vllm/tests/fixtures/toy_qwen");
    prefill_graph_worker.Prepare(256, KVCacheBackendType::kPaged);
    prefill_graph_worker.SetPrefillCudaGraphMode(
        mytrue_vllm::PrefillCudaGraphMode::kAuto);

    const IterationExecutionResult first_prefill =
        prefill_graph_worker.ExecuteIteration(prefill_only_context);
    if (first_prefill.prefill_cuda_graph.used ||
        first_prefill.prefill_cuda_graph.cache_hit ||
        first_prefill.prefill_cuda_graph.captured ||
        first_prefill.prefill_cuda_graph.fallback_reason != "warmup") {
      throw std::runtime_error(
          "first graphable prefill-only iteration should warm up");
    }

    const IterationExecutionResult second_prefill =
        prefill_graph_worker.ExecuteIteration(prefill_only_context);
    if (!second_prefill.prefill_cuda_graph.used ||
        second_prefill.prefill_cuda_graph.cache_hit ||
        !second_prefill.prefill_cuda_graph.captured) {
      throw std::runtime_error(
          "second graphable prefill-only iteration should capture");
    }
```

并在 `mytrue_vllm/tests/cpp/test_llm_engine_batch.cpp` 追加 trace 断言：

```cpp
      mytrue_vllm::GenerationConfig prefill_graph_cfg = cfg;
      prefill_graph_cfg.prefill_cuda_graph_mode =
          mytrue_vllm::PrefillCudaGraphMode::kAuto;
      prefill_graph_cfg.packed_prefill_cuda_graph_mode =
          mytrue_vllm::PackedPrefillCudaGraphMode::kOff;
```

```cpp
      bool saw_prefill_graph_warmup = false;
      bool saw_prefill_graph_capture = false;
      for (const auto& iteration : prefill_graph_result.iterations) {
        if (iteration.batch_kind != "prefill-only" ||
            iteration.packed_prefill_group_count != 0) {
          continue;
        }
        if (!iteration.prefill_cuda_graph_used &&
            iteration.prefill_cuda_graph_fallback_reason == "warmup") {
          saw_prefill_graph_warmup = true;
        }
        if (iteration.prefill_cuda_graph_used &&
            iteration.prefill_cuda_graph_captured) {
          saw_prefill_graph_capture = true;
        }
      }
      if (!saw_prefill_graph_warmup || !saw_prefill_graph_capture) {
        throw std::runtime_error(
            "prefill graph auto mode should expose warmup and capture iterations");
      }
```

- [ ] **Step 2: 运行测试，确认它先失败**

Run:

```powershell
uv tool run --from cmake cmake --build mytrue_vllm/build --config Release --target test_gpu_worker test_llm_engine_batch
```

Expected:

- 编译通过但运行失败，原因是 `GPUWorker` 还没有普通 prefill graph path。

- [ ] **Step 3: 在 GPUWorker 中新增 graphable prefill-only 识别与 eager helper**

在 `mytrue_vllm/src/runtime/gpu_worker.cpp` 新增判断：

```cpp
bool IsGraphablePrefillOnlyIteration(
    const BatchExecutionContext& context,
    const ModelRunner& model_runner) {
  return context.batch_kind == BatchKind::kPrefillOnly &&
         context.decode_entries.empty() &&
         !context.prefill_entries.empty() &&
         context.packed_prefill_groups.empty() &&
         model_runner.backend_type() == KVCacheBackendType::kPaged;
}
```

再把普通 prefill eager loop 抽成 helper：

```cpp
void GPUWorker::ExecutePrefillEntriesEager(
    const BatchExecutionContext& context,
    const StagedPrefillExecutionMetadataBatch& staged_prefill_batch,
    std::vector<PrefillExecutionOutput>* outputs);
```

- [ ] **Step 4: 用 PrefillCudaGraphRunner 接管纯普通 prefill-only iteration**

在 `GPUWorker::ExecuteIteration(...)` 中把 `covered_prefill_entries == 0` 的普通 prefill-only 场景改为：

```cpp
  const bool graphable_prefill_only_iteration =
      IsGraphablePrefillOnlyIteration(context, model_runner_);

  if (prefill_cuda_graph_mode_ == PrefillCudaGraphMode::kOff) {
    ExecutePrefillEntriesEager(context, staged_prefill_batch, &result.prefill_results);
  } else if (!graphable_prefill_only_iteration) {
    if (prefill_cuda_graph_mode_ == PrefillCudaGraphMode::kForce) {
      throw std::runtime_error(
          "prefill cuda graph force mode requires a paged prefill-only iteration without packed groups");
    }
    result.prefill_cuda_graph.fallback_reason =
        context.packed_prefill_groups.empty() ? "non_prefill_only_iteration"
                                              : "has_packed_prefill_groups";
    ExecutePrefillEntriesEager(context, staged_prefill_batch, &result.prefill_results);
  } else {
    const PrefillGraphKey key =
        BuildPrefillGraphKey(context, staged_prefill_batch);
    const auto plan = prefill_graph_runner_.Plan(key, prefill_cuda_graph_mode_);
    ...
  }
```

要求：

- `auto` 模式允许 warmup / graph_execution_failed 后 eager fallback。
- `force` 模式在非 graphable 场景与 graph 执行失败时都要 fail-closed。
- graph path 返回后仍要构造完整的 `PrefillExecutionOutput` 与 `physical_blocks`。

- [ ] **Step 5: 增加 Python integration 覆盖 CLI / JSON trace**

新建 `mytrue_vllm/tests/python/test_prefill_cuda_graph_integration.py`：

```python
from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import pytest


@pytest.mark.integration
def test_prefill_cuda_graph_cli_trace_fields(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parents[2]
    bin_path = os.environ.get(
        "MYTRUE_VLLM_BIN",
        str(repo_root / "build" / "Release" / "qwen_infer.exe"),
    )
    requests_json = tmp_path / "requests.json"
    actual_json = tmp_path / "actual.json"
    requests_json.write_text(
        json.dumps(
            {
                "requests": [
                    {"request_id": "a", "token_ids": [1] * 12, "max_new_tokens": 1},
                    {"request_id": "b", "token_ids": [2] * 12, "max_new_tokens": 1},
                ]
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    subprocess.run(
        [
            bin_path,
            "--model-dir",
            str(repo_root / "tests" / "fixtures" / "toy_qwen"),
            "--requests-json",
            str(requests_json),
            "--kv-cache-backend",
            "paged",
            "--max-running-requests",
            "2",
            "--max-batch-tokens",
            "8",
            "--prefill-chunk-tokens",
            "4",
            "--prefill-cuda-graph-mode",
            "auto",
            "--packed-prefill-cuda-graph-mode",
            "off",
            "--dump-steps-json",
            str(actual_json),
        ],
        check=True,
        cwd=repo_root,
    )

    payload = json.loads(actual_json.read_text(encoding="utf-8"))
    assert any(item["prefill_cuda_graph_mode"] == "auto" for item in payload["iterations"])
    assert all("prefill_cuda_graph_used" in item for item in payload["iterations"])
    assert all("prefill_cuda_graph_cache_hit" in item for item in payload["iterations"])
    assert all("prefill_cuda_graph_captured" in item for item in payload["iterations"])
```

- [ ] **Step 6: 跑完整的 Phase 11C focused verification**

Run:

```powershell
uv tool run --from cmake cmake --build mytrue_vllm/build --config Release --target test_prefill_cuda_graph_runner test_model_runner_full_prefill_stream test_model_runner_prefill_chunk_stream test_gpu_worker test_llm_engine_batch qwen_infer
uv tool run --from cmake ctest --test-dir mytrue_vllm/build -V -C Release -R "prefill_cuda_graph_runner|model_runner_full_prefill_stream|model_runner_prefill_chunk_stream|test_gpu_worker|gpu_worker|llm_engine_batch"
$env:UV_OFFLINE='1'
uv run --python 3.12 --no-project --with pytest pytest mytrue_vllm/tests/python/test_prefill_cuda_graph_integration.py -v -m integration
```

Expected:

- Phase 11C 的 planner、ModelRunner、GPUWorker、LLMEngine、CLI integration 全部通过。
- 纯普通 prefill-only iteration 至少出现一次 warmup 与一次 capture。
- packed-prefill 相关行为不回退。

- [ ] **Step 7: 记录 Task 4 检查点**

Run:

```powershell
Add-Content mytrue_vllm/tmp_phase11c11d_execution_checkpoints.log "Task 4 complete: phase11c gpuworker integration and cli regression passed on $(Get-Date -Format o)"
```

Expected:

- 检查点日志新增一条 Task 4 记录。

## Task 5: 实现 Phase 11D 的 Graph-Safe Packed-Prefill Device Path

**Files:**

- Modify: `mytrue_vllm/include/model/causal_lm_model.h`
- Modify: `mytrue_vllm/include/model/decoder_only_model_base.h`
- Modify: `mytrue_vllm/src/model/decoder_only_model_base.cpp`
- Modify: `mytrue_vllm/include/model/decoder_layer.h`
- Modify: `mytrue_vllm/src/model/decoder_layer.cpp`
- Modify: `mytrue_vllm/include/runtime/model_runner.h`
- Modify: `mytrue_vllm/src/runtime/model_runner.cpp`
- Modify: `mytrue_vllm/tests/cpp/test_model_runner_prefill_chunk_stream.cpp`

- [ ] **Step 1: 先把现有“拒绝非空 compute_stream”测试翻成 RED**

在 `mytrue_vllm/tests/cpp/test_model_runner_prefill_chunk_stream.cpp` 把当前 rejection 断言替换成 stream-capable 一致性断言：

```cpp
    cudaStream_t packed_graph_stream = nullptr;
    MYTRUE_CUDA_CHECK(cudaStreamCreate(&packed_graph_stream));
    const mytrue_vllm::PackedPrefillGroupExecutionOutput packed_cuda_stream_output =
        packed_cuda_runner.RunPackedPrefillGroup(
            packed_cuda_group_input,
            packed_graph_stream);
    MYTRUE_CUDA_CHECK(cudaStreamSynchronize(packed_graph_stream));
    MYTRUE_CUDA_CHECK(cudaStreamDestroy(packed_graph_stream));

    if (packed_cuda_stream_output.execution_mode !=
        mytrue_vllm::PackedPrefillExecutionMode::kGroupCudaBaseline) {
      throw std::runtime_error(
          "cuda baseline packed prefill should stay on the cuda baseline path with a non-null stream");
    }
```

并增加与默认流输出比对：

```cpp
    AssertPackedGroupOutputsEquivalent(
        packed_cuda_stream_output,
        packed_cuda_group_output,
        "stream and default-stream packed cuda outputs");
```

- [ ] **Step 2: 运行测试，确认它先失败**

Run:

```powershell
uv tool run --from cmake cmake --build mytrue_vllm/build --config Release --target test_model_runner_prefill_chunk_stream
uv tool run --from cmake ctest --test-dir mytrue_vllm/build -V -C Release -R "model_runner_prefill_chunk_stream"
```

Expected:

- 运行失败，原因是当前 `kGroupCudaBaseline` 仍然显式拒绝 `compute_stream != nullptr`。

- [ ] **Step 3: 在模型接口层定义 packed-prefill graph batch 输入**

在 `mytrue_vllm/include/model/causal_lm_model.h` 中增加：

```cpp
struct PackedPrefillGraphBatchHostInput {
  std::vector<std::int32_t> group_indptr;
  std::vector<std::int32_t> packed_token_indptr;
  std::vector<std::int32_t> token_ids;
  std::vector<std::int32_t> token_positions;
  std::vector<std::int32_t> request_slots;
  std::vector<std::int32_t> sequence_ids;
  std::vector<std::int32_t> chunk_starts;
  std::vector<std::int32_t> chunk_ends;
};

virtual std::vector<ModelStepOutput> ForwardPackedPrefillGraphBatchArgmaxDevice(
    const PackedPrefillGraphBatchHostInput& host_input,
    PagedKVCache& kv_cache,
    cudaStream_t compute_stream,
    PackedPrefillCudaKernelMode cuda_kernel_mode,
    PackedPrefillDeviceTransferStats* device_transfer) = 0;
```

- [ ] **Step 4: 把 `group_cuda_baseline` 改造成 stream-capable / graph-safe**

在 `mytrue_vllm/src/runtime/model_runner.cpp` 删除当前 fail-closed 限制：

```cpp
  if (packed_prefill_execution_mode_ == PackedPrefillExecutionMode::kGroupCudaBaseline &&
      compute_stream != nullptr) {
    throw std::runtime_error(...);
  }
```

并在 `mytrue_vllm/src/model/decoder_only_model_base.cpp` / `decoder_layer.cpp` 把以下默认流假设全部替换掉：

```cpp
  const cudaStream_t device_stream = compute_stream;
```

```cpp
  if (compute_stream != nullptr) {
    throw std::runtime_error(
        "packed prefill cuda baseline device path does not support a non-null compute_stream");
  }
```

同时把“最后 token hidden 回主机再做 lm_head”的逻辑改成真正的 device path：

```cpp
  DeviceBuffer last_token_hidden_device;
  last_token_hidden_device.AllocateBytes(
      static_cast<std::size_t>(segments.size()) * hidden_size * sizeof(float));
  LaunchGatherLastTokenRows(
      static_cast<const float*>(final_hidden_device.data()),
      segment_last_token_indices_device,
      static_cast<std::int32_t>(segments.size()),
      hidden_size,
      static_cast<float*>(last_token_hidden_device.data()),
      compute_stream);

  DeviceBuffer logits_device;
  RunLinearDevice(
      static_cast<const float*>(last_token_hidden_device.data()),
      static_cast<std::int32_t>(segments.size()),
      lm_head_,
      gemm_,
      logits_device,
      compute_stream);

  DeviceBuffer argmax_token_ids_device;
  argmax_token_ids_device.AllocateBytes(
      static_cast<std::size_t>(segments.size()) * sizeof(std::int32_t));
  LaunchGreedyArgmax(
      MakeCudaTensor(
          static_cast<const float*>(logits_device.data()),
          {static_cast<std::int32_t>(segments.size()), cfg_.vocab_size}),
      static_cast<std::int32_t*>(argmax_token_ids_device.data()),
      compute_stream);
```

要求：

- captured region 中不再逐 segment `cudaMemcpy(..., cudaMemcpyDeviceToHost)`。
- `compute_stream` 非空时必须走同一条真实 device path，而不是偷偷切回默认流。

- [ ] **Step 5: 在 ModelRunner 中补 `RunPackedPrefillGraphBatch(...)` 包装器**

在 `mytrue_vllm/include/runtime/model_runner.h` / `.cpp` 中新增：

```cpp
std::vector<ModelStepOutput> RunPackedPrefillGraphBatch(
    const PackedPrefillGraphBatchHostInput& host_input,
    cudaStream_t compute_stream,
    PackedPrefillDeviceTransferStats* device_transfer);
```

```cpp
std::vector<ModelStepOutput> ModelRunner::RunPackedPrefillGraphBatch(
    const PackedPrefillGraphBatchHostInput& host_input,
    cudaStream_t compute_stream,
    PackedPrefillDeviceTransferStats* device_transfer) {
  auto* paged_cache = dynamic_cast<PagedKVCache*>(&GetKVCacheBackend());
  if (paged_cache == nullptr) {
    throw std::runtime_error("packed prefill graph batch requires a paged kv cache backend");
  }
  return GetModel().ForwardPackedPrefillGraphBatchArgmaxDevice(
      host_input,
      *paged_cache,
      compute_stream,
      packed_prefill_cuda_kernel_mode_,
      device_transfer);
}
```

- [ ] **Step 6: 重新运行 packed-prefill stream focused regression**

Run:

```powershell
uv tool run --from cmake cmake --build mytrue_vllm/build --config Release --target test_model_runner_prefill_chunk_stream
uv tool run --from cmake ctest --test-dir mytrue_vllm/build -V -C Release -R "model_runner_prefill_chunk_stream"
```

Expected:

- `kGroupCudaBaseline` 在非空 stream 下不再拒绝。
- stream 与默认流输出一致。
- 现有 baseline / auto / specialized packed-prefill regression 不回退。

- [ ] **Step 7: 记录 Task 5 检查点**

Run:

```powershell
Add-Content mytrue_vllm/tmp_phase11c11d_execution_checkpoints.log "Task 5 complete: phase11d graph-safe packed-prefill device path passed stream regression on $(Get-Date -Format o)"
```

Expected:

- 检查点日志新增一条 Task 5 记录。

## Task 6: 接入 Phase 11D 到 GPUWorker、LLMEngine、CLI 与阶段收口文档

**Files:**

- Modify: `mytrue_vllm/include/runtime/gpu_worker.h`
- Modify: `mytrue_vllm/src/runtime/gpu_worker.cpp`
- Modify: `mytrue_vllm/include/runtime/prefill_cuda_graph_runner.h`
- Modify: `mytrue_vllm/src/runtime/prefill_cuda_graph_runner.cpp`
- Modify: `mytrue_vllm/tests/cpp/test_gpu_worker.cpp`
- Modify: `mytrue_vllm/tests/cpp/test_llm_engine_batch.cpp`
- Create: `mytrue_vllm/tests/python/test_packed_prefill_cuda_graph_integration.py`
- Modify: `mytrue_vllm/README.md`
- Modify: `mytrue_vllm/docs/README.md`
- Create: `mytrue_vllm/docs/阶段十一/summaries/2026-05-08-phase11c11d-summary.zh-CN.md`

- [ ] **Step 1: 先写 packed-prefill graph 的 GPUWorker / trace RED tests**

在 `mytrue_vllm/tests/cpp/test_gpu_worker.cpp` 新增“纯 packed-prefill iteration 覆盖全部 prefill entries”的 case：

```cpp
    packed_graph_worker.SetPackedPrefillExecutionMode(
        mytrue_vllm::PackedPrefillExecutionMode::kGroupCudaBaseline);
    packed_graph_worker.SetPackedPrefillCudaGraphMode(
        mytrue_vllm::PackedPrefillCudaGraphMode::kAuto);

    const IterationExecutionResult first_packed =
        packed_graph_worker.ExecuteIteration(packed_only_context);
    if (first_packed.packed_prefill_cuda_graph.used ||
        first_packed.packed_prefill_cuda_graph.cache_hit ||
        first_packed.packed_prefill_cuda_graph.captured ||
        first_packed.packed_prefill_cuda_graph.fallback_reason != "warmup") {
      throw std::runtime_error(
          "first graphable packed-prefill iteration should warm up");
    }

    const IterationExecutionResult second_packed =
        packed_graph_worker.ExecuteIteration(packed_only_context);
    if (!second_packed.packed_prefill_cuda_graph.used ||
        second_packed.packed_prefill_cuda_graph.cache_hit ||
        !second_packed.packed_prefill_cuda_graph.captured) {
      throw std::runtime_error(
          "second graphable packed-prefill iteration should capture");
    }
```

在 `mytrue_vllm/tests/cpp/test_llm_engine_batch.cpp` 增加 trace 断言：

```cpp
      if (iteration.packed_prefill_group_count > 0 &&
          iteration.packed_prefill_execution_backend == "group_cuda_baseline") {
        if (iteration.packed_prefill_cuda_graph_mode != "auto") {
          throw std::runtime_error(
              "packed prefill graph trace should expose auto mode");
        }
      }
```

- [ ] **Step 2: 运行测试，确认它先失败**

Run:

```powershell
uv tool run --from cmake cmake --build mytrue_vllm/build --config Release --target test_gpu_worker test_llm_engine_batch
```

Expected:

- 运行失败，原因是 `GPUWorker` 还没有 packed-prefill graph 路径与相关 telemetry。

- [ ] **Step 3: 在 GPUWorker 中加入 packed-prefill graphable 条件与 graph path**

在 `mytrue_vllm/src/runtime/gpu_worker.cpp` 中增加：

```cpp
bool IsGraphablePackedPrefillIteration(
    const BatchExecutionContext& context,
    const ModelRunner& model_runner) {
  const std::size_t covered_prefill_entries = context.packed_prefill_groups.empty()
      ? 0
      : static_cast<std::size_t>(context.packed_prefill_groups.back().entry_end);
  return context.batch_kind == BatchKind::kPrefillOnly &&
         context.decode_entries.empty() &&
         !context.prefill_entries.empty() &&
         !context.packed_prefill_groups.empty() &&
         covered_prefill_entries == context.prefill_entries.size() &&
         model_runner.backend_type() == KVCacheBackendType::kPaged &&
         model_runner.packed_prefill_execution_mode() ==
             PackedPrefillExecutionMode::kGroupCudaBaseline;
}
```

并在 `ExecuteIteration(...)` 中优先级明确为：

1. `packed-prefill graph` 命中条件时，先走 packed graph path
2. 否则如果是普通 `prefill-only + no packed groups`，走 Phase 11C 普通 prefill graph path
3. 其余全部 eager fallback

fallback reason 至少覆盖：

- `mode_off`
- `non_prefill_only_iteration`
- `has_packed_prefill_groups`
- `unpacked_prefill_suffix_present`
- `non_paged_backend`
- `non_cuda_baseline_packed_prefill_mode`
- `warmup`
- `graph_execution_failed`

- [ ] **Step 4: 增加 packed-prefill CLI integration 测试与 JSON 字段**

新建 `mytrue_vllm/tests/python/test_packed_prefill_cuda_graph_integration.py`：

```python
from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import pytest


@pytest.mark.integration
def test_packed_prefill_cuda_graph_cli_trace_fields(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parents[2]
    model_dir = os.environ.get("MYTRUE_VLLM_MODEL_DIR")
    if not model_dir:
        pytest.skip("MYTRUE_VLLM_MODEL_DIR not set")

    bin_path = os.environ.get(
        "MYTRUE_VLLM_BIN",
        str(repo_root / "build" / "Release" / "qwen_infer.exe"),
    )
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
            bin_path,
            "--model-dir",
            model_dir,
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
            "--packed-prefill-execution-mode",
            "cuda",
            "--packed-prefill-cuda-graph-mode",
            "auto",
            "--dump-steps-json",
            str(actual_json),
        ],
        check=True,
        cwd=repo_root,
    )

    payload = json.loads(actual_json.read_text(encoding="utf-8"))
    assert any(
        item["packed_prefill_group_count"] > 0 and
        item["packed_prefill_cuda_graph_mode"] == "auto"
        for item in payload["iterations"]
    )
    assert all("packed_prefill_cuda_graph_used" in item for item in payload["iterations"])
    assert all("packed_prefill_cuda_graph_cache_hit" in item for item in payload["iterations"])
    assert all("packed_prefill_cuda_graph_captured" in item for item in payload["iterations"])
```

- [ ] **Step 5: 更新 README / docs 索引与阶段总结**

在 `mytrue_vllm/README.md` 增加示例：

```powershell
mytrue_vllm/build/Release/qwen_infer.exe --model-dir mytrue_vllm/models/Qwen2.5-0.5B-Instruct --requests-json mytrue_vllm/tmp_requests.json --kv-cache-backend paged --prefill-cuda-graph-mode auto --packed-prefill-execution-mode cuda --packed-prefill-cuda-graph-mode auto --dump-steps-json mytrue_vllm/tmp_phase11_graph.json
```

新建 `mytrue_vllm/docs/阶段十一/summaries/2026-05-08-phase11c11d-summary.zh-CN.md`，至少记录：

- `Phase 11C` 与 `Phase 11D` 的 graphability 边界
- 哪些 trace 字段已经对外稳定
- 哪些能力仍未实现：`mixed iteration`、`continuous backend`、`group_prefill_math graph`
- focused verification 命令与结果

- [ ] **Step 6: 跑完整 Phase 11C/11D 验证矩阵**

Run:

```powershell
uv tool run --from cmake cmake --build mytrue_vllm/build --config Release --target test_prefill_cuda_graph_runner test_model_runner_full_prefill_stream test_model_runner_prefill_chunk_stream test_gpu_worker test_llm_engine_batch qwen_infer
uv tool run --from cmake ctest --test-dir mytrue_vllm/build -V -C Release -R "prefill_cuda_graph_runner|model_runner_full_prefill_stream|model_runner_prefill_chunk_stream|test_gpu_worker|gpu_worker|llm_engine_batch"
$env:UV_OFFLINE='1'
uv run --python 3.12 --no-project --with pytest pytest mytrue_vllm/tests/python/test_prefill_cuda_graph_integration.py -v -m integration
$env:UV_OFFLINE='1'
uv run --python 3.12 --no-project --with pytest pytest mytrue_vllm/tests/python/test_packed_prefill_cuda_graph_integration.py -v -m integration
$env:UV_OFFLINE='1'
uv run --python 3.12 --no-project --with pytest pytest mytrue_vllm/tests/python/test_packed_prefill_cuda_path_integration.py -v -m integration
```

Expected:

- 普通 prefill graph 与 packed-prefill graph 的 C++ / Python focused regression 全部通过。
- 已有 packed-prefill cuda path integration 不回退。
- `BatchIterationTrace` 能清晰区分 `off` / `warmup` / `capture` / `cache_hit` / `graph_execution_failed`。

- [ ] **Step 7: 记录 Task 6 检查点**

Run:

```powershell
Add-Content mytrue_vllm/tmp_phase11c11d_execution_checkpoints.log "Task 6 complete: phase11d gpuworker integration, docs, and focused verification finished on $(Get-Date -Format o)"
```

Expected:

- 检查点日志新增一条 Task 6 记录。

## Focused Verification Matrix

全部实现完成后，至少再手动复跑一轮下面这组命令：

```powershell
uv tool run --from cmake cmake --build mytrue_vllm/build --config Release --target test_prefill_cuda_graph_runner test_model_runner_full_prefill_stream test_model_runner_prefill_chunk_stream test_gpu_worker test_llm_engine_batch qwen_infer
uv tool run --from cmake ctest --test-dir mytrue_vllm/build -V -C Release -R "prefill_cuda_graph_runner|model_runner_full_prefill_stream|model_runner_prefill_chunk_stream|test_gpu_worker|gpu_worker|llm_engine_batch"
$env:UV_OFFLINE='1'
uv run --python 3.12 --no-project --with pytest pytest mytrue_vllm/tests/python/test_prefill_cuda_graph_integration.py -v -m integration
$env:UV_OFFLINE='1'
uv run --python 3.12 --no-project --with pytest pytest mytrue_vllm/tests/python/test_packed_prefill_cuda_graph_integration.py -v -m integration
$env:UV_OFFLINE='1'
uv run --python 3.12 --no-project --with pytest pytest mytrue_vllm/tests/python/test_packed_prefill_cuda_path_integration.py -v -m integration
```

验证完成时必须能明确回答：

- 纯普通 `prefill-only` iteration 是否能在第二次相同 exact-shape 后进入 capture / replay
- 纯 `packed-prefill` iteration 是否能在 `kGroupCudaBaseline` 下进入 capture / replay
- `group_cuda_baseline` 是否已经真正支持非空 `compute_stream`
- `decode graph`、普通 eager prefill、现有 packed-prefill cuda path 是否都没有回退

## Risks To Watch During Execution

- 如果 `Phase 11C` 仍然把 `RunLinearHost(...)`、host vector 拼接或 `cudaStreamSynchronize(...)` 留在 captured region，graph capture 很可能直接失败。
- 如果普通 prefill graph key 绑定了 `token_id`、`request_slot`、`sequence_id` 或 physical block id，cache 命中率会低到几乎等于没做 graph。
- 如果 packed-prefill graph 没有要求 `covered_prefill_entries == context.prefill_entries.size()`，会把“部分 packed + 剩余 eager suffix”混进一个 iteration，导致边界复杂度暴涨。
- 如果 `group_cuda_baseline` 只是“收到非空 stream 后内部偷偷切回默认流”，那不算 graph-safe，也会让 trace 与性能认知失真。
- 如果 trace path 没有继续回填 `physical_blocks`、`actual_decode_*` 等字段，会破坏已有 batch trace 语义与对齐检查。

## Self-Review Checklist

- 本计划已经完整覆盖 approved design 中的 6 类需求：控制面、planner、Phase 11C ModelRunner、Phase 11C GPUWorker、Phase 11D ModelRunner、Phase 11D GPUWorker/CLI/docs。
- 本计划没有使用需要后补信息的占位语、空步骤或模糊引用。
- 关键命名在各任务之间保持一致：`PrefillCudaGraphMode`、`PackedPrefillCudaGraphMode`、`PrefillGraphKey`、`PackedPrefillGraphKey`、`PrefillCudaGraphRunner`、`PrefillGraphBatchHostInput`、`PackedPrefillGraphBatchHostInput`、`RunPrefillGraphBatch(...)`、`RunPackedPrefillGraphBatch(...)`、`tmp_phase11c11d_execution_checkpoints.log`。
