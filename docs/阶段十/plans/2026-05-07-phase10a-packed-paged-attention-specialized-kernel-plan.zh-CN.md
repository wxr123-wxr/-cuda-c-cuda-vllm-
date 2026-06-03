# Phase 10A Packed Paged Attention Specialized Kernel Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 在保留 `serial_chunk_reuse / group_prefill_math / group_cuda_baseline` 三条 packed-prefill 顶层路径不变的前提下，为 `group_cuda_baseline` 引入可切换、可回归、可观测的 packed paged attention specialized CUDA kernel。

**Architecture:** 先在 `LaunchPagedAttentionPackedPrefill(...)` 这一层建立 `baseline / auto / specialized` 的 kernel-mode dispatch 与 telemetry，再把该 mode 沿 `DecoderLayer -> QwenModel -> ModelRunner -> GPUWorker -> LLMEngine -> CLI / trace / benchmark` 整条链路向上贯通。默认保持 `baseline`，确保 Phase 9A 既有行为不回退；`auto` 和 `specialized` 作为显式 opt-in 路径，用于回归、profile 和性能验证。

**Tech Stack:** C++17、CUDA、现有 `DeviceBuffer` / `TensorView` / `PagedKVCache` / `QwenModel` runtime、`uv`、CMake、ctest、pytest、PowerShell。

---

执行注记：

- 当前工作区没有 `.git`；本计划把每个任务最后的“提交”步骤替换为“写入执行检查点日志”。
- 检查点日志统一写到 `mytrue_vllm/tmp_phase10a_execution_checkpoints.log`。
- 除非任务里另有说明，所有 C++ 变更完成后都使用 `uv tool run --from cmake cmake --build mytrue_vllm/build --config Release --target <target>` 编译目标测试。

## Scope Check

这份 spec 只覆盖一个子系统：`group_cuda_baseline` 内部的 packed paged attention kernel specialization。它不会同时展开 Llama、multi-GPU、quantization、CUDA Graph 或整层 fused，因此可以用一份实现计划落地，不需要再拆成多份子计划。

## File Map

### 核心配置与 telemetry

- Modify: `mytrue_vllm/include/runtime/attention_metadata.h`
  - 放置 `PackedPrefillCudaKernelMode`、`PackedPrefillCudaKernelVariant` 及名称 helper，作为 launcher / model / runtime 共享类型定义点。
- Modify: `mytrue_vllm/include/kernels/launchers.h`
  - 为 packed paged attention 增加带 options/stats 的 launch overload，同时保留现有旧签名作为兼容入口。
- Modify: `mytrue_vllm/include/runtime/model_runner.h`
  - 给 `ModelRunner` 和 `PackedPrefillGroupExecutionOutput` 增加 kernel mode / variant / fallback telemetry。
- Modify: `mytrue_vllm/include/runtime/gpu_worker.h`
  - 给 `IterationExecutionResult` 增加 kernel variant / fallback telemetry，并暴露 `SetPackedPrefillCudaKernelMode(...)`。
- Modify: `mytrue_vllm/include/engine/llm_engine.h`
  - 给 `GenerationConfig` 和 `BatchIterationTrace` 增加 Phase 10A 所需字段。

### Kernel 与模型链路

- Modify: `mytrue_vllm/src/kernels/paged_attention.cu`
  - 实现 packed attention launch dispatcher、baseline/fallback 逻辑与 specialized kernel。
- Modify: `mytrue_vllm/include/model/decoder_layer.h`
  - 给 device packed-prefill 路径追加 kernel mode / launch stats 参数。
- Modify: `mytrue_vllm/src/model/decoder_layer.cpp`
  - 在线路 `ForwardPrefillPagedPackedGroupDevice(...)` 中把 kernel mode 传进 `LaunchPagedAttentionPackedPrefill(...)` 并回传 per-layer launch stats。
- Modify: `mytrue_vllm/include/model/qwen_model.h`
  - 给 `ForwardPackedPrefillGroupArgmaxDevice(...)` 追加 kernel mode / telemetry 出口。
- Modify: `mytrue_vllm/src/model/qwen_model.cpp`
  - 聚合 per-layer kernel variant 与 fallback reason，写回 `ModelStepOutput` 上层出口。
- Modify: `mytrue_vllm/src/runtime/model_runner.cpp`
  - 管理 default kernel mode、向下传参、把 low-level launch telemetry 汇总进 group output。

### Runtime / CLI / JSON / Benchmark

- Modify: `mytrue_vllm/src/runtime/gpu_worker.cpp`
  - 把 packed attention kernel variant / fallback reason 从 `ModelRunner` 提升到 iteration 结果。
- Modify: `mytrue_vllm/src/engine/llm_engine.cpp`
  - 把新 telemetry 写入 `BatchIterationTrace`。
- Modify: `mytrue_vllm/src/main.cpp`
  - 新增 `--packed-prefill-cuda-kernel-mode baseline|auto|specialized` 参数，并把新 trace 字段写入 batch JSON。
- Modify: `mytrue_vllm/scripts/benchmark_packed_prefill.py`
  - 新增 `--packed-prefill-cuda-kernel-mode` 入口，并在输出 JSON 中暴露 requested mode、实际 kernel variant 和 fallback reason。

### 测试与文档

- Modify: `mytrue_vllm/tests/cpp/test_paged_attention.cpp`
  - 为 low-level packed attention launch 新增 baseline/auto/specialized/fail-closed 回归。
- Modify: `mytrue_vllm/tests/cpp/test_model_runner_prefill_chunk_stream.cpp`
  - 为 `ModelRunner` packed cuda 路径新增 kernel mode 贯通与 telemetry 回归。
- Modify: `mytrue_vllm/tests/cpp/test_llm_engine_batch.cpp`
  - 为 batch trace 增加 kernel variant / fallback reason 回归。
- Modify: `mytrue_vllm/tests/python/test_packed_prefill_trace_integration.py`
  - 校验新 JSON 字段存在并对非-cuda 或默认路径语义正确。
- Modify: `mytrue_vllm/tests/python/test_packed_prefill_cuda_path_integration.py`
  - 校验 `cuda + baseline` 与 `cuda + auto` 的 trace 行为。
- Modify: `mytrue_vllm/README.md`
  - 更新 Phase 10A runtime snapshot 与新 CLI 示例。
- Modify: `mytrue_vllm/docs/README.md`
  - 把 Phase 10A 计划入口挂到 docs 索引。
- Create: `mytrue_vllm/docs/阶段十/summaries/2026-05-07-phase10a-summary.zh-CN.md`
  - 记录 Phase 10A 完成边界、验证矩阵与 benchmark 产物路径。

## Task 1: 建立 Packed Attention Launch Mode 与 Dispatch Scaffold

**Files:**
- Modify: `mytrue_vllm/include/runtime/attention_metadata.h`
- Modify: `mytrue_vllm/include/kernels/launchers.h`
- Modify: `mytrue_vllm/src/kernels/paged_attention.cu`
- Test: `mytrue_vllm/tests/cpp/test_paged_attention.cpp`

- [ ] **Step 1: 先写失败的 low-level 单元测试**

在 `mytrue_vllm/tests/cpp/test_paged_attention.cpp` 追加下面两组 helper 与测试函数：

```cpp
void ExpectKernelVariant(
    mytrue_vllm::PackedPrefillAttentionLaunchStats stats,
    mytrue_vllm::PackedPrefillCudaKernelVariant expected_variant,
    const char* expected_reason,
    const char* label) {
  if (stats.cuda_kernel_variant != expected_variant) {
    throw std::runtime_error(std::string(label) + " kernel variant mismatch");
  }
  if (std::string(stats.fallback_reason) != std::string(expected_reason)) {
    throw std::runtime_error(std::string(label) + " fallback reason mismatch");
  }
}

void TestPagedAttentionPackedPrefillCudaBaselineStats() {
  if (!CanRunCudaPagedAttentionTests()) {
    return;
  }

  constexpr std::int32_t block_tokens = 2;
  constexpr std::int32_t num_attention_heads = 1;
  constexpr std::int32_t num_key_value_heads = 1;
  constexpr std::int32_t head_dim = 2;

  std::vector<float> key_pool{
      1.0f, 0.0f,
      0.0f, 1.0f,
      1.0f, 1.0f,
      -1.0f, 1.0f,
  };
  std::vector<float> value_pool{
      1.0f, 10.0f,
      2.0f, 20.0f,
      3.0f, 30.0f,
      4.0f, 40.0f,
  };
  std::vector<float> packed_q{
      1.0f, 0.0f,
      0.0f, 1.0f,
  };
  std::vector<std::int32_t> query_segment_ids{0, 0};
  std::vector<std::int32_t> query_positions{0, 1};
  std::vector<std::int32_t> segment_block_tables{0};
  std::vector<std::int32_t> segment_block_table_indptr{0, 1};

  mytrue_vllm::PackedPrefillAttentionMetadata packed_metadata;
  packed_metadata.query_segment_ids = query_segment_ids.data();
  packed_metadata.query_positions = query_positions.data();
  packed_metadata.segment_block_tables = segment_block_tables.data();
  packed_metadata.segment_block_table_indptr = segment_block_table_indptr.data();
  packed_metadata.packed_token_count = 2;
  packed_metadata.num_segments = 1;

  DeviceTensor device_q(packed_q, {2, num_attention_heads, head_dim});
  DeviceTensor device_key_cache(key_pool, {2, num_key_value_heads, block_tokens, head_dim});
  DeviceTensor device_value_cache(value_pool, {2, num_key_value_heads, block_tokens, head_dim});
  DeviceTensor device_output(packed_q.size(), {2, num_attention_heads, head_dim});

  mytrue_vllm::PackedPrefillAttentionLaunchOptions options;
  options.cuda_kernel_mode = mytrue_vllm::PackedPrefillCudaKernelMode::kBaseline;
  mytrue_vllm::PackedPrefillAttentionLaunchStats stats;

  mytrue_vllm::LaunchPagedAttentionPackedPrefill(
      device_q.view,
      device_key_cache.view,
      device_value_cache.view,
      packed_metadata,
      options,
      &stats,
      device_output.view);

  ExpectKernelVariant(
      stats,
      mytrue_vllm::PackedPrefillCudaKernelVariant::kBaseline,
      "",
      "baseline launch stats");
}

void TestPagedAttentionPackedPrefillCudaAutoFallbackStats() {
  if (!CanRunCudaPagedAttentionTests()) {
    return;
  }

  constexpr std::int32_t block_tokens = 2;
  constexpr std::int32_t num_attention_heads = 1;
  constexpr std::int32_t num_key_value_heads = 1;
  constexpr std::int32_t head_dim = 3;

  std::vector<float> key_pool{
      1.0f, 0.0f, 0.5f,
      0.0f, 1.0f, 1.5f,
  };
  std::vector<float> value_pool{
      1.0f, 10.0f, 100.0f,
      2.0f, 20.0f, 200.0f,
  };
  std::vector<float> packed_q{
      1.0f, 0.0f, 0.5f,
  };
  std::vector<std::int32_t> query_segment_ids{0};
  std::vector<std::int32_t> query_positions{0};
  std::vector<std::int32_t> segment_block_tables{0};
  std::vector<std::int32_t> segment_block_table_indptr{0, 1};

  mytrue_vllm::PackedPrefillAttentionMetadata packed_metadata;
  packed_metadata.query_segment_ids = query_segment_ids.data();
  packed_metadata.query_positions = query_positions.data();
  packed_metadata.segment_block_tables = segment_block_tables.data();
  packed_metadata.segment_block_table_indptr = segment_block_table_indptr.data();
  packed_metadata.packed_token_count = 1;
  packed_metadata.num_segments = 1;

  DeviceTensor device_q(packed_q, {1, num_attention_heads, head_dim});
  DeviceTensor device_key_cache(key_pool, {1, num_key_value_heads, block_tokens, head_dim});
  DeviceTensor device_value_cache(value_pool, {1, num_key_value_heads, block_tokens, head_dim});
  DeviceTensor device_output(packed_q.size(), {1, num_attention_heads, head_dim});

  mytrue_vllm::PackedPrefillAttentionLaunchOptions options;
  options.cuda_kernel_mode = mytrue_vllm::PackedPrefillCudaKernelMode::kAuto;
  mytrue_vllm::PackedPrefillAttentionLaunchStats stats;

  mytrue_vllm::LaunchPagedAttentionPackedPrefill(
      device_q.view,
      device_key_cache.view,
      device_value_cache.view,
      packed_metadata,
      options,
      &stats,
      device_output.view);

  ExpectKernelVariant(
      stats,
      mytrue_vllm::PackedPrefillCudaKernelVariant::kBaselineFallback,
      "unsupported_head_dim",
      "auto fallback stats");
}
```

并在 `main()` 中加入：

```cpp
    TestPagedAttentionPackedPrefillCudaBaselineStats();
    TestPagedAttentionPackedPrefillCudaAutoFallbackStats();
```

- [ ] **Step 2: 运行测试，确认它先失败**

Run:

```powershell
uv tool run --from cmake cmake --build mytrue_vllm/build --config Release --target test_paged_attention
```

Expected:

- 编译失败，提示 `PackedPrefillAttentionLaunchOptions`、`PackedPrefillAttentionLaunchStats`、`PackedPrefillCudaKernelMode` 或新的 overload 尚未定义。

- [ ] **Step 3: 增加 launch option / stats 类型与 baseline/fallback dispatch scaffold**

先在 `mytrue_vllm/include/runtime/attention_metadata.h` 增加共享类型：

```cpp
enum class PackedPrefillCudaKernelMode : std::int32_t {
  kBaseline = 0,
  kAuto = 1,
  kSpecialized = 2,
};

inline const char* PackedPrefillCudaKernelModeName(PackedPrefillCudaKernelMode mode) {
  switch (mode) {
    case PackedPrefillCudaKernelMode::kBaseline:
      return "baseline";
    case PackedPrefillCudaKernelMode::kAuto:
      return "auto";
    case PackedPrefillCudaKernelMode::kSpecialized:
      return "specialized";
  }
  return "unknown";
}

enum class PackedPrefillCudaKernelVariant : std::int32_t {
  kNotApplicable = 0,
  kBaseline = 1,
  kSpecialized = 2,
  kBaselineFallback = 3,
};

inline const char* PackedPrefillCudaKernelVariantName(
    PackedPrefillCudaKernelVariant variant) {
  switch (variant) {
    case PackedPrefillCudaKernelVariant::kNotApplicable:
      return "not_applicable";
    case PackedPrefillCudaKernelVariant::kBaseline:
      return "baseline";
    case PackedPrefillCudaKernelVariant::kSpecialized:
      return "specialized";
    case PackedPrefillCudaKernelVariant::kBaselineFallback:
      return "baseline_fallback";
  }
  return "unknown";
}
```

再在 `mytrue_vllm/include/kernels/launchers.h` 增加 packed attention options/stats 与 overload：

```cpp
struct PackedPrefillAttentionLaunchOptions {
  PackedPrefillCudaKernelMode cuda_kernel_mode =
      PackedPrefillCudaKernelMode::kBaseline;
};

struct PackedPrefillAttentionLaunchStats {
  PackedPrefillCudaKernelVariant cuda_kernel_variant =
      PackedPrefillCudaKernelVariant::kNotApplicable;
  const char* fallback_reason = "";
};

void LaunchPagedAttentionPackedPrefill(
    const TensorView& q,
    const TensorView& key_cache,
    const TensorView& value_cache,
    const PackedPrefillAttentionMetadata& attention_metadata,
    const PackedPrefillAttentionLaunchOptions& options,
    PackedPrefillAttentionLaunchStats* stats,
    TensorView output);
```

然后在 `mytrue_vllm/src/kernels/paged_attention.cu` 中把旧函数改成 forwarder，并补一个只支持 baseline/fallback 的 scaffold：

```cpp
namespace {

bool CanUsePackedPrefillSpecializedKernel(
    std::int32_t head_dim,
    DeviceType device) {
  return device == DeviceType::kCUDA && head_dim > 0 && head_dim <= 128 &&
         (head_dim % 4) == 0;
}

void FillPackedPrefillLaunchStats(
    PackedPrefillAttentionLaunchStats* stats,
    PackedPrefillCudaKernelVariant variant,
    const char* fallback_reason) {
  if (stats == nullptr) {
    return;
  }
  stats->cuda_kernel_variant = variant;
  stats->fallback_reason = fallback_reason;
}

}  // namespace

void LaunchPagedAttentionPackedPrefill(
    const TensorView& q,
    const TensorView& key_cache,
    const TensorView& value_cache,
    const PackedPrefillAttentionMetadata& attention_metadata,
    TensorView output) {
  PackedPrefillAttentionLaunchOptions options;
  options.cuda_kernel_mode = PackedPrefillCudaKernelMode::kBaseline;
  LaunchPagedAttentionPackedPrefill(
      q,
      key_cache,
      value_cache,
      attention_metadata,
      options,
      nullptr,
      output);
}

void LaunchPagedAttentionPackedPrefill(
    const TensorView& q,
    const TensorView& key_cache,
    const TensorView& value_cache,
    const PackedPrefillAttentionMetadata& attention_metadata,
    const PackedPrefillAttentionLaunchOptions& options,
    PackedPrefillAttentionLaunchStats* stats,
    TensorView output) {
  if (q.dtype != DType::kFloat32 || key_cache.dtype != DType::kFloat32 ||
      value_cache.dtype != DType::kFloat32 || output.dtype != DType::kFloat32) {
    throw std::runtime_error("LaunchPagedAttentionPackedPrefill only supports float32");
  }
  if (q.shape.size() != 3 || key_cache.shape.size() != 4 || value_cache.shape.size() != 4 ||
      output.shape != q.shape) {
    throw std::runtime_error("LaunchPagedAttentionPackedPrefill received invalid shapes");
  }

  const std::int32_t packed_token_count = static_cast<std::int32_t>(q.shape[0]);
  const std::int32_t total_physical_blocks = static_cast<std::int32_t>(key_cache.shape[0]);
  const std::int32_t num_attention_heads = static_cast<std::int32_t>(q.shape[1]);
  const std::int32_t num_key_value_heads = static_cast<std::int32_t>(key_cache.shape[1]);
  const std::int32_t block_tokens = static_cast<std::int32_t>(key_cache.shape[2]);
  const std::int32_t head_dim = static_cast<std::int32_t>(q.shape[2]);

  if (packed_token_count <= 0 || attention_metadata.packed_token_count != packed_token_count ||
      attention_metadata.num_segments <= 0 || value_cache.shape != key_cache.shape ||
      key_cache.shape[3] != q.shape[2] || num_attention_heads % num_key_value_heads != 0) {
    throw std::runtime_error(
        "LaunchPagedAttentionPackedPrefill received incompatible q/k/v tensors");
  }

  ValidatePackedPrefillMetadataHost(
      attention_metadata, total_physical_blocks, block_tokens);

  if (q.device == DeviceType::kCPU && key_cache.device == DeviceType::kCPU &&
      value_cache.device == DeviceType::kCPU && output.device == DeviceType::kCPU) {
    FillPackedPrefillLaunchStats(
        stats,
        PackedPrefillCudaKernelVariant::kNotApplicable,
        "");
    // 直接复用当前 CPU packed prefill 实现
    return;
  }

  if (q.device != DeviceType::kCUDA || key_cache.device != DeviceType::kCUDA ||
      value_cache.device != DeviceType::kCUDA || output.device != DeviceType::kCUDA) {
    throw std::runtime_error(
        "LaunchPagedAttentionPackedPrefill requires all tensors on the same device");
  }

  const bool specialized_supported =
      CanUsePackedPrefillSpecializedKernel(head_dim, q.device);
  if (options.cuda_kernel_mode == PackedPrefillCudaKernelMode::kSpecialized &&
      !specialized_supported) {
    throw std::runtime_error(
        "LaunchPagedAttentionPackedPrefill specialized path unsupported_head_dim");
  }

  if (options.cuda_kernel_mode == PackedPrefillCudaKernelMode::kAuto &&
      !specialized_supported) {
    FillPackedPrefillLaunchStats(
        stats,
        PackedPrefillCudaKernelVariant::kBaselineFallback,
        "unsupported_head_dim");
  } else {
    FillPackedPrefillLaunchStats(
        stats,
        PackedPrefillCudaKernelVariant::kBaseline,
        "");
  }

  // 继续复用当前 metadata staging 逻辑，然后落到 baseline kernel
}
```

- [ ] **Step 4: 重新编译并跑 focused test，确认 scaffold 生效**

Run:

```powershell
uv tool run --from cmake cmake --build mytrue_vllm/build --config Release --target test_paged_attention
uv tool run --from cmake ctest --test-dir mytrue_vllm/build -V -C Release -R "paged_attention"
```

Expected:

- `test_paged_attention` 通过
- 新增的 baseline / auto-fallback low-level 用例通过

- [ ] **Step 5: 记录 Task 1 检查点**

Run:

```powershell
Add-Content mytrue_vllm/tmp_phase10a_execution_checkpoints.log "Task 1 complete: launch scaffold + low-level baseline/fallback tests passed on $(Get-Date -Format o)"
```

Expected:

- `mytrue_vllm/tmp_phase10a_execution_checkpoints.log` 新增一行 Task 1 检查点。

### Task 2: 实现 Specialized Packed Attention Kernel

**Files:**
- Modify: `mytrue_vllm/src/kernels/paged_attention.cu`
- Test: `mytrue_vllm/tests/cpp/test_paged_attention.cpp`

- [ ] **Step 1: 先补 specialized/fail-closed 的失败用例**

在 `mytrue_vllm/tests/cpp/test_paged_attention.cpp` 追加下面两组测试：

```cpp
void TestPagedAttentionPackedPrefillCudaSpecializedMatchesCpuBaseline() {
  if (!CanRunCudaPagedAttentionTests()) {
    return;
  }

  constexpr std::int32_t block_tokens = 2;
  constexpr std::int32_t num_attention_heads = 4;
  constexpr std::int32_t num_key_value_heads = 2;
  constexpr std::int32_t head_dim = 4;

  std::vector<float> key_pool{
      1.0f, 0.0f, 0.5f, 1.5f,
      0.0f, 1.0f, 1.5f, 0.5f,
      1.0f, 1.0f, 0.5f, 0.5f,
      2.0f, 0.0f, 1.0f, 1.0f,

      0.0f, 2.0f, 2.0f, 0.0f,
      2.0f, 2.0f, 0.0f, 2.0f,
      1.0f, -1.0f, 1.0f, -1.0f,
      0.5f, 1.5f, 1.5f, 0.5f,

      1.5f, 0.5f, 0.0f, 1.0f,
      -0.5f, 1.0f, 2.0f, 1.0f,
      2.0f, 1.0f, 0.5f, 1.5f,
      1.0f, 2.0f, 1.5f, 0.5f,
  };
  std::vector<float> value_pool{
      10.0f, 1.0f, 100.0f, 11.0f,
      20.0f, 2.0f, 200.0f, 22.0f,
      30.0f, 3.0f, 300.0f, 33.0f,
      40.0f, 4.0f, 400.0f, 44.0f,

      100.0f, 10.0f, 1000.0f, 101.0f,
      200.0f, 20.0f, 2000.0f, 202.0f,
      300.0f, 30.0f, 3000.0f, 303.0f,
      400.0f, 40.0f, 4000.0f, 404.0f,

      50.0f, 5.0f, 500.0f, 55.0f,
      60.0f, 6.0f, 600.0f, 66.0f,
      500.0f, 50.0f, 5000.0f, 505.0f,
      600.0f, 60.0f, 6000.0f, 606.0f,
  };
  std::vector<float> packed_q{
      1.0f, 0.0f, 0.5f, 1.5f,  1.0f, 0.0f, 0.5f, 1.5f,  0.0f, 1.0f, 1.5f, 0.5f,  0.0f, 1.0f, 1.5f, 0.5f,
      0.2f, 0.8f, 1.2f, 0.1f,  0.2f, 0.8f, 1.2f, 0.1f,  1.2f, 0.1f, 0.2f, 0.8f,  1.2f, 0.1f, 0.2f, 0.8f,
      1.0f, 1.0f, 0.3f, 0.9f,  1.0f, 1.0f, 0.3f, 0.9f,  0.3f, 0.9f, 1.0f, 1.0f,  0.3f, 0.9f, 1.0f, 1.0f,
      1.5f, 0.5f, 0.2f, 1.4f,  1.5f, 0.5f, 0.2f, 1.4f,  0.2f, 1.4f, 1.5f, 0.5f,  0.2f, 1.4f, 1.5f, 0.5f,
  };
  std::vector<std::int32_t> query_segment_ids{0, 0, 1, 1};
  std::vector<std::int32_t> query_positions{1, 2, 0, 1};
  std::vector<std::int32_t> segment_block_tables{0, 1, 2};
  std::vector<std::int32_t> segment_block_table_indptr{0, 2, 3};

  mytrue_vllm::PackedPrefillAttentionMetadata packed_metadata;
  packed_metadata.query_segment_ids = query_segment_ids.data();
  packed_metadata.query_positions = query_positions.data();
  packed_metadata.segment_block_tables = segment_block_tables.data();
  packed_metadata.segment_block_table_indptr = segment_block_table_indptr.data();
  packed_metadata.packed_token_count = 4;
  packed_metadata.num_segments = 2;

  std::vector<float> cpu_output(
      static_cast<std::size_t>(packed_metadata.packed_token_count) *
          num_attention_heads * head_dim,
      0.0f);
  mytrue_vllm::LaunchPagedAttentionPackedPrefill(
      MakeTensor(packed_q, {4, num_attention_heads, head_dim}),
      MakeTensor(key_pool, {3, num_key_value_heads, block_tokens, head_dim}),
      MakeTensor(value_pool, {3, num_key_value_heads, block_tokens, head_dim}),
      packed_metadata,
      MakeTensor(cpu_output, {4, num_attention_heads, head_dim}));

  DeviceTensor device_q(packed_q, {4, num_attention_heads, head_dim});
  DeviceTensor device_key_cache(key_pool, {3, num_key_value_heads, block_tokens, head_dim});
  DeviceTensor device_value_cache(value_pool, {3, num_key_value_heads, block_tokens, head_dim});
  DeviceTensor device_output(cpu_output.size(), {4, num_attention_heads, head_dim});

  mytrue_vllm::PackedPrefillAttentionLaunchOptions options;
  options.cuda_kernel_mode = mytrue_vllm::PackedPrefillCudaKernelMode::kSpecialized;
  mytrue_vllm::PackedPrefillAttentionLaunchStats stats;

  mytrue_vllm::LaunchPagedAttentionPackedPrefill(
      device_q.view,
      device_key_cache.view,
      device_value_cache.view,
      packed_metadata,
      options,
      &stats,
      device_output.view);

  ExpectKernelVariant(
      stats,
      mytrue_vllm::PackedPrefillCudaKernelVariant::kSpecialized,
      "",
      "specialized launch stats");
  ExpectAllClose(
      device_output.CopyToHost(cpu_output.size()),
      cpu_output,
      1e-4f,
      "specialized CUDA output should match CPU baseline");
}

void TestPagedAttentionPackedPrefillCudaSpecializedRejectsUnsupportedHeadDim() {
  if (!CanRunCudaPagedAttentionTests()) {
    return;
  }

  constexpr std::int32_t block_tokens = 2;
  constexpr std::int32_t num_attention_heads = 1;
  constexpr std::int32_t num_key_value_heads = 1;
  constexpr std::int32_t head_dim = 3;

  std::vector<float> key_pool{
      1.0f, 0.0f, 0.5f,
      0.0f, 1.0f, 1.5f,
  };
  std::vector<float> value_pool{
      1.0f, 10.0f, 100.0f,
      2.0f, 20.0f, 200.0f,
  };
  std::vector<float> packed_q{
      1.0f, 0.0f, 0.5f,
  };
  std::vector<std::int32_t> query_segment_ids{0};
  std::vector<std::int32_t> query_positions{0};
  std::vector<std::int32_t> segment_block_tables{0};
  std::vector<std::int32_t> segment_block_table_indptr{0, 1};

  mytrue_vllm::PackedPrefillAttentionMetadata packed_metadata;
  packed_metadata.query_segment_ids = query_segment_ids.data();
  packed_metadata.query_positions = query_positions.data();
  packed_metadata.segment_block_tables = segment_block_tables.data();
  packed_metadata.segment_block_table_indptr = segment_block_table_indptr.data();
  packed_metadata.packed_token_count = 1;
  packed_metadata.num_segments = 1;

  DeviceTensor device_q(packed_q, {1, num_attention_heads, head_dim});
  DeviceTensor device_key_cache(key_pool, {1, num_key_value_heads, block_tokens, head_dim});
  DeviceTensor device_value_cache(value_pool, {1, num_key_value_heads, block_tokens, head_dim});
  DeviceTensor device_output(packed_q.size(), {1, num_attention_heads, head_dim});

  mytrue_vllm::PackedPrefillAttentionLaunchOptions options;
  options.cuda_kernel_mode = mytrue_vllm::PackedPrefillCudaKernelMode::kSpecialized;
  mytrue_vllm::PackedPrefillAttentionLaunchStats stats;

  bool threw = false;
  try {
    mytrue_vllm::LaunchPagedAttentionPackedPrefill(
        device_q.view,
        device_key_cache.view,
        device_value_cache.view,
        packed_metadata,
        options,
        &stats,
        device_output.view);
  } catch (const std::runtime_error& ex) {
    threw = std::string(ex.what()).find("unsupported_head_dim") != std::string::npos;
  }

  if (!threw) {
    throw std::runtime_error(
        "specialized kernel mode should fail closed for unsupported head_dim");
  }
}
```

并在 `main()` 中加入：

```cpp
    TestPagedAttentionPackedPrefillCudaSpecializedMatchesCpuBaseline();
    TestPagedAttentionPackedPrefillCudaSpecializedRejectsUnsupportedHeadDim();
```

- [ ] **Step 2: 运行测试，确认它因为 specialized 未实现而失败**

Run:

```powershell
uv tool run --from cmake cmake --build mytrue_vllm/build --config Release --target test_paged_attention
uv tool run --from cmake ctest --test-dir mytrue_vllm/build -V -C Release -R "paged_attention"
```

Expected:

- `test_paged_attention` 失败
- 失败点是 `kSpecialized` 仍然落到 baseline/fallback，或 fail-closed 行为尚未完整实现

- [ ] **Step 3: 在 `paged_attention.cu` 中实现 specialized kernel 与 dispatcher**

在 `mytrue_vllm/src/kernels/paged_attention.cu` 增加一个块级协作 kernel，核心逻辑按下面实现：

```cpp
namespace {

constexpr int kPackedPrefillMaxSpecializedThreads = 128;

__global__ void PagedAttentionPackedPrefillSpecializedKernel(
    const float* q,
    const float* key_cache,
    const float* value_cache,
    const std::int32_t* query_segment_ids,
    const std::int32_t* query_positions,
    const std::int32_t* segment_block_tables,
    const std::int32_t* segment_block_table_indptr,
    std::int32_t num_attention_heads,
    std::int32_t num_key_value_heads,
    std::int32_t block_tokens,
    std::int32_t head_dim,
    float scale,
    float* output) {
  __shared__ float q_shared[kPackedPrefillMaxSpecializedThreads];
  __shared__ float reduce_shared[kPackedPrefillMaxSpecializedThreads];
  __shared__ float running_max;
  __shared__ float running_sum;
  __shared__ float alpha;
  __shared__ float beta;

  const std::int32_t packed_token_idx = static_cast<std::int32_t>(blockIdx.x);
  const std::int32_t head = static_cast<std::int32_t>(blockIdx.y);
  const std::int32_t tid = static_cast<std::int32_t>(threadIdx.x);
  const std::int32_t group_size = num_attention_heads / num_key_value_heads;
  const std::int32_t kv_head = head / group_size;

  const std::int32_t segment_id = query_segment_ids[packed_token_idx];
  const std::int32_t query_position = query_positions[packed_token_idx];
  const std::int32_t block_begin = segment_block_table_indptr[segment_id];
  const std::int32_t* block_table = segment_block_tables + block_begin;

  const float* q_vec = DenseTokenHeadPtr(
      q, packed_token_idx, num_attention_heads, head, head_dim);
  float* out_vec = output +
      (static_cast<std::size_t>(packed_token_idx) * num_attention_heads + head) * head_dim;

  if (tid < head_dim) {
    q_shared[tid] = q_vec[tid];
    out_vec[tid] = 0.0f;
  }
  if (tid == 0) {
    running_max = -FLT_MAX;
    running_sum = 0.0f;
  }
  __syncthreads();

  for (std::int32_t key_pos = 0; key_pos <= query_position; ++key_pos) {
    const std::int32_t logical_block_idx = key_pos / block_tokens;
    const std::int32_t block_offset = key_pos % block_tokens;
    const std::int32_t physical_block_idx = block_table[logical_block_idx];

    float partial = 0.0f;
    if (tid < head_dim) {
      const float* k_vec = PagedTokenHeadPtr(
          key_cache,
          physical_block_idx,
          num_key_value_heads,
          kv_head,
          block_tokens,
          block_offset,
          head_dim);
      partial = q_shared[tid] * k_vec[tid];
    }
    reduce_shared[tid] = partial;
    __syncthreads();

    for (std::int32_t stride = blockDim.x / 2; stride > 0; stride /= 2) {
      if (tid < stride) {
        reduce_shared[tid] += reduce_shared[tid + stride];
      }
      __syncthreads();
    }

    if (tid == 0) {
      const float score = reduce_shared[0] * scale;
      const float new_max = fmaxf(running_max, score);
      alpha = running_sum == 0.0f ? 0.0f : expf(running_max - new_max);
      beta = expf(score - new_max);
      running_sum = running_sum * alpha + beta;
      running_max = new_max;
    }
    __syncthreads();

    if (tid < head_dim) {
      const float* v_vec = PagedTokenHeadPtr(
          value_cache,
          physical_block_idx,
          num_key_value_heads,
          kv_head,
          block_tokens,
          block_offset,
          head_dim);
      out_vec[tid] = out_vec[tid] * alpha + beta * v_vec[tid];
    }
    __syncthreads();
  }

  if (tid < head_dim && running_sum > 0.0f) {
    out_vec[tid] /= running_sum;
  }
}

unsigned int PackedPrefillSpecializedThreads(std::int32_t head_dim) {
  unsigned int threads = 32;
  while (threads < static_cast<unsigned int>(head_dim) &&
         threads < kPackedPrefillMaxSpecializedThreads) {
    threads <<= 1;
  }
  return threads;
}

}  // namespace
```

然后把 dispatcher 改成下面的决策顺序：

```cpp
const bool specialized_supported =
    CanUsePackedPrefillSpecializedKernel(head_dim, q.device);

if (q.device == DeviceType::kCUDA) {
  if (options.cuda_kernel_mode == PackedPrefillCudaKernelMode::kSpecialized &&
      !specialized_supported) {
    throw std::runtime_error(
        "LaunchPagedAttentionPackedPrefill specialized path unsupported_head_dim");
  }

  if ((options.cuda_kernel_mode == PackedPrefillCudaKernelMode::kAuto ||
       options.cuda_kernel_mode == PackedPrefillCudaKernelMode::kSpecialized) &&
      specialized_supported) {
    FillPackedPrefillLaunchStats(
        stats,
        PackedPrefillCudaKernelVariant::kSpecialized,
        "");
    const unsigned int threads = PackedPrefillSpecializedThreads(head_dim);
    dim3 grid(
        static_cast<unsigned int>(packed_token_count),
        static_cast<unsigned int>(num_attention_heads),
        1);
    PagedAttentionPackedPrefillSpecializedKernel<<<grid, threads>>>(
        q_ptr,
        key_ptr,
        value_ptr,
        static_cast<const std::int32_t*>(query_segment_ids_buffer.data()),
        static_cast<const std::int32_t*>(query_positions_buffer.data()),
        static_cast<const std::int32_t*>(segment_block_tables_buffer.data()),
        static_cast<const std::int32_t*>(segment_block_table_indptr_buffer.data()),
        num_attention_heads,
        num_key_value_heads,
        block_tokens,
        head_dim,
        scale,
        static_cast<float*>(output.data));
    MYTRUE_CUDA_CHECK(cudaGetLastError());
    return;
  }

  if (options.cuda_kernel_mode == PackedPrefillCudaKernelMode::kAuto &&
      !specialized_supported) {
    FillPackedPrefillLaunchStats(
        stats,
        PackedPrefillCudaKernelVariant::kBaselineFallback,
        "unsupported_head_dim");
  } else {
    FillPackedPrefillLaunchStats(
        stats,
        PackedPrefillCudaKernelVariant::kBaseline,
        "");
  }

  PagedAttentionPackedPrefillBaselineKernel<<<grid, 32>>>(
      q_ptr,
      key_ptr,
      value_ptr,
      static_cast<const std::int32_t*>(query_segment_ids_buffer.data()),
      static_cast<const std::int32_t*>(query_positions_buffer.data()),
      static_cast<const std::int32_t*>(segment_block_tables_buffer.data()),
      static_cast<const std::int32_t*>(segment_block_table_indptr_buffer.data()),
      num_attention_heads,
      num_key_value_heads,
      block_tokens,
      head_dim,
      scale,
      static_cast<float*>(output.data()));
  MYTRUE_CUDA_CHECK(cudaGetLastError());
  return;
}
```

- [ ] **Step 4: 重新运行 low-level test，确认 specialized 与 fail-closed 都正确**

Run:

```powershell
uv tool run --from cmake cmake --build mytrue_vllm/build --config Release --target test_paged_attention
uv tool run --from cmake ctest --test-dir mytrue_vllm/build -V -C Release -R "paged_attention"
```

Expected:

- `test_paged_attention` 通过
- `kSpecialized` 与 CPU baseline 数值对齐
- `kSpecialized` 对 `head_dim=3` fail-closed

- [ ] **Step 5: 记录 Task 2 检查点**

Run:

```powershell
Add-Content mytrue_vllm/tmp_phase10a_execution_checkpoints.log "Task 2 complete: specialized kernel + fail-closed low-level tests passed on $(Get-Date -Format o)"
```

Expected:

- 检查点日志新增 Task 2 记录。

### Task 3: 把 Kernel Mode 贯通到 ModelRunner / QwenModel / DecoderLayer

**Files:**
- Modify: `mytrue_vllm/include/runtime/model_runner.h`
- Modify: `mytrue_vllm/src/runtime/model_runner.cpp`
- Modify: `mytrue_vllm/include/model/qwen_model.h`
- Modify: `mytrue_vllm/src/model/qwen_model.cpp`
- Modify: `mytrue_vllm/include/model/decoder_layer.h`
- Modify: `mytrue_vllm/src/model/decoder_layer.cpp`
- Test: `mytrue_vllm/tests/cpp/test_model_runner_prefill_chunk_stream.cpp`

- [ ] **Step 1: 先写失败的 ModelRunner 贯通测试**

在 `mytrue_vllm/tests/cpp/test_model_runner_prefill_chunk_stream.cpp` 增加一个 `packed_auto_runner`，并补下面这组断言：

```cpp
    mytrue_vllm::ModelRunner packed_auto_runner;
    packed_auto_runner.Load("mytrue_vllm/tests/fixtures/toy_qwen");
    packed_auto_runner.Prepare(prepared_max_seq_len, mytrue_vllm::KVCacheBackendType::kPaged);
    packed_auto_runner.SetPackedPrefillExecutionMode(
        mytrue_vllm::PackedPrefillExecutionMode::kGroupCudaBaseline);
    packed_auto_runner.SetPackedPrefillCudaKernelMode(
        mytrue_vllm::PackedPrefillCudaKernelMode::kAuto);

    const std::int32_t packed_auto_first_sequence_id = packed_auto_runner.CreateSequence();
    const std::int32_t packed_auto_second_sequence_id = packed_auto_runner.CreateSequence();

    static_cast<void>(packed_auto_runner.RunPrefillChunk(
        first_prompt_token_ids,
        0,
        2,
        packed_auto_first_sequence_id));
    static_cast<void>(packed_auto_runner.RunPrefillChunk(
        second_prompt_token_ids,
        0,
        1,
        packed_auto_second_sequence_id));

    mytrue_vllm::PackedPrefillGroupExecutionInput packed_auto_group_input =
        packed_group_input;
    packed_auto_group_input.segments[0].sequence_id = packed_auto_first_sequence_id;
    packed_auto_group_input.segments[1].sequence_id = packed_auto_second_sequence_id;

    const mytrue_vllm::PackedPrefillGroupExecutionOutput packed_auto_group_output =
        packed_auto_runner.RunPackedPrefillGroup(packed_auto_group_input);

    if (packed_cuda_group_output.device_transfer.packed_attention_cuda_kernel_variant !=
        mytrue_vllm::PackedPrefillCudaKernelVariant::kBaseline) {
      throw std::runtime_error(
          "default cuda packed prefill should report the baseline kernel variant");
    }
    if (!packed_cuda_group_output.device_transfer
             .packed_attention_cuda_kernel_fallback_reason.empty()) {
      throw std::runtime_error(
          "default cuda packed prefill baseline path should not carry a fallback reason");
    }
    if (packed_auto_group_output.device_transfer.packed_attention_cuda_kernel_variant !=
        mytrue_vllm::PackedPrefillCudaKernelVariant::kSpecialized) {
      throw std::runtime_error(
          "auto cuda packed prefill should report the specialized kernel variant on supported shapes");
    }
    if (!packed_auto_group_output.device_transfer
             .packed_attention_cuda_kernel_fallback_reason.empty()) {
      throw std::runtime_error(
          "auto specialized path should not carry a fallback reason");
    }
```

并在清理阶段追加：

```cpp
    packed_auto_runner.ReleaseSequence(packed_auto_first_sequence_id);
    packed_auto_runner.ReleaseSequence(packed_auto_second_sequence_id);
```

- [ ] **Step 2: 运行测试，确认它因为上层还没有 kernel mode/telemetry 而失败**

Run:

```powershell
uv tool run --from cmake cmake --build mytrue_vllm/build --config Release --target test_model_runner_prefill_chunk_stream
```

Expected:

- 编译失败，提示 `SetPackedPrefillCudaKernelMode(...)`、`packed_attention_cuda_kernel_variant` 或 `packed_attention_cuda_kernel_fallback_reason` 尚未定义。

- [ ] **Step 3: 在 `ModelRunner -> QwenModel -> DecoderLayer` 上贯通 kernel mode 与 launch stats**

先在 `mytrue_vllm/include/runtime/model_runner.h` 增补字段和 setter：

```cpp
struct PackedPrefillDeviceTransferStats {
  bool device_path_enabled = false;
  bool kv_cache_device_mirror_used = false;
  std::size_t h2d_bytes = 0;
  std::size_t d2h_bytes = 0;
  bool bytes_are_lower_bounds = false;
  PackedPrefillCudaKernelVariant packed_attention_cuda_kernel_variant =
      PackedPrefillCudaKernelVariant::kNotApplicable;
  std::string packed_attention_cuda_kernel_fallback_reason;
};

class ModelRunner {
 public:
  PackedPrefillGroupExecutionOutput RunPackedPrefillGroup(
      const PackedPrefillGroupExecutionInput& group_input,
      cudaStream_t compute_stream);
  PackedPrefillGroupExecutionOutput RunPackedPrefillGroup(
      const PackedPrefillGroupExecutionInput& group_input);
  void SetPackedPrefillExecutionMode(PackedPrefillExecutionMode mode);
  void SetPackedPrefillCudaKernelMode(PackedPrefillCudaKernelMode mode) {
    packed_prefill_cuda_kernel_mode_ = mode;
  }
  PackedPrefillCudaKernelMode packed_prefill_cuda_kernel_mode() const {
    return packed_prefill_cuda_kernel_mode_;
  }
 private:
  PackedPrefillExecutionMode packed_prefill_execution_mode_ =
      PackedPrefillExecutionMode::kGroupPrefillMath;
  PackedPrefillCudaKernelMode packed_prefill_cuda_kernel_mode_ =
      PackedPrefillCudaKernelMode::kBaseline;
  FullPrefillExecutionTrace last_full_prefill_trace_;
};
```

再把 mode 沿 `QwenModel` 和 `DecoderLayer` 向下传：

```cpp
std::vector<ModelStepOutput> ForwardPackedPrefillGroupArgmaxDevice(
    const std::vector<PackedPrefillSegmentForwardInput>& segments,
    const std::vector<std::int32_t>& packed_token_ids,
    const std::vector<std::int32_t>& packed_token_positions,
    PagedKVCache& kv_cache,
    PackedPrefillCudaKernelMode cuda_kernel_mode,
    PackedPrefillDeviceTransferStats* device_transfer,
    cudaStream_t compute_stream);
```

```cpp
void ForwardPrefillPagedPackedGroupDevice(
    float* hidden_states_device,
    const std::vector<std::int32_t>& positions,
    const std::vector<TokenBlockLocation>& token_locations,
    const PackedPrefillAttentionMetadata& attention_metadata,
    PagedKVCache& kv_cache,
    std::int32_t layer_idx,
    GemmRunner& gemm,
    WorkspaceManager& input_workspace,
    WorkspaceManager& output_workspace,
    PackedPrefillCudaKernelMode cuda_kernel_mode,
    PackedPrefillAttentionLaunchStats* launch_stats,
    cudaStream_t compute_stream) const;
```

在 `mytrue_vllm/src/model/decoder_layer.cpp` 中，把 packed attention call 改为：

```cpp
  PackedPrefillAttentionLaunchOptions launch_options;
  launch_options.cuda_kernel_mode = cuda_kernel_mode;
  PackedPrefillAttentionLaunchStats local_launch_stats;

  LaunchPagedAttentionPackedPrefill(
      MakeCudaTensor(
          static_cast<const float*>(q.data()),
          {seq_len, num_attention_heads, head_dim}),
      kv_cache.LayerKeyDeviceTensor(layer_idx),
      kv_cache.LayerValueDeviceTensor(layer_idx),
      attention_metadata,
      launch_options,
      &local_launch_stats,
      MakeCudaTensor(
          static_cast<float*>(attn_context.data()),
          {seq_len, num_attention_heads, head_dim}));

  if (launch_stats != nullptr) {
    *launch_stats = local_launch_stats;
  }
```

在 `mytrue_vllm/src/model/qwen_model.cpp` 中聚合 per-layer stats：

```cpp
  PackedPrefillCudaKernelVariant aggregated_variant =
      PackedPrefillCudaKernelVariant::kNotApplicable;
  std::string aggregated_reason;

  for (std::size_t layer_idx = 0; layer_idx < layers_.size(); ++layer_idx) {
    PackedPrefillAttentionLaunchStats layer_launch_stats;
    layers_[layer_idx].ForwardPrefillPagedPackedGroupDevice(
        static_cast<float*>(hidden_states_device.data()),
        positions,
        token_locations,
        attention_metadata.view(),
        paged_cache,
        static_cast<std::int32_t>(layer_idx),
        gemm_,
        input_workspace_,
        output_workspace_,
        cuda_kernel_mode,
        &layer_launch_stats,
        device_stream);

    if (layer_launch_stats.cuda_kernel_variant ==
        PackedPrefillCudaKernelVariant::kBaselineFallback) {
      aggregated_variant = PackedPrefillCudaKernelVariant::kBaselineFallback;
      if (aggregated_reason.empty()) {
        aggregated_reason = layer_launch_stats.fallback_reason;
      }
    } else if (layer_launch_stats.cuda_kernel_variant ==
               PackedPrefillCudaKernelVariant::kSpecialized &&
               aggregated_variant != PackedPrefillCudaKernelVariant::kBaselineFallback) {
      aggregated_variant = PackedPrefillCudaKernelVariant::kSpecialized;
    } else if (aggregated_variant == PackedPrefillCudaKernelVariant::kNotApplicable) {
      aggregated_variant = layer_launch_stats.cuda_kernel_variant;
    }
  }

  if (device_transfer != nullptr) {
    device_transfer->packed_attention_cuda_kernel_variant = aggregated_variant;
    device_transfer->packed_attention_cuda_kernel_fallback_reason = aggregated_reason;
  }
```

最后在 `mytrue_vllm/src/runtime/model_runner.cpp` 中调用：

```cpp
      model_outputs = model_.ForwardPackedPrefillGroupArgmaxDevice(
          model_segments,
          group_input.token_ids,
          group_input.token_positions,
          *paged_cache,
          packed_prefill_cuda_kernel_mode_,
          &group_output.device_transfer,
          compute_stream);
```

- [ ] **Step 4: 重新运行 focused ModelRunner test**

Run:

```powershell
uv tool run --from cmake cmake --build mytrue_vllm/build --config Release --target test_model_runner_prefill_chunk_stream
uv tool run --from cmake ctest --test-dir mytrue_vllm/build -V -C Release -R "model_runner_prefill_chunk_stream"
```

Expected:

- `test_model_runner_prefill_chunk_stream` 通过
- 默认 `cuda` 路径报告 `baseline`
- 显式 `auto` 在 toy packed path 上报告 `specialized`

- [ ] **Step 5: 记录 Task 3 检查点**

Run:

```powershell
Add-Content mytrue_vllm/tmp_phase10a_execution_checkpoints.log "Task 3 complete: ModelRunner/Qwen/Decoder kernel-mode threading tests passed on $(Get-Date -Format o)"
```

Expected:

- 检查点日志新增 Task 3 记录。

### Task 4: 贯通 GPUWorker / LLMEngine / CLI / JSON / Benchmark

**Files:**
- Modify: `mytrue_vllm/include/runtime/gpu_worker.h`
- Modify: `mytrue_vllm/src/runtime/gpu_worker.cpp`
- Modify: `mytrue_vllm/include/engine/llm_engine.h`
- Modify: `mytrue_vllm/src/engine/llm_engine.cpp`
- Modify: `mytrue_vllm/src/main.cpp`
- Modify: `mytrue_vllm/scripts/benchmark_packed_prefill.py`
- Test: `mytrue_vllm/tests/cpp/test_llm_engine_batch.cpp`
- Test: `mytrue_vllm/tests/python/test_packed_prefill_trace_integration.py`
- Test: `mytrue_vllm/tests/python/test_packed_prefill_cuda_path_integration.py`

- [ ] **Step 1: 先写失败的 batch trace 与 Python integration 回归**

在 `mytrue_vllm/tests/cpp/test_llm_engine_batch.cpp` 的 cuda 断言段后面追加：

```cpp
      if (cuda_result.iterations[0].packed_prefill_cuda_kernel_variant != "baseline") {
        throw std::runtime_error(
            "cuda batch trace should expose the baseline packed attention kernel variant by default");
      }
      if (!cuda_result.iterations[0].packed_prefill_cuda_kernel_fallback_reason.empty()) {
        throw std::runtime_error(
            "default cuda batch trace should not expose a packed attention fallback reason");
      }
```

在 `mytrue_vllm/tests/python/test_packed_prefill_trace_integration.py` 追加字段存在性断言：

```python
    assert all(
        "packed_prefill_cuda_kernel_variant" in iteration
        for iteration in actual["iterations"]
    )
    assert all(
        "packed_prefill_cuda_kernel_fallback_reason" in iteration
        for iteration in actual["iterations"]
    )
```

在 `mytrue_vllm/tests/python/test_packed_prefill_cuda_path_integration.py` 中把默认 cuda 用例补成：

```python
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
            "--packed-prefill-cuda-kernel-mode",
            "baseline",
            "--dump-steps-json",
            str(actual_json),
        ],
        check=True,
    )
```

并追加：

```python
    assert target_iteration["packed_prefill_cuda_kernel_variant"] == "baseline"
    assert target_iteration["packed_prefill_cuda_kernel_fallback_reason"] == ""
```

再增加一个 auto 命中 specialized 的 integration：

```python
@pytest.mark.integration
def test_packed_prefill_cuda_auto_mode_reports_specialized(tmp_path: Path) -> None:
    model_dir = os.environ.get("MYTRUE_VLLM_MODEL_DIR")
    if not model_dir and DEFAULT_MODEL_DIR.exists():
        model_dir = str(DEFAULT_MODEL_DIR)
    if not model_dir:
        pytest.skip("MYTRUE_VLLM_MODEL_DIR not set")

    requests_json = tmp_path / "requests_auto.json"
    actual_json = tmp_path / "actual_auto.json"
    requests_json.write_text(
        json.dumps(
            {
                "requests": [
                    {"request_id": "short", "token_ids": [1, 2, 3, 4], "max_new_tokens": 2},
                    {"request_id": "long", "token_ids": [1] * 12, "max_new_tokens": 2},
                ]
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    bin_path = os.environ.get("MYTRUE_VLLM_BIN", "mytrue_vllm/build/Release/qwen_infer.exe")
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
            "--packed-prefill-cuda-kernel-mode",
            "auto",
            "--dump-steps-json",
            str(actual_json),
        ],
        check=True,
    )

    actual = json.loads(actual_json.read_text(encoding="utf-8"))
    target_iteration = next(
        iteration
        for iteration in actual["iterations"]
        if iteration["packed_prefill_execution_used"] is True
    )

    assert target_iteration["packed_prefill_execution_backend"] == "group_cuda_baseline"
    assert target_iteration["packed_prefill_cuda_kernel_variant"] == "specialized"
    assert target_iteration["packed_prefill_cuda_kernel_fallback_reason"] == ""
```

- [ ] **Step 2: 运行这些测试，确认它们先失败**

Run:

```powershell
uv tool run --from cmake cmake --build mytrue_vllm/build --config Release --target test_llm_engine_batch
$env:UV_OFFLINE='1'
$env:MYTRUE_VLLM_HF_REFERENCE_DEVICE='cpu'
uv run --python 3.12 --no-project --with pytest pytest mytrue_vllm/tests/python/test_packed_prefill_trace_integration.py -v -m integration
uv run --python 3.12 --no-project --with pytest pytest mytrue_vllm/tests/python/test_packed_prefill_cuda_path_integration.py -v -m integration
```

Expected:

- C++ 或 Python 测试失败
- 失败原因是 CLI 参数、JSON 字段、batch trace 字段或 benchmark 输出还没有接入

- [ ] **Step 3: 实现 runtime / CLI / JSON / benchmark 贯通**

在 `mytrue_vllm/include/runtime/gpu_worker.h` 和 `mytrue_vllm/include/engine/llm_engine.h` 增加字段：

```cpp
struct IterationExecutionResult {
  BatchKind batch_kind = BatchKind::kEmpty;
  MetadataTransferStats metadata_transfer;
  bool used_packed_prefill_execution = false;
  std::int32_t packed_prefill_group_execution_count = 0;
  PackedPrefillExecutionMode packed_prefill_execution_mode =
      PackedPrefillExecutionMode::kGroupPrefillMath;
  bool packed_prefill_device_path_enabled = false;
  bool kv_cache_device_mirror_used = false;
  std::size_t device_bytes_h2d = 0;
  std::size_t device_bytes_d2h = 0;
  bool device_transfer_bytes_are_lower_bounds = false;
  PackedPrefillCudaKernelVariant packed_prefill_cuda_kernel_variant =
      PackedPrefillCudaKernelVariant::kNotApplicable;
  std::string packed_prefill_cuda_kernel_fallback_reason;
  std::vector<DecodeExecutionOutput> decode_results;
  std::vector<PrefillExecutionOutput> prefill_results;
};

struct GenerationConfig {
  std::int32_t max_new_tokens = 0;
  std::int32_t eos_token_id = -1;
  std::int32_t prefill_chunk_tokens = 0;
  KVCacheBackendType kv_cache_backend_type = KVCacheBackendType::kPaged;
  PackedPrefillExecutionMode packed_prefill_execution_mode =
      PackedPrefillExecutionMode::kGroupPrefillMath;
  PackedPrefillCudaKernelMode packed_prefill_cuda_kernel_mode =
      PackedPrefillCudaKernelMode::kBaseline;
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
  bool packed_prefill_device_path_enabled = false;
  bool kv_cache_device_mirror_used = false;
  std::size_t device_bytes_h2d = 0;
  std::size_t device_bytes_d2h = 0;
  bool device_transfer_bytes_are_lower_bounds = false;
  std::string packed_prefill_cuda_kernel_variant;
  std::string packed_prefill_cuda_kernel_fallback_reason;
  std::int32_t packed_prefill_token_count = 0;
  std::vector<PackedPrefillGroupTrace> packed_prefill_groups;
  std::int32_t total_token_count = 0;
};
```

在 `mytrue_vllm/src/runtime/gpu_worker.cpp` 中贯通 mode 与 result：

```cpp
void GPUWorker::SetPackedPrefillCudaKernelMode(PackedPrefillCudaKernelMode mode) {
  model_runner_.SetPackedPrefillCudaKernelMode(mode);
}
```

```cpp
    result.packed_prefill_cuda_kernel_variant =
        group_output.device_transfer.packed_attention_cuda_kernel_variant;
    if (result.packed_prefill_cuda_kernel_fallback_reason.empty()) {
      result.packed_prefill_cuda_kernel_fallback_reason =
          group_output.device_transfer.packed_attention_cuda_kernel_fallback_reason;
    }
```

在 `mytrue_vllm/src/engine/llm_engine.cpp` 中写 trace：

```cpp
    iteration_trace.packed_prefill_cuda_kernel_variant =
        PackedPrefillCudaKernelVariantName(
            execution_result.packed_prefill_cuda_kernel_variant);
    iteration_trace.packed_prefill_cuda_kernel_fallback_reason =
        execution_result.packed_prefill_cuda_kernel_fallback_reason;
```

在 `mytrue_vllm/src/main.cpp` 中新增 parse 与 JSON 写出：

```cpp
mytrue_vllm::PackedPrefillCudaKernelMode ParsePackedPrefillCudaKernelMode(
    const std::string& value) {
  if (value == "baseline") {
    return mytrue_vllm::PackedPrefillCudaKernelMode::kBaseline;
  }
  if (value == "auto") {
    return mytrue_vllm::PackedPrefillCudaKernelMode::kAuto;
  }
  if (value == "specialized") {
    return mytrue_vllm::PackedPrefillCudaKernelMode::kSpecialized;
  }
  throw std::runtime_error("unsupported packed prefill cuda kernel mode: " + value);
}
```

```cpp
    mytrue_vllm::PackedPrefillCudaKernelMode packed_prefill_cuda_kernel_mode =
        mytrue_vllm::PackedPrefillCudaKernelMode::kBaseline;
```

```cpp
      } else if (arg == "--packed-prefill-cuda-kernel-mode") {
        packed_prefill_cuda_kernel_mode = ParsePackedPrefillCudaKernelMode(
            take_value("--packed-prefill-cuda-kernel-mode"));
```

```cpp
    cfg.packed_prefill_cuda_kernel_mode = packed_prefill_cuda_kernel_mode;
```

```cpp
    ofs << "      \"packed_prefill_cuda_kernel_variant\": \""
        << iteration.packed_prefill_cuda_kernel_variant << "\",\n";
    ofs << "      \"packed_prefill_cuda_kernel_fallback_reason\": \""
        << iteration.packed_prefill_cuda_kernel_fallback_reason << "\",\n";
```

并更新 usage：

```cpp
             "[--packed-prefill-execution-mode serial|group|cuda] "
             "[--packed-prefill-cuda-kernel-mode baseline|auto|specialized] "
```

最后在 `mytrue_vllm/scripts/benchmark_packed_prefill.py` 中新增参数与输出字段：

```python
    parser.add_argument(
        "--packed-prefill-cuda-kernel-mode",
        choices=("baseline", "auto", "specialized", "all"),
        default="baseline",
    )
```

```python
def _cuda_kernel_mode_list(mode: str, execution_mode: str) -> list[str]:
    if execution_mode != "cuda":
      return ["baseline"]
    if mode == "all":
      return ["baseline", "auto", "specialized"]
    return [mode]
```

```python
        "--packed-prefill-cuda-kernel-mode",
        packed_prefill_cuda_kernel_mode,
```

```python
        "requested_packed_prefill_cuda_kernel_mode": packed_prefill_cuda_kernel_mode,
        "packed_prefill_cuda_kernel_variant": (
            packed_iterations[0].get("packed_prefill_cuda_kernel_variant", "not_applicable")
            if packed_iterations
            else "not_applicable"
        ),
        "packed_prefill_cuda_kernel_fallback_reason": (
            packed_iterations[0].get("packed_prefill_cuda_kernel_fallback_reason", "")
            if packed_iterations
            else ""
        ),
```

在 `main()` 中把 run 维度改成：

```python
        runs = []
        for mode in _mode_list(args.packed_prefill_execution_mode):
            for cuda_kernel_mode in _cuda_kernel_mode_list(
                args.packed_prefill_cuda_kernel_mode, mode
            ):
                runs.append(
                    _run_single_benchmark(
                        model_dir=args.model_dir,
                        requests_json=normalized_requests_json,
                        output_json=output_json,
                        qwen_infer_bin=args.qwen_infer_bin,
                        max_running_requests=args.max_running_requests,
                        max_batch_tokens=args.max_batch_tokens,
                        prefill_chunk_tokens=args.prefill_chunk_tokens,
                        kv_cache_backend=args.kv_cache_backend,
                        packed_prefill_execution_mode=mode,
                        packed_prefill_cuda_kernel_mode=cuda_kernel_mode,
                    )
                )
```

- [ ] **Step 4: 运行 focused C++ / Python 测试并做一次 benchmark smoke**

Run:

```powershell
uv tool run --from cmake cmake --build mytrue_vllm/build --config Release --target test_llm_engine_batch
uv tool run --from cmake ctest --test-dir mytrue_vllm/build -V -C Release -R "llm_engine_batch"
$env:UV_OFFLINE='1'
$env:MYTRUE_VLLM_HF_REFERENCE_DEVICE='cpu'
uv run --python 3.12 --no-project --with pytest pytest mytrue_vllm/tests/python/test_packed_prefill_trace_integration.py -v -m integration
uv run --python 3.12 --no-project --with pytest pytest mytrue_vllm/tests/python/test_packed_prefill_cuda_path_integration.py -v -m integration
uv run --python 3.12 --no-project python mytrue_vllm/scripts/benchmark_packed_prefill.py --model-dir mytrue_vllm/models/Qwen2.5-0.5B-Instruct --requests-json mytrue_vllm/tests/fixtures/requests/mixed_short_long.json --output-json mytrue_vllm/tmp_phase10a_benchmark_smoke.json --packed-prefill-execution-mode cuda --packed-prefill-cuda-kernel-mode all
```

Expected:

- `test_llm_engine_batch` 通过
- 两个 Python integration 通过
- `mytrue_vllm/tmp_phase10a_benchmark_smoke.json` 生成成功，并同时包含 `baseline`、`auto`、`specialized` 三个 cuda run

- [ ] **Step 5: 记录 Task 4 检查点**

Run:

```powershell
Add-Content mytrue_vllm/tmp_phase10a_execution_checkpoints.log "Task 4 complete: runtime/CLI/JSON/benchmark kernel-mode plumbing passed on $(Get-Date -Format o)"
```

Expected:

- 检查点日志新增 Task 4 记录。

### Task 5: 完成 Phase 10A 文档收口与完整验证矩阵

**Files:**
- Modify: `mytrue_vllm/README.md`
- Modify: `mytrue_vllm/docs/README.md`
- Create: `mytrue_vllm/docs/阶段十/summaries/2026-05-07-phase10a-summary.zh-CN.md`

- [ ] **Step 1: 先跑完整 focused 验证矩阵**

Run:

```powershell
uv tool run --from cmake cmake --build mytrue_vllm/build --config Release --target test_paged_attention test_model_runner_prefill_chunk_stream test_gpu_worker test_llm_engine_batch
uv tool run --from cmake ctest --test-dir mytrue_vllm/build -V -C Release -R "paged_attention|model_runner_prefill_chunk_stream|test_gpu_worker|llm_engine_batch"
$env:UV_OFFLINE='1'
$env:MYTRUE_VLLM_HF_REFERENCE_DEVICE='cpu'
uv run --python 3.12 --no-project --with pytest pytest mytrue_vllm/tests/python/test_packed_prefill_trace_integration.py -v -m integration
uv run --python 3.12 --no-project --with pytest pytest mytrue_vllm/tests/python/test_packed_prefill_cuda_path_integration.py -v -m integration
uv run --python 3.12 --no-project --with pytest pytest mytrue_vllm/tests/python/test_continuous_batching_mixed_requests.py -v -m integration
```

Expected:

- 所有 C++ focused tests 通过
- 所有 Python focused integration 通过

- [ ] **Step 2: 产出 Phase 10A benchmark artifact**

Run:

```powershell
$env:UV_OFFLINE='1'
uv run --python 3.12 --no-project python mytrue_vllm/scripts/benchmark_packed_prefill.py --model-dir mytrue_vllm/models/Qwen2.5-0.5B-Instruct --requests-json mytrue_vllm/tests/fixtures/requests/mixed_short_long.json --output-json mytrue_vllm/tmp_phase10a_benchmark.json --packed-prefill-execution-mode cuda --packed-prefill-cuda-kernel-mode all
```

Expected:

- 生成 `mytrue_vllm/tmp_phase10a_benchmark.json`
- 结果至少包含三条 cuda run：
  - `requested_packed_prefill_cuda_kernel_mode=baseline`
  - `requested_packed_prefill_cuda_kernel_mode=auto`
  - `requested_packed_prefill_cuda_kernel_mode=specialized`

- [ ] **Step 3: 更新 README 与 docs 索引**

在 `mytrue_vllm/README.md` 的 runtime snapshot / batch output / benchmark helper 段落追加：

```md
- `group_cuda_baseline` now supports `baseline|auto|specialized` packed attention kernel modes for Phase 10A kernel specialization regression
- batch trace now exposes `packed_prefill_cuda_kernel_variant` and `packed_prefill_cuda_kernel_fallback_reason`
```

并在 CLI 示例中增加：

```powershell
mytrue_vllm/build/Release/qwen_infer.exe --model-dir E:\VLLM_program\vllm\vllm-main\mytrue_vllm\models\Qwen2.5-0.5B-Instruct --requests-json mytrue_vllm/tmp_requests.json --kv-cache-backend paged --max-running-requests 2 --max-batch-tokens 16 --prefill-chunk-tokens 8 --packed-prefill-execution-mode cuda --packed-prefill-cuda-kernel-mode auto --dump-steps-json mytrue_vllm/tmp_batch_cuda_auto.json
```

在 `mytrue_vllm/docs/README.md` 增加计划入口：

```md
- [阶段十计划（10A）](./阶段十/plans/2026-05-07-phase10a-packed-paged-attention-specialized-kernel-plan.zh-CN.md)
```

- [ ] **Step 4: 写 Phase 10A 总结文档**

创建 `mytrue_vllm/docs/阶段十/summaries/2026-05-07-phase10a-summary.zh-CN.md`，内容使用下面模板：

```md
# Phase 10A 总结

日期：2026-05-07

## 本阶段完成内容

- `group_cuda_baseline` 现已支持 `baseline|auto|specialized` packed attention kernel mode
- `LaunchPagedAttentionPackedPrefill(...)` 新增 specialized CUDA kernel 与 fail-closed dispatch
- `BatchIterationTrace` / JSON / benchmark 新增：
  - `packed_prefill_cuda_kernel_variant`
  - `packed_prefill_cuda_kernel_fallback_reason`

## 验证矩阵

- C++:
  - `paged_attention`
  - `model_runner_prefill_chunk_stream`
  - `test_gpu_worker`
  - `llm_engine_batch`
- Python:
  - `test_packed_prefill_trace_integration.py`
  - `test_packed_prefill_cuda_path_integration.py`
  - `test_continuous_batching_mixed_requests.py`

## Benchmark Artifact

- `mytrue_vllm/tmp_phase10a_benchmark.json`

## 阶段边界

- 本阶段完成的是 packed paged attention specialized kernel
- 本阶段仍未完成整层 fused、全链路 FP16、Llama、CUDA Graph、quantization、multi-GPU
```

- [ ] **Step 5: 记录 Task 5 检查点**

Run:

```powershell
Add-Content mytrue_vllm/tmp_phase10a_execution_checkpoints.log "Task 5 complete: docs + summary + full verification matrix finished on $(Get-Date -Format o)"
```

Expected:

- 检查点日志新增 Task 5 记录。

## Verification Commands

完整执行本计划时，至少应保留以下命令输出：

```powershell
uv tool run --from cmake cmake --build mytrue_vllm/build --config Release --target test_paged_attention test_model_runner_prefill_chunk_stream test_gpu_worker test_llm_engine_batch
uv tool run --from cmake ctest --test-dir mytrue_vllm/build -V -C Release -R "paged_attention|model_runner_prefill_chunk_stream|test_gpu_worker|llm_engine_batch"
$env:UV_OFFLINE='1'
$env:MYTRUE_VLLM_HF_REFERENCE_DEVICE='cpu'
uv run --python 3.12 --no-project --with pytest pytest mytrue_vllm/tests/python/test_packed_prefill_trace_integration.py -v -m integration
uv run --python 3.12 --no-project --with pytest pytest mytrue_vllm/tests/python/test_packed_prefill_cuda_path_integration.py -v -m integration
uv run --python 3.12 --no-project --with pytest pytest mytrue_vllm/tests/python/test_continuous_batching_mixed_requests.py -v -m integration
uv run --python 3.12 --no-project python mytrue_vllm/scripts/benchmark_packed_prefill.py --model-dir mytrue_vllm/models/Qwen2.5-0.5B-Instruct --requests-json mytrue_vllm/tests/fixtures/requests/mixed_short_long.json --output-json mytrue_vllm/tmp_phase10a_benchmark.json --packed-prefill-execution-mode cuda --packed-prefill-cuda-kernel-mode all
```
