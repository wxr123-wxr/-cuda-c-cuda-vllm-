# Phase 9A Device-Backed Packed Prefill Performance Deepening Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 为 `packed-prefill group` 增加一条真实可回归的 `group_cuda_baseline` 执行路径，让大张量主链尽量留在 GPU 上，同时保留现有 `serial_chunk_reuse` 与 `group_prefill_math` 作为 correctness baseline。

**Architecture:** 先在 `PagedKVCache` 内部引入 device mirror，保证 paged KV 在不破坏现有 host 语义的前提下可被 CUDA 路径读取。随后补齐 `EmbeddingGather / RMSNorm / RoPE / pointwise / Packed Paged Attention` 的 device 分支，并把 `QwenModel -> DecoderLayer -> ModelRunner` 的 packed group 前向切到 device-backed 主链。最后再把新的 `group_cuda_baseline` 通过 `GPUWorker / LLMEngine / CLI / benchmark / trace / docs` 暴露出去，并完成三路径 A/B/C 回归。

**Tech Stack:** `C++17`, `CUDA Runtime`, `cuBLAS`, existing `DeviceBuffer`, `WorkspaceManager`, `PagedKVCache`, `QwenModel`, `DecoderLayer`, `ModelRunner`, `GPUWorker`, `LLMEngine`, `ctest`, `uv`, `pytest`, PowerShell

---

> 约束说明 1：本阶段只做 `device-backed baseline`，不把最终版 fused kernel、CUDA Graph、multi-GPU、量化、Llama 全量兼容混入当前计划。  
> 约束说明 2：默认 packed-prefill 执行模式在本阶段结束前仍保持 `group_prefill_math`，`group_cuda_baseline` 先作为显式可选路径做回归与 benchmark。  
> 约束说明 3：现有 scheduler / batch planning contract 不重写；`src/engine/scheduler.cpp`、`src/runtime/batch_execution_context.cpp`、`src/runtime/execution_metadata_arena.cpp` 只读不改。  
> 约束说明 4：所有 Python 命令继续走 `uv`；Windows 下不要并行 build 同一个 `mytrue_vllm/build` 目录里的多个 target。  
> 约束说明 5：当前目录若不存在 `.git`，所有 commit 步骤统一按“若存在 `.git` 则提交，否则跳过”执行。  

## File Map

### Modify

- `mytrue_vllm/CMakeLists.txt`
  - 把 `src/runtime/device_buffer.cpp` 链接到所有使用 `src/memory/paged_kv_cache.cpp` 且即将依赖 device mirror 的 target。
  - 把新的 `src/kernels/elementwise.cu` 加到 `qwen_infer`、`test_kernel_primitives`、`test_model_runner_prefill_chunk_stream`、`test_gpu_worker`、`test_llm_engine_batch` 等 target。
- `mytrue_vllm/include/runtime/model_runner.h`
  - 新增 `PackedPrefillExecutionMode::kGroupCudaBaseline`。
  - 为 packed-prefill group 输出补充 device-path 统计字段。
- `mytrue_vllm/src/runtime/model_runner.cpp`
  - 在 `RunPackedPrefillGroup(...)` 中接入 `group_cuda_baseline`。
  - 维护 packed-prefill device-path 统计信息。
- `mytrue_vllm/include/runtime/gpu_worker.h`
  - 在 iteration 结果结构中暴露 `packed_prefill_device_path_enabled`、`kv_cache_device_mirror_used`、`device_bytes_h2d`、`device_bytes_d2h`。
- `mytrue_vllm/src/runtime/gpu_worker.cpp`
  - 从 `ModelRunner` 接收 packed-prefill device-path 统计并写入 iteration 结果。
- `mytrue_vllm/include/engine/llm_engine.h`
  - `GenerationConfig` 增加 `group_cuda_baseline` 支持。
  - `BatchIterationTrace` 增加 device-path 观测字段。
- `mytrue_vllm/src/engine/llm_engine.cpp`
  - 透传 packed-prefill 新模式与新的 trace 字段。
- `mytrue_vllm/src/main.cpp`
  - 解析 `--packed-prefill-execution-mode cuda`。
  - 将新的 trace 字段写入 JSON。
- `mytrue_vllm/include/memory/paged_kv_cache.h`
  - 增加 paged KV device mirror 能力、dirty 标记、device tensor 视图、device 写入入口。
- `mytrue_vllm/src/memory/paged_kv_cache.cpp`
  - 实现 `EnableDeviceMirror()`、`WriteTokenDevice(...)`、host/device 同步逻辑。
- `mytrue_vllm/include/kernels/launchers.h`
  - 为 `EmbeddingGather / RMSNorm / RoPE / Packed Paged Attention` 补齐 device 分支约定。
  - 声明新的 pointwise kernel：`LaunchAddBias(...)`、`LaunchResidualAdd(...)`、`LaunchSiluMul(...)`。
- `mytrue_vllm/src/kernels/embedding.cu`
  - 增加 `output.device == DeviceType::kCUDA` 路径。
- `mytrue_vllm/src/kernels/rmsnorm.cu`
  - 增加 CUDA RMSNorm 路径。
- `mytrue_vllm/src/kernels/rope.cu`
  - 增加 CUDA RoPE 路径，允许 `positions` 仍由 host pointer 输入并在 launcher 内部做小规模 staging。
- `mytrue_vllm/src/kernels/paged_attention.cu`
  - 为 `LaunchPagedAttentionPackedPrefill(...)` 增加 CUDA 路径。
  - 在 launcher 内部 stage packed metadata 到 device。
- `mytrue_vllm/include/model/decoder_layer.h`
  - 为 `DeviceLinear` 增加 `bias_device`，并增加 packed group device 主链入口。
- `mytrue_vllm/src/model/decoder_layer.cpp`
  - 实现 packed group device 主链。
  - 新增 `RunLinearDevice(...)` 与 device pointwise 调用。
- `mytrue_vllm/include/model/qwen_model.h`
  - 增加 packed group device 前向 helper。
- `mytrue_vllm/src/model/qwen_model.cpp`
  - 在 device 路径下做 packed embedding、逐层前向，并只把 segment 最后 token hidden 拉回 host。
- `mytrue_vllm/tests/cpp/test_paged_kv_cache.cpp`
  - 增加 device mirror round-trip 回归。
- `mytrue_vllm/tests/cpp/test_kernel_primitives.cpp`
  - 增加 `EmbeddingGather / RMSNorm / RoPE / AddBias / ResidualAdd / SiluMul` 的 CPU/CUDA 一致性回归。
- `mytrue_vllm/tests/cpp/test_paged_attention.cpp`
  - 增加 packed paged attention 的 CUDA/CPU 一致性回归。
- `mytrue_vllm/tests/cpp/test_model_runner_prefill_chunk_stream.cpp`
  - 验证 `group_prefill_math` 与 `group_cuda_baseline` 的 packed group 输出一致。
- `mytrue_vllm/tests/cpp/test_gpu_worker.cpp`
  - 验证 GPUWorker iteration trace 暴露 device-path 统计字段。
- `mytrue_vllm/tests/cpp/test_llm_engine_batch.cpp`
  - 验证 batch trace / JSON 暴露 `group_cuda_baseline` 与 device-path 观测字段。
- `mytrue_vllm/tests/python/test_packed_prefill_trace_integration.py`
  - 验证 `group_cuda_baseline` 下 batch JSON 含新的 packed/device trace 字段。
- `mytrue_vllm/tests/python/test_continuous_batching_mixed_requests.py`
  - 验证 `serial / group(host) / cuda` 三路径在 mixed workload 下生成结果一致。
- `mytrue_vllm/scripts/benchmark_packed_prefill.py`
  - 增加 `cuda` 模式与 device 字节统计输出。
- `mytrue_vllm/README.md`
  - 更新 Phase 9A 边界、命令、验证矩阵。
- `mytrue_vllm/docs/README.md`
  - 加入阶段九设计 / 计划 / 总结入口。

### Create

- `mytrue_vllm/include/runtime/tensor_view_utils.h`
  - 统一构造 `CPU / CUDA TensorView`，避免 `decoder_layer.cpp` 与 `qwen_model.cpp` 重复拼装。
- `mytrue_vllm/src/kernels/elementwise.cu`
  - 放置 `LaunchAddBias(...)`、`LaunchResidualAdd(...)` 与 `LaunchSiluMul(...)` 的 CPU/CUDA 实现。
- `mytrue_vllm/tests/python/test_packed_prefill_cuda_path_integration.py`
  - 新增 device-path 端到端回归，聚焦 `--packed-prefill-execution-mode cuda`。
- `mytrue_vllm/scripts/profile_phase9a_packed_prefill.ps1`
  - 生成 `serial / group / cuda` 三组 profiling 命令模板。
- `mytrue_vllm/docs/阶段九/summaries/2026-05-07-phase9a-summary.zh-CN.md`
  - 记录本阶段的完成边界、验证矩阵与非目标。

### Explicitly Do Not Modify

- `mytrue_vllm/src/engine/scheduler.cpp`
- `mytrue_vllm/src/runtime/batch_execution_context.cpp`
- `mytrue_vllm/src/runtime/execution_metadata_arena.cpp`
- `mytrue_vllm/src/model/weight_loader.cpp`

> 说明：Phase 9A 只在现有运行时与模型边界内把 packed-prefill 主链推进到 device-backed baseline，不改变现有调度 contract，也不引入新的模型格式。

## Task 1: Add Device Mirror Support to `PagedKVCache`

**Files:**
- Modify: `mytrue_vllm/CMakeLists.txt`
- Modify: `mytrue_vllm/include/memory/paged_kv_cache.h`
- Modify: `mytrue_vllm/src/memory/paged_kv_cache.cpp`
- Test: `mytrue_vllm/tests/cpp/test_paged_kv_cache.cpp`

- [ ] **Step 1: Write the failing device-mirror regression**

在 `mytrue_vllm/tests/cpp/test_paged_kv_cache.cpp` 新增两个回归块：

1. `EnableDeviceMirror()` 后，host `WriteToken(...)` 会同步更新 device mirror。
2. `WriteTokenDevice(...)` 写入 device mirror 后，调用 host 读取接口会自动看到同步结果。

至少加入下面这组断言：

```cpp
cache.EnableDeviceMirror();
if (!cache.device_mirror_enabled()) {
  throw std::runtime_error("paged kv cache should report device mirror enabled");
}

cache.WriteToken(0, location, key_token, value_token);
std::vector<float> key_back(key_token.size(), 0.0f);
MYTRUE_CUDA_CHECK(cudaMemcpy(
    key_back.data(),
    cache.LayerKeyDeviceTensor(0).data,
    key_back.size() * sizeof(float),
    cudaMemcpyDeviceToHost));
if (key_back[0] != key_token[0]) {
  throw std::runtime_error("host WriteToken should synchronize the device mirror");
}

cache.WriteTokenDevice(0, location, d_key.data(), d_value.data(), nullptr);
std::vector<float> dense_key;
std::vector<float> dense_value;
cache.MaterializeLayerDense(0, sequence_id, dense_key, dense_value);
if (dense_key[0] != device_authored_key[0]) {
  throw std::runtime_error("host materialization should see device-authored kv writes");
}
```

- [ ] **Step 2: Run the focused test and verify it fails**

Run:

```powershell
uv tool run --from cmake cmake --build mytrue_vllm/build --config Release --target test_paged_kv_cache
```

Expected:

- 编译失败，报错落在：
  - `EnableDeviceMirror` / `device_mirror_enabled` / `LayerKeyDeviceTensor` / `WriteTokenDevice` 尚未声明
  - 或 `PagedKVCache` 还没有 device mirror 字段

- [ ] **Step 3: Implement device mirror, dirty host sync, and target linkage**

先在 `mytrue_vllm/include/memory/paged_kv_cache.h` 增加 `DeviceBuffer` 依赖与接口：

```cpp
#include "runtime/device_buffer.h"
#include "runtime/tensor.h"

struct PagedLayerKVCache {
  std::vector<float> key_pool;
  std::vector<float> value_pool;
  DeviceBuffer key_pool_device;
  DeviceBuffer value_pool_device;
  mutable bool host_view_dirty = false;
};

class PagedKVCache : public KVCacheBackend {
 public:
  void EnableDeviceMirror();
  bool device_mirror_enabled() const;
  TensorView LayerKeyDeviceTensor(std::int32_t layer_idx);
  TensorView LayerValueDeviceTensor(std::int32_t layer_idx);
  void WriteTokenDevice(
      std::int32_t layer_idx,
      const TokenBlockLocation& location,
      const float* key_token_device,
      const float* value_token_device,
      cudaStream_t stream);
```

在 `mytrue_vllm/src/memory/paged_kv_cache.cpp` 实现三类逻辑：

1. mirror 初始化：

```cpp
void PagedKVCache::EnableDeviceMirror() {
  if (device_mirror_enabled_) {
    return;
  }
  const std::size_t bytes = ElementsPerLayerPool() * sizeof(float);
  for (auto& layer : layers_) {
    layer.key_pool_device.AllocateBytes(bytes);
    layer.value_pool_device.AllocateBytes(bytes);
    layer.key_pool_device.CopyFromHost(layer.key_pool.data(), bytes);
    layer.value_pool_device.CopyFromHost(layer.value_pool.data(), bytes);
    layer.host_view_dirty = false;
  }
  device_mirror_enabled_ = true;
}
```

2. host 写入时同步 device mirror：

```cpp
if (device_mirror_enabled_) {
  layer.key_pool_device.CopyFromHost(
      key_token.data() + src_offset,
      head_dim_ * sizeof(float));
  layer.value_pool_device.CopyFromHost(
      value_token.data() + src_offset,
      head_dim_ * sizeof(float));
}
```

3. device 写入时只写 device，host 视图标脏，host 读时自动同步：

```cpp
void PagedKVCache::WriteTokenDevice(
    std::int32_t layer_idx,
    const TokenBlockLocation& location,
    const float* key_token_device,
    const float* value_token_device,
    cudaStream_t stream) {
  auto& layer = Layer(layer_idx);
  if (!device_mirror_enabled_) {
    throw std::runtime_error("paged kv cache device mirror is not enabled");
  }
  for (std::int32_t kv_head_idx = 0; kv_head_idx < num_key_value_heads_; ++kv_head_idx) {
    const std::size_t src_offset = static_cast<std::size_t>(kv_head_idx) * head_dim_;
    const std::size_t dst_offset = PoolOffset(
        location.physical_block_idx, kv_head_idx, location.block_offset, 0);
    void* key_dst = static_cast<float*>(layer.key_pool_device.data()) + dst_offset;
    void* value_dst = static_cast<float*>(layer.value_pool_device.data()) + dst_offset;
    if (stream == nullptr) {
      MYTRUE_CUDA_CHECK(cudaMemcpy(
          key_dst,
          key_token_device + src_offset,
          head_dim_ * sizeof(float),
          cudaMemcpyDeviceToDevice));
      MYTRUE_CUDA_CHECK(cudaMemcpy(
          value_dst,
          value_token_device + src_offset,
          head_dim_ * sizeof(float),
          cudaMemcpyDeviceToDevice));
    } else {
      MYTRUE_CUDA_CHECK(cudaMemcpyAsync(
          key_dst,
          key_token_device + src_offset,
          head_dim_ * sizeof(float),
          cudaMemcpyDeviceToDevice,
          stream));
      MYTRUE_CUDA_CHECK(cudaMemcpyAsync(
          value_dst,
          value_token_device + src_offset,
          head_dim_ * sizeof(float),
          cudaMemcpyDeviceToDevice,
          stream));
    }
  }
  layer.host_view_dirty = true;
}
```

同步补一个私有 helper，并在 `Layer(...) const` 与 `MaterializeLayerDense(...)` 入口调用：

```cpp
void PagedKVCache::EnsureLayerHostSynchronized(std::int32_t layer_idx) const {
  auto& layer = const_cast<PagedLayerKVCache&>(layers_[static_cast<std::size_t>(layer_idx)]);
  if (!device_mirror_enabled_ || !layer.host_view_dirty) {
    return;
  }
  const std::size_t bytes = ElementsPerLayerPool() * sizeof(float);
  layer.key_pool_device.CopyToHost(layer.key_pool.data(), bytes);
  layer.value_pool_device.CopyToHost(layer.value_pool.data(), bytes);
  layer.host_view_dirty = false;
}
```

最后在 `mytrue_vllm/CMakeLists.txt` 把 `src/runtime/device_buffer.cpp` 链接到所有使用 `src/memory/paged_kv_cache.cpp` 且之前未显式链接该文件的 target，例如：

```cmake
add_executable(
  test_paged_kv_cache
  tests/cpp/test_paged_kv_cache.cpp
  src/memory/paged_kv_cache.cpp
  src/runtime/device_buffer.cpp)
target_link_libraries(test_paged_kv_cache PRIVATE mytrue_vllm_common CUDA::cudart)
```

同样处理：

- `test_shared_paged_kv_cache`
- `test_block_table_boundary`
- `test_batch_metadata`
- `test_predicted_decode_metadata`
- `test_batch_execution_context`

- [ ] **Step 4: Run the focused regression and verify it passes**

Run:

```powershell
uv tool run --from cmake ctest --test-dir mytrue_vllm/build -V -C Release -R "paged_kv_cache|shared_paged_kv_cache|block_table_boundary|batch_metadata|predicted_decode_metadata|test_batch_execution_context"
```

Expected:

- `paged_kv_cache` PASS
- `shared_paged_kv_cache` PASS
- `block_table_boundary` PASS
- `batch_metadata` PASS
- `predicted_decode_metadata` PASS
- `test_batch_execution_context` PASS

- [ ] **Step 5: Commit**

```powershell
if (Test-Path .git) {
  git add mytrue_vllm/CMakeLists.txt `
          mytrue_vllm/include/memory/paged_kv_cache.h `
          mytrue_vllm/src/memory/paged_kv_cache.cpp `
          mytrue_vllm/tests/cpp/test_paged_kv_cache.cpp
  git commit -m "feat: add paged kv cache device mirror foundation"
} else {
  Write-Host "Skip commit: .git not present"
}
```

## Task 2: Add Device-Capable Kernel Primitives and Pointwise Ops

**Files:**
- Modify: `mytrue_vllm/CMakeLists.txt`
- Modify: `mytrue_vllm/include/kernels/launchers.h`
- Modify: `mytrue_vllm/src/kernels/embedding.cu`
- Modify: `mytrue_vllm/src/kernels/rmsnorm.cu`
- Modify: `mytrue_vllm/src/kernels/rope.cu`
- Create: `mytrue_vllm/src/kernels/elementwise.cu`
- Test: `mytrue_vllm/tests/cpp/test_kernel_primitives.cpp`

- [ ] **Step 1: Write the failing CPU/CUDA primitive equivalence tests**

在 `mytrue_vllm/tests/cpp/test_kernel_primitives.cpp` 增加四组测试：

1. `LaunchEmbeddingGather(...)` 的 CPU / CUDA 输出一致
2. `LaunchRmsNorm(...)` 的 CPU / CUDA 输出一致
3. `LaunchRoPE(...)` 的 CPU / CUDA 输出一致
4. `LaunchAddBias(...)`、`LaunchResidualAdd(...)` 与 `LaunchSiluMul(...)` 的 CPU / CUDA 输出一致

至少加入下面这些断言：

```cpp
LaunchEmbeddingGather(cpu_table, token_ids.data(), token_ids.size(), cpu_out);
LaunchEmbeddingGather(cuda_table, token_ids.data(), token_ids.size(), cuda_out);
if (cuda_out_host != cpu_out_host) {
  throw std::runtime_error("device embedding gather should match cpu baseline");
}

LaunchRmsNorm(cpu_input, cpu_weight, 1e-5f, cpu_norm);
LaunchRmsNorm(cuda_input, cuda_weight, 1e-5f, cuda_norm);
if (cuda_norm_host != cpu_norm_host) {
  throw std::runtime_error("device rmsnorm should match cpu baseline");
}

LaunchAddBias(cuda_matrix, cuda_bias);
LaunchResidualAdd(cuda_target, cuda_update);
LaunchSiluMul(cuda_gate, cuda_up, cuda_activated);
if (cuda_activated_host != cpu_activated_host) {
  throw std::runtime_error("device silu-mul should match cpu baseline");
}
```

- [ ] **Step 2: Run the primitive target and verify it fails**

Run:

```powershell
uv tool run --from cmake cmake --build mytrue_vllm/build --config Release --target test_kernel_primitives
```

Expected:

- 编译失败，报错落在：
  - `LaunchAddBias` / `LaunchResidualAdd` / `LaunchSiluMul` 尚未声明
  - 或 `LaunchEmbeddingGather` / `LaunchRmsNorm` / `LaunchRoPE` 仍只支持 CPU tensor

- [ ] **Step 3: Implement the CUDA-capable primitive subset**

先在 `mytrue_vllm/include/kernels/launchers.h` 声明新的 pointwise kernel：

```cpp
void LaunchAddBias(TensorView matrix, const TensorView& bias);
void LaunchResidualAdd(TensorView target, const TensorView& update);
void LaunchSiluMul(const TensorView& gate, const TensorView& up, TensorView output);
```

创建 `mytrue_vllm/src/kernels/elementwise.cu`，同时支持 CPU / CUDA：

```cpp
void LaunchAddBias(TensorView matrix, const TensorView& bias) {
  const std::int32_t rows = static_cast<std::int32_t>(matrix.shape[0]);
  const std::int32_t cols = static_cast<std::int32_t>(matrix.shape[1]);
  if (matrix.device == DeviceType::kCPU) {
    auto* matrix_ptr = static_cast<float*>(matrix.data);
    const auto* bias_ptr = static_cast<const float*>(bias.data);
    for (std::int32_t row = 0; row < rows; ++row) {
      for (std::int32_t col = 0; col < cols; ++col) {
        matrix_ptr[static_cast<std::size_t>(row) * cols + col] += bias_ptr[col];
      }
    }
    return;
  }
  AddBiasKernel<<<rows, 256>>>(
      static_cast<float*>(matrix.data),
      static_cast<const float*>(bias.data),
      rows,
      cols);
  MYTRUE_CUDA_CHECK(cudaGetLastError());
}

void LaunchResidualAdd(TensorView target, const TensorView& update) {
  std::size_t numel = 1;
  for (std::int64_t dim : target.shape) {
    numel *= static_cast<std::size_t>(dim);
  }
  if (target.device == DeviceType::kCPU) {
    auto* target_ptr = static_cast<float*>(target.data);
    const auto* update_ptr = static_cast<const float*>(update.data);
    for (std::size_t idx = 0; idx < numel; ++idx) {
      target_ptr[idx] += update_ptr[idx];
    }
    return;
  }
  const dim3 block(256);
  const dim3 grid(static_cast<unsigned int>((numel + block.x - 1) / block.x));
  ResidualAddKernel<<<grid, block>>>(static_cast<float*>(target.data), static_cast<const float*>(update.data), numel);
  MYTRUE_CUDA_CHECK(cudaGetLastError());
}

void LaunchSiluMul(const TensorView& gate, const TensorView& up, TensorView output) {
  std::size_t numel = 1;
  for (std::int64_t dim : gate.shape) {
    numel *= static_cast<std::size_t>(dim);
  }
  if (gate.device == DeviceType::kCPU) {
    const auto* gate_ptr = static_cast<const float*>(gate.data);
    const auto* up_ptr = static_cast<const float*>(up.data);
    auto* output_ptr = static_cast<float*>(output.data);
    for (std::size_t idx = 0; idx < numel; ++idx) {
      const float x = gate_ptr[idx];
      output_ptr[idx] = (x / (1.0f + std::exp(-x))) * up_ptr[idx];
    }
    return;
  }
  const dim3 block(256);
  const dim3 grid(static_cast<unsigned int>((numel + block.x - 1) / block.x));
  SiluMulKernel<<<grid, block>>>(static_cast<const float*>(gate.data), static_cast<const float*>(up.data), static_cast<float*>(output.data), numel);
  MYTRUE_CUDA_CHECK(cudaGetLastError());
}
```

然后把现有三个 primitive 改成双分支：

1. `embedding.cu`

```cpp
if (embedding_table.device == DeviceType::kCUDA && output.device == DeviceType::kCUDA) {
  const std::int32_t vocab_size = static_cast<std::int32_t>(embedding_table.shape[0]);
  const std::int32_t hidden_size = static_cast<std::int32_t>(embedding_table.shape[1]);
  DeviceBuffer token_ids_device;
  token_ids_device.AllocateBytes(static_cast<std::size_t>(num_tokens) * sizeof(std::int32_t));
  token_ids_device.CopyFromHost(token_ids, static_cast<std::size_t>(num_tokens) * sizeof(std::int32_t));
  const dim3 block(256);
  const dim3 grid(static_cast<unsigned int>((static_cast<std::size_t>(num_tokens) * hidden_size + block.x - 1) / block.x));
  EmbeddingGatherKernel<<<grid, block>>>(
      static_cast<const float*>(embedding_table.data),
      static_cast<const std::int32_t*>(token_ids_device.data()),
      vocab_size,
      hidden_size,
      num_tokens,
      static_cast<float*>(output.data));
  MYTRUE_CUDA_CHECK(cudaGetLastError());
  return;
}
```

2. `rmsnorm.cu`

```cpp
if (input.device == DeviceType::kCUDA && weight.device == DeviceType::kCUDA &&
    output.device == DeviceType::kCUDA) {
  const std::int32_t hidden_size = static_cast<std::int32_t>(input.shape.back());
  std::int32_t rows = 1;
  for (std::size_t i = 0; i + 1 < input.shape.size(); ++i) {
    rows *= static_cast<std::int32_t>(input.shape[i]);
  }
  RmsNormKernel<<<rows, 256>>>(
      static_cast<const float*>(input.data),
      static_cast<const float*>(weight.data),
      eps,
      rows,
      hidden_size,
      static_cast<float*>(output.data));
  MYTRUE_CUDA_CHECK(cudaGetLastError());
  return;
}
```

3. `rope.cu`

```cpp
if (q.device == DeviceType::kCUDA && k.device == DeviceType::kCUDA) {
  DeviceBuffer positions_device;
  positions_device.AllocateBytes(static_cast<std::size_t>(seq_len) * sizeof(std::int32_t));
  positions_device.CopyFromHost(positions, static_cast<std::size_t>(seq_len) * sizeof(std::int32_t));
  RopeKernel<<<seq_len, 256>>>(
      static_cast<float*>(q.data),
      static_cast<float*>(k.data),
      static_cast<const std::int32_t*>(positions_device.data()),
      seq_len,
      q_heads,
      k_heads,
      head_dim,
      rope_theta);
  MYTRUE_CUDA_CHECK(cudaGetLastError());
  return;
}
```

最后把 `src/kernels/elementwise.cu` 加进 `mytrue_vllm/CMakeLists.txt` 的这些 target：

```cmake
src/kernels/elementwise.cu
```

- `qwen_infer`
- `test_kernel_primitives`
- `test_model_runner_prefill_chunk_stream`
- `test_gpu_worker`
- `test_llm_engine_batch`
- `test_model_runner_decode_stream`
- `test_model_runner_full_prefill_stream`

- [ ] **Step 4: Run the primitive regression and verify it passes**

Run:

```powershell
uv tool run --from cmake ctest --test-dir mytrue_vllm/build -V -C Release -R "kernel_primitives"
```

Expected:

- `kernel_primitives` PASS

- [ ] **Step 5: Commit**

```powershell
if (Test-Path .git) {
  git add mytrue_vllm/CMakeLists.txt `
          mytrue_vllm/include/kernels/launchers.h `
          mytrue_vllm/src/kernels/embedding.cu `
          mytrue_vllm/src/kernels/rmsnorm.cu `
          mytrue_vllm/src/kernels/rope.cu `
          mytrue_vllm/src/kernels/elementwise.cu `
          mytrue_vllm/tests/cpp/test_kernel_primitives.cpp
  git commit -m "feat: add device-capable kernel primitive subset"
} else {
  Write-Host "Skip commit: .git not present"
}
```

## Task 3: Add CUDA `LaunchPagedAttentionPackedPrefill(...)`

**Files:**
- Modify: `mytrue_vllm/CMakeLists.txt`
- Modify: `mytrue_vllm/src/kernels/paged_attention.cu`
- Test: `mytrue_vllm/tests/cpp/test_paged_attention.cpp`

- [ ] **Step 1: Write the failing packed-attention CPU/CUDA equivalence regression**

在 `mytrue_vllm/tests/cpp/test_paged_attention.cpp` 追加一个 CUDA case：

- 先沿用已有 packed prefill metadata 构造
- 再把 `q / key_cache / value_cache / output` 放到 device
- 要求 device 输出回传后与 CPU `LaunchPagedAttentionPackedPrefill(...)` 输出一致

至少加入下面的断言：

```cpp
mytrue_vllm::LaunchPagedAttentionPackedPrefill(
    cpu_q, cpu_key_cache, cpu_value_cache, metadata.view(), cpu_output);
mytrue_vllm::LaunchPagedAttentionPackedPrefill(
    cuda_q, cuda_key_cache, cuda_value_cache, metadata.view(), cuda_output);
if (cuda_output_host != cpu_output_host) {
  throw std::runtime_error("device packed paged attention should match the cpu baseline");
}
```

- [ ] **Step 2: Run the packed-attention target and verify it fails**

Run:

```powershell
uv tool run --from cmake cmake --build mytrue_vllm/build --config Release --target test_paged_attention
```

Expected:

- 运行失败，错误落在：
  - `LaunchPagedAttentionPackedPrefill only supports CPU tensors`
  - 或新的 CUDA case 构造通过但输出不一致

- [ ] **Step 3: Implement the CUDA packed-paged-attention path**

在 `mytrue_vllm/src/kernels/paged_attention.cu` 保留现有 CPU 路径不动，并在 `LaunchPagedAttentionPackedPrefill(...)` 顶部加入 CUDA 分支：

```cpp
if (q.device == DeviceType::kCUDA && key_cache.device == DeviceType::kCUDA &&
    value_cache.device == DeviceType::kCUDA && output.device == DeviceType::kCUDA) {
  DeviceBuffer segment_ids_device;
  DeviceBuffer query_positions_device;
  DeviceBuffer block_tables_device;
  DeviceBuffer block_indptr_device;
  segment_ids_device.CopyFromHost(
      attention_metadata.query_segment_ids,
      static_cast<std::size_t>(packed_token_count) * sizeof(std::int32_t));
  query_positions_device.CopyFromHost(
      attention_metadata.query_positions,
      static_cast<std::size_t>(packed_token_count) * sizeof(std::int32_t));
  block_tables_device.CopyFromHost(
      attention_metadata.segment_block_tables,
      static_cast<std::size_t>(attention_metadata.segment_block_table_indptr[attention_metadata.num_segments]) * sizeof(std::int32_t));
  block_indptr_device.CopyFromHost(
      attention_metadata.segment_block_table_indptr,
      static_cast<std::size_t>(attention_metadata.num_segments + 1) * sizeof(std::int32_t));

  PackedPagedPrefillAttentionKernel<<<dim3(num_attention_heads, packed_token_count), 256>>>(
      static_cast<const float*>(q.data),
      static_cast<const float*>(key_cache.data),
      static_cast<const float*>(value_cache.data),
      static_cast<const std::int32_t*>(segment_ids_device.data()),
      static_cast<const std::int32_t*>(query_positions_device.data()),
      static_cast<const std::int32_t*>(block_tables_device.data()),
      static_cast<const std::int32_t*>(block_indptr_device.data()),
      packed_token_count,
      attention_metadata.num_segments,
      total_physical_blocks,
      num_attention_heads,
      num_key_value_heads,
      block_tokens,
      head_dim,
      static_cast<float*>(output.data));
  MYTRUE_CUDA_CHECK(cudaGetLastError());
  return;
}
```

kernel 语义保持与 CPU baseline 一致：

- 一个 `(packed_token_idx, head)` 对应一个输出向量
- `segment_id` 决定 block table slice
- `query_position` 决定只看 `0..query_position`
- 先做 score / max / exp / sum，再回写 weighted value

同时在 `mytrue_vllm/CMakeLists.txt` 为 `test_paged_attention` 显式补上：

```cmake
add_executable(
  test_paged_attention
  tests/cpp/test_paged_attention.cpp
  src/runtime/device_buffer.cpp
  src/kernels/dense_attention.cu
  src/kernels/paged_attention.cu)
target_link_libraries(test_paged_attention PRIVATE mytrue_vllm_common CUDA::cudart)
```

- [ ] **Step 4: Run the packed-attention regression and verify it passes**

Run:

```powershell
uv tool run --from cmake ctest --test-dir mytrue_vllm/build -V -C Release -R "paged_attention"
```

Expected:

- `paged_attention` PASS

- [ ] **Step 5: Commit**

```powershell
if (Test-Path .git) {
  git add mytrue_vllm/src/kernels/paged_attention.cu `
          mytrue_vllm/tests/cpp/test_paged_attention.cpp
  git commit -m "feat: add cuda packed paged attention baseline"
} else {
  Write-Host "Skip commit: .git not present"
}
```

## Task 4: Implement the Packed Group Device Main Path

**Files:**
- Create: `mytrue_vllm/include/runtime/tensor_view_utils.h`
- Modify: `mytrue_vllm/include/runtime/model_runner.h`
- Modify: `mytrue_vllm/src/runtime/model_runner.cpp`
- Modify: `mytrue_vllm/include/model/decoder_layer.h`
- Modify: `mytrue_vllm/src/model/decoder_layer.cpp`
- Modify: `mytrue_vllm/include/model/qwen_model.h`
- Modify: `mytrue_vllm/src/model/qwen_model.cpp`
- Test: `mytrue_vllm/tests/cpp/test_model_runner_prefill_chunk_stream.cpp`

- [ ] **Step 1: Write the failing `group_prefill_math` vs `group_cuda_baseline` regression**

在 `mytrue_vllm/tests/cpp/test_model_runner_prefill_chunk_stream.cpp` 新增第三条 packed group 执行路径：

- `serial_chunk_reuse`
- `group_prefill_math`
- `group_cuda_baseline`

要求 `group_cuda_baseline` 与 `group_prefill_math` 保持输出一致，同时执行模式字段正确。

至少加入下面的断言：

```cpp
packed_cuda_runner.SetPackedPrefillExecutionMode(
    mytrue_vllm::PackedPrefillExecutionMode::kGroupCudaBaseline);
const auto cuda_output = packed_cuda_runner.RunPackedPrefillGroup(group_input);
if (cuda_output.execution_mode !=
    mytrue_vllm::PackedPrefillExecutionMode::kGroupCudaBaseline) {
  throw std::runtime_error("packed cuda baseline should report its execution mode");
}
AssertPackedGroupOutputsEquivalent(
    cuda_output,
    group_output,
    "cuda baseline should match group math baseline");
```

- [ ] **Step 2: Run the packed-group stream test and verify it fails**

Run:

```powershell
uv tool run --from cmake cmake --build mytrue_vllm/build --config Release --target test_model_runner_prefill_chunk_stream
```

Expected:

- 编译失败，报错落在：
  - `kGroupCudaBaseline` 尚未定义
  - 或 `RunPackedPrefillGroup(...)` 还没有 device-backed 分支

- [ ] **Step 3: Add the device-backed packed group path**

先在 `mytrue_vllm/include/runtime/model_runner.h` 增加新的执行模式与统计结构：

```cpp
enum class PackedPrefillExecutionMode : std::int32_t {
  kSerialChunkReuse = 0,
  kGroupPrefillMath = 1,
  kGroupCudaBaseline = 2,
};

struct PackedPrefillDeviceTransferStats {
  bool device_path_enabled = false;
  bool kv_cache_device_mirror_used = false;
  std::size_t h2d_bytes = 0;
  std::size_t d2h_bytes = 0;
};

struct PackedPrefillGroupExecutionOutput {
  std::vector<PackedPrefillSegmentExecutionOutput> segment_outputs;
  std::int32_t executed_token_count = 0;
  PackedPrefillExecutionMode execution_mode =
      PackedPrefillExecutionMode::kGroupPrefillMath;
  PackedPrefillDeviceTransferStats device_transfer;
};
```

创建 `mytrue_vllm/include/runtime/tensor_view_utils.h`，统一构造 host / cuda tensor：

```cpp
inline TensorView MakeCpuTensor(float* data, std::initializer_list<std::int64_t> shape) {
  TensorView tensor;
  tensor.data = data;
  tensor.dtype = DType::kFloat32;
  tensor.device = DeviceType::kCPU;
  tensor.shape.assign(shape.begin(), shape.end());
  return tensor;
}

inline TensorView MakeCudaTensor(float* data, std::initializer_list<std::int64_t> shape) {
  TensorView tensor;
  tensor.data = data;
  tensor.dtype = DType::kFloat32;
  tensor.device = DeviceType::kCUDA;
  tensor.shape.assign(shape.begin(), shape.end());
  return tensor;
}
```

先在 `mytrue_vllm/include/model/decoder_layer.h` 扩展 `DeviceLinear` 与层内 device 权重：

```cpp
struct DeviceLinear {
  std::int32_t in_features = 0;
  std::int32_t out_features = 0;
  DeviceBuffer weight_t;
  std::vector<float> bias;
  DeviceBuffer bias_device;
};
```

并在 `DecoderLayer` / `QwenModel` 中增加 device 常驻权重：

```cpp
class DecoderLayer {
 private:
  std::vector<float> input_norm_weight_;
  DeviceBuffer input_norm_weight_device_;
  DeviceLinear q_proj_;
  DeviceLinear k_proj_;
  DeviceLinear v_proj_;
  DeviceLinear o_proj_;
  std::vector<float> post_attention_norm_weight_;
  DeviceBuffer post_attention_norm_weight_device_;
  DeviceLinear gate_proj_;
  DeviceLinear up_proj_;
  DeviceLinear down_proj_;
};

class QwenModel {
 public:
  std::vector<ModelStepOutput> ForwardPackedPrefillGroupArgmaxDevice(
      const std::vector<PackedPrefillSegmentForwardInput>& segments,
      const std::vector<std::int32_t>& packed_token_ids,
      const std::vector<std::int32_t>& packed_token_positions,
      PagedKVCache& paged_cache,
      cudaStream_t compute_stream);

 private:
  std::vector<float> embedding_table_host_;
  DeviceBuffer embedding_table_device_;
  std::vector<float> final_norm_weight_;
  DeviceBuffer final_norm_weight_device_;
};
```

然后在 `mytrue_vllm/include/model/decoder_layer.h` 增加 device 主链入口：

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
    cudaStream_t compute_stream) const;
```

在 `mytrue_vllm/src/model/decoder_layer.cpp` 的 `DeviceLinear::LoadFromHost(...)` 与 `mytrue_vllm/src/model/qwen_model.cpp` 的 `QwenModel::Load(...)` 中补齐 device 权重复制：

```cpp
if (!bias.empty()) {
  bias_device.AllocateBytes(bias.size() * sizeof(float));
  bias_device.CopyFromHost(bias.data(), bias.size() * sizeof(float));
}

input_norm_weight_device_.AllocateBytes(input_norm_weight_.size() * sizeof(float));
input_norm_weight_device_.CopyFromHost(
    input_norm_weight_.data(),
    input_norm_weight_.size() * sizeof(float));

post_attention_norm_weight_device_.AllocateBytes(
    post_attention_norm_weight_.size() * sizeof(float));
post_attention_norm_weight_device_.CopyFromHost(
    post_attention_norm_weight_.data(),
    post_attention_norm_weight_.size() * sizeof(float));

embedding_table_device_.AllocateBytes(
    embedding_table_host_.size() * sizeof(float));
embedding_table_device_.CopyFromHost(
    embedding_table_host_.data(),
    embedding_table_host_.size() * sizeof(float));

final_norm_weight_device_.AllocateBytes(
    final_norm_weight_.size() * sizeof(float));
final_norm_weight_device_.CopyFromHost(
    final_norm_weight_.data(),
    final_norm_weight_.size() * sizeof(float));
```

再在 `mytrue_vllm/src/model/decoder_layer.cpp` 新增 `RunLinearDevice(...)`，避免 `RunLinearHost(...)` 的 `H2D -> GEMM -> D2H` 往返：

```cpp
float* RunLinearDevice(
    const float* input_device,
    std::int32_t rows,
    const DeviceLinear& linear,
    GemmRunner& gemm,
    WorkspaceManager& output_workspace,
    cudaStream_t stream) {
  float* d_output = static_cast<float*>(
      output_workspace.Request(static_cast<std::size_t>(rows) * linear.out_features * sizeof(float)));
  gemm.MatMulFp32(
      input_device,
      static_cast<const float*>(linear.weight_t.data()),
      d_output,
      rows,
      linear.out_features,
      linear.in_features,
      stream);
  if (!linear.bias.empty()) {
    LaunchAddBias(
        MakeCudaTensor(d_output, {rows, linear.out_features}),
        MakeCudaTensor(static_cast<float*>(linear.bias_device.data()), {linear.out_features}));
  }
  return d_output;
}
```

然后实现 device 主链：

```cpp
void DecoderLayer::ForwardPrefillPagedPackedGroupDevice(...) const {
  const std::int32_t seq_len = static_cast<std::int32_t>(positions.size());
  const std::int32_t hidden_size = cfg_.hidden_size;
  const std::int32_t head_dim = hidden_size / cfg_.num_attention_heads;

  float* normed = static_cast<float*>(input_workspace.Request(
      static_cast<std::size_t>(seq_len) * hidden_size * sizeof(float)));
  LaunchRmsNorm(
      MakeCudaTensor(hidden_states_device, {seq_len, hidden_size}),
      MakeCudaTensor(static_cast<float*>(input_norm_weight_device_.data()), {hidden_size}),
      cfg_.rms_norm_eps,
      MakeCudaTensor(normed, {seq_len, hidden_size}));

  float* q = RunLinearDevice(normed, seq_len, q_proj_, gemm, output_workspace, compute_stream);
  float* k = RunLinearDevice(normed, seq_len, k_proj_, gemm, output_workspace, compute_stream);
  float* v = RunLinearDevice(normed, seq_len, v_proj_, gemm, output_workspace, compute_stream);

  LaunchRoPE(
      MakeCudaTensor(q, {seq_len, cfg_.num_attention_heads, head_dim}),
      MakeCudaTensor(k, {seq_len, cfg_.num_key_value_heads, head_dim}),
      positions.data(),
      cfg_.rope_theta);

  for (std::int32_t token_idx = 0; token_idx < seq_len; ++token_idx) {
    kv_cache.WriteTokenDevice(
        layer_idx,
        token_locations[static_cast<std::size_t>(token_idx)],
        k + static_cast<std::size_t>(token_idx) * cfg_.num_key_value_heads * head_dim,
        v + static_cast<std::size_t>(token_idx) * cfg_.num_key_value_heads * head_dim,
        compute_stream);
  }

  const TensorView key_cache = kv_cache.LayerKeyDeviceTensor(layer_idx);
  const TensorView value_cache = kv_cache.LayerValueDeviceTensor(layer_idx);
  float* attn_context = static_cast<float*>(input_workspace.Request(
      static_cast<std::size_t>(seq_len) * hidden_size * sizeof(float)));
  LaunchPagedAttentionPackedPrefill(
      MakeCudaTensor(q, {seq_len, cfg_.num_attention_heads, head_dim}),
      key_cache,
      value_cache,
      attention_metadata,
      MakeCudaTensor(attn_context, {seq_len, cfg_.num_attention_heads, head_dim}));

  float* attn_output = RunLinearDevice(attn_context, seq_len, o_proj_, gemm, output_workspace, compute_stream);
  LaunchResidualAdd(
      MakeCudaTensor(hidden_states_device, {seq_len, hidden_size}),
      MakeCudaTensor(attn_output, {seq_len, hidden_size}));

  float* post_norm = static_cast<float*>(input_workspace.Request(
      static_cast<std::size_t>(seq_len) * hidden_size * sizeof(float)));
  LaunchRmsNorm(
      MakeCudaTensor(hidden_states_device, {seq_len, hidden_size}),
      MakeCudaTensor(static_cast<float*>(post_attention_norm_weight_device_.data()), {hidden_size}),
      cfg_.rms_norm_eps,
      MakeCudaTensor(post_norm, {seq_len, hidden_size}));

  float* gate = RunLinearDevice(post_norm, seq_len, gate_proj_, gemm, output_workspace, compute_stream);
  float* up = RunLinearDevice(post_norm, seq_len, up_proj_, gemm, output_workspace, compute_stream);
  float* activated = static_cast<float*>(input_workspace.Request(
      static_cast<std::size_t>(seq_len) * cfg_.intermediate_size * sizeof(float)));
  LaunchSiluMul(
      MakeCudaTensor(gate, {seq_len, cfg_.intermediate_size}),
      MakeCudaTensor(up, {seq_len, cfg_.intermediate_size}),
      MakeCudaTensor(activated, {seq_len, cfg_.intermediate_size}));
  float* mlp_output = RunLinearDevice(activated, seq_len, down_proj_, gemm, output_workspace, compute_stream);
  LaunchResidualAdd(
      MakeCudaTensor(hidden_states_device, {seq_len, hidden_size}),
      MakeCudaTensor(mlp_output, {seq_len, hidden_size}));
}
```

在 `mytrue_vllm/src/model/qwen_model.cpp` 文件上方先加一个最小 gather kernel，再增加 device 版本 packed group 前向：

```cpp
__global__ void GatherLastTokenRowsKernel(
    const float* hidden_states,
    const std::int32_t* last_token_indices,
    std::int32_t hidden_size,
    std::int32_t row_count,
    float* out) {
  const std::int32_t row = blockIdx.x;
  if (row >= row_count) {
    return;
  }
  const std::int32_t src_row = last_token_indices[row];
  for (std::int32_t col = threadIdx.x; col < hidden_size; col += blockDim.x) {
    out[static_cast<std::size_t>(row) * hidden_size + col] =
        hidden_states[static_cast<std::size_t>(src_row) * hidden_size + col];
  }
}

std::vector<ModelStepOutput> QwenModel::ForwardPackedPrefillGroupArgmaxDevice(
    const std::vector<PackedPrefillSegmentForwardInput>& segments,
    const std::vector<std::int32_t>& packed_token_ids,
    const std::vector<std::int32_t>& packed_token_positions,
    PagedKVCache& paged_cache,
    cudaStream_t compute_stream) {
  paged_cache.EnableDeviceMirror();
  DeviceBuffer hidden_states_device;
  hidden_states_device.AllocateBytes(
      static_cast<std::size_t>(packed_token_ids.size()) * cfg_.hidden_size * sizeof(float));
  LaunchEmbeddingGather(
      MakeCudaTensor(static_cast<float*>(embedding_table_device_.data()), {cfg_.vocab_size, cfg_.hidden_size}),
      packed_token_ids.data(),
      static_cast<std::int32_t>(packed_token_ids.size()),
      MakeCudaTensor(static_cast<float*>(hidden_states_device.data()), {static_cast<std::int32_t>(packed_token_ids.size()), cfg_.hidden_size}));

  std::vector<TokenBlockLocation> token_locations;
  token_locations.reserve(packed_token_ids.size());
  OwnedPackedPrefillAttentionMetadata attention_metadata;
  attention_metadata.query_segment_ids.reserve(packed_token_ids.size());
  attention_metadata.query_positions.reserve(packed_token_positions.size());
  attention_metadata.segment_block_table_indptr.reserve(segments.size() + 1);
  attention_metadata.segment_block_table_indptr.push_back(0);
  std::vector<std::int32_t> segment_last_token_indices;
  segment_last_token_indices.reserve(segments.size());

  for (std::size_t segment_idx = 0; segment_idx < segments.size(); ++segment_idx) {
    const auto& segment = segments[segment_idx];
    for (std::int32_t position = segment.chunk_start; position < segment.chunk_end; ++position) {
      token_locations.push_back(paged_cache.AppendTokenSlot(segment.sequence_id));
      attention_metadata.query_segment_ids.push_back(static_cast<std::int32_t>(segment_idx));
      attention_metadata.query_positions.push_back(position);
    }
    const std::vector<std::int32_t> block_table =
        paged_cache.SequencePhysicalBlocks(segment.sequence_id);
    attention_metadata.segment_block_tables.insert(
        attention_metadata.segment_block_tables.end(),
        block_table.begin(),
        block_table.end());
    attention_metadata.segment_block_table_indptr.push_back(
        static_cast<std::int32_t>(attention_metadata.segment_block_tables.size()));
    segment_last_token_indices.push_back(
        static_cast<std::int32_t>(token_locations.size() - 1));
  }
  DeviceBuffer segment_last_token_indices_device;
  segment_last_token_indices_device.AllocateBytes(
      segment_last_token_indices.size() * sizeof(std::int32_t));
  segment_last_token_indices_device.CopyFromHost(
      segment_last_token_indices.data(),
      segment_last_token_indices.size() * sizeof(std::int32_t));

  for (std::int32_t layer_idx = 0; layer_idx < cfg_.num_hidden_layers; ++layer_idx) {
    layers_[static_cast<std::size_t>(layer_idx)].ForwardPrefillPagedPackedGroupDevice(
        static_cast<float*>(hidden_states_device.data()),
        packed_token_positions,
        token_locations,
        attention_metadata.view(),
        paged_cache,
        layer_idx,
        gemm_,
        input_workspace_,
        output_workspace_,
        compute_stream);
  }

  DeviceBuffer last_hidden_device;
  last_hidden_device.AllocateBytes(
      static_cast<std::size_t>(segments.size()) * cfg_.hidden_size * sizeof(float));
  GatherLastTokenRowsKernel<<<segments.size(), 256>>>(
      static_cast<const float*>(hidden_states_device.data()),
      static_cast<const std::int32_t*>(segment_last_token_indices_device.data()),
      cfg_.hidden_size,
      static_cast<std::int32_t>(segments.size()),
      static_cast<float*>(last_hidden_device.data()));
  MYTRUE_CUDA_CHECK(cudaGetLastError());

  std::vector<float> last_hidden_host(
      static_cast<std::size_t>(segments.size()) * cfg_.hidden_size,
      0.0f);
  last_hidden_device.CopyToHost(
      last_hidden_host.data(),
      last_hidden_host.size() * sizeof(float));
  std::vector<float> final_hidden(last_hidden_host.size(), 0.0f);
  LaunchRmsNorm(
      MakeCpuTensor(last_hidden_host.data(), {static_cast<std::int32_t>(segments.size()), cfg_.hidden_size}),
      MakeCpuTensor(final_norm_weight_.data(), {cfg_.hidden_size}),
      cfg_.rms_norm_eps,
      MakeCpuTensor(final_hidden.data(), {static_cast<std::int32_t>(segments.size()), cfg_.hidden_size}));

  const std::vector<float> logits = RunLinearHost(
      final_hidden,
      static_cast<std::int32_t>(segments.size()),
      lm_head_,
      gemm_,
      input_workspace_,
      output_workspace_);
  std::vector<ModelStepOutput> outputs;
  outputs.reserve(segments.size());
  for (std::size_t idx = 0; idx < segments.size(); ++idx) {
    const float* row_ptr = logits.data() + idx * cfg_.vocab_size;
    std::int32_t argmax_token_id = 0;
    float best = row_ptr[0];
    for (std::int32_t token_id = 1; token_id < cfg_.vocab_size; ++token_id) {
      if (row_ptr[token_id] > best) {
        best = row_ptr[token_id];
        argmax_token_id = token_id;
      }
    }
    ModelStepOutput output;
    output.argmax_token_id = argmax_token_id;
    output.processed_tokens = segments[idx].chunk_end - segments[idx].chunk_start;
    output.kv_cache_seq_len = segments[idx].chunk_end;
    output.kv_cache_logical_block_count =
        paged_cache.LogicalBlockCount(segments[idx].sequence_id);
    output.attention_backend = "paged_prefill";
    output.actual_decode_block_table =
        paged_cache.SequencePhysicalBlocks(segments[idx].sequence_id);
    output.actual_decode_query_position = segments[idx].chunk_end - 1;
    output.actual_decode_kv_seq_len = segments[idx].chunk_end;
    output.has_actual_decode_metadata = true;
    outputs.push_back(std::move(output));
  }
  return outputs;
```

最后在 `mytrue_vllm/src/runtime/model_runner.cpp` 接入新模式：

```cpp
if (packed_prefill_execution_mode_ == PackedPrefillExecutionMode::kGroupCudaBaseline) {
  auto* paged_cache = dynamic_cast<PagedKVCache*>(&GetKVCacheBackend());
  if (paged_cache == nullptr) {
    throw std::runtime_error("group_cuda_baseline requires paged kv cache");
  }
  const std::vector<ModelStepOutput> model_outputs =
      model_.ForwardPackedPrefillGroupArgmaxDevice(
          model_segments,
          group_input.token_ids,
          group_input.token_positions,
          *paged_cache,
          compute_stream);
  group_output.execution_mode = PackedPrefillExecutionMode::kGroupCudaBaseline;
  group_output.device_transfer.device_path_enabled = true;
  group_output.device_transfer.kv_cache_device_mirror_used = paged_cache->device_mirror_enabled();
  group_output.segment_outputs.reserve(validated_segments.size());
  for (std::size_t idx = 0; idx < validated_segments.size(); ++idx) {
    PackedPrefillSegmentExecutionOutput segment_output;
    segment_output.request_slot = validated_segments[idx].input.request_slot;
    segment_output.sequence_id = validated_segments[idx].input.sequence_id;
    segment_output.chunk_start = validated_segments[idx].input.chunk_start;
    segment_output.chunk_end = validated_segments[idx].input.chunk_end;
    segment_output.model_output = model_outputs[idx];
    group_output.segment_outputs.push_back(std::move(segment_output));
  }
  return group_output;
}
```

- [ ] **Step 4: Run the packed-group focused matrix and verify it passes**

Run:

```powershell
uv tool run --from cmake ctest --test-dir mytrue_vllm/build -V -C Release -R "paged_kv_cache|kernel_primitives|paged_attention|model_runner_prefill_chunk_stream"
```

Expected:

- `paged_kv_cache` PASS
- `kernel_primitives` PASS
- `paged_attention` PASS
- `model_runner_prefill_chunk_stream` PASS

- [ ] **Step 5: Commit**

```powershell
if (Test-Path .git) {
  git add mytrue_vllm/include/runtime/tensor_view_utils.h `
          mytrue_vllm/include/runtime/model_runner.h `
          mytrue_vllm/src/runtime/model_runner.cpp `
          mytrue_vllm/include/model/decoder_layer.h `
          mytrue_vllm/src/model/decoder_layer.cpp `
          mytrue_vllm/include/model/qwen_model.h `
          mytrue_vllm/src/model/qwen_model.cpp `
          mytrue_vllm/tests/cpp/test_model_runner_prefill_chunk_stream.cpp
  git commit -m "feat: add device-backed packed group execution path"
} else {
  Write-Host "Skip commit: .git not present"
}
```

## Task 5: Expose `group_cuda_baseline` Through Runtime, CLI, Trace, and Benchmark

**Files:**
- Modify: `mytrue_vllm/include/runtime/model_runner.h`
- Modify: `mytrue_vllm/include/runtime/gpu_worker.h`
- Modify: `mytrue_vllm/src/runtime/gpu_worker.cpp`
- Modify: `mytrue_vllm/include/engine/llm_engine.h`
- Modify: `mytrue_vllm/src/engine/llm_engine.cpp`
- Modify: `mytrue_vllm/src/main.cpp`
- Modify: `mytrue_vllm/scripts/benchmark_packed_prefill.py`
- Create: `mytrue_vllm/scripts/profile_phase9a_packed_prefill.ps1`
- Modify: `mytrue_vllm/tests/cpp/test_gpu_worker.cpp`
- Modify: `mytrue_vllm/tests/cpp/test_llm_engine_batch.cpp`
- Modify: `mytrue_vllm/tests/python/test_packed_prefill_trace_integration.py`
- Modify: `mytrue_vllm/tests/python/test_continuous_batching_mixed_requests.py`
- Create: `mytrue_vllm/tests/python/test_packed_prefill_cuda_path_integration.py`

- [ ] **Step 1: Write the failing public-surface regressions**

补三类失败用例：

1. C++：`GPUWorker` 与 `LLMEngine` batch trace 应暴露新的 device 字段。
2. Python：CLI `--packed-prefill-execution-mode cuda` 可用，且 batch JSON 带新字段。
3. Python：`serial / group / cuda` 三路径生成结果一致。

至少加入下面这些断言：

```cpp
if (iteration.packed_prefill_execution_backend != "group_cuda_baseline") {
  throw std::runtime_error("gpu worker trace should expose the cuda packed-prefill backend");
}
if (!iteration.packed_prefill_device_path_enabled) {
  throw std::runtime_error("gpu worker trace should mark the device packed-prefill path");
}
if (!iteration.kv_cache_device_mirror_used) {
  throw std::runtime_error("gpu worker trace should report device mirror usage");
}
```

```python
assert target_iteration["packed_prefill_execution_backend"] == "group_cuda_baseline"
assert target_iteration["packed_prefill_device_path_enabled"] is True
assert target_iteration["kv_cache_device_mirror_used"] is True
assert target_iteration["device_bytes_h2d"] >= 0
assert target_iteration["device_bytes_d2h"] >= 0
```

- [ ] **Step 2: Run the focused C++/Python targets and verify they fail**

Run:

```powershell
uv tool run --from cmake cmake --build mytrue_vllm/build --config Release --target test_gpu_worker
uv tool run --from cmake cmake --build mytrue_vllm/build --config Release --target test_llm_engine_batch

$env:UV_OFFLINE='1'
$env:MYTRUE_VLLM_HF_REFERENCE_DEVICE='cpu'
uv run --python 3.12 --no-project --with pytest pytest mytrue_vllm/tests/python/test_packed_prefill_trace_integration.py -v -m integration
uv run --python 3.12 --no-project --with pytest pytest mytrue_vllm/tests/python/test_continuous_batching_mixed_requests.py -v -m integration
```

Expected:

- C++ 或 Python 失败，表现为：
  - `PackedPrefillExecutionModeName(...)` 还不能返回 `group_cuda_baseline`
  - CLI 还不接受 `cuda`
  - trace / JSON 还没有 device-path 字段

- [ ] **Step 3: Wire the new mode, trace schema, and benchmark/profile harness**

先在 `mytrue_vllm/include/runtime/model_runner.h` 的名称映射里增加：

```cpp
case PackedPrefillExecutionMode::kGroupCudaBaseline:
  return "group_cuda_baseline";
```

在 `mytrue_vllm/include/runtime/gpu_worker.h` 与 `mytrue_vllm/include/engine/llm_engine.h` 增加字段：

```cpp
bool packed_prefill_device_path_enabled = false;
bool kv_cache_device_mirror_used = false;
std::size_t device_bytes_h2d = 0;
std::size_t device_bytes_d2h = 0;
```

在 `mytrue_vllm/src/runtime/gpu_worker.cpp` 记录：

```cpp
result.packed_prefill_execution_mode = model_runner_.packed_prefill_execution_mode();
result.packed_prefill_device_path_enabled =
    packed_group_output.device_transfer.device_path_enabled;
result.kv_cache_device_mirror_used =
    packed_group_output.device_transfer.kv_cache_device_mirror_used;
result.device_bytes_h2d = packed_group_output.device_transfer.h2d_bytes;
result.device_bytes_d2h = packed_group_output.device_transfer.d2h_bytes;
```

在 `mytrue_vllm/src/main.cpp` 解析 `cuda`：

```cpp
if (value == "cuda") {
  return mytrue_vllm::PackedPrefillExecutionMode::kGroupCudaBaseline;
}
```

并把新字段写入 batch JSON：

```cpp
iteration_json["packed_prefill_device_path_enabled"] =
    trace.packed_prefill_device_path_enabled;
iteration_json["kv_cache_device_mirror_used"] =
    trace.kv_cache_device_mirror_used;
iteration_json["device_bytes_h2d"] = static_cast<Json::UInt64>(trace.device_bytes_h2d);
iteration_json["device_bytes_d2h"] = static_cast<Json::UInt64>(trace.device_bytes_d2h);
```

扩展 `mytrue_vllm/scripts/benchmark_packed_prefill.py`：

```python
MODES = {
    "serial": "serial",
    "group": "group",
    "cuda": "cuda",
}

def summarize_run(mode: str, output_json: dict, elapsed_ms: float) -> dict:
    iterations = output_json["iterations"]
    return {
        "requested_mode": mode,
        "packed_prefill_execution_backend": iterations[0]["packed_prefill_execution_backend"],
        "packed_prefill_device_path_enabled": any(
            it.get("packed_prefill_device_path_enabled", False) for it in iterations
        ),
        "kv_cache_device_mirror_used": any(
            it.get("kv_cache_device_mirror_used", False) for it in iterations
        ),
        "device_bytes_h2d": sum(it.get("device_bytes_h2d", 0) for it in iterations),
        "device_bytes_d2h": sum(it.get("device_bytes_d2h", 0) for it in iterations),
        "elapsed_ms": elapsed_ms,
        "generated_token_count": sum(len(req["generated_token_ids"]) for req in output_json["requests"]),
    }
```

创建 `mytrue_vllm/scripts/profile_phase9a_packed_prefill.ps1`：

```powershell
param(
  [Parameter(Mandatory = $true)] [string] $ModelDir,
  [Parameter(Mandatory = $true)] [string] $RequestsJson,
  [Parameter(Mandatory = $true)] [string] $OutputDir
)

$modes = @("serial", "group", "cuda")
foreach ($mode in $modes) {
  $traceBase = Join-Path $OutputDir ("packed_prefill_" + $mode)
  Write-Host "nsys profile --output $traceBase --trace cuda,nvtx,osrt mytrue_vllm/build/Release/qwen_infer.exe --model-dir $ModelDir --requests-json $RequestsJson --kv-cache-backend paged --max-running-requests 2 --max-batch-tokens 16 --prefill-chunk-tokens 8 --packed-prefill-execution-mode $mode"
}
```

- [ ] **Step 4: Run the end-to-end focused matrix and verify it passes**

Run:

```powershell
uv tool run --from cmake ctest --test-dir mytrue_vllm/build -V -C Release -R "test_gpu_worker|llm_engine_batch|model_runner_prefill_chunk_stream"

$env:UV_OFFLINE='1'
$env:MYTRUE_VLLM_HF_REFERENCE_DEVICE='cpu'
uv run --python 3.12 --no-project --with pytest pytest mytrue_vllm/tests/python/test_packed_prefill_trace_integration.py -v -m integration
uv run --python 3.12 --no-project --with pytest pytest mytrue_vllm/tests/python/test_continuous_batching_mixed_requests.py -v -m integration
uv run --python 3.12 --no-project --with pytest pytest mytrue_vllm/tests/python/test_packed_prefill_cuda_path_integration.py -v -m integration

$env:UV_OFFLINE='1'
uv run --python 3.12 --no-project python mytrue_vllm/scripts/benchmark_packed_prefill.py `
  --model-dir mytrue_vllm/models/Qwen2.5-0.5B-Instruct `
  --requests-json mytrue_vllm/tests/fixtures/requests/mixed_short_long.json `
  --output-json mytrue_vllm/tmp_phase9a_benchmark.json `
  --packed-prefill-execution-mode all
```

Expected:

- `test_gpu_worker` PASS
- `llm_engine_batch` PASS
- `model_runner_prefill_chunk_stream` PASS
- 3 条 Python integration 全部 PASS
- `tmp_phase9a_benchmark.json` 同时包含 `serial_chunk_reuse`、`group_prefill_math`、`group_cuda_baseline`

- [ ] **Step 5: Commit**

```powershell
if (Test-Path .git) {
  git add mytrue_vllm/include/runtime/model_runner.h `
          mytrue_vllm/include/runtime/gpu_worker.h `
          mytrue_vllm/src/runtime/gpu_worker.cpp `
          mytrue_vllm/include/engine/llm_engine.h `
          mytrue_vllm/src/engine/llm_engine.cpp `
          mytrue_vllm/src/main.cpp `
          mytrue_vllm/scripts/benchmark_packed_prefill.py `
          mytrue_vllm/scripts/profile_phase9a_packed_prefill.ps1 `
          mytrue_vllm/tests/cpp/test_gpu_worker.cpp `
          mytrue_vllm/tests/cpp/test_llm_engine_batch.cpp `
          mytrue_vllm/tests/python/test_packed_prefill_trace_integration.py `
          mytrue_vllm/tests/python/test_continuous_batching_mixed_requests.py `
          mytrue_vllm/tests/python/test_packed_prefill_cuda_path_integration.py
  git commit -m "feat: expose packed prefill cuda baseline mode"
} else {
  Write-Host "Skip commit: .git not present"
}
```

## Task 6: Document Phase 9A and Run the Closeout Matrix

**Files:**
- Modify: `mytrue_vllm/README.md`
- Modify: `mytrue_vllm/docs/README.md`
- Create: `mytrue_vllm/docs/阶段九/summaries/2026-05-07-phase9a-summary.zh-CN.md`

- [ ] **Step 1: Write the failing documentation checklist**

这一步不先写测试文件，但要明确 closeout 文档必须回答四件事：

1. Phase 9A 做到了哪些真实能力
2. `group_cuda_baseline` 与 `group_prefill_math` 的边界区别
3. benchmark / profiling 怎样运行
4. 本阶段明确没有做到哪些内容

README 与 summary 至少要出现下面这段边界说明：

```text
Phase 9A boundary:

- packed-prefill now has a device-backed `group_cuda_baseline` path.
- paged KV can expose a device mirror for CUDA packed-prefill reads.
- embedding / rmsnorm / rope / packed paged attention now have CUDA baseline paths.
- this is still not the final warp-specialized fused-kernel phase.
```

- [ ] **Step 2: Update README, docs index, and write the phase summary**

在 `mytrue_vllm/README.md` 增加：

```text
Use the new packed-prefill CUDA baseline:

mytrue_vllm/build/Release/qwen_infer.exe --model-dir ... --requests-json ... --kv-cache-backend paged --prefill-chunk-tokens 8 --packed-prefill-execution-mode cuda --dump-steps-json mytrue_vllm/tmp_batch_cuda.json
```

并补充 focused checks：

```text
Phase 9A focused C++ checks:
- paged_kv_cache
- kernel_primitives
- paged_attention
- model_runner_prefill_chunk_stream
- test_gpu_worker
- llm_engine_batch

Phase 9A focused Python checks:
- test_packed_prefill_trace_integration.py
- test_continuous_batching_mixed_requests.py
- test_packed_prefill_cuda_path_integration.py
```

在 `mytrue_vllm/docs/README.md` 加入：

- `阶段九/designs/2026-05-07-phase9a-device-backed-packed-prefill-performance-deepening-design.zh-CN.md`
- `阶段九/plans/2026-05-07-phase9a-device-backed-packed-prefill-performance-deepening-plan.zh-CN.md`
- `阶段九/summaries/2026-05-07-phase9a-summary.zh-CN.md`

在 `mytrue_vllm/docs/阶段九/summaries/2026-05-07-phase9a-summary.zh-CN.md` 写明：

- `group_cuda_baseline` 已完成的真实边界
- closeout matrix 的实际通过情况
- benchmark 输出位置：`mytrue_vllm/tmp_phase9a_benchmark.json`
- 未完成项：最终 fused kernel、全链路 FP16、Llama、CUDA Graph、multi-GPU、量化

- [ ] **Step 3: Run the Phase 9A closeout matrix**

Run:

```powershell
uv tool run --from cmake ctest --test-dir mytrue_vllm/build -V -C Release -R "paged_kv_cache|kernel_primitives|paged_attention|model_runner_prefill_chunk_stream|test_gpu_worker|llm_engine_batch"

$env:UV_OFFLINE='1'
$env:MYTRUE_VLLM_HF_REFERENCE_DEVICE='cpu'
uv run --python 3.12 --no-project --with pytest pytest mytrue_vllm/tests/python/test_packed_prefill_trace_integration.py -v -m integration
uv run --python 3.12 --no-project --with pytest pytest mytrue_vllm/tests/python/test_continuous_batching_mixed_requests.py -v -m integration
uv run --python 3.12 --no-project --with pytest pytest mytrue_vllm/tests/python/test_packed_prefill_cuda_path_integration.py -v -m integration

$env:UV_OFFLINE='1'
uv run --python 3.12 --no-project python mytrue_vllm/scripts/benchmark_packed_prefill.py `
  --model-dir mytrue_vllm/models/Qwen2.5-0.5B-Instruct `
  --requests-json mytrue_vllm/tests/fixtures/requests/mixed_short_long.json `
  --output-json mytrue_vllm/tmp_phase9a_benchmark.json `
  --packed-prefill-execution-mode all
```

Expected:

- C++ focused matrix 全部 PASS
- 3 条 Python integration 全部 PASS
- `tmp_phase9a_benchmark.json` 生成成功
- 文档准确保留 “Phase 9A != 最终 fused-kernel 阶段” 的边界

- [ ] **Step 4: Commit**

```powershell
if (Test-Path .git) {
  git add mytrue_vllm/README.md `
          mytrue_vllm/docs/README.md `
          mytrue_vllm/docs/阶段九/summaries/2026-05-07-phase9a-summary.zh-CN.md
  git commit -m "docs: close out phase 9a"
} else {
  Write-Host "Skip commit: .git not present"
}
```
