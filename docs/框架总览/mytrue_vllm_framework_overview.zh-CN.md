# mytrue_vllm 工程完整框架设计说明

## 1. 文档目的

这份文档不是简单重复 `README.md`，也不是把每个源码文件逐行翻译一遍，而是站在“整体框架设计 + 工程落地结构 + 代码调用关系”的角度，对当前 `mytrue_vllm` 项目做一次完整梳理。

这份文档重点解决四个问题：

1. 这个项目整体到底在做什么。
2. 这套推理引擎从入口到 CUDA kernel 的完整执行链路是什么。
3. 当前工程里每个文件夹、每个核心文件、每组核心函数各自负责什么。
4. 各个模块之间是如何衔接的，后续如果要继续扩展或答辩，应该从哪里切入。

和早期的 `llm_implementation_framework.md` 一样，这份文档会先从整体设计入手，再逐步下沉到工程目录、模块职责、关键数据流、关键函数与相互联系，最终形成一张能够直接对照源码阅读的“工程地图”。

---

## 2. 项目总体定位

`mytrue_vllm` 是一个基于 `C++ / CUDA` 实现的、面向 decoder-only 大模型的轻量级高性能推理引擎。它不是训练框架，也不是仅仅调用第三方推理库的外层封装，而是自己实现了请求调度、KV-Cache 管理、模型执行组织、CUDA kernel、运行时验证与性能分析链路。

从当前工程实现来看，这个项目的核心定位可以概括成下面几点：

- 以 `Qwen` 为当前主验证对象，同时沿着共享 decoder-only 主干兼容 `Llama`。
- 以 `Paged KV-Cache` 替代传统连续 KV 布局，复刻 vLLM 的分页思路。
- 以 `Continuous Batching` 替代简单静态 batch，支持混合长短请求的迭代级调度。
- 以 `Chunked Prefill`、`Packed Prefill`、`Decode CUDA Graph`、`Prefill CUDA Graph`、`Packed-Prefill CUDA Graph` 逐步压缩高频小算子的 launch 开销。
- 以 correctness-first 为当前边界，先把框架链路、数据结构、调度机制、执行路径和验证体系搭起来，再逐步做更深的 kernel 优化。

如果从系统分层上看，这个工程大体可以分成六层：

1. `CLI / 脚本入口层`
2. `Engine 控制层`
3. `Scheduler / Metadata 规划层`
4. `GPUWorker / ModelRunner 运行时执行层`
5. `Model / KV-Cache / Weights 模型与显存后端层`
6. `CUDA Kernel 计算层`

整个工程最重要的两条主链路分别是：

- 控制链：`main.cpp -> LLMEngine -> Scheduler -> BatchMetadata / PredictedDecodeMetadata -> BatchExecutionContext`
- 执行链：`BatchExecutionContext -> GPUWorker -> ExecutionMetadataArena -> ModelRunner -> DecoderOnlyModelBase / DecoderLayer -> kernels/*.cu`

---

## 3. 当前工程目录结构

当前 `mytrue_vllm` 的核心目录结构如下：

```text
mytrue_vllm/
├─ CMakeLists.txt
├─ README.md
├─ llm_implementation_framework.md
├─ include/
│  ├─ common/
│  ├─ engine/
│  ├─ kernels/
│  ├─ memory/
│  ├─ model/
│  └─ runtime/
├─ src/
│  ├─ engine/
│  ├─ kernels/
│  ├─ memory/
│  ├─ model/
│  └─ runtime/
├─ scripts/
├─ tests/
│  ├─ cpp/
│  ├─ python/
│  └─ fixtures/
├─ docs/
│  ├─ 框架总览/
│  ├─ 阶段一 ~ 阶段十三/
├─ models/
├─ reports/
└─ build/
```

下面先说明每个顶层目录的作用。

### 3.1 `include/`

`include/` 存放整个推理引擎的头文件声明，是理解工程边界最重要的入口。这里定义了：

- 引擎对外能力
- 请求与调度结构
- KV-Cache 接口与实现类
- 模型抽象接口与具体模型
- 运行时 metadata 结构
- CUDA graph 规划器
- Tensor / DeviceBuffer / Workspace 等基础设施
- CUDA kernel launcher 声明

### 3.2 `src/`

`src/` 存放与 `include/` 对应的实现，是整个工程真正的行为落点。这里完成：

- 请求生成与 batch 调度
- BatchMetadata 与执行上下文构造
- GPUWorker 迭代执行逻辑
- ModelRunner 的 prefill / decode / packed-prefill / graph 执行路径
- PagedKVCache / ContinuousKVCache 的显存管理
- Qwen / Llama 权重加载与模型前向
- CUDA kernel 具体实现

### 3.3 `scripts/`

`scripts/` 负责工程的外部辅助流程，主要包括：

- 模型下载
- tokenizer 输入准备
- HuggingFace 参考生成
- packed-prefill benchmark
- resume metrics 汇总
- Nsight Systems profile 抓取与解析
- 本地验证报告生成
- GPU 显存采样

这部分不是主推理链路本身，但决定了这个工程是否可验证、可 benchmark、可形成可写进简历的指标。

### 3.4 `tests/`

`tests/` 是当前工程 correctness-first 边界的重要保证，分为三部分：

- `tests/cpp/`：核心 C++ 结构、运行时组件、metadata、KV-Cache、graph planner、kernel primitive 的单元测试
- `tests/python/`：CLI 级集成测试、benchmark 脚本测试、报告脚本测试、本地验证链路测试
- `tests/fixtures/`：toy 模型配置、请求样例、prompt 文本、验证输入

### 3.5 `docs/`

`docs/` 里保存了整个项目分阶段推进时积累下来的设计文档、计划书和阶段总结，是这套工程的“研发过程记录层”。其中：

- `docs/框架总览/`：整体架构类文档
- `docs/阶段一 ~ 阶段十三/`：每个阶段的 design / plan / summary

### 3.6 `models/`

本地模型目录。当前可见的主要模型有：

- `Qwen2.5-0.5B-Instruct`
- `Qwen2.5-1.5B-Instruct`

此外测试里还有 `toy_qwen`、`toy_llama` 这类轻量夹具模型路径。

### 3.7 `reports/`

性能与验证结果输出目录。当前已经包含：

- `resume_metrics/`：吞吐、延迟、稳定性、paged-vs-continuous、continuous-vs-static、packed-prefill 等验证结果
- `nsys_hotspot/`：Nsight Systems 抓取后的 profile 与统计 JSON

### 3.8 `build/`

构建产物目录。对理解架构没有直接帮助，但说明当前工程已经具备可编译、可执行、可测试的完整形态。

---

## 4. 整体执行流程

这一部分回答一个最关键的问题：一次推理请求进入系统之后，究竟经历了哪些层。

### 4.1 单请求执行流程

单请求的最短主链如下：

1. `src/main.cpp` 解析命令行参数。
2. 根据 `--model-dir`、`--tokens-json`、`--max-new-tokens`、`--kv-cache-backend` 等参数构造 `GenerationConfig`。
3. `LLMEngine::LoadModel()` 载入模型。
4. `LLMEngine::Generate()` 或 `LLMEngine::GenerateBatch()` 进入执行逻辑。
5. `ModelRunner` 或 `GPUWorker` 负责创建 sequence、准备 KV-Cache、执行 prefill / decode。
6. `DecoderOnlyModelBase` 负责组织 embedding、layer 前向、final norm、lm_head 和 argmax。
7. `DecoderLayer` 在每一层内部调用 RMSNorm、QKV GEMM、RoPE、Attention、MLP 等子过程。
8. `src/kernels/*.cu` 中的 CUDA kernel 或 CPU-host fallback 逻辑完成底层计算。
9. 结果被整理为 `GenerationResult` 或 `BatchGenerationResult`，再被 `main.cpp` 写成 JSON 或输出到终端。

### 4.2 多请求批处理执行流程

多请求 batch 路径是整个工程最核心的部分，其主链如下：

1. `main.cpp` 通过 `ParseBatchRequests()` 读取 `requests.json`。
2. `LLMEngine::GenerateBatch()` 为每个请求创建 `RequestState`。
3. `Scheduler::BuildIterationPlan()` 在每个 iteration 内决定：
   - 哪些请求做 decode
   - 哪些请求做 prefill
   - 每个 prefill chunk 的边界
   - 是否可以构成 packed-prefill group
4. `BatchMetadata::Build()` 把调度结果转换为 batch 级 metadata。
5. `PredictedDecodeBatchMetadata::Build()` 根据 `PagedKVCache::PredictAppendTokenSlot()` 的预测结果构造 decode 预测 metadata。
6. `BuildBatchExecutionContext()` 把上面所有规划数据整理成一次可直接执行的 `BatchExecutionContext`。
7. `GPUWorker::ExecuteIteration()` 根据 context：
   - 通过 `ExecutionMetadataArena::Stage()` 把 metadata 异步下发到 device
   - 判断是否走 eager / decode graph / prefill graph / packed-prefill graph
   - 调用 `ModelRunner` 执行 decode、full prefill、chunked prefill 或 packed-prefill
8. `ModelRunner` 再调用模型主干和 KV-Cache 后端。
9. iteration 结束后，`LLMEngine` 更新各请求状态、写入 trace、回收已完成请求的 paged blocks。
10. 重复直到所有请求完成。

### 4.3 当前工程中的三种 prefill 形态

当前工程里 prefill 并不是单一路径，而是已经分化出三种重要形态：

1. `full prefill`
   - 一次性处理整个 prompt
   - 常用于单请求或整个 prompt 刚好完整进入 batch 的情况
2. `chunked prefill`
   - 把 prompt 切成多个 chunk，逐 iteration 推进
   - 用于连续调度和长 prompt 干扰治理
3. `packed prefill`
   - 把多个请求的 prefill chunk 打包成一组连续 packed tokens
   - 进一步减少对齐浪费，为 CUDA path 和 graph path 提供更紧凑的执行形态

---

## 5. 工程总体模块划分

从实现责任来看，当前工程可以拆成下面几个大模块：

1. `common`：基础类型、CUDA 错误检查、tensor 抽象
2. `engine`：请求对象、请求状态、调度器、总控引擎
3. `memory`：KV-Cache 抽象、continuous backend、paged backend
4. `runtime`：batch metadata、执行上下文、device staging、GPU worker、CUDA graph planner
5. `model`：模型配置、权重读取、decoder-only 统一前向、Qwen/Llama 适配
6. `kernels`：embedding、RMSNorm、RoPE、elementwise、attention、sampling 等 CUDA kernel
7. `scripts`：验证、benchmark、profiling、报告
8. `tests`：单元测试、集成测试、回归测试

下面开始按模块详细展开。

---

## 6. `common` 模块

### 6.1 文件夹作用

`include/common/` 存放整个工程的通用基础设施，虽然文件不多，但很多模块都直接依赖这里的抽象。

### 6.2 文件说明

#### `include/common/types.h`

作用：

- 定义基础数据类型枚举。

核心内容：

- `enum class DType`
  - 表示 tensor 数据类型，当前主要覆盖 `kFloat16`、`kFloat32`、`kInt32`
- `enum class DeviceType`
  - 表示 tensor 所在设备，区分 `kCPU` 与 `kCUDA`

与其他模块关系：

- `runtime/tensor.h` 直接依赖它定义 `TensorView`
- `kernels/launchers.h` 和具体 kernel 实现通过它判断 CPU / CUDA 路径

#### `include/common/cuda_utils.h`

作用：

- 提供统一 CUDA 错误检查宏。

核心内容：

- `MYTRUE_CUDA_CHECK(expr)`
  - 包装 CUDA API 调用
  - 在失败时直接抛出 `std::runtime_error`

与其他模块关系：

- `DeviceBuffer`
- `GemmRunner`
- `PagedKVCache` 的 device path
- 具体 CUDA kernel 调用路径

---

## 7. `engine` 模块

### 7.1 文件夹作用

`engine` 是系统的控制中心，负责把“请求”组织成“可调度、可执行、可回收”的推理过程。

### 7.2 文件说明

#### `include/engine/request.h`

作用：

- 定义一个推理请求在系统中的业务状态。

核心类型：

- `enum class FinishReason`
  - `kNone`
  - `kEos`
  - `kMaxNewTokens`
- `struct Request`
  - 保存 prompt tokens、generated tokens、all tokens、当前长度、最大生成长度、结束状态等

核心函数：

- `void AppendGeneratedToken(std::int32_t token_id)`
  - 将新生成 token 写入 `generated_token_ids` 与 `all_token_ids`
  - 同步更新 `num_generated_tokens`、`cur_seq_len`

关系：

- 被 `RequestState` 持有
- 被 `LLMEngine` 在迭代结束后更新

#### `include/engine/request_state.h`

作用：

- 在 `Request` 之上再补一层“运行时调度状态”。

核心类型：

- `enum class SchedulerState`
  - `kWaitingPrefill`
  - `kRunningPrefill`
  - `kReadyDecode`
  - `kFinished`
- `struct RequestState`
  - 包含 `Request`
  - 包含 prefill 已消耗 token 数
  - 包含 arrival order / arrival iteration
  - 包含 paged sequence id
  - 包含 admission / first-token / finish 时间戳

核心函数：

- `static RequestState FromRequest(...)`
  - 从普通 request 构造调度态 request
- `std::int32_t RemainingPromptTokens() const`
  - 计算还有多少 prompt token 未被 prefill
- `bool HasPendingPrefill() const`
  - 判断是否还有待处理 prompt
- `bool IsDecodeReady() const`
  - 判断是否已经可以进入 decode
- `bool IsFinished() const`
  - 判断请求是否结束

关系：

- `Scheduler` 直接以它为输入
- `LLMEngine::GenerateBatch()` 维护整个 `RequestState` 数组

#### `include/engine/scheduler.h`

作用：

- 根据当前请求状态决定每个 iteration 要做什么。

核心类型：

- `struct SchedulerConfig`
  - `max_running_requests`
  - `max_batch_tokens`
  - `prefill_chunk_tokens`
- `struct PrefillChunk`
  - 描述一个请求此次要 prefill 的 token 区间
- `struct PackedPrefillSegment`
  - 描述 packed group 内单个 segment 对应哪个请求、哪个 chunk 区间、映射到 packed token 的哪个子区间
- `struct PackedPrefillGroup`
  - 描述整组 packed-prefill
- `struct IterationPlan`
  - 一个 iteration 的完整调度结果

核心函数：

- `Scheduler(SchedulerConfig cfg)`
  - 校验调度参数合法性
- `const SchedulerConfig& config() const`
  - 返回调度配置
- `IterationPlan BuildIterationPlan(const std::vector<RequestState*>& requests) const`
  - 调度主函数
  - 先筛出 decode candidate、running-prefill candidate、waiting-prefill candidate
  - 受 `max_running_requests` 和 `max_batch_tokens` 限制
  - 为每个 prefill 请求切出 chunk
  - 再通过内部 `BuildPackedPrefillGroups()` 生成 packed group

关系：

- 上游由 `LLMEngine` 调用
- 下游产出 `IterationPlan` 给 `BatchMetadata`

#### `include/engine/llm_engine.h`

作用：

- 整个推理引擎的总控入口。

核心结构：

- `GenerationConfig`
  - 控制 max_new_tokens、eos、prefill chunk 大小、KV backend、packed-prefill mode、graph mode
- `GenerationStep`
  - 记录单步输出 trace
- `GenerationResult`
  - 单请求结果
- `BatchRequestInput`
  - 批请求输入
- `RequestValidationTrace`
  - 单请求 admission / TTFT / TPOT / finish 等验证字段
- `BatchValidationSummary`
  - 整体批次的验证字段和 paged runtime 统计
- `BatchIterationTrace`
  - 最重要的迭代 trace 结构，记录每轮 batch 的 decode/prefill/packed/graph/metadata/kv 统计
- `BatchGenerationResult`
  - 整个批处理结果

核心函数：

- `void LoadModel(const std::string& model_dir)`
  - 加载模型并默认初始化 `GPUWorker`
- `BatchGenerationResult GenerateBatch(...)`
  - 批量推理主入口
- `GenerationResult Generate(...)`
  - 单请求推理主入口
- `void EnsureGPUWorkerLoaded()`
  - 懒加载 GPUWorker，保证 batch 路径使用 heavyweight GPU backend
- `void EnsureModelRunnerLoaded()`
  - 懒加载 ModelRunner，保证单请求路径可直接调用 model runner

关系：

- `main.cpp` 直接依赖它
- 它又依赖 `Scheduler`、`GPUWorker`、`ModelRunner`

### 7.3 `src/engine/` 实现说明

#### `src/engine/request.cpp`

- 实现 `Request::AppendGeneratedToken()`

#### `src/engine/request_state.cpp`

- 实现 `FromRequest()`
- 实现剩余 prompt、是否 decode ready、是否完成等查询逻辑

#### `src/engine/scheduler.cpp`

- 实现 `BuildPackedPrefillGroups()`
- 实现 `Scheduler::BuildIterationPlan()`
- 这里是 continuous batching、chunked prefill、packed-prefill 形状规划的第一落点

#### `src/engine/llm_engine.cpp`

这是整个工程最重要的控制实现文件之一。

核心内部辅助函数：

- `MakeRequest(...)`
  - 从 batch 输入构造内部 request
- `AppendGenerationStep(...)`
  - 把模型输出转成简化 trace
- `RequestStateForSlot(...)`
  - 通过 request_slot 找回 `RequestState`
- `RequestResultForSlot(...)`
  - 通过 request_slot 找回结果对象
- `TotalReservedTokens(...)`
  - 计算此次运行需要的 token 容量上界
- `PackedPrefillTokenCount(...)`
  - 统计 packed-prefill token 总数
- `RequestHasArrived(...)`
  - 处理动态到达
- `ShouldPreferOrdinaryPrefillGraphPlan(...)`
  - 判定是否优先走普通 prefill graph 方案
- `TracePrefillMode(...)`
  - 把 prefill mode 枚举转成 trace 文本
- `NowSteadyMicros()` / `NormalizeEndMicros(...)`
  - 采样时间戳并规范化持续时间

核心成员函数：

- `LLMEngine::LoadModel()`
- `LLMEngine::GenerateBatch()`
- `LLMEngine::Generate()`

其中 `GenerateBatch()` 的职责尤其关键：

1. 检查 config
2. 准备 `GPUWorker`
3. 为每个请求创建 sequence
4. 初始化 `RequestState`
5. 每一轮调用 `Scheduler`
6. 构造 `BatchMetadata`
7. 构造 `PredictedDecodeBatchMetadata`
8. 构造 `BatchExecutionContext`
9. 调用 `GPUWorker::ExecuteIteration()`
10. 根据执行结果更新请求状态
11. 回收已结束请求的 paged blocks
12. 汇总 iteration trace 与 validation summary

---

## 8. `memory` 模块

### 8.1 文件夹作用

`memory` 负责 KV-Cache 抽象与实现，是这个项目和传统 naive 连续显存实现最本质的差异点之一。

### 8.2 文件说明

#### `include/memory/kv_cache_backend.h`

作用：

- 提供 KV backend 统一抽象接口。

核心内容：

- `enum class KVCacheBackendType`
  - `kContinuous`
  - `kPaged`
- `class KVCacheBackend`
  - `Allocate(...)`
  - `num_layers()`
  - `max_seq_len()`
  - `seq_len()`
  - `Reset()`

关系：

- `ModelRunner` 持有 `std::unique_ptr<KVCacheBackend>`
- `ContinuousKVCache` 和 `PagedKVCache` 都实现该接口

#### `include/memory/continuous_kv_cache.h`

作用：

- 提供回归基线用的连续 KV-Cache 实现。

核心类型：

- `struct LayerKVCache`
  - 单层 K/V host buffer
- `class ContinuousKVCache`
  - 传统连续布局

核心函数：

- `Allocate(...)`
- `Layer(...)`
- `SetSeqLen(...)`
- `Reset()`

关系：

- 主要被早期单请求路径和 regression 用例使用
- 也是和 `PagedKVCache` 做 A/B 的基础参照

#### `include/memory/paged_kv_cache.h`

作用：

- 当前工程最核心的显存管理组件，负责分页 KV。

核心类型：

- `struct PagedLayerKVCache`
  - 单层分页 K/V host pool + device pool
- `struct TokenBlockLocation`
  - 某个 token 落在哪个 logical block / physical block / block offset
- `struct PagedSequenceState`
  - 一个 sequence 当前的逻辑块映射和长度
- `struct PredictedAppendResult`
  - decode 预测 append 结果
- `struct PagedKVRuntimeStats`
  - 运行时统计，如 block 数、live token、slack token、allocation count

核心函数：

- `Allocate(...)`
  - 分配分页 KV 池
- `CreateSequence()`
  - 创建独立 sequence
- `ReleaseSequence(...)`
  - 释放 sequence 占用的 physical blocks
- `AppendTokenSlot(...)`
  - 为新 token 分配槽位
- `PredictAppendTokenSlot(...)`
  - 预测 decode 后 block table 如何变化
- `RestoreSequenceState(...)`
  - 从外部恢复 sequence 的逻辑块映射
- `TokenLocation(...)`
  - 查询 token 的 block 位置
- `physical_block_for_logical_block(...)`
  - logical 到 physical 的映射查询
- `WriteToken(...)`
  - host 路径写入 K/V
- `EnableDeviceMirror()`
  - 开启 device mirror
- `LayerKeyDeviceTensor(...)` / `LayerValueDeviceTensor(...)`
  - 暴露 device tensor 视图
- `WriteTokenDevice(...)`
  - CUDA 路径直接写入 paged KV
- `MaterializeLayerDense(...)`
  - 将分页 K/V 还原成 dense 视图，便于验证和某些 CPU 路径使用
- `SequencePhysicalBlocks(...)`
  - 返回 sequence 的 physical block 表
- `PhysicalBlocksForTokenRange(...)`
  - 返回 token 范围对应的 physical blocks
- `RuntimeStats()`
  - 汇总分页运行时指标
- `Reset()`

私有辅助函数：

- `AllocatePhysicalBlock()`
- `GetSequenceState()`
- `ResetFreeBlocks()`
- `PoolOffset()`
- `EnsureLayerHostSynchronized()`

关系：

- `GPUWorker` 和 `ModelRunner` 都围绕它组织 decode/prefill
- `PredictedDecodeBatchMetadata` 直接依赖 `PredictAppendTokenSlot()`
- `DecoderLayer` 的 paged attention 路径直接用它提供的 device tensor 与 block table

### 8.3 `src/memory/` 实现说明

#### `src/memory/continuous_kv_cache.cpp`

实现连续 KV 的分配、访问和 reset。

#### `src/memory/paged_kv_cache.cpp`

这是 paged memory 核心实现文件，完成：

- block 池初始化
- sequence 生命周期管理
- logical block 到 physical block 的映射维护
- token append 预测
- host/device 双视图维护
- paged KV 写入
- paged runtime 指标统计

---

## 9. `runtime` 模块

### 9.1 文件夹作用

`runtime` 是整个工程的执行编排层。它把调度器给出的计划转化成真正能下发到 GPU 上执行的上下文，并负责 metadata staging、执行路径选择、graph 规划和结果回传。

### 9.2 文件说明

#### `include/runtime/tensor.h`

作用：

- 定义一个轻量级 `TensorView`。

核心字段：

- `data`
- `dtype`
- `device`
- `shape`
- `stride`

关系：

- 所有 kernel launcher 都围绕 `TensorView` 工作

#### `include/runtime/tensor_view_utils.h`

作用：

- 快速构造 CPU/CUDA tensor view。

核心函数：

- `MakeCpuTensor(...)`
- `MakeCudaTensor(...)`

关系：

- 模型层和 kernel 层构造 launcher 参数时常用

#### `include/runtime/device_buffer.h`

作用：

- 封装 `cudaMalloc/cudaMemcpy/cudaFree` 风格的 device buffer 生命周期。

核心函数：

- `AllocateBytes(...)`
- `ReserveBytes(...)`
- `CopyFromHost(...)`
- `CopyFromHostAsync(...)`
- `CopyToHost(...)`
- `CopyToHostAsync(...)`
- `data()`
- `size_bytes()`

关系：

- `PagedKVCache`
- `ExecutionMetadataArena`
- `DecoderLayer`
- `DecoderOnlyModelBase`
- `ModelRunner`

#### `include/runtime/workspace_manager.h`

作用：

- 管理临时 workspace buffer。

核心函数：

- `void* Request(std::size_t bytes)`
  - 申请或扩容临时 device buffer

关系：

- `DecoderLayer` 内部前向计算反复使用

#### `include/runtime/gemm_runner.h`

作用：

- 封装 cuBLAS GEMM。

核心函数：

- `MatMulFp32(...)`
- `MatMulFp32(..., cudaStream_t stream)`

关系：

- `DecoderLayer` 的各种线性层投影都通过它做矩阵乘

#### `include/runtime/attention_metadata.h`

作用：

- 定义 decode 和 packed-prefill attention 所需的 metadata 视图。

核心类型：

- `DecodeAttentionMetadata`
- `OwnedDecodeAttentionMetadata`
- `PackedPrefillAttentionMetadata`
- `PackedPrefillCudaKernelMode`
- `PackedPrefillCudaKernelVariant`
- `PackedPrefillDeviceTransferStats`
- `OwnedPackedPrefillAttentionMetadata`

核心函数：

- `MakeDecodeAttentionMetadata(...)`
  - 从 `BatchMetadata` 中提取 decode attention view
- `BuildOwnedDecodeAttentionMetadata(...)`
  - 从 `PagedKVCache` 直接构建 owned decode metadata
- `BuildOwnedDecodeAttentionMetadataFromBlockTable(...)`
  - 用现成 block table 构造 metadata

关系：

- `ModelRunner::RunDecodeStep()`
- `DecoderLayer::ForwardDecodePaged()`
- `DecoderLayer::ForwardPrefillPagedPackedGroup*()`
- `kernels/paged_attention.cu`

#### `include/runtime/batch_metadata.h`

作用：

- 把 `IterationPlan` 转换成 batch 级 metadata。

核心类型：

- `BatchKind`
- `DecodeMetadataEntry`
- `PrefillMetadataEntry`
- `BatchMetadata`

核心函数：

- `Build(...)`
  - 根据调度结果和 sequence block table 生成 decode/prefill metadata
- `Reset()`
- 一系列 getter
- `ToString(BatchKind)`

关系：

- 上游是 `Scheduler`
- 下游是 `PredictedDecodeBatchMetadata` 和 `BuildBatchExecutionContext()`

#### `include/runtime/predicted_decode_metadata.h`

作用：

- 为 decode 路径准备“预测后的下一步 block table”。

核心类型：

- `PredictedDecodeEntry`
- `PredictedDecodeBatchMetadata`

核心函数：

- `Build(...)`
  - 用 `BatchMetadata + PredictAppendTokenSlot()` 构造预测 decode metadata
- `Reset()`
- `MakePredictedDecodeAttentionMetadata(...)`
  - 直接生成 decode attention view

关系：

- 这是 paged decode 预测调度非常关键的一层
- `GPUWorker` 与 `BuildBatchExecutionContext()` 都依赖它

#### `include/runtime/batch_execution_context.h`

作用：

- 把 batch metadata 真正整理成一次执行所需的完整 host-side 执行上下文。

核心类型：

- `PrefillExecutionMode`
- `DecodeExecutionEntry`
- `PrefillExecutionEntry`
- `DecodeHostMetadataBuffer`
- `PrefillHostMetadataBuffer`
- `PackedPrefillExecutionGroup`
- `PackedPrefillHostMetadataBuffer`
- `BatchExecutionContext`

核心函数：

- `std::string ToString(PrefillExecutionMode mode)`
- `void Validate() const`
  - 校验 decode/prefill/packed-prefill 三套 metadata 缓冲的一致性
- `std::size_t SerializedMetadataBytes() const`
  - 统计 metadata 总字节数
- `BuildBatchExecutionContext(...)`
  - 最关键函数之一
  - 将 plan、request state、batch metadata、predicted metadata 融合成一次执行上下文

关系：

- 上游：`LLMEngine`
- 下游：`GPUWorker::ExecuteIteration()`

#### `include/runtime/execution_metadata_arena.h`

作用：

- 统一管理 metadata 的 device staging。

核心类型：

- `MetadataTransferStats`
- `DecodeDeviceMetadataView`
- `PrefillDeviceMetadataView`
- `PackedPrefillDeviceMetadataView`

核心函数：

- `Stage(const BatchExecutionContext&, cudaStream_t stream)`
  - 将 batch metadata 复制到 device
- `Stage(const SingleFullPrefillExecutionContext&, cudaStream_t stream)`
  - 将 full-prefill metadata 复制到 device
- `decode_view()`
- `prefill_view()`
- `packed_prefill_view()`
- `stats()`
- `decode_block_tables_buffer()`

关系：

- `GPUWorker` 和 `ModelRunner` 通过它实现 metadata 批量下发
- 这是“BatchMetadata 异步批量下发”的最直接实现落点

#### `include/runtime/staged_decode_metadata.h`

作用：

- 把已下发到 device 的 decode metadata 重新 materialize 回 host owned 结构。

核心类型：

- `StagedDecodeExecutionMetadataEntry`
- `StagedDecodeExecutionMetadataBatch`

核心函数：

- `MaterializeStagedDecodeMetadata(...)`
- 带 `cudaStream_t` 的异步版本

关系：

- `GPUWorker` 某些路径会把 staged metadata 再次整理成 host-owned 结构以复用已有模型接口

#### `include/runtime/staged_prefill_metadata.h`

作用：

- 与 `staged_decode_metadata` 类似，但面向 prefill 和 packed-prefill。

核心类型：

- `StagedPrefillExecutionMetadataEntry`
- `StagedPackedPrefillGroup`
- `StagedPrefillExecutionMetadataBatch`

核心函数：

- `MaterializeStagedPrefillMetadata(...)`
- 普通 prefill 版本
- packed-prefill 版本
- stream 版本

关系：

- `GPUWorker` 处理 chunked/full/packed-prefill 时都会用到

#### `include/runtime/full_prefill_execution_context.h`

作用：

- 单请求 full-prefill 的独立 metadata 上下文。

核心类型：

- `FullPrefillHostMetadataBuffer`
- `SingleFullPrefillExecutionContext`

核心函数：

- `Validate()`
- `SerializedMetadataBytes()`
- `BuildSingleFullPrefillExecutionContext(...)`

关系：

- `ModelRunner::RunPrefill()` 的 owned staged full-prefill 路径依赖它

#### `include/runtime/cuda_graph_runner.h`

作用：

- 管理 decode-only CUDA graph 的 shape key、warmup、capture、replay 判定。

核心类型：

- `DecodeCudaGraphMode`
- `DecodeCudaGraphTelemetry`
- `DecodeGraphKey`
- `DecodeGraphPlanDecision`
- `DecodeGraphCacheEntry`
- `DecodeGraphKeyHasher`
- `DecodeGraphPlannedRun`
- `DecodeGraphPlanner`
- `CudaGraphRunner`

核心函数：

- `DecodeGraphPlanner::ObserveKey(...)`
- `MarkCaptured(...)`
- `Invalidate(...)`
- `CudaGraphRunner::Plan(...)`
  - 根据 staged decode batch 和 mode 返回本轮 graph 规划结果

关系：

- `GPUWorker::ExecuteIteration()` 用它决定 decode-only iteration 是否 graph 化

#### `include/runtime/prefill_cuda_graph_runner.h`

作用：

- 为 prefill-only 与 packed-prefill-only 提供 graph planner。

核心类型：

- `PrefillCudaGraphMode`
- `PackedPrefillCudaGraphMode`
- `PrefillCudaGraphTelemetry`
- `PackedPrefillCudaGraphTelemetry`
- `PrefillGraphShapeInput`
- `PackedPrefillGraphShapeInput`
- `PrefillGraphKey`
- `PackedPrefillGraphKey`
- `PrefillGraphPlanDecision`
- `PackedPrefillGraphPlanDecision`
- `PrefillGraphPlanner`
- `PackedPrefillGraphPlanner`
- `PrefillCudaGraphRunner`
- `PackedPrefillCudaGraphRunner`

核心函数：

- `BuildKey(...)`
- `Plan(...)`
- `MarkCaptured(...)`
- `Invalidate(...)`

关系：

- `GPUWorker::ExecuteIteration()` 中普通 prefill graph 和 packed-prefill graph 的规划核心

#### `include/runtime/gpu_worker.h`

作用：

- 批处理执行总控器，是 batch path 的真正执行中枢。

核心类型：

- `DecodeExecutionOutput`
- `PrefillExecutionOutput`
- `IterationExecutionResult`
- `GPUWorker`

核心函数：

- `LoadModel(...)`
  - 初始化内部 `ModelRunner`
- `Prepare(...)`
  - 准备 KV backend
- `CreateSequence()`
- `ReleaseSequence(...)`
- `PredictAppendTokenSlot(...)`
- `SequencePhysicalBlocks(...)`
- `PhysicalBlocksForTokenRange(...)`
- `SetPackedPrefillExecutionMode(...)`
- `SetPackedPrefillCudaKernelMode(...)`
- `SetPrefillCudaGraphMode(...)`
- `SetPackedPrefillCudaGraphMode(...)`
- `SetDecodeCudaGraphMode(...)`
- `PagedRuntimeStats() const`
- `IterationExecutionResult ExecuteIteration(const BatchExecutionContext& context)`
  - 整个 batch iteration 的执行主入口

私有函数：

- `ExecuteDecodeEntriesEager(...)`
- `ExecutePrefillEntriesEager(...)`
- `OnStagedPrefillBatchMaterialized(...)`

关系：

- 上游：`LLMEngine`
- 下游：`ExecutionMetadataArena`、`CudaGraphRunner`、`PrefillCudaGraphRunner`、`ModelRunner`

#### `include/runtime/model_runner.h`

作用：

- 对单次模型计算进行编排，是模型层和运行时层之间的桥梁。

核心类型：

- `PackedPrefillExecutionMode`
- `FullPrefillExecutionTrace`
- `PackedPrefillSegmentExecutionInput`
- `PackedPrefillGroupExecutionInput`
- `PackedPrefillSegmentExecutionOutput`
- `PackedPrefillGroupExecutionOutput`
- `ModelRunner`

核心函数：

- `Load(...)`
  - 加载模型
- `Prepare(...)`
  - 准备 KV backend 与执行态
- `CreateSequence()`
- `ReleaseSequence(...)`
- `RunPrefill(...)`
  - full prefill 主路径
- `RunPrefillChunk(...)`
  - chunked prefill 主路径
- `RunPrefillGraphBatch(...)`
  - prefill CUDA graph batch 路径
- `RunPackedPrefillGroup(...)`
  - packed-prefill 执行主路径
- `SetPackedPrefillExecutionMode(...)`
- `SetPackedPrefillCudaKernelMode(...)`
- `RunDecodeStep(...)`
  - decode 主路径
- `RunDecodeGraphBatch(...)`
  - decode CUDA graph batch 路径
- `PredictAppendTokenSlot(...)`
- `paged_block_tokens() const`
- `RestorePagedSequenceState(...)`
- `SequencePhysicalBlocks(...)`
- `PhysicalBlocksForTokenRange(...)`
- `PagedRuntimeStats() const`
- `RunDecodeGraphEntryForTest(...)`
- `config() const`

私有关键函数：

- `GetModel()`
- `GetKVCacheBackend()`
- `ResetFullPrefillTrace()`
- `RecoverOwnedPrefillFailureNoThrow()`
- `RunPrefillDirect(...)`
- `RunPrefillChunkDirect(...)`
- `EnsureDecodeGraphTestBuffersCapacity(...)`
- `StageDecodeGraphHostInput(...)`
- `ReadBackDecodeGraphEntryResult(...)`

关系：

- 上游：`GPUWorker`、`LLMEngine::Generate()`
- 下游：`CausalLMModel`、`PagedKVCache / ContinuousKVCache`

### 9.3 `src/runtime/` 实现说明

#### `src/runtime/batch_metadata.cpp`

- 实现 `BatchKind` 推断
- 实现 `BatchMetadata::Build()`
- 负责把 decode 与 prefill 的 metadata 展平成紧凑数组

#### `src/runtime/predicted_decode_metadata.cpp`

- 实现预测 block table 的拼接与 decode attention metadata 生成

#### `src/runtime/batch_execution_context.cpp`

这是 metadata 规划到执行上下文落地的关键文件。

核心实现内容：

- `ValidatePromptChunkBounds(...)`
- `CoversWholePromptSpan(...)`
- `BatchExecutionContext::Validate()`
- `BatchExecutionContext::SerializedMetadataBytes()`
- `BuildBatchExecutionContext(...)`

特别重要的是 `Validate()`，它会检查：

- decode block table indptr 是否单调
- prefill chunk 范围是否合法
- prefill mode 是否和 chunk span 匹配
- packed-prefill group / token indptr / segment metadata 是否一致

这相当于整套 batch metadata 的“最后一道结构正确性保护”。

#### `src/runtime/execution_metadata_arena.cpp`

- 实现各种 metadata buffer 的 device 分配、扩容和异步拷贝
- 汇总 `metadata_bytes`、`metadata_copy_count`、`device_buffer_resized`

#### `src/runtime/staged_decode_metadata.cpp`

- 把 staged decode metadata 从 device 还原到 host-owned 结构

#### `src/runtime/staged_prefill_metadata.cpp`

- 把 staged prefill / packed-prefill metadata 从 device 还原到 host-owned 结构

#### `src/runtime/full_prefill_execution_context.cpp`

- 为 full-prefill 独立 staged metadata 路径提供构建和校验能力

#### `src/runtime/device_buffer.cpp`

- 负责 device buffer 生命周期管理

#### `src/runtime/workspace_manager.cpp`

- 实现可复用 workspace buffer 申请

#### `src/runtime/gemm_runner.cpp`

- 封装 cuBLAS matmul 调用和 stream 绑定

#### `src/runtime/cuda_graph_runner.cpp`

- 实现 decode graph key 哈希
- 实现 warmup / capture / replay / LRU 驱逐逻辑

#### `src/runtime/prefill_cuda_graph_runner.cpp`

- 实现普通 prefill graph 与 packed-prefill graph 两套 planner
- 逻辑与 decode graph 平行，但 shape key 更复杂

#### `src/runtime/gpu_worker.cpp`

这是整个 batch 运行时的第二个核心文件。

关键职责：

1. 管理 metadata stream 和 compute stream
2. 管理 metadata_ready_event 与 packed_prefill_handoff_event
3. 组织 eager path 与 graph path 的执行选择
4. 管理 paged runtime 统计
5. 统一收集 decode/prefill/graph/device-transfer telemetry

关键函数：

- `GPUWorker::LoadModel(...)`
- `GPUWorker::Prepare(...)`
- `GPUWorker::CreateSequence()`
- `GPUWorker::ReleaseSequence(...)`
- `GPUWorker::PredictAppendTokenSlot(...)`
- `GPUWorker::ExecuteDecodeEntriesEager(...)`
- `GPUWorker::ExecutePrefillEntriesEager(...)`
- `GPUWorker::ExecuteIteration(...)`

其中 `ExecuteIteration()` 是整套 batch 执行的真正核心：

- 判断 batch kind
- stage metadata
- materialize staged metadata
- 判断 eager / graph
- 调用 `ModelRunner`
- 回填 iteration 级 trace 与 telemetry

#### `src/runtime/model_runner.cpp`

这是模型执行编排层的核心实现文件。

它主要负责：

- 加载模型与 KV backend
- 组织 full prefill / chunked prefill / packed-prefill / decode
- 组织 graph path 的 host input staging 和结果回读
- 管理单请求 full-prefill 的 owned staged metadata 路径

这是连接“运行时”和“模型主干”的最关键桥梁。

---

## 10. `model` 模块

### 10.1 文件夹作用

`model` 负责模型结构本身的抽象与实现，包括：

- 模型配置解析
- safetensors 读取
- 权重组织
- decoder-only 主干
- Qwen / Llama 兼容
- 单层 decoder 前向

### 10.2 文件说明

#### `include/model/model_config.h`

作用：

- 定义模型结构配置。

核心类型：

- `ModelFamily`
  - `kUnknown`
  - `kQwen`
  - `kLlama`
- `ModelConfig`
  - hidden size
  - intermediate size
  - layer 数
  - attention heads
  - kv heads
  - vocab size
  - max position
  - rms norm eps
  - rope theta

核心函数：

- `ModelConfig LoadModelConfig(const std::string& path)`
  - 从模型目录读取配置

关系：

- `WeightLoader`
- `QwenModel`
- `LlamaModel`
- `PagedKVCache`
- `DecoderLayer`

#### `include/model/safetensors_reader.h`

作用：

- 提供 safetensors 文件读取器。

核心类型：

- `TensorDescriptor`
- `SafeTensorsReader`

核心函数：

- `SafeTensorsReader(const std::string& path)`
- `const TensorDescriptor& Get(const std::string& name) const`
- `bool Contains(const std::string& name) const`
- `const std::uint8_t* DataPtr(const TensorDescriptor& desc) const`

关系：

- `weight_loader.cpp` 依赖它解析模型权重

#### `include/model/weight_loader.h`

作用：

- 定义 host 权重组织结构和权重加载接口。

核心类型：

- `HostTensor`
- `DecoderLayerWeights`
- `DecoderOnlyWeights`
- `QwenWeights`
- `LlamaWeights`

核心函数：

- `LoadQwenWeights(...)`
- `LoadLlamaWeights(...)`

关系：

- `QwenModel::Load()`
- `LlamaModel::Load()`

#### `include/model/causal_lm_model.h`

作用：

- 提供 decoder-only 模型统一抽象接口。

核心类型：

- `ModelStepOutput`
- `PackedPrefillSegmentForwardInput`
- `PrefillGraphBatchHostInput`
- `PrefillGraphBatchDeviceView`
- `PrefillGraphBatchResultView`
- `DecodeGraphBatchHostInput`
- `DecodeGraphBatchLayout`
- `DecodeGraphBatchDeviceView`
- `DecodeGraphEntryResult`
- `DecodeGraphEntryResultView`
- `class CausalLMModel`

核心虚函数：

- `Load(...)`
- `ForwardPrefillArgmax(...)`
- `ForwardPrefillChunkArgmax(...)`
- `ForwardPrefillChunkTokensArgmax(...)`
- `ForwardPrefillGraphBatchArgmax(...)`
- `ForwardPackedPrefillGroupArgmax(...)`
- `ForwardPackedPrefillGroupArgmaxDevice(...)`
- `ForwardDecodeArgmax(...)`
- `ForwardDecodeGraphEntry(...)`
- `config() const`

关系：

- `ModelRunner` 面向的是这个抽象，而不是直接面向 `QwenModel` 或 `LlamaModel`

#### `include/model/decoder_only_model_base.h`

作用：

- 提供 `QwenModel` 和 `LlamaModel` 共用的 decoder-only 主干实现。

核心函数：

- `ForwardPrefillArgmax(...)`
- `ForwardPrefillChunkArgmax(...)`
- `ForwardPrefillChunkTokensArgmax(...)`
- `ForwardPrefillGraphBatchArgmax(...)`
- `ForwardPackedPrefillGroupArgmax(...)`
- `ForwardPackedPrefillGroupArgmaxDevice(...)`
- `ForwardDecodeArgmax(...)`
- `ForwardDecodeGraphEntry(...)`
- `CopyVectorToDeviceBuffer(...)`

关系：

- `QwenModel` 和 `LlamaModel` 都只在其上做 load 阶段的架构差异处理
- 真正的数学主链在这个类和 `DecoderLayer` 里

#### `include/model/decoder_layer.h`

作用：

- 定义单层 decoder block 的计算。

核心类型：

- `DeviceLinear`
  - 保存 device 上的线性层权重和 bias
- `DecoderLayer`

核心函数：

- `DeviceLinear::LoadFromHost(...)`
- `DeviceLinear::LoadFromFloatMatrix(...)`
- `DecoderLayer::Load(...)`
- `ForwardPrefill(...)`
- `ForwardDecode(...)`
- `ForwardPrefillPaged(...)`
- `ForwardPrefillPagedChunk(...)`
- `ForwardPrefillPagedPackedGroup(...)`
- `ForwardPrefillPagedPackedGroupDevice(...)`
- `ForwardDecodePaged(...)`
- `ForwardDecodePagedDevice(...)`

关系：

- `DecoderOnlyModelBase` 在 layer 维度上反复调用它
- 它内部直接调用 `GemmRunner` 和各类 CUDA launcher

#### `include/model/qwen_model.h`

作用：

- Qwen 具体模型类型。

核心函数：

- `void Load(const std::string& model_dir) override`

关系：

- 主要职责是把 Qwen 权重加载到共享 decoder-only 主干

#### `include/model/llama_model.h`

作用：

- Llama 具体模型类型。

核心函数：

- `void Load(const std::string& model_dir) override`

关系：

- 也是在共享 decoder-only 主干上做适配

### 10.3 `src/model/` 实现说明

#### `src/model/model_config.cpp`

- 负责读取模型配置并判定 family

#### `src/model/safetensors_reader.cpp`

- 解析 safetensors header、tensor 描述和底层 byte span

#### `src/model/weight_loader.cpp`

- 把 safetensors 中的张量映射成 `HostTensor`
- 组织出 layer weights / lm head / embedding / norm 等结构

#### `src/model/qwen_model.cpp`

- 用 `LoadQwenWeights()` 读取 Qwen 权重
- 初始化共享 decoder-only 模型主干

#### `src/model/llama_model.cpp`

- 用 `LoadLlamaWeights()` 读取 Llama 权重
- 初始化共享 decoder-only 模型主干

#### `src/model/decoder_only_model_base.cpp`

这是整个模型主干实现的最核心文件之一。

负责：

- embedding gather
- 逐层 prefill / chunked-prefill / packed-prefill / decode 前向
- final norm
- lm_head
- greedy argmax
- decode graph entry 执行
- graph batch 输入与输出组织

#### `src/model/decoder_layer.cpp`

这是单层计算最核心的实现文件。

负责：

- 输入 RMSNorm
- Q/K/V/O 四组线性投影
- RoPE
- dense attention / paged attention / packed-prefill attention
- MLP gate/up/down
- residual add
- device path decode/prefill

如果说 `DecoderOnlyModelBase` 负责“整条模型主干怎么串”，那 `DecoderLayer` 负责“每一层内部怎么算”。

---

## 11. `kernels` 模块

### 11.1 文件夹作用

`kernels` 是底层 CUDA 计算层，对上承接 `DecoderLayer`，对下直接落到 CUDA kernel。

### 11.2 文件说明

#### `include/kernels/launchers.h`

作用：

- 对外统一暴露 kernel launcher 接口。

核心函数分组：

- embedding
  - `LaunchEmbeddingGather(...)`
  - `LaunchEmbeddingGatherDeviceIds(...)`
- normalization
  - `LaunchRmsNorm(...)`
- positional encoding
  - `LaunchRoPE(...)`
  - `LaunchRoPEDevicePositions(...)`
- elementwise
  - `LaunchAddBias(...)`
  - `LaunchResidualAdd(...)`
  - `LaunchSiluMul(...)`
- attention
  - `LaunchDenseAttentionPrefill(...)`
  - `LaunchDenseAttentionDecode(...)`
  - `LaunchPagedAttentionDecode(...)`
  - `LaunchPagedAttentionDecodeDevice(...)`
  - `LaunchPagedAttentionPrefill(...)`
  - `LaunchPagedAttentionPackedPrefill(...)`
  - `PackedPrefillSpecializedKernelSupported(...)`
- KV 写入
  - `LaunchPagedKVWriteTokenDevice(...)`
- sampling
  - `LaunchGreedyArgmax(...)`
  - `LaunchGreedySampleForTest(...)`

关系：

- `DecoderLayer` 几乎直接依赖全部这些 launcher

### 11.3 `src/kernels/` 实现说明

#### `src/kernels/embedding.cu`

作用：

- 实现 embedding gather。

核心内容：

- `EmbeddingGatherKernel`
- `LaunchEmbeddingGather(...)`
- `LaunchEmbeddingGatherDeviceIds(...)`

#### `src/kernels/rmsnorm.cu`

作用：

- 实现 RMSNorm。

核心内容：

- `RmsNormKernel`
- `LaunchRmsNorm(...)`

#### `src/kernels/rope.cu`

作用：

- 实现旋转位置编码。

核心内容：

- `RotaryKernel`
- `LaunchRoPE(...)`
- `LaunchRoPEDevicePositions(...)`

#### `src/kernels/elementwise.cu`

作用：

- 实现 elementwise 基元。

核心内容：

- `AddBiasKernel`
- `ResidualAddKernel`
- `SiluMulKernel`
- `LaunchAddBias(...)`
- `LaunchResidualAdd(...)`
- `LaunchSiluMul(...)`

#### `src/kernels/dense_attention.cu`

作用：

- 实现 dense prefill / dense decode attention。

核心内容：

- `LaunchDenseAttentionPrefill(...)`
- `LaunchDenseAttentionDecode(...)`

#### `src/kernels/paged_attention.cu`

这是当前 kernel 层最关键的实现文件之一。

负责：

- paged KV 的 token 写入
- paged decode attention
- paged prefill attention
- packed-prefill attention baseline path
- packed-prefill attention specialized kernel path

关键内部 kernel / helper：

- `PagedTokenHeadPtr(...)`
- `DenseTokenHeadPtr(...)`
- `PagedTokenHeadOffset(...)`
- `WritePagedKVTokenDeviceKernel`
- `PagedAttentionDecodeDeviceKernel`
- `PagedAttentionPackedPrefillBaselineKernel`
- `PagedAttentionPackedPrefillSpecializedKernel`

对外 launcher：

- `LaunchPagedAttentionDecode(...)`
- `LaunchPagedKVWriteTokenDevice(...)`
- `LaunchPagedAttentionDecodeDevice(...)`
- `LaunchPagedAttentionPrefill(...)`
- `LaunchPagedAttentionPackedPrefill(...)`

#### `src/kernels/sampler.cu`

作用：

- 实现 greedy argmax sampling。

核心内容：

- `GreedyArgmaxKernel`
- `LaunchGreedyArgmax(...)`
- `LaunchGreedySampleForTest(...)`

---

## 12. `main.cpp` 与入口层

### 12.1 文件作用

`src/main.cpp` 是整个程序入口，也是 CLI 层和 engine 层的连接点。

### 12.2 主要职责

1. 解析运行模式和参数
2. 读取 token JSON 或 requests JSON
3. 选择 KV backend、packed-prefill mode、CUDA graph mode
4. 调用 `LLMEngine`
5. 写出结果 JSON
6. 可选开启 `cudaProfilerStart/Stop` 包围生成区间

### 12.3 核心函数

- `ParseKVCacheBackendType(...)`
- `ParsePackedPrefillExecutionMode(...)`
- `ParsePackedPrefillCudaKernelMode(...)`
- `ParseDecodeCudaGraphMode(...)`
- `ParsePrefillCudaGraphMode(...)`
- `ParsePackedPrefillCudaGraphMode(...)`
- `ParseCudaProfilerRangeMode(...)`
- `ScopedCudaProfilerRange`
  - 用于 profile generation 段
- `ReadAllText(...)`
- `ParseTokenIds(...)`
- `ParseInt32List(...)`
- `ParseBatchRequests(...)`
- `WriteStepsJson(...)`
- `WriteBatchStepsJson(...)`
- `main(...)`

### 12.4 与其他模块关系

- 直接依赖 `LLMEngine`
- 是脚本与二进制交互的核心入口点
- 大量 Python 集成测试实际上就是在驱动这个 CLI

---

## 13. `scripts` 模块

### 13.1 文件夹作用

`scripts/` 负责把“工程能力”变成“可验证、可 benchmark、可展示的结果”。

### 13.2 文件说明

#### `download_qwen_snapshot.py`

作用：

- 从 HuggingFace 下载 Qwen 模型到本地目录。

核心函数：

- `parse_args()`
- `main()`

#### `tokenize_qwen.py`

作用：

- 用 tokenizer 把 prompt 文本转换成 token JSON。

核心函数：

- `parse_args()`
- `main()`

#### `hf_reference_generate.py`

作用：

- 用 HuggingFace / torch 生成参考输出，作为 correctness 对照。

核心函数：

- `parse_args()`
- `main()`

#### `compare_next_token.py`

作用：

- 对比引擎输出与 HF 参考输出的 next-token 是否一致。

核心函数：

- `parse_args()`
- `main()`

#### `create_toy_qwen_fixture.py`

作用：

- 生成轻量 toy Qwen 测试夹具。

核心函数：

- `parse_args()`
- `main()`

#### `create_toy_llama_fixture.py`

作用：

- 生成轻量 toy Llama 测试夹具。

核心函数：

- `parse_args()`
- `validate_args(...)`
- `build_config(...)`
- `build_tensors(...)`
- `main()`

#### `inspect_paged_kv_layout.py`

作用：

- 可视化查看 paged KV 块布局。

核心函数：

- `logical_block_count(...)`
- `build_block_table(...)`
- `print_layout(...)`
- `main()`

#### `benchmark_packed_prefill.py`

作用：

- 对 packed-prefill 不同执行模式进行 benchmark。

核心函数：

- `parse_args()`
- `_load_requests_payload(...)`
- `_tokenize_prompt(...)`
- `_materialize_request_tokens(...)`
- `_mode_list(...)`
- `_cuda_kernel_mode_list(...)`
- `_default_backend_for_mode(...)`
- `_aggregate_cuda_kernel_variant(...)`
- `_aggregate_cuda_kernel_fallback_reason(...)`
- `_run_single_benchmark(...)`
- `main()`

#### `benchmark_resume_metrics.py`

作用：

- 汇总项目里最关键的一组结果验证指标。

覆盖内容：

- 并发 sweep
- paged vs continuous
- continuous vs static
- packed-prefill 模式对比
- Nsight profile 调用
- 稳定结果选择

核心函数：

- `build_sweep_payload(...)`
- `_extract_decode_iteration_latency_us(...)`
- `compute_percent_gain(...)`
- `run_single_engine_benchmark(...)`
- `run_single_request_regression_benchmark(...)`
- `emulate_static_replay_summary(...)`
- `run_static_replay_groups(...)`
- `run_stability_sweep(...)`
- `run_paged_vs_continuous_benchmark(...)`
- `run_continuous_vs_static_benchmark(...)`
- `run_packed_prefill_modes(...)`
- `run_nsys_profiles(...)`
- `choose_best_stable_sweep_result(...)`
- `split_requests_by_arrival_iteration(...)`
- `main()`

#### `nsys_profile_utils.py`

作用：

- 负责定位 `nsys`、读取 profile 统计 JSON，并萃取可写入报告的 hotspot 指标。

核心函数：

- `resolve_nsys_executable(...)`
- `_read_report_rows(...)`
- `_safe_float(...)`
- `_safe_int(...)`
- `_find_named_row(...)`
- `_summarize_api_row(...)`
- `_summarize_operation_row(...)`
- `_build_launch_bound_examples(...)`
- `extract_profile_metrics(...)`
- `run_nsys_profile_capture(...)`

#### `sample_gpu_memory.py`

作用：

- 周期采样 `nvidia-smi` 输出并生成显存摘要。

核心函数：

- `parse_nvidia_smi_csv_row(...)`
- `query_once(...)`
- `summarize_samples(...)`
- `class MemorySampler`
- `main()`

#### `runtime_validation_common.py`

作用：

- 提供验证脚本的公共函数。

核心函数：

- `read_json(...)`
- `write_json(...)`
- `command_exists(...)`
- `run_checked(...)`
- `_normalize_token_ids(...)`
- `_materialize_prompt_file_tokens(...)`
- `materialize_request_tokens(...)`

#### `verify_local_runtime.py`

作用：

- 在本机 GPU 上跑一组验证 workload，并记录输出、显存、trace 与 summary。

核心函数：

- `run_workload(...)`
- `sample_memory_summary(...)`
- `resolve_gpu_name(...)`
- `materialize_request_tokens_from_project_root(...)`
- `write_summary_artifacts(...)`
- `parse_args()`
- `main()`

#### `render_validation_report.py`

作用：

- 把 local validation 的原始 JSON 转成 summary JSON 和 Markdown 报告。

核心函数：

- `_read_json(...)`
- `_write_json(...)`
- `build_resume_mapping(...)`
- `build_summary_payload(...)`
- `render_summary_markdown(...)`
- `main()`

#### `render_resume_metrics_report.py`

作用：

- 把 resume metrics 原始结果转成便于总结和简历表达的摘要。

核心函数：

- `read_json(...)`
- `write_json(...)`
- `build_resume_mapping(...)`
- `build_summary_payload(...)`
- `render_summary_markdown(...)`

#### PowerShell 脚本

- `run_local_validation.ps1`
  - 启动本地验证套件
- `run_resume_metrics.ps1`
  - 启动 resume metrics 套件
- `profile_phase8_packed_prefill.ps1`
  - 执行 packed-prefill profile
- `profile_phase9a_packed_prefill.ps1`
  - 执行后续阶段 packed-prefill profile

---

## 14. `tests` 模块

### 14.1 文件夹作用

`tests/` 是当前工程 correctness-first 路线的关键组成部分。它不是附属内容，而是这套推理框架能否继续推进优化的底盘。

### 14.2 `tests/cpp/`

这部分主要验证底层结构和运行时组件。

代表性测试文件及作用：

- `test_config_request.cpp`
  - request/config 基础行为
- `test_scheduler.cpp`
  - 调度器 iteration plan 行为
- `test_batch_metadata.cpp`
  - batch metadata 生成
- `test_predicted_decode_metadata.cpp`
  - decode 预测 metadata
- `test_batch_execution_context.cpp`
  - 执行上下文合法性
- `test_execution_metadata_arena.cpp`
  - metadata staging
- `test_paged_kv_cache.cpp`
  - paged KV 基础行为
- `test_shared_paged_kv_cache.cpp`
  - sequence 共享与隔离
- `test_continuous_kv_cache.cpp`
  - continuous backend 基线
- `test_block_table_boundary.cpp`
  - block 边界行为
- `test_paged_attention.cpp`
  - paged attention 结果
- `test_kernel_primitives.cpp`
  - kernel 基元
- `test_weight_loader.cpp`
  - 权重读取
- `test_runtime_base.cpp`
  - runtime 基础设施
- `test_gpu_worker.cpp`
  - GPUWorker 执行行为
- `test_cuda_graph_runner.cpp`
  - decode graph planner
- `test_prefill_cuda_graph_runner.cpp`
  - prefill graph planner
- `test_model_runner_decode_stream.cpp`
  - decode stream 路径
- `test_model_runner_prefill_chunk_stream.cpp`
  - chunked-prefill stream 路径
- `test_model_runner_full_prefill_stream.cpp`
  - full-prefill stream 路径
- `test_llm_engine_batch.cpp`
  - batch 引擎总流程
- `test_smoke.cpp`
  - 构建级 smoke

### 14.3 `tests/python/`

这部分主要验证 CLI 集成、脚本链路和端到端行为。

代表性测试文件及作用：

- `test_qwen_generate_integration.py`
  - 多步 argmax 与参考对齐
- `test_prefill_first_token.py`
  - prefill 首 token 正确性
- `test_decode_step.py`
  - decode 第二 token 对齐
- `test_paged_decode_step.py`
  - paged decode 对齐
- `test_chunked_prefill_integration.py`
  - chunked prefill 正确性
- `test_full_prefill_matches_chunked_prefill.py`
  - full 与 chunked 一致性
- `test_default_paged_backend.py`
  - 默认 paged backend 检查
- `test_continuous_batching_mixed_requests.py`
  - 连续 batching 混合请求验证
- `test_request_block_reuse_integration.py`
  - 已完成请求 block 复用
- `test_predicted_decode_trace_integration.py`
  - predicted trace 与 actual trace 对齐
- `test_gpuworker_metadata_trace_integration.py`
  - metadata staging trace 暴露
- `test_packed_prefill_trace_integration.py`
  - packed group trace 暴露
- `test_packed_prefill_cuda_path_integration.py`
  - packed CUDA 路径 trace
- `test_decode_cuda_graph_integration.py`
  - decode CUDA graph trace
- `test_prefill_cuda_graph_integration.py`
  - prefill CUDA graph trace
- `test_packed_prefill_cuda_graph_integration.py`
  - packed-prefill CUDA graph trace
- `test_llama_toy_integration.py`
  - toy llama 路径
- `test_benchmark_packed_prefill.py`
  - packed-prefill benchmark 脚本
- `test_resume_metrics_suite.py`
  - resume metrics 套件
- `test_resume_metrics_report.py`
  - resume report 渲染
- `test_local_validation_suite.py`
  - local validation 套件
- `test_local_validation_report.py`
  - validation report 渲染
- `test_nsys_profile_utils.py`
  - nsys 工具链

### 14.4 `tests/fixtures/`

作用：

- 提供稳定可重复的测试输入

内容包括：

- `configs/`
- `prompts/`
- `requests/`
- `validation/`
- `toy_qwen/`
- `toy_qwen_unsupported_head_dim/`

---

## 15. 关键数据流与控制流

### 15.1 请求流

请求流主链：

`main.cpp -> BatchRequestInput -> Request -> RequestState -> Scheduler -> IterationPlan -> BatchExecutionContext -> GPUWorker -> ModelRunner -> GenerationResult`

其中：

- `Request` 负责业务语义
- `RequestState` 负责运行时调度语义
- `IterationPlan` 负责本轮调度决策
- `BatchExecutionContext` 负责执行形态落地

### 15.2 KV 流

KV 流主链：

`RequestState.sequence_id -> PagedKVCache sequence state -> logical block table -> predicted append -> decode attention metadata -> paged attention kernel`

这里最关键的是三件事：

1. sequence 不再依赖连续 KV 地址，而是依赖 logical-to-physical block 映射
2. decode 前先做 `PredictAppendTokenSlot()`，提前知道 append 后 block table 长什么样
3. kernel 通过 block table 间接访问 K/V，真正实现分页读取

### 15.3 Metadata 流

metadata 流主链：

`Scheduler -> BatchMetadata -> PredictedDecodeBatchMetadata -> BatchExecutionContext -> ExecutionMetadataArena::Stage() -> DeviceMetadataView -> MaterializeStaged*Metadata -> ModelRunner`

这条链正对应项目里“BatchMetadata 异步批量下发”的核心思想。

### 15.4 Graph 规划流

graph 流主链：

- decode：
  `staged decode batch -> CudaGraphRunner::Plan() -> eager / warmup / capture / replay`
- prefill：
  `prefill shape -> PrefillCudaGraphRunner::Plan() -> eager / warmup / capture / replay`
- packed-prefill：
  `packed shape -> PackedPrefillCudaGraphRunner::Plan() -> eager / warmup / capture / replay`

### 15.5 模型计算流

模型计算流主链：

`ModelRunner -> CausalLMModel -> DecoderOnlyModelBase -> DecoderLayer -> kernels`

再细化到单层内部则是：

`RMSNorm -> QKV GEMM -> RoPE -> Attention -> O-Projection -> Residual -> Post-Attn RMSNorm -> Gate/Up/Down -> Residual`

---

## 16. 当前工程已经实现到什么程度

从当前工程形态来看，下面这些能力已经落地：

- `Qwen` 主路径已可运行，`Llama` 已有共享 decoder-only 兼容主线与 toy fixture 验证路径
- `PagedKVCache` 已实现，并具备 sequence 粒度的逻辑块到物理块映射
- `PredictAppendTokenSlot()` 已实现，decode 预测 metadata 已打通
- `Continuous Batching` 已实现 iteration-level 调度基础形态
- `Chunked Prefill` 已实现
- `Full Prefill` 与 `Chunked Prefill` 已在 batch trace 中区分
- `Packed Prefill` 已实现 control-plane 到 runtime-plane 的打通
- `Packed Prefill CUDA baseline path` 已实现
- `Packed Prefill specialized kernel` 已具备选择与 fallback 机制
- `Decode CUDA Graph` 已实现规划与 telemetry
- `Prefill CUDA Graph` 已实现规划与 telemetry
- `Packed-Prefill CUDA Graph` 已实现规划与 telemetry
- `BatchMetadata` 批量 device staging 已实现
- `Local validation`、`resume metrics`、`nsys profiling`、`report rendering` 这一整套验证链已经具备

换句话说，这个工程已经不是“只有几个 kernel demo”的状态，而是已经具备：

- 可运行的 C++/CUDA 推理主干
- 可调度的 batch runtime
- 可扩展的 paged memory 模型
- 可验证的 correctness 套件
- 可分析的 profiling 套件
- 可汇报的 benchmark / report 套件

---

## 17. 当前边界与尚未纳入主范围的内容

尽管工程已经很完整，但仍有明确边界。

当前尚未纳入主范围或尚未完全落满的内容主要包括：

- quantization
- multi-GPU
- OpenAI-compatible service server
- 更激进的算子融合与整层 fully fused 路径
- 比当前 correctness-first 路线更进一步的极致 kernel 优化

另外，当前 CUDA graph 的实现重点是：

- decode-only paged iteration
- prefill-only paged iteration
- fully packed prefill-only iteration 的 graph 规划与 telemetry

这和“所有混合形态全部 graph 化”仍然有差距，但作为当前工程阶段已经非常合理。

---

## 18. 建议的源码阅读顺序

如果后面你要自己继续深入源码，建议按下面顺序读：

1. `README.md`
2. `src/main.cpp`
3. `include/engine/llm_engine.h`
4. `src/engine/llm_engine.cpp`
5. `include/engine/scheduler.h`
6. `src/engine/scheduler.cpp`
7. `include/runtime/batch_metadata.h`
8. `include/runtime/predicted_decode_metadata.h`
9. `include/runtime/batch_execution_context.h`
10. `src/runtime/gpu_worker.cpp`
11. `include/runtime/model_runner.h`
12. `src/runtime/model_runner.cpp`
13. `include/memory/paged_kv_cache.h`
14. `src/memory/paged_kv_cache.cpp`
15. `include/model/decoder_only_model_base.h`
16. `src/model/decoder_only_model_base.cpp`
17. `include/model/decoder_layer.h`
18. `src/model/decoder_layer.cpp`
19. `include/kernels/launchers.h`
20. `src/kernels/paged_attention.cu`

如果你先按这个顺序走一遍，基本就能把整个项目主脉络抓住。

---

## 19. 总结

`mytrue_vllm` 当前已经形成了一套相对完整的、以 `C++/CUDA` 为主实现语言的 decoder-only 大模型推理框架。

它的核心价值不只是“能跑通一个模型”，而是已经把下面这些工程能力串成了一体：

- 从请求到 batch 的调度链
- 从 logical block 到 physical block 的 paged KV 映射链
- 从 metadata 规划到 device staging 的运行时链
- 从 model runner 到 decoder layer 再到 CUDA kernel 的计算链
- 从 correctness 检查到 benchmark / nsys / report 的验证链

如果用一句话来概括当前这套工程：

它已经不是“一个 CUDA 练手项目”，而是一套具备 vLLM 核心思想雏形、拥有真实运行时结构、可持续演进到更高性能阶段的轻量级 LLM 推理引擎。
