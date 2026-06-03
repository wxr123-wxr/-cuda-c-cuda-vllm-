# mytrue_vllm 工程框架总览（详细版）

> 这是一份面向“看源码、复现项目、准备面试讲解”的详细版导读文档。
> 原始文件 [mytrue_vllm_framework_overview.zh-CN.md](./mytrue_vllm_framework_overview.zh-CN.md) 与 [mytrue_vllm_framework_overview.zh-CN.docx](./mytrue_vllm_framework_overview.zh-CN.docx) 保留不动；本文件是并列新增的更细版本。

## 1. 这份文档要解决什么问题

这份文档不是 README 的扩写，也不是把所有头文件逐行翻译一遍。它要解决的是下面四类更实际的问题：

1. `mytrue_vllm` 这套工程从系统层面到底是怎么工作的。
2. 一个请求从 `main.cpp` 进入后，如何一路走到 `Scheduler`、`BatchMetadata`、`GPUWorker`、`ModelRunner`、`DecoderLayer` 和 CUDA kernel。
3. 每个目录、每个核心文件、每个核心类型、每个关键函数分别负责什么。
4. 这些对象之间的所有权、生命周期、调用关系是什么；如果后面继续扩展或答辩，应该从哪里切入。

阅读建议：

- 如果你第一次接触这个项目，先看“总体执行链路”和“生命周期”两章。
- 如果你已经能跑通程序，但对 `runtime/` 层不清楚，重点看第 5 章和第 9 章。
- 如果你要讲项目设计，优先看第 3、4、5、14 章。
- 如果你要下手改代码，优先看第 6 到第 12 章。

## 2. 工程一句话定位

`mytrue_vllm` 是一个基于 `C++ / CUDA` 实现的轻量级 decoder-only 大模型推理框架。它不是简单调用第三方推理库的壳，而是自己实现了：

- 请求对象与运行时状态管理
- iteration-level 调度
- continuous batching
- chunked prefill
- packed prefill
- continuous / paged 两种 KV-Cache 后端
- batch metadata 到 device metadata 的 staged 传输
- decode / prefill / packed-prefill 的 CUDA graph 规划
- Qwen / Llama 兼容的 decoder-only 模型主干
- attention / rope / rmsnorm / sampler 等 CUDA kernel

如果只用一句话总结当前工程的主干思想，可以写成：

```text
控制面把“请求”加工成“可执行的批次上下文”，执行面再把这个上下文压成最适合 GPU 消费的 metadata，
最后由模型主干和 CUDA kernel 完成真正的 token 级前向与 KV 写入。
```

从系统分层看，它基本可以拆成六层：

1. `CLI / 脚本入口层`
2. `Engine 控制层`
3. `Scheduler / Metadata 规划层`
4. `GPUWorker / ModelRunner 执行层`
5. `Model / KV-Cache / 权重加载层`
6. `CUDA Kernel 计算层`

最重要的两条链路分别是：

```text
控制链
main.cpp
-> LLMEngine
-> Scheduler
-> BatchMetadata
-> PredictedDecodeBatchMetadata
-> BatchExecutionContext

执行链
BatchExecutionContext
-> GPUWorker
-> ExecutionMetadataArena
-> ModelRunner
-> CausalLMModel
-> DecoderOnlyModelBase
-> DecoderLayer
-> kernels/*.cu
```

## 3. 顶层目录与整体布局

### 3.1 顶层目录作用

`mytrue_vllm/` 下当前最重要的目录作用如下：

- `include/`
  头文件层，定义系统接口、核心类型、抽象边界。
- `src/`
  实现层，真正落地控制逻辑、执行逻辑和 CUDA 行为。
- `scripts/`
  运行、验证、benchmark、profiling、报告渲染的辅助脚本层。
- `tests/`
  correctness-first 的验证层，覆盖 C++ 单测、Python 集成测试、fixtures。
- `docs/`
  设计文档、阶段总结、计划书、报告。
- `models/`
  本地模型目录，例如 Qwen2.5 系列和 toy fixtures。
- `reports/`
  本地验证结果、resume metrics、profiling 结果输出目录。
- `build/`
  构建产物目录。

### 3.2 `include/` 的职责边界

`include/` 是理解工程边界最关键的入口。它定义了：

- engine 层对外暴露的推理接口
- request/request_state/scheduler 这些控制面对象
- KV-Cache 抽象与具体后端
- 模型抽象接口和具体模型实现
- batch / staged / graph / metadata 这些运行时结构
- device buffer / tensor / workspace / GEMM 等基础设施
- kernel launcher 接口

### 3.3 `src/` 的职责边界

`src/` 是具体行为落地点。它完成了：

- 请求到 batch 的编排
- metadata 的构建、校验、异步下发
- GPUWorker 的 iteration 执行
- ModelRunner 的 prefill/decode/graph/paged 行为
- paged KV 的分块、映射、写入和物化
- Qwen/Llama 权重加载与前向
- CUDA kernel 的 host launcher 和 device 实现

## 4. 总体执行链路

### 4.1 单请求推理链路

单请求路径主要用于 `LLMEngine::Generate()`。主线如下：

1. `src/main.cpp` 解析 CLI 参数和 token 输入。
2. `LLMEngine::LoadModel()` 载入模型目录，初始化 `GPUWorker` 或 `ModelRunner`。
3. `LLMEngine::Generate()` 选择轻量单请求路径，通常直接走 `ModelRunner`。
4. 若是 prefill，则调用 `ModelRunner::RunPrefill()` 或 `RunPrefillChunk()`。
5. 若是 decode，则调用 `ModelRunner::RunDecodeStep()`。
6. `ModelRunner` 把控制请求翻译成 `CausalLMModel` 可消费的输入。
7. `DecoderOnlyModelBase` 组织 embedding、逐层 forward、final norm、lm head、argmax。
8. `DecoderLayer` 在每层内部执行 RMSNorm、QKV GEMM、RoPE、Attention、MLP、Residual。
9. `kernels/*.cu` 完成底层 CUDA 计算。
10. `ModelStepOutput` 返回给上层，再被整理成 `GenerationResult`。

### 4.2 批处理推理链路

批处理路径是整个工程的核心，主线发生在 `LLMEngine::GenerateBatch()`：

1. 为每个 `BatchRequestInput` 构建 `Request`。
2. 再用 `RequestState::FromRequest()` 包成运行时状态对象。
3. 对于真正需要 decode 的请求，预先通过 `GPUWorker::CreateSequence()` 在 KV 后端中创建 sequence。
4. 每个 iteration 里，`Scheduler::BuildIterationPlan()` 决定：
   - 哪些请求做 decode
   - 哪些请求做 prefill
   - prefill 是 full prompt 还是 chunked
   - 哪些 prefill chunk 可以打包成 packed-prefill group
5. `BatchMetadata::Build()` 把调度结果转换成批次级结构化 metadata。
6. `PredictedDecodeBatchMetadata::Build()` 基于 `PredictAppendTokenSlot()` 结果，提前构造 decode 后的 block table。
7. `BuildBatchExecutionContext()` 把上面的信息合成真正用于执行的一次性上下文。
8. `GPUWorker::ExecuteIteration()`：
   - 先通过 `ExecutionMetadataArena::Stage()` 把 host metadata 批量拷到 device
   - 再把 staged metadata 物化回 host，用于 graph 规划、校验、调试
   - 根据 batch 类型和 graph mode 决定走 eager、warmup、capture 还是 replay
   - 最后调用 `ModelRunner`
9. `ModelRunner` 执行本轮 prefill / decode / packed-prefill。
10. `LLMEngine::GenerateBatch()` 根据返回的 `IterationExecutionResult` 更新所有 `RequestState`、记录 trace、释放已完成 sequence 的物理块。

### 4.3 三种 prefill 形态

工程里 prefill 不是单一路径，而是三种主要形态：

- `full prefill`
  一次完整处理整个 prompt，适合单请求或某些图模式。
- `chunked prefill`
  把 prompt 分段推进，用来避免长 prompt 独占 batch。
- `packed prefill`
  把多个请求的 prefill chunk 按 token 拼接成更致密的 packed tokens，减少对齐浪费。

### 4.4 decode 路径和 prefill 路径的本质差异

这两条路径的关键区别不只是“输入 token 数量不同”，而是 metadata 的语义不同：

- prefill 处理的是“还没写入 KV 的一段 prompt”
- decode 处理的是“当前时刻只追加 1 个 token，但要读取完整历史 KV”

因此工程里：

- prefill 更关注 `chunk_start/chunk_end`
- decode 更关注 `query_position/kv_seq_len/block_table`

### 4.5 graph 路径在什么时候介入

graph 不是替代 eager 的另一套模型实现，而是对已有执行路径的“捕获与重放”：

- `CudaGraphRunner` 规划 decode-only paged batch
- `PrefillCudaGraphRunner` 规划普通 prefill-only paged batch
- `PackedPrefillCudaGraphRunner` 规划 packed-prefill-only paged batch

它们的输入不是 token 本身，而是“shape 是否足够稳定”。

## 5. 核心生命周期与所有权

这一章是旧版报告最薄弱、也是理解工程最关键的部分。

### 5.1 `Request` 与 `RequestState` 的生命周期

`Request` 是业务语义对象，描述“用户到底要生成什么”：

- request id
- prompt token ids
- 已生成 token ids
- prompt/generated/total 长度
- max_new_tokens
- finish_reason

`RequestState` 是运行时调度对象，描述“这个请求当前在系统里处于什么状态”：

- 已消费多少 prompt token
- 当前在 waiting/prefill/decode/finished 哪个状态
- arrival order / arrival iteration
- 对应的 `sequence_id`
- admission / first token / finish 时间戳

所有权关系：

- `LLMEngine::GenerateBatch()` 拥有 `std::vector<RequestState>`
- `Scheduler` 不拥有请求，只读取这些 `RequestState*`
- `BatchMetadata` 和 `BatchExecutionContext` 只保存 request id / request_slot / sequence_id 等引用性信息，不拥有请求本体

也就是说，请求状态真正的“唯一真相源”在 `LLMEngine` 的 `request_states` 数组里。

### 5.2 `sequence_id` 的生命周期

`sequence_id` 是请求和 KV-Cache 的桥梁。

创建时机：

- 当请求需要真正进入 paged decode / prefill 路径时，由 `GPUWorker::CreateSequence()` 或 `ModelRunner::CreateSequence()` 创建。

使用方式：

- 调度层用 `sequence_id` 找到这条序列的逻辑块映射。
- 模型层通过 `sequence_id` 写入或读取这条序列的 KV。

释放时机：

- 请求完成后，`LLMEngine` 调用 `ReleaseSequence()`，底层 `PagedKVCache::ReleaseSequence()` 回收该序列占用的全部物理块。

### 5.3 paged block 的生命周期

每个 sequence 的 KV 在逻辑上是连续的，但在物理上被拆成 block。

一次 token 追加流程大致是：

1. `PredictAppendTokenSlot(sequence_id)` 预测再追加一个 token 后会不会新分配块。
2. 调度层拿到 predicted block table，用它构造 decode metadata。
3. 真正执行时，`AppendTokenSlot(sequence_id)` 再正式拿到写入位置。
4. `WriteTokenDevice()` 或 paged KV kernel 把 K/V 写进底层 pool。

关键点：

- 并不会每生成一个 token 就把 KV 全量拷回 CPU。
- `PagedKVCache` 的主存储长期驻留在 GPU 的 layer pool 中。
- 只有在显式调用 `Layer()` 或 `MaterializeLayerDense()` 这类 host 观察接口时，才会发生必要的 host 同步。
- `EnableDeviceMirror()` 打开后，host view 只是镜像，不是主工作副本。

### 5.4 batch metadata 的生命周期

这一层有四种容易混淆的对象：

1. `BatchMetadata`
   调度计划到“结构化批次描述”的第一层 host 对象。
2. `PredictedDecodeBatchMetadata`
   decode 专用的“未来一拍” block table 预测对象。
3. `BatchExecutionContext`
   真正可执行的一次性 host context，里面已经包含 decode/prefill/packed-prefill 的展开结果。
4. `ExecutionMetadataArena`
   把 `BatchExecutionContext` 中的 host metadata 批量 staged 到 device，并发布 device pointers。

所有权链：

```text
LLMEngine
  owns BatchMetadata / PredictedDecodeBatchMetadata / BatchExecutionContext (per iteration temporary)

GPUWorker or ModelRunner
  owns ExecutionMetadataArena (long-lived staging buffers)
```

其中最重要的一点是：

- `BatchMetadata` 更偏“调度视角”
- `BatchExecutionContext` 更偏“执行视角”
- `ExecutionMetadataArena` 更偏“传输视角”

### 5.5 `Owned*AttentionMetadata` 的生命周期

`OwnedDecodeAttentionMetadata` 和 `OwnedPackedPrefillAttentionMetadata` 是 host 侧拥有存储、再导出只读 view 的包装结构。

它们存在的原因是：

- 底层 kernel 需要原始指针和长度
- 上层 C++ 代码更容易以 `std::vector` 组织 block table 和 segment 信息

使用模式：

1. 先在 host 侧构造 `Owned...`
2. 再调用 `view()` 得到不拥有数据的轻量结构
3. 在当前函数栈内立即使用

因此这些 `Owned*` 对象通常是短生命周期的“桥接对象”，它们不应该被长期缓存。

### 5.6 graph cache 的生命周期

三个 graph runner 内部都维护了“按 shape 键控的缓存”：

- decode 使用 `DecodeGraphKey`
- prefill 使用 `PrefillGraphKey`
- packed-prefill 使用 `PackedPrefillGraphKey`

缓存状态大体分三步：

1. `warmup`
   第一次见到 shape，只记录，不重放。
2. `captured`
   已经成功为这个 shape 捕获 graph。
3. `replayable`
   后续同 shape batch 可以直接 replay。

缓存驻留位置：

- 长期存活在 `GPUWorker` 拥有的 graph runner 中
- 直到显式 `Invalidate()` 或 LRU 淘汰

### 5.7 streams、events 和 staging buffer 的生命周期

这里有两个很重要的长生命周期执行者：

- `GPUWorker`
- `ModelRunner`

它们都持有：

- metadata stream
- compute stream
- ready/handoff event
- 可复用 `DeviceBuffer`

设计目的：

- 避免每轮 iteration 都新建 stream/event/buffer
- 让 metadata H2D 和 compute 之间可以用 event 串联
- 让 graph capture 与普通 eager path 共用稳定的执行环境

## 6. 顶层入口文件

### 6.1 `src/main.cpp`

#### 文件作用

程序入口、CLI 参数解释器、文件 I/O 入口、结果序列化入口。

#### 主要职责

- 解析运行模式
- 解析模型路径、token 输入、batch 请求文件
- 解析 KV backend、packed-prefill mode、graph mode
- 构造 `GenerationConfig`
- 调用 `LLMEngine`
- 把结果写回 JSON
- 可选控制 CUDA profiler 包围区间

#### 核心函数

- `ParseKVCacheBackendType(...)`
  把命令行字符串映射成 `KVCacheBackendType`。
- `ParsePackedPrefillExecutionMode(...)`
  解析 packed-prefill 的高层执行模式。
- `ParsePackedPrefillCudaKernelMode(...)`
  解析 packed attention 内部 kernel 选择策略。
- `ParseDecodeCudaGraphMode(...)`
  解析 decode graph 模式。
- `ParsePrefillCudaGraphMode(...)`
  解析普通 prefill graph 模式。
- `ParsePackedPrefillCudaGraphMode(...)`
  解析 packed-prefill graph 模式。
- `ParseCudaProfilerRangeMode(...)`
  控制是否在生成阶段启停 profiler。
- `ScopedCudaProfilerRange`
  RAII 风格的 profile 区间包装器。
- `ReadAllText(...)`
  读取文本文件。
- `ParseTokenIds(...)`
  解析 token ids 输入。
- `ParseInt32List(...)`
  辅助解析 int 列表。
- `ParseBatchRequests(...)`
  从 JSON 读入 batch 请求。
- `WriteStepsJson(...)`
  序列化单请求步骤结果。
- `WriteBatchStepsJson(...)`
  序列化批处理 trace。
- `main(...)`
  实际程序入口。

#### 与其他文件的关系

- 上游没有其他调用者，它是系统起点。
- 下游核心依赖 [include/engine/llm_engine.h](../../include/engine/llm_engine.h)。

## 7. `common` 模块

### 7.1 `include/common/types.h`

#### 文件作用

定义工程共享的基础枚举类型。

#### 核心类型

- `DType`
  描述 tensor 数据类型，例如 `kFloat16`、`kFloat32`、`kInt32`。
- `DeviceType`
  描述 tensor 所在设备，例如 `kCPU`、`kCUDA`。

#### 作用说明

`TensorView`、kernel launcher、device/host 分发逻辑都依赖这两个枚举来理解张量是什么、张量在哪里。

### 7.2 `include/common/cuda_utils.h`

#### 文件作用

统一 CUDA API 的错误检查入口。

#### 核心宏

- `MYTRUE_CUDA_CHECK(expr)`
  执行 CUDA API 并在失败时抛出 `std::runtime_error`。

#### 与其他模块的关系

几乎所有 device buffer、stream、event、kernel launcher、KV device 写入、graph 辅助逻辑都会使用它。

## 8. `engine` 模块

`engine/` 是控制面的中心。它负责把“用户请求”变成“可被执行面消费的 batch”。

### 8.1 `include/engine/request.h` + `src/engine/request.cpp`

#### 文件作用

定义业务语义上的推理请求对象。

#### 核心类型

- `FinishReason`
  表示请求结束原因：
  - `kNone`
  - `kEos`
  - `kMaxNewTokens`
- `Request`
  保存 prompt、已生成 token、总 token、长度、完成状态、结束原因。

#### 关键函数

- `Request::AppendGeneratedToken(std::int32_t token_id)`
  把一个新 token 同时追加到：
  - `generated_token_ids`
  - `all_token_ids`
  并更新：
  - `num_generated_tokens`
  - `cur_seq_len`

#### 与其他文件的关系

- 被 `RequestState` 包裹。
- 真正的“业务结果”最终从这里导出。

### 8.2 `include/engine/request_state.h` + `src/engine/request_state.cpp`

#### 文件作用

在 `Request` 之上增加调度所需的运行时状态。

#### 核心类型

- `SchedulerState`
  描述请求当前所处的调度阶段：
  - `kWaitingPrefill`
  - `kRunningPrefill`
  - `kReadyDecode`
  - `kFinished`
- `RequestState`
  除 `Request` 本身外，还包含：
  - `num_prompt_tokens_consumed`
  - `arrival_order`
  - `arrival_iteration`
  - `sequence_id`
  - `admitted`
  - `first_token_emitted`
  - admission / first-token / finish 时间戳

#### 关键函数

- `RequestState::FromRequest(...)`
  把纯业务请求升级为调度态请求，并绑定 arrival 信息和 sequence id。
- `RemainingPromptTokens()`
  计算还有多少 prompt token 未 prefill。
- `HasPendingPrefill()`
  判断是否还有待处理 prompt。
- `IsDecodeReady()`
  判断是否已经完成 prefill，可以进入 decode。
- `IsFinished()`
  判断请求是否结束。

#### 与其他文件的关系

- `Scheduler` 直接消费 `RequestState*`。
- `LLMEngine::GenerateBatch()` 持有所有 `RequestState` 的最终所有权。

### 8.3 `include/engine/scheduler.h` + `src/engine/scheduler.cpp`

#### 文件作用

给定一批 `RequestState`，为当前 iteration 产出调度计划。

#### 核心类型

- `SchedulerConfig`
  控制调度策略：
  - `max_running_requests`
  - `max_batch_tokens`
  - `prefill_chunk_tokens`
- `PrefillChunk`
  描述某请求本轮要 prefill 的 token 区间。
- `PackedPrefillSegment`
  描述某个 prefill chunk 在 packed tokens 中的位置。
- `PackedPrefillGroup`
  把多个 segment 打包成一个 group。
- `IterationPlan`
  一轮调度的完整结果：
  - `decode_request_ids`
  - `prefill_chunks`
  - `packed_prefill_groups`
  - `total_token_count`

#### 关键函数

- `Scheduler::Scheduler(SchedulerConfig cfg)`
  构造并校验调度配置。
- `config()`
  返回配置。
- `BuildIterationPlan(const std::vector<RequestState*>& requests)`
  本文件的主函数，完成：
  - 筛选可参与本轮的请求
  - 优先安排 decode
  - 再按 token budget 安排 prefill
  - 长 prompt 切 chunk
  - 尝试形成 packed-prefill groups

#### 设计特点

- `Scheduler` 目前更像“纯 planner”，而不是长期持有队列状态的复杂调度器。
- 调度状态仍由 `RequestState` 承载。

#### 与其他文件的关系

- 上游：`LLMEngine`
- 下游：`BatchMetadata`

### 8.4 `include/engine/llm_engine.h` + `src/engine/llm_engine.cpp`

#### 文件作用

整个推理引擎对外暴露的总入口，也是控制层的主 orchestrator。

#### 核心类型

- `GenerationConfig`
  汇总运行参数：
  - `max_new_tokens`
  - `eos_token_id`
  - `prefill_chunk_tokens`
  - `kv_cache_backend_type`
  - packed-prefill mode
  - decode/prefill/packed-prefill graph mode
- `GenerationStep`
  单请求单步 trace。
- `GenerationResult`
  单请求最终结果。
- `BatchRequestInput`
  批处理输入项。
- `RequestValidationTrace`
  单请求 admission、TTFT、TPOT、finish 等验证字段。
- `BatchValidationSummary`
  批处理级别的时间和 paged runtime 汇总。
- `RequestGenerationResult`
  单请求在 batch 场景下的完整输出。
- `BatchIterationTrace`
  整个项目最关键的运行痕迹对象，保存每个 iteration 的：
  - batch kind
  - decode metadata 预测与实际对比
  - prefill chunk 轨迹
  - packed-prefill 轨迹
  - metadata 传输量
  - paged KV runtime 统计
  - graph telemetry
- `BatchGenerationResult`
  整个 batch 的最终结果。

#### `llm_engine.cpp` 内部辅助函数

- `MakeRequest(...)`
  从外部输入构建内部 `Request`。
- `AppendGenerationStep(...)`
  把 `ModelStepOutput` 变成对外更友好的 `GenerationStep`。
- `RequestStateForSlot(...)`
  通过 request slot 找回 `RequestState`。
- `RequestResultForSlot(...)`
  通过 request slot 找回结果容器。
- `TotalReservedTokens(...)`
  为本轮 KV 预估最大 token 容量。
- `PackedPrefillTokenCount(...)`
  统计 packed-prefill 总 token 数。
- `RequestHasArrived(...)`
  判断请求在当前 iteration 是否已到达。
- `ShouldPreferOrdinaryPrefillGraphPlan(...)`
  判断本轮是否优先走普通 prefill graph。
- `TracePrefillMode(...)`
  把 prefill mode 转成 trace 文本。
- `NowSteadyMicros()`
  统一 steady clock 微秒时间戳。
- `NormalizeEndMicros(...)`
  保证 end 时间不早于 start。

#### 关键成员函数

- `LoadModel(const std::string& model_dir)`
  记录模型目录并初始化重量级后端。
- `EnsureGPUWorkerLoaded()`
  确保 batch 路径使用 `GPUWorker`。
- `EnsureModelRunnerLoaded()`
  确保单请求路径使用 `ModelRunner`。
- `GenerateBatch(...)`
  整个 batch 处理的主循环：
  - 创建 request states
  - 为可解码请求创建 sequence
  - 调度
  - 构建 metadata
  - 执行 iteration
  - 更新请求状态
  - 回收 sequence
- `Generate(...)`
  单请求主入口。

#### 所有权关系

- `LLMEngine` 持有：
  - `model_dir_`
  - `model_config_`
  - `std::unique_ptr<GPUWorker>`
  - `std::unique_ptr<ModelRunner>`
- 两个重量级后端不会同时常驻；切换时会 reset 另一个。

#### 与其他文件的关系

- 上游：`main.cpp`
- 下游：`Scheduler`、`GPUWorker`、`ModelRunner`

## 9. `memory` 模块

`memory/` 负责 KV-Cache 的抽象和具体落地，是“paged vLLM 风格设计”最核心的地方之一。

### 9.1 `include/memory/kv_cache_backend.h`

#### 文件作用

定义所有 KV-Cache 后端必须满足的最小抽象接口。

#### 核心类型

- `KVCacheBackendType`
  - `kContinuous`
  - `kPaged`
- `KVCacheBackend`
  抽象基类，要求实现：
  - `Allocate(...)`
  - `num_layers()`
  - `max_seq_len()`
  - `seq_len()`
  - `Reset()`

#### 与其他文件的关系

- `ModelRunner` 和 `CausalLMModel` 面向这个抽象编程。
- `ContinuousKVCache` 与 `PagedKVCache` 都实现它。

### 9.2 `include/memory/continuous_kv_cache.h` + `src/memory/continuous_kv_cache.cpp`

#### 文件作用

实现连续存储版本的 KV-Cache，主要用于 baseline、兼容路径和对照实验。

#### 核心类型

- `LayerKVCache`
  按层保存连续的 `key` / `value` host 数组。
- `ContinuousKVCache`
  按层管理所有连续 KV。

#### 关键函数

- `Allocate(const ModelConfig&, std::int32_t max_seq_len)`
  按模型形状和最大长度一次性分配所有层的连续 KV。
- `Layer(layer_idx)`
  返回某层的连续 KV 引用。
- `num_layers() / max_seq_len() / seq_len()`
  查询缓存形状。
- `kv_hidden_size() / num_key_value_heads() / head_dim()`
  查询 KV 维度。
- `SetSeqLen(seq_len)`
  更新当前连续缓存已写入长度。
- `Reset()`
  清空连续缓存状态。

#### 适用场景

- 简单单请求路径
- 与 paged 实现做正确性对比

### 9.3 `include/memory/paged_kv_cache.h` + `src/memory/paged_kv_cache.cpp`

#### 文件作用

实现基于物理块的非连续 paged KV-Cache，是工程的关键内存后端。

#### 核心类型

- `PagedLayerKVCache`
  每层的底层存储，包括：
  - `key_pool`
  - `value_pool`
  - `key_pool_device`
  - `value_pool_device`
  - `host_view_dirty`
- `TokenBlockLocation`
  描述一个 token 的写入位置：
  - `logical_block_idx`
  - `physical_block_idx`
  - `block_offset`
- `PagedSequenceState`
  某个 sequence 的状态：
  - `seq_len`
  - `logical_to_physical_block`
- `PredictedAppendResult`
  decode 前瞻信息：
  - `current_block_table`
  - `predicted_block_table`
  - `query_position`
  - `kv_seq_len`
  - `reservation_added_block`
- `PagedKVRuntimeStats`
  运行时统计：
  - `block_tokens`
  - `total_block_count`
  - `free_block_count`
  - `active_physical_block_count`
  - `live_token_count`
  - `slack_token_count`
  - `runtime_block_allocation_count`

#### 关键公有函数

- `Allocate(cfg, max_seq_len)`
  使用默认 block size 分配 paged KV。
- `Allocate(cfg, max_seq_len, block_tokens)`
  显式指定 block size 分配。
- `Layer(layer_idx)`
  返回 host 视角层缓存；如果 device mirror 更新过，会先同步 host view。
- `CreateSequence()`
  为新请求分配 sequence id。
- `ReleaseSequence(sequence_id)`
  回收该 sequence 的全部物理块。
- `AppendTokenSlot(sequence_id)`
  正式为 sequence 追加一个 token slot，必要时新分配物理块。
- `PredictAppendTokenSlot(sequence_id) const`
  预测追加一个 token 后的 block table 形态，用于 decode 预构图。
- `RestoreSequenceState(...)`
  恢复 sequence 长度和逻辑到物理块映射，常用于测试或回放。
- `TokenLocation(sequence_id, token_idx) const`
  把逻辑 token 位置映射到物理块位置。
- `physical_block_for_logical_block(...)`
  查询逻辑块映射到哪个物理块。
- `WriteToken(...)`
  host 侧写入单 token 的 K/V。
- `EnableDeviceMirror()`
  打开 device mirror 路径。
- `device_mirror_enabled()`
  查询是否启用 device mirror。
- `LayerKeyDeviceTensor(layer_idx) / LayerValueDeviceTensor(layer_idx)`
  暴露底层 device tensor 视图给 kernel。
- `WriteTokenDevice(...)`
  device 侧直接写入 K/V，给 decode/paged path 和 CUDA kernel 使用。
- `MaterializeLayerDense(...)`
  把 paged 布局物化回 dense 布局，用于验证、对照和调试。
- `SequenceSeqLen(sequence_id) const`
  查询 sequence 当前长度。
- `LogicalBlockCount(sequence_id) const`
  查询 sequence 当前逻辑块数。
- `SequencePhysicalBlocks(sequence_id) const`
  返回该 sequence 当前 block table。
- `PhysicalBlocksForTokenRange(sequence_id, start, end) const`
  返回某一 token 范围覆盖到的物理块。
- `RuntimeStats() const`
  汇总 paged KV 当前运行状态。
- `Reset()`
  重置整个后端。

#### 关键私有函数

- `AllocatePhysicalBlock()`
  从空闲块池取一个物理块。
- `GetSequenceState()` / `GetMutableSequenceState()`
  访问 sequence 状态。
- `ResetFreeBlocks()`
  重建空闲块池。
- `ElementsPerLayerPool()` / `LayerPoolBytes()`
  计算底层池的大小。
- `PoolOffset(...)`
  计算某个 token/head/dim 在底层池中的偏移。
- `EnsureLayerHostSynchronized(layer_idx) const`
  在 host 读取前做必要同步。

#### 这个文件为什么重要

它把“逻辑连续序列”与“物理不连续存储”分离开了。上层始终只关心：

- sequence id
- token index
- block table

底层如何分配、映射、复用、同步，全部隐藏在 `PagedKVCache` 内部。

## 10. `runtime` 模块

`runtime/` 是整个工程最容易看花眼、但也是价值最高的一层。它负责把调度计划变成 GPU 可以高效消费的执行上下文。

### 10.1 `include/runtime/tensor.h`

#### 文件作用

定义跨模块共享的轻量张量视图。

#### 核心类型

- `TensorView`
  描述：
  - `void* data`
  - `DType dtype`
  - `DeviceType device`
  - `shape`
  - `stride`

#### 作用说明

`TensorView` 不是拥有内存的张量类，而是统一“我手里这块内存怎样被解释”的元描述对象。

### 10.2 `include/runtime/tensor_view_utils.h`

#### 文件作用

提供把原始 pointer 快速包装成 CPU/CUDA `TensorView` 的辅助函数。

#### 与其他文件的关系

- launcher
- `PagedKVCache`
- `DecoderLayer`
- `DecoderOnlyModelBase`

都会用这些辅助函数临时构造视图。

### 10.3 `include/runtime/device_buffer.h` + `src/runtime/device_buffer.cpp`

#### 文件作用

对 `cudaMalloc/cudaFree/cudaMemcpy` 做 RAII 封装。

#### 核心函数

- `AllocateBytes(bytes)`
  分配精确大小的 device 内存。
- `ReserveBytes(bytes)`
  若现有容量不足则扩容；足够时复用。
- `CopyFromHost(...)`
  同步 H2D 拷贝。
- `CopyFromHostAsync(..., stream)`
  异步 H2D 拷贝。
- `CopyToHost(...)`
  同步 D2H 拷贝。
- `CopyToHostAsync(..., stream)`
  异步 D2H 拷贝。
- `data()`
  返回裸指针。
- `size_bytes()`
  返回当前容量。
- `Release()`
  释放内存。

#### 设计意义

几乎所有 staged metadata、graph test buffer、device 权重、layer 临时区都基于它复用显存，而不是每轮临时 `cudaMalloc`。

### 10.4 `include/runtime/workspace_manager.h` + `src/runtime/workspace_manager.cpp`

#### 文件作用

管理可复用临时工作区。

#### 核心函数

- `Request(bytes)`
  保证内部 buffer 至少有给定大小，并返回可用 pointer。

#### 与其他文件的关系

- `DecoderLayer`
- `DecoderOnlyModelBase`

都依赖它复用中间计算空间，避免重复分配。

### 10.5 `include/runtime/gemm_runner.h` + `src/runtime/gemm_runner.cpp`

#### 文件作用

对 cuBLAS 做最小封装，提供矩阵乘法能力。

#### 核心函数

- `GemmRunner() / ~GemmRunner()`
  创建和销毁 `cublasHandle_t`。
- `MatMulFp32(a, b, c, m, n, k)`
  在默认流上执行 FP32 GEMM。
- `MatMulFp32(..., stream)`
  在指定流上执行 FP32 GEMM。

#### 与其他文件的关系

- `DecoderLayer` 用它做 q_proj、k_proj、v_proj、o_proj、gate/up/down 等线性层。

### 10.6 `include/runtime/batch_metadata.h` + `src/runtime/batch_metadata.cpp`

#### 文件作用

把 `IterationPlan` 转成更接近批次执行语义的 metadata。

#### 核心类型

- `BatchKind`
  - `kEmpty`
  - `kPrefillOnly`
  - `kDecodeOnly`
  - `kMixed`
- `DecodeMetadataEntry`
  每个 decode 请求的 metadata：
  - request id
  - sequence id
  - query position
  - kv seq len
  - block table span
- `PrefillMetadataEntry`
  每个 prefill chunk 的 metadata：
  - request id
  - sequence id
  - chunk start/end
  - `kv_seq_len_before_chunk`
- `BatchMetadata`
  保存整个 batch 的 decode/prefill 元数据数组。

#### `batch_metadata.cpp` 内部辅助函数

- `FindRequestState(...)`
  根据 request id 在 request states 中找到对应对象。
- `InferBatchKind(...)`
  根据 plan 中有无 decode/prefill 推断批类型。

#### 关键成员函数

- `Build(plan, request_states, sequence_block_tables)`
  完成：
  - decode entries 构建
  - block table 扁平化
  - query positions / kv seq lens 构建
  - prefill entries 构建
  - packed-prefill indptr 构建
- `Reset()`
  清空本轮 metadata。
- 各种 getter
  暴露内部数组给下游。

#### 与其他文件的关系

- 上游：`Scheduler`
- 下游：`PredictedDecodeBatchMetadata`、`BuildBatchExecutionContext()`

### 10.7 `include/runtime/predicted_decode_metadata.h` + `src/runtime/predicted_decode_metadata.cpp`

#### 文件作用

把 decode 请求的“当前 block table”提升成“追加下一个 token 后的预测 block table”。

#### 核心类型

- `PredictedDecodeEntry`
  描述预测后的：
  - request id
  - sequence id
  - query position
  - kv seq len
  - predicted block table span
  - 是否新增了块
- `PredictedDecodeBatchMetadata`
  保存整个 decode batch 的预测结果。

#### 关键函数

- `Build(batch_metadata, predictions)`
  把每个 sequence 的 `PredictedAppendResult` 扁平化成批量结构。
- `Reset()`
  清空。
- `decode_entries() / block_tables()`
  暴露内部结果。
- `MakePredictedDecodeAttentionMetadata(...)`
  把某个预测 entry 转成 `DecodeAttentionMetadata` 视图。

#### 设计意义

它解决的是 decode 场景下一个很关键的问题：

> 执行这一轮 decode 时，attention 需要看到的是“追加完当前 token 之后”的 block table，而不是上一个时刻的 block table。

### 10.8 `include/runtime/batch_execution_context.h` + `src/runtime/batch_execution_context.cpp`

#### 文件作用

把批次 metadata 进一步加工成“真正准备执行”的上下文对象。

#### 核心类型

- `PrefillExecutionMode`
  - `kChunked`
  - `kFullPrompt`
- `DecodeExecutionEntry`
  真正要喂给 decode 执行面的对象，包含：
  - request id
  - request slot
  - sequence id
  - input token id
  - query position
  - kv seq len
  - block table span
  - `reservation_added_block`
- `PrefillExecutionEntry`
  真正要喂给 prefill 执行面的对象，包含：
  - request id
  - request slot
  - sequence id
  - chunk start/end
  - 全量 `prompt_token_ids`
  - prefill mode
- `DecodeHostMetadataBuffer`
  decode 相关的 host 平铺数组。
- `PrefillHostMetadataBuffer`
  prefill 相关的 host 平铺数组。
- `PackedPrefillExecutionGroup`
  packed-prefill 的 group 边界。
- `PackedPrefillHostMetadataBuffer`
  packed-prefill 的扁平 token / segment / indptr 结构。
- `BatchExecutionContext`
  一次 iteration 真正的执行上下文。

#### `batch_execution_context.cpp` 内部辅助函数

- `FindRequestState(...)`
  通过 request id 找回 request state。
- `SerializedBytesForVector(...)`
  计算 metadata 字节数。
- `CoversWholePromptSpan(...)`
  判断 chunk 是否覆盖整条 prompt。
- `ValidatePromptChunkBounds(...)`
  校验 chunk 边界。

#### 关键成员函数

- `Validate()`
  大量校验内部结构一致性，确保：
  - `indptr` 递增合法
  - decode entry 的 block span 与扁平化数组一致
  - prefill chunk 范围合法
  - packed-prefill 的 token 展开与 segment 边界一致
- `SerializedMetadataBytes()`
  估算本轮 metadata 总大小，用于 trace / profiling。

#### 关键自由函数

- `BuildBatchExecutionContext(plan, request_states, batch_metadata, predicted_metadata)`
  这是控制面和执行面的核心连接点。它会：
  - 用 `PredictedDecodeBatchMetadata` 构造真正 decode entries
  - 从 `RequestState` 拿到 request slot、最后一个生成 token、prompt token ids
  - 根据 chunk 是否覆盖整个 prompt 标注 full/chunked prefill
  - 展开 packed-prefill group 的 token ids、token positions、segment metadata
  - 最终调用 `Validate()`

#### 与其他文件的关系

- 上游：`LLMEngine`
- 下游：`GPUWorker`

### 10.9 `include/runtime/full_prefill_execution_context.h` + `src/runtime/full_prefill_execution_context.cpp`

#### 文件作用

给单请求 full-prefill 路径准备一个更轻量的一次性 context。

#### 核心类型

- `FullPrefillHostMetadataBuffer`
  单条 full-prefill 元数据。
- `SingleFullPrefillExecutionContext`
  保存：
  - request slot
  - sequence id
  - chunk start/end
  - prompt token ids
  - 一条 prefill host metadata

#### 关键函数

- `Validate()`
  确保它一定是单条、从 0 开始、覆盖全 prompt 的 context。
- `SerializedMetadataBytes()`
  统计 metadata 大小。
- `BuildSingleFullPrefillExecutionContext(...)`
  从 prompt 和 sequence id 快速构建该 context。

#### 作用定位

它不是 batch scheduler 主链路对象，而是 `ModelRunner` 单请求 full-prefill 路径的轻量辅助结构。

### 10.10 `include/runtime/execution_metadata_arena.h` + `src/runtime/execution_metadata_arena.cpp`

#### 文件作用

负责把 host metadata 批量 staged 到 GPU，并发布只含 device 指针的 view。

#### 核心类型

- `MetadataTransferStats`
  统计：
  - `metadata_bytes`
  - `metadata_copy_count`
  - `device_buffer_resized`
- `DecodeDeviceMetadataView`
  decode 相关 device 指针集合。
- `PrefillDeviceMetadataView`
  prefill 相关 device 指针集合。
- `PackedPrefillDeviceMetadataView`
  packed-prefill 相关 device 指针集合和计数。
- `ExecutionMetadataArena`
  持有所有 staging `DeviceBuffer` 和已发布的 device view。

#### `execution_metadata_arena.cpp` 内部辅助函数

- `StageVector(...)`
  核心辅助函数：
  - 如果 host vector 非空，就确保 buffer 容量足够
  - 异步拷贝到 device
  - 累计 H2D 字节数和 copy 次数
  - 返回 device pointer

#### 关键成员函数

- `Stage(const BatchExecutionContext&, cudaStream_t)`
  对 batch context 做 staged 传输。
- `Stage(const SingleFullPrefillExecutionContext&, cudaStream_t)`
  对单 full-prefill context 做 staged 传输。
- `decode_view() / prefill_view() / packed_prefill_view()`
  暴露发布后的 device 视图。
- `stats()`
  暴露 metadata 传输统计。
- `decode_block_tables_buffer()`
  暴露 decode block table buffer，便于测试和调试。
- `ClearPublishedState()`
  每次重新 stage 前先清空已发布状态。

#### 设计意义

这就是项目里“BatchMetadata 异步批量下发”的真正落地点。

### 10.11 `include/runtime/staged_decode_metadata.h` + `src/runtime/staged_decode_metadata.cpp`

#### 文件作用

把 `ExecutionMetadataArena` 里已经 staged 到 device 的 decode metadata 再物化回 host，供 graph planner、测试和一致性检查使用。

#### 核心类型

- `StagedDecodeExecutionMetadataEntry`
  host 侧解包后的 decode entry：
  - block_table
  - query_position
  - kv_seq_len
  - sequence_id
  - request_slot
- `StagedDecodeExecutionMetadataBatch`
  多条 decode entries。

#### `staged_decode_metadata.cpp` 内部辅助函数

- `CopyDeviceArrayToHost(...)`
  通用 D2H 拷贝工具。
- `ValidateRequiredEntryPointers(...)`
  校验 decode device view 中必要指针非空。

#### 关键函数

- `MaterializeStagedDecodeMetadata(view, count)`
- `MaterializeStagedDecodeMetadata(view, count, stream)`
  这两个重载会：
  - 先读 `block_table_indptr`
  - 再按 span 读平铺的 block tables
  - 再读 query positions / kv seq lens / sequence ids / request slots
  - 最终组装回 host entries

#### 为什么需要“先下发再物化回主机”

这看起来绕，但它有两个用途：

- 验证真正 staged 到 GPU 的 metadata 和控制面预测是否一致
- 用统一的 staged 视图作为 decode graph 规划输入，而不是直接依赖原始 host 结构

### 10.12 `include/runtime/staged_prefill_metadata.h` + `src/runtime/staged_prefill_metadata.cpp`

#### 文件作用

与上一个文件类似，但针对 prefill 和 packed-prefill。

#### 核心类型

- `StagedPrefillExecutionMetadataEntry`
  一条 prefill entry 的 host 化结果。
- `StagedPackedPrefillGroup`
  一组 packed-prefill 的 token/segment 元信息。
- `StagedPrefillExecutionMetadataBatch`
  prefill entries + packed groups 的组合结果。

#### `staged_prefill_metadata.cpp` 内部辅助函数

- `CopyDeviceArrayToHost(...)`
  通用 D2H 辅助。
- `ValidateRequiredEntryPointers(...)`
  校验普通 prefill 指针。
- `ValidateRequiredPackedPointers(...)`
  校验 packed-prefill 指针。
- `MaterializePrefillEntries(...)`
  先物化普通 prefill entries。
- `MaterializePackedGroups(...)`
  再把 packed-prefill 的 group/segment/token 信息解包回来。

#### 关键函数

- `MaterializeStagedPrefillMetadata(...)`
  提供多个重载：
  - 只读普通 prefill
  - 读普通 prefill + packed-prefill
  - 可选 stream

#### 与其他文件的关系

- 上游：`ExecutionMetadataArena`
- 下游：`GPUWorker`、graph 规划逻辑、测试

### 10.13 `include/runtime/cuda_graph_runner.h` + `src/runtime/cuda_graph_runner.cpp`

#### 文件作用

负责 decode-only paged batch 的 CUDA graph 规划。

#### 核心类型

- `DecodeCudaGraphMode`
  - `kOff`
  - `kAuto`
  - `kForce`
- `DecodeCudaGraphTelemetry`
  暴露本轮 decode graph 决策：
  - mode
  - used
  - cache_hit
  - captured
  - fallback_reason
  - key_repr
- `DecodeGraphKey`
  用 shape 表示一个 decode batch：
  - batch size
  - block_table_indptr
  - block_table_value_count
- `DecodeGraphPlanDecision`
  当前 shape 的调度决策。
- `DecodeGraphCacheEntry`
  记录某个 key 是否已 captured、是否 warmup seen。
- `DecodeGraphPlanner`
  纯规划器。
- `CudaGraphRunner`
  对外的 decode graph 规划器包装。

#### `cuda_graph_runner.cpp` 核心函数

- `KeyToString(...)`
  把 key 序列化为 trace 文本。
- `DecodeGraphKeyHasher::operator()`
  key 的哈希实现。
- `DecodeGraphPlanner::ObserveKey(...)`
  规划决策核心：
  - mode off 直接禁用
  - 第一次见到 key 标记 warmup
  - 已 warmup 未 captured 时建议 capture
  - 已 captured 时建议 replay
- `MarkCaptured(...)`
  把某个 key 标记成可 replay。
- `Invalidate(...)`
  失效某个 key。
- `TouchKey(...) / RememberWarmup(...) / EvictIfNeeded() / RemoveKey(...)`
  LRU 管理。
- `CudaGraphRunner::Plan(...)`
  从 staged decode batch 构建 key 并返回决策。
- `BuildKey(...)`
  根据每个 entry 的 block table 长度生成 decode graph shape。

### 10.14 `include/runtime/prefill_cuda_graph_runner.h` + `src/runtime/prefill_cuda_graph_runner.cpp`

#### 文件作用

把 graph 规划扩展到：

- 普通 prefill-only paged batch
- packed-prefill-only paged batch

#### 核心类型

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

#### `prefill_cuda_graph_runner.cpp` 内部辅助函数

- `HashCombine(...)`
  key 哈希组合器。
- `MakeModeOffDecision(...)`
  mode off 的公共决策构造器。
- `MakeCapacityZeroDecision(...)`
  容量为零的公共决策构造器。
- `PrefillKeyToString(...)`
  prefill key 文本化。
- `PackedPrefillKeyToString(...)`
  packed-prefill key 文本化。
- `ValidatePrefillShapeInput(...)`
  校验普通 prefill shape。
- `ValidatePackedPrefillShapeInput(...)`
  校验 packed-prefill shape。

#### 关键成员函数

- `PrefillGraphKeyHasher::operator()`
- `PackedPrefillGraphKeyHasher::operator()`
- `PrefillGraphPlanner::ObserveKey(...)`
- `PackedPrefillGraphPlanner::ObserveKey(...)`
- `MarkCaptured(...) / Invalidate(...) / TouchKey(...) / RememberWarmup(...) / EvictIfNeeded() / RemoveKey(...)`
- `PrefillCudaGraphRunner::BuildKey(...)`
- `PrefillCudaGraphRunner::Plan(...)`
- `PackedPrefillCudaGraphRunner::BuildKey(...)`
- `PackedPrefillCudaGraphRunner::Plan(...)`

#### 与 decode graph 的区别

decode graph 的 key 更关注：

- batch size
- block table 稀疏形状

prefill graph 的 key 还要关注：

- entry token 分段
- 每个 segment 需要访问多少 block
- packed group 与 packed token 的边界

### 10.15 `include/runtime/model_runner.h` + `src/runtime/model_runner.cpp`

#### 文件作用

`ModelRunner` 是执行层中的模型编排器。它知道怎样把：

- prompt token ids
- chunk 范围
- decode metadata
- packed-prefill group

翻译成对 `CausalLMModel` 的具体调用。

#### 核心类型

- `PackedPrefillExecutionMode`
  - `kSerialChunkReuse`
  - `kGroupPrefillMath`
  - `kGroupCudaBaseline`
- `FullPrefillExecutionTrace`
  单 full-prefill 路径的 metadata transfer trace。
- `PackedPrefillSegmentExecutionInput`
  packed-prefill 中某段的执行输入。
- `PackedPrefillGroupExecutionInput`
  一组 packed-prefill 的整体输入。
- `PackedPrefillSegmentExecutionOutput`
  某个 segment 的模型输出。
- `PackedPrefillGroupExecutionOutput`
  一组 packed-prefill 的输出与 telemetry。

#### `model_runner.cpp` 内部辅助函数

- `BestEffortSynchronize(...)`
  尽力同步 stream，用于错误恢复。
- `CopyDeviceIntBufferToHost(...)`
  把 device int buffer 拷回 host。
- `ValidatePackedPrefillGroupInput(...)`
  校验 packed group 的 segment/token 布局。
- `ValidatePrefillGraphBatchHostInput(...)`
  校验 prefill graph host 输入。
- `ValidateDecodeGraphBatchHostInput(...)`
  校验 decode graph host 输入。
- `LogicalBlockCountForSeqLen(...)`
  根据 seq len 推导逻辑块数。
- `ValidatePrefillGraphBatchExecutionState(...)`
  校验 paged KV 是否已经为 graph batch 准备好。
- `CreateModelForFamily(...)`
  按模型族实例化 `QwenModel` 或 `LlamaModel`。
- `ResetFullPrefillTrace()`
  清空 full-prefill trace。
- `RecoverOwnedPrefillFailureNoThrow()`
  在 prefill 失败时回收内部状态，避免悬挂。
- `RunPrefillDirect(...)`
  直接走 full prefill。
- `RunPrefillChunkDirect(...)`
  直接走 chunked prefill。
- `EnsureDecodeGraphTestBuffersCapacity(...)`
  确保 decode graph test buffer 容量足够。
- `StageDecodeGraphHostInput(...)`
  把 decode graph host 输入 staged 到内部 test buffers。
- `ReadBackDecodeGraphEntryResult(...)`
  把 decode graph 单 entry 结果读回 host。

#### 关键成员函数

- `Load(model_dir)`
  读 config 并创建正确的模型实现。
- `Prepare(max_seq_len, backend_type)`
  根据 backend 选择 `ContinuousKVCache` 或 `PagedKVCache`，并分配缓存。
- `CreateSequence() / ReleaseSequence(sequence_id)`
  代理给 KV 后端。
- `RunPrefill(...)`
  执行完整 prompt prefill。
- `RunPrefillChunk(...)`
  执行 chunked prefill。
- `RunPrefillGraphBatch(...)`
  执行 graphable 的多 entry prefill batch。
- `RunPackedPrefillGroup(...)`
  执行 packed-prefill group。
- `SetPackedPrefillExecutionMode(...)`
  设置 packed-prefill 高层执行路径。
- `SetPackedPrefillCudaKernelMode(...)`
  设置 packed attention kernel 选择模式。
- `RunDecodeStep(...)`
  执行 decode 单步；提供多个重载：
  - 指定 attention metadata
  - 不指定 metadata，由 sequence id 反查
  - 指定或不指定 stream
- `RunDecodeGraphBatch(...)`
  执行 decode graph batch。
- `PredictAppendTokenSlot(sequence_id)`
  向上层暴露 paged decode 预测能力。
- `paged_block_tokens()`
  查询 paged block 大小。
- `RestorePagedSequenceState(...)`
  恢复 sequence 状态。
- `SequencePhysicalBlocks(...)`
  查询某序列当前 block table。
- `PhysicalBlocksForTokenRange(...)`
  查询 token 范围对应 block。
- `PagedRuntimeStats()`
  暴露 paged runtime 统计。
- `RunDecodeGraphEntryForTest(...)`
  测试辅助函数，执行单个 graph entry。
- `GetModel() / GetKVCacheBackend()`
  获取内部模型或 KV 抽象。

#### 成员所有权

- `std::unique_ptr<CausalLMModel> model_`
- `std::unique_ptr<KVCacheBackend> kv_cache_`
- `ExecutionMetadataArena metadata_arena_`
- `metadata_stream_ / compute_stream_ / metadata_ready_event_`
- packed-prefill 模式状态
- `FullPrefillExecutionTrace`
- decode graph test buffers

#### 与其他文件的关系

- 上游：`GPUWorker`、`LLMEngine::Generate()`
- 下游：`CausalLMModel`、`KVCacheBackend`

### 10.16 `include/runtime/gpu_worker.h` + `src/runtime/gpu_worker.cpp`

#### 文件作用

`GPUWorker` 是 batch 执行层的总调度器。它比 `ModelRunner` 更靠外一层，负责把 batch execution context 真正转换成一次 GPU iteration。

#### 核心类型

- `DecodeExecutionOutput`
  一条 decode 执行结果。
- `PrefillExecutionOutput`
  一条 prefill 执行结果。
- `IterationExecutionResult`
  一轮 iteration 的总体结果和 telemetry：
  - batch kind
  - metadata transfer
  - packed-prefill 设备路径信息
  - graph telemetry
  - decode results
  - prefill results

#### `gpu_worker.cpp` 内部辅助函数

- `AggregatePackedPrefillCudaKernelVariant(...)`
  汇总整个 iteration 的 packed kernel 变体结果。
- `BestEffortSynchronize(...)`
  尽力同步 stream。
- `ValidateStagedPrefillEntryIdentity(...)`
  确认 staged prefill entry 与 execution entry 一致。
- `ValidateStagedDecodeEntryIdentity(...)`
  确认 staged decode entry 与 execution entry 一致。
- `BuildDecodeGraphBatchHostInput(...)`
  从 `BatchExecutionContext + StagedDecodeExecutionMetadataBatch` 构造 decode graph host 输入。
- `IsGraphableDecodeOnlyIteration(...)`
  判断本轮是否适合走 decode graph。
- `IsGraphablePrefillOnlyIteration(...)`
  判断本轮是否适合走普通 prefill graph。
- `LogicalBlockCountForSeqLen(...)`
  推导逻辑块数。
- `IsGraphablePackedPrefillIteration(...)`
  判断本轮是否适合走 packed-prefill graph。
- `BuildPrefillGraphShapeInput(...)`
  为普通 prefill graph 生成 shape 输入。
- `BuildPrefillGraphBatchHostInput(...)`
  构造普通 prefill graph host 输入。
- `BuildPackedPrefillGroupInput(...)`
  从 context 和 staged group 构造 packed-prefill 执行输入。
- `BuildPackedPrefillGraphShapeInput(...)`
  为 packed-prefill graph 生成 shape 输入。

#### 关键成员函数

- `GPUWorker() / ~GPUWorker()`
  创建和销毁 streams、events、内部执行器。
- `LoadModel(model_dir)`
  委托给 `ModelRunner`。
- `Prepare(max_seq_len, backend_type)`
  准备 KV 后端。
- `CreateSequence() / ReleaseSequence()`
  代理 sequence 管理。
- `PredictAppendTokenSlot(sequence_id)`
  暴露 decode 预测能力。
- `SequencePhysicalBlocks(sequence_id)`
  查询 block table。
- `PhysicalBlocksForTokenRange(...)`
  查询 token 范围对应物理块。
- `SetPackedPrefillExecutionMode(...)`
- `SetPackedPrefillCudaKernelMode(...)`
- `SetPrefillCudaGraphMode(...)`
- `SetPackedPrefillCudaGraphMode(...)`
- `SetDecodeCudaGraphMode(...)`
  设置执行模式和 graph 策略。
- `PagedRuntimeStats()`
  代理 paged 统计。
- `ExecuteIteration(const BatchExecutionContext& context)`
  整个 batch iteration 的主函数：
  - stage metadata
  - materialize staged metadata
  - 评估 graph 资格
  - 选择 eager / capture / replay
  - 收集 decode/prefill 输出和 telemetry
- `ExecuteDecodeEntriesEager(...)`
  普通 eager decode 路径。
- `ExecutePrefillEntriesEager(...)`
  普通 eager prefill 路径。
- `OnStagedPrefillBatchMaterialized(...)`
  预留给测试或派生类的 hook。

#### `GPUWorker` 与 `ModelRunner` 的区别

- `GPUWorker` 负责“这一轮 batch 怎么执行”
- `ModelRunner` 负责“某种 prefill/decode 输入怎么跑模型”

前者更偏 batch 编排，后者更偏单次模型执行。

## 11. `model` 模块

`model/` 负责把模型配置、权重、层结构和执行接口组织起来。

### 11.1 `include/model/model_config.h` + `src/model/model_config.cpp`

#### 文件作用

读取并保存模型结构配置。

#### 核心类型

- `ModelFamily`
  - `kUnknown`
  - `kQwen`
  - `kLlama`
- `ModelConfig`
  保存：
  - family
  - hidden size
  - intermediate size
  - num hidden layers
  - num attention heads
  - num key value heads
  - vocab size
  - max position embeddings
  - rms norm eps
  - rope theta

#### 关键函数

- `LoadModelConfig(const std::string& path)`
  从 `config.json` 解析上述结构。

#### 与其他文件的关系

- `PagedKVCache` 用它决定底层池尺寸。
- `DecoderLayer` 用它决定 head 形状和 rope 参数。
- `LoadModel()` 逻辑用 `family` 决定实例化哪个模型。

### 11.2 `include/model/safetensors_reader.h` + `src/model/safetensors_reader.cpp`

#### 文件作用

读取 safetensors 文件并提供张量描述与裸字节访问。

#### 核心类型

- `TensorDescriptor`
  包含：
  - name
  - dtype
  - shape
  - data_begin / data_end
- `SafeTensorsReader`
  内部持有：
  - 文件全部字节
  - 张量名到描述的映射
  - data offset

#### 关键函数

- `SafeTensorsReader(path)`
  读取并解析文件头。
- `Get(name) const`
  获取张量描述。
- `Contains(name) const`
  判断是否有某个张量。
- `DataPtr(desc) const`
  返回某个张量数据起始指针。

### 11.3 `include/model/weight_loader.h` + `src/model/weight_loader.cpp`

#### 文件作用

把原始 safetensors 权重加载为工程内部可消费的 host tensor 结构。

#### 核心类型

- `HostTensor`
  保存：
  - dtype
  - shape
  - bytes
- `DecoderLayerWeights`
  单层 decoder 的全部权重：
  - input norm
  - q/k/v/o proj
  - post attention norm
  - gate/up/down proj
- `DecoderOnlyWeights`
  整个 decoder-only 模型权重：
  - embed tokens
  - 所有层
  - final norm
  - lm head
- `QwenWeights` / `LlamaWeights`
  类型别名。

#### 关键函数

- `LoadQwenWeights(model_dir)`
  读取 Qwen 权重并填充 `DecoderOnlyWeights`。
- `LoadLlamaWeights(model_dir)`
  读取 Llama 权重并填充 `DecoderOnlyWeights`。

#### 与其他文件的关系

- `QwenModel::Load()` 和 `LlamaModel::Load()` 会调用它。
- `DeviceLinear::LoadFromHost()` 和 `DecoderLayer::Load()` 消费它产出的 `HostTensor`。

### 11.4 `include/model/causal_lm_model.h`

#### 文件作用

定义 `ModelRunner` 与具体模型实现之间的抽象执行契约。

#### 核心类型

- `ModelStepOutput`
  单步前向的最小输出：
  - `argmax_token_id`
  - `processed_tokens`
  - `kv_cache_seq_len`
  - `kv_cache_logical_block_count`
  - `attention_backend`
  - actual decode metadata
- `PackedPrefillSegmentForwardInput`
  packed-prefill 单 segment 的最小输入。
- `PrefillGraphBatchHostInput`
  普通 prefill graph 的 host 输入。
- `PrefillGraphBatchDeviceView`
  普通 prefill graph 的 device 输入视图。
- `PrefillGraphBatchResultView`
  普通 prefill graph 的输出视图。
- `DecodeGraphBatchHostInput`
  decode graph host 输入。
- `DecodeGraphBatchLayout`
  decode graph 布局信息。
- `DecodeGraphBatchDeviceView`
  decode graph device 输入。
- `DecodeGraphEntryResult`
  decode graph 单 entry 输出。
- `DecodeGraphEntryResultView`
  decode graph 批输出视图。
- `CausalLMModel`
  抽象接口。

#### 关键虚函数

- `Load(model_dir)`
  载入权重并完成模型对象初始化。
- `ForwardPrefillArgmax(...)`
  完整 prompt prefill。
- `ForwardPrefillChunkArgmax(...)`
  chunked prefill。
- `ForwardPrefillChunkTokensArgmax(...)`
  当上层已经把 chunk token 单独切出时执行 prefill。
- `ForwardPrefillGraphBatchArgmax(...)`
  graph 友好的普通 prefill batch。
- `ForwardPackedPrefillGroupArgmax(...)`
  host 驱动的 packed-prefill。
- `ForwardPackedPrefillGroupArgmaxDevice(...)`
  device-backed packed-prefill。
- `ForwardDecodeArgmax(...)`
  多个重载的 decode 单步接口。
- `ForwardDecodeGraphEntry(...)`
  decode graph replay 中的单 entry 执行接口。
- `config() const`
  返回模型配置。

#### 设计意义

`ModelRunner` 并不知道自己在跑 Qwen 还是 Llama，它只知道自己在调用一个满足 `CausalLMModel` 协议的 decoder-only 模型。

### 11.5 `include/model/decoder_layer.h` + `src/model/decoder_layer.cpp`

#### 文件作用

实现单层 decoder 的前向逻辑，是模型计算层最核心的实现文件之一。

#### 核心类型

- `DeviceLinear`
  封装 device 线性层权重：
  - `in_features`
  - `out_features`
  - `weight_t`
  - `bias`
  - `bias_device`
- `DecoderLayer`
  表示一层完整 decoder。

#### `DeviceLinear` 关键函数

- `LoadFromHost(const HostTensor&, const HostTensor* bias_tensor = nullptr)`
  从 host tensor 读取权重并上传到 device。
- `LoadFromFloatMatrix(...)`
  从直接给出的 float 矩阵构造线性层，常用于测试或 toy 模型。

#### `DecoderLayer` 关键函数

- `DecoderLayer(const ModelConfig& cfg)`
  保存模型结构参数。
- `Load(const DecoderLayerWeights& weights)`
  加载本层所有 norm / proj 权重。
- `ForwardPrefill(...)`
  连续 KV 路径下的完整 prefill。
- `ForwardDecode(...)`
  连续 KV 路径下的单 token decode。
- `ForwardPrefillPaged(...)`
  paged KV 下的普通 prefill。
- `ForwardPrefillPagedChunk(...)`
  paged KV 下的 chunked prefill；会利用已有 prefix 的 decode-style attention metadata。
- `ForwardPrefillPagedPackedGroup(...)`
  host 组织的 packed-prefill 前向。
- `ForwardPrefillPagedPackedGroupDevice(...)`
  device-backed packed-prefill 前向，可选择 baseline/specialized kernel。
- `ForwardDecodePaged(...)`
  paged decode 的 host 驱动版本。
- `ForwardDecodePagedDevice(...)`
  paged decode 的 device 指针版本，适合 staged metadata 和 graph 复用。

#### 私有成员为什么值得关注

`DecoderLayer` 内部有很多 `mutable DeviceBuffer`，例如：

- `decode_normed_device_`
- `decode_q_device_`
- `decode_k_device_`
- `decode_v_device_`
- `decode_attn_context_device_`
- `decode_attn_output_device_`
- `decode_post_attn_norm_device_`
- `decode_gate_device_`
- `decode_up_device_`
- `decode_activated_device_`
- `decode_mlp_output_device_`

这些 buffer 的意义是：

- decode 通常是高频、细粒度、小张量操作
- 如果每步都重新申请显存，开销很大
- 因此层对象内部长期持有这些临时区以复用

#### 与其他文件的关系

- 上游：`DecoderOnlyModelBase`
- 下游：`LaunchEmbeddingGather` 之外几乎所有核心 launcher

### 11.6 `include/model/decoder_only_model_base.h` + `src/model/decoder_only_model_base.cpp`

#### 文件作用

实现 Qwen 和 Llama 共享的 decoder-only 主干逻辑。

#### 关键成员

- `cfg_`
- `embedding_table_host_ / embedding_table_device_`
- `final_norm_weight_ / final_norm_weight_device_`
- `lm_head_`
- `layers_`
- `gemm_`
- `input_workspace_ / output_workspace_`
- `graph_hidden_state_device_ / graph_final_hidden_device_ / graph_logits_device_`

#### 关键函数

- `CopyVectorToDeviceBuffer(...)`
  小型 host 向量复制到 device buffer 的辅助函数。
- `ForwardPrefillArgmax(...)`
  完整 prompt prefill；提供带 stream 和不带 stream 两类重载。
- `ForwardPrefillChunkArgmax(...)`
  chunked prefill；提供重载。
- `ForwardPrefillChunkTokensArgmax(...)`
  上层已准备好 chunk token 时直接执行。
- `ForwardPrefillGraphBatchArgmax(...)`
  把多条 prefill entry 合在一起执行，服务于普通 prefill graph。
- `ForwardPackedPrefillGroupArgmax(...)`
  host 驱动的 packed-prefill 路径。
- `ForwardPackedPrefillGroupArgmaxDevice(...)`
  device-backed packed-prefill 路径；会回填 `PackedPrefillDeviceTransferStats`。
- `ForwardDecodeArgmax(...)`
  decode 单步主入口；有多种重载：
  - 自动从 sequence 反查 metadata
  - 显式传入 metadata
  - 指定 stream
- `ForwardDecodeGraphEntry(...)`
  decode graph 中的单 entry 前向。
- `config() const`
  返回共享配置。

#### 这一层做了什么

它把“模型是一堆层”这件事真正组织起来，完成：

- embedding gather
- 逐层调用 `DecoderLayer`
- final norm
- lm head
- argmax

同时根据运行模式选择：

- continuous 还是 paged
- full prefill 还是 chunked prefill
- host packed-prefill 还是 device packed-prefill
- eager decode 还是 graph decode

### 11.7 `include/model/qwen_model.h` + `src/model/qwen_model.cpp`

#### 文件作用

Qwen 具体模型实现。

#### 关键函数

- `Load(const std::string& model_dir)`
  读取 Qwen 配置与权重，填充：
  - embedding
  - decoder layers
  - final norm
  - lm head

#### 与其他文件的关系

- 继承 `DecoderOnlyModelBase`
- 通过 `LoadQwenWeights()` 获取原始权重

### 11.8 `include/model/llama_model.h` + `src/model/llama_model.cpp`

#### 文件作用

Llama 具体模型实现。

#### 关键函数

- `Load(const std::string& model_dir)`
  读取 Llama 配置与权重，完成同样的模型装配。

#### 与其他文件的关系

- 继承 `DecoderOnlyModelBase`
- 通过 `LoadLlamaWeights()` 获取原始权重

## 12. `kernels` 模块

`kernels/` 是底层 CUDA 计算层。`include/kernels/launchers.h` 统一声明 host launcher，`src/kernels/*.cu` 提供实现。

### 12.1 `include/kernels/launchers.h`

#### 文件作用

定义所有对外可调用的 kernel launcher 和 packed-prefill kernel 选择相关结构。

#### 核心类型

- `PackedPrefillAttentionLaunchOptions`
  控制 packed attention kernel mode。
- `PackedPrefillAttentionLaunchStats`
  返回实际采用的 kernel variant 和 fallback 原因。

#### 核心函数族

- embedding
  - `LaunchEmbeddingGather`
  - `LaunchEmbeddingGatherDeviceIds`
- norm
  - `LaunchRmsNorm`
- rope
  - `LaunchRoPE`
  - `LaunchRoPEDevicePositions`
- elementwise
  - `LaunchAddBias`
  - `LaunchResidualAdd`
  - `LaunchSiluMul`
- dense attention
  - `LaunchDenseAttentionPrefill`
  - `LaunchDenseAttentionDecode`
- paged attention / KV write
  - `LaunchPagedAttentionDecode`
  - `LaunchPagedKVWriteTokenDevice`
  - `LaunchPagedAttentionDecodeDevice`
  - `LaunchPagedAttentionPrefill`
  - `LaunchPagedAttentionPackedPrefill`
  - `PackedPrefillSpecializedKernelSupported`
- sampler
  - `LaunchGreedyArgmax`
  - `LaunchGreedySampleForTest`

#### 与其他文件的关系

- `DecoderLayer` 是最主要调用方。

### 12.2 `src/kernels/embedding.cu`

#### 文件作用

实现 token id 到 embedding 向量的 gather。

#### 核心函数

- `EmbeddingGatherKernel`
- `LaunchEmbeddingGather(...)`
- `LaunchEmbeddingGatherDeviceIds(...)`

### 12.3 `src/kernels/rmsnorm.cu`

#### 文件作用

实现 RMSNorm。

#### 核心函数

- `RmsNormKernel`
- `LaunchRmsNorm(...)`

### 12.4 `src/kernels/rope.cu`

#### 文件作用

实现旋转位置编码。

#### 核心函数

- `RotaryKernel`
- `LaunchRoPE(...)`
- `LaunchRoPEDevicePositions(...)`

### 12.5 `src/kernels/elementwise.cu`

#### 文件作用

实现几个高频 elementwise 原语。

#### 核心函数

- `AddBiasKernel`
- `ResidualAddKernel`
- `SiluMulKernel`
- `LaunchAddBias(...)`
- `LaunchResidualAdd(...)`
- `LaunchSiluMul(...)`

### 12.6 `src/kernels/dense_attention.cu`

#### 文件作用

实现 dense prefill / dense decode attention，主要服务 continuous 路径和某些 baseline。

#### 核心函数

- `LaunchDenseAttentionPrefill(...)`
- `LaunchDenseAttentionDecode(...)`

### 12.7 `src/kernels/paged_attention.cu`

#### 文件作用

实现整个项目中最关键的一组 paged CUDA 算法：

- paged decode attention
- paged prefill attention
- packed-prefill paged attention
- paged KV token 写入

#### 关键内部函数 / kernel

- `PagedTokenHeadPtr(...)`
  计算 paged pool 中某 token/head 起始位置。
- `DenseTokenHeadPtr(...)`
  计算 dense 布局中的对应位置。
- `PagedTokenHeadOffset(...)`
  计算 pool offset。
- `WritePagedKVTokenDeviceKernel`
  把当前 token 的 K/V 写入 paged pool。
- `PagedAttentionDecodeDeviceKernel`
  decode 场景的 paged attention kernel。
- `PagedAttentionPackedPrefillBaselineKernel`
  packed-prefill baseline kernel。
- `PagedAttentionPackedPrefillSpecializedKernel`
  packed-prefill specialized kernel。

#### 对外 launcher

- `LaunchPagedAttentionDecode(...)`
- `LaunchPagedKVWriteTokenDevice(...)`
- `LaunchPagedAttentionDecodeDevice(...)`
- `LaunchPagedAttentionPrefill(...)`
- `LaunchPagedAttentionPackedPrefill(...)`

#### 这个文件为什么最重要

因为 paged 架构的价值不是“有了 block table”就自动出现的，而是要真正把 block table 转换成高效的 K/V 访存。这个文件正是在完成这件事。

### 12.8 `src/kernels/sampler.cu`

#### 文件作用

实现 greedy sampling。

#### 核心函数

- `GreedyArgmaxKernel`
- `LaunchGreedyArgmax(...)`
- `LaunchGreedySampleForTest(...)`

## 13. `scripts` 模块

`scripts/` 负责把“工程能力”变成“可下载、可运行、可验证、可 benchmark、可出报告”的结果。

### 13.1 模型与输入准备脚本

#### `download_qwen_snapshot.py`

- 作用：下载 Qwen 模型快照到本地。
- 核心函数：
  - `parse_args()`
  - `main()`

#### `tokenize_qwen.py`

- 作用：把文本 prompt 转成 token JSON。
- 核心函数：
  - `parse_args()`
  - `main()`

#### `create_toy_qwen_fixture.py`

- 作用：生成 toy Qwen fixture。
- 核心函数：
  - `parse_args()`
  - `main()`

#### `create_toy_llama_fixture.py`

- 作用：生成 toy Llama fixture。
- 核心函数：
  - `parse_args()`
  - `validate_args(...)`
  - `build_config(...)`
  - `build_tensors(...)`
  - `main()`

### 13.2 正确性对照脚本

#### `hf_reference_generate.py`

- 作用：调用 HuggingFace 参考实现生成对照输出。
- 核心函数：
  - `parse_args()`
  - `main()`

#### `compare_next_token.py`

- 作用：对比本项目输出与 HF 参考输出的 next-token。
- 核心函数：
  - `parse_args()`
  - `main()`

### 13.3 可视化与布局检查脚本

#### `inspect_paged_kv_layout.py`

- 作用：查看 paged KV block 布局。
- 核心函数：
  - `logical_block_count(...)`
  - `build_block_table(...)`
  - `print_layout(...)`
  - `main()`

### 13.4 benchmark 与 resume metrics

#### `benchmark_packed_prefill.py`

- 作用：benchmark packed-prefill 多种执行模式。
- 核心函数：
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

- 作用：运行更完整的实验套件，汇总吞吐、延迟、稳定性、模式对比、profiling。
- 核心函数：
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

### 13.5 profiling 与显存采样

#### `nsys_profile_utils.py`

- 作用：运行或解析 Nsight Systems profiling。
- 核心函数：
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

- 作用：周期性采样 `nvidia-smi` 并汇总显存占用。
- 核心函数：
  - `parse_nvidia_smi_csv_row(...)`
  - `query_once(...)`
  - `summarize_samples(...)`
  - `MemorySampler`
  - `main()`

### 13.6 本地验证与报告渲染

#### `runtime_validation_common.py`

- 作用：本地验证脚本共享工具。
- 核心函数：
  - `read_json(...)`
  - `write_json(...)`
  - `command_exists(...)`
  - `run_checked(...)`
  - `_normalize_token_ids(...)`
  - `_materialize_prompt_file_tokens(...)`
  - `materialize_request_tokens(...)`

#### `verify_local_runtime.py`

- 作用：在本机上跑一组 workload，记录输出、trace、显存和摘要。
- 核心函数：
  - `run_workload(...)`
  - `sample_memory_summary(...)`
  - `resolve_gpu_name(...)`
  - `materialize_request_tokens_from_project_root(...)`
  - `write_summary_artifacts(...)`
  - `parse_args()`
  - `main()`

#### `render_validation_report.py`

- 作用：把本地验证原始 JSON 渲染成 summary JSON 和 Markdown 报告。
- 核心函数：
  - `_read_json(...)`
  - `_write_json(...)`
  - `build_resume_mapping(...)`
  - `build_summary_payload(...)`
  - `render_summary_markdown(...)`
  - `main()`

#### `render_resume_metrics_report.py`

- 作用：把 resume metrics 原始结果渲染成可写进总结或简历的摘要。
- 核心函数：
  - `read_json(...)`
  - `write_json(...)`
  - `build_resume_mapping(...)`
  - `build_summary_payload(...)`
  - `render_summary_markdown(...)`

### 13.7 PowerShell 脚本

#### `run_local_validation.ps1`

- 作用：启动本地验证套件。

#### `run_resume_metrics.ps1`

- 作用：启动 resume metrics 套件。

#### `profile_phase8_packed_prefill.ps1`

- 作用：运行 Phase 8 的 packed-prefill profiling。

#### `profile_phase9a_packed_prefill.ps1`

- 作用：运行 Phase 9A 的 packed-prefill profiling。

## 14. `tests` 模块

`tests/` 不是附属物，而是这套工程继续演进的安全底盘。

### 14.1 `tests/cpp/`

这些测试更关注：

- 数据结构正确性
- metadata 组织正确性
- paged KV 行为
- runtime 组件行为
- graph planner 决策

核心文件与作用：

- `test_config_request.cpp`
  覆盖 config / request 基础语义。
- `test_scheduler.cpp`
  覆盖 iteration plan 生成。
- `test_batch_metadata.cpp`
  覆盖 `BatchMetadata` 构建。
- `test_predicted_decode_metadata.cpp`
  覆盖 decode 预测 metadata。
- `test_batch_execution_context.cpp`
  覆盖 execution context 一致性。
- `test_execution_metadata_arena.cpp`
  覆盖 staged 传输。
- `test_paged_kv_cache.cpp`
  覆盖 paged KV 基本行为。
- `test_shared_paged_kv_cache.cpp`
  覆盖 sequence 之间的隔离与共享约束。
- `test_continuous_kv_cache.cpp`
  覆盖连续 KV baseline。
- `test_block_table_boundary.cpp`
  覆盖 block 边界行为。
- `test_paged_attention.cpp`
  覆盖 paged attention 结果。
- `test_kernel_primitives.cpp`
  覆盖基础 kernel 原语。
- `test_weight_loader.cpp`
  覆盖权重加载。
- `test_runtime_base.cpp`
  覆盖 runtime 基础设施。
- `test_gpu_worker.cpp`
  覆盖 GPUWorker batch 执行语义。
- `test_cuda_graph_runner.cpp`
  覆盖 decode graph planner。
- `test_prefill_cuda_graph_runner.cpp`
  覆盖 prefill graph planner。
- `test_model_runner_decode_stream.cpp`
  覆盖 decode 流路径。
- `test_model_runner_prefill_chunk_stream.cpp`
  覆盖 chunked prefill 流路径。
- `test_model_runner_full_prefill_stream.cpp`
  覆盖 full-prefill 流路径。
- `test_llm_engine_batch.cpp`
  覆盖 batch engine 主流程。
- `test_smoke.cpp`
  基础 smoke test。

### 14.2 `tests/python/`

这些测试更关注：

- CLI 集成
- 端到端行为
- correctness 对照
- benchmark/report/profiling 脚本链路

核心文件与作用：

- `test_qwen_generate_integration.py`
  多步 Qwen 生成集成测试。
- `test_prefill_first_token.py`
  prefill 首 token 正确性。
- `test_decode_step.py`
  decode 第二步行为对齐。
- `test_paged_decode_step.py`
  paged decode 行为对齐。
- `test_chunked_prefill_integration.py`
  chunked prefill 集成验证。
- `test_full_prefill_matches_chunked_prefill.py`
  full prefill 与 chunked prefill 一致性。
- `test_default_paged_backend.py`
  默认后端检查。
- `test_continuous_batching_mixed_requests.py`
  混合长短请求的 continuous batching。
- `test_request_block_reuse_integration.py`
  block 回收复用。
- `test_predicted_decode_trace_integration.py`
  predicted trace 与 actual trace 对齐。
- `test_gpuworker_metadata_trace_integration.py`
  metadata transfer trace 暴露。
- `test_packed_prefill_trace_integration.py`
  packed-prefill trace 暴露。
- `test_packed_prefill_cuda_path_integration.py`
  packed CUDA 路径 trace。
- `test_decode_cuda_graph_integration.py`
  decode graph trace。
- `test_prefill_cuda_graph_integration.py`
  prefill graph trace。
- `test_packed_prefill_cuda_graph_integration.py`
  packed-prefill graph trace。
- `test_llama_toy_integration.py`
  toy Llama 集成路径。
- `test_benchmark_packed_prefill.py`
  packed-prefill benchmark 脚本。
- `test_resume_metrics_suite.py`
  resume metrics 套件。
- `test_resume_metrics_report.py`
  resume metrics 报告渲染。
- `test_local_validation_suite.py`
  本地验证套件。
- `test_local_validation_report.py`
  本地验证报告。
- `test_nsys_profile_utils.py`
  nsys 工具链。

### 14.3 `tests/fixtures/`

这个目录提供稳定可重放的测试输入，包括：

- `configs/`
- `prompts/`
- `requests/`
- `validation/`
- `toy_qwen/`
- `toy_qwen_unsupported_head_dim/`

## 15. 关键对象之间的调用关系

这一章把最容易混淆的文件和对象串起来。

### 15.1 从请求到调度

```text
main.cpp
-> BatchRequestInput
-> Request
-> RequestState
-> Scheduler::BuildIterationPlan()
```

这个阶段只关心：

- 请求内容
- 到达时间
- 已消费 prompt 进度
- 当前是否应该 decode/prefill

### 15.2 从调度到 metadata

```text
IterationPlan
-> BatchMetadata::Build()
-> PredictedDecodeBatchMetadata::Build()
-> BuildBatchExecutionContext()
```

这个阶段把“调度语义”变成“执行语义”：

- decode 用 predicted block table
- prefill 展开 chunk 和 packed segments
- 把 request id 转成 request slot / sequence id

### 15.3 从 execution context 到 staged device metadata

```text
BatchExecutionContext
-> ExecutionMetadataArena::Stage()
-> DecodeDeviceMetadataView / PrefillDeviceMetadataView / PackedPrefillDeviceMetadataView
```

这是 host 控制面和 GPU 执行面之间的真正桥梁。

### 15.4 从 staged metadata 到 graph 规划

```text
ExecutionMetadataArena::Stage()
-> MaterializeStagedDecodeMetadata()
-> CudaGraphRunner::Plan()

ExecutionMetadataArena::Stage()
-> MaterializeStagedPrefillMetadata()
-> PrefillCudaGraphRunner::Plan()
-> PackedPrefillCudaGraphRunner::Plan()
```

graph 规划依赖的是 staged 后的真实 shape，而不是原始 host 结构。

### 15.5 从 `GPUWorker` 到 `ModelRunner`

```text
GPUWorker::ExecuteIteration()
-> eager path / graph path 选择
-> ModelRunner::RunPrefill(...)
-> ModelRunner::RunDecodeStep(...)
-> ModelRunner::RunPackedPrefillGroup(...)
-> ModelRunner::RunDecodeGraphBatch(...)
-> ModelRunner::RunPrefillGraphBatch(...)
```

### 15.6 从 `ModelRunner` 到模型主干

```text
ModelRunner
-> CausalLMModel
-> DecoderOnlyModelBase
-> DecoderLayer
```

这一层决定具体调用哪种模型前向：

- Qwen 还是 Llama
- continuous 还是 paged
- full/chunked/packed
- eager 还是 graph

### 15.7 从 `DecoderLayer` 到 kernel

```text
DecoderLayer
-> LaunchRmsNorm
-> GemmRunner::MatMulFp32
-> LaunchRoPE
-> LaunchDenseAttention* or LaunchPagedAttention*
-> LaunchAddBias / LaunchResidualAdd / LaunchSiluMul
-> GemmRunner::MatMulFp32
-> LaunchGreedyArgmax
```

### 15.8 decode 场景下 block table 的关键流转

```text
PagedKVCache::PredictAppendTokenSlot(sequence_id)
-> PredictedDecodeBatchMetadata
-> BuildBatchExecutionContext
-> ExecutionMetadataArena::Stage
-> StagedDecodeExecutionMetadataBatch
-> DecodeAttentionMetadata / DecodeGraphBatchHostInput
-> LaunchPagedAttentionDecode*
```

这条链路就是 paged decode 能成立的关键。

## 16. 对“Owned 对象生命周期”的直接回答

你之前问过一个很关键的问题：上层调度器到底怎么管理这些 `Owned*Metadata` 或 execution context 之类对象的生命周期。

这个项目当前的答案是：

### 16.1 谁拥有 `Request` / `RequestState`

- `LLMEngine::GenerateBatch()` 的局部 `std::vector<RequestState>` 拥有它们。
- 它们在整个 batch 结束前一直有效。

### 16.2 谁拥有 `BatchMetadata` / `PredictedDecodeBatchMetadata` / `BatchExecutionContext`

- 也是 `LLMEngine::GenerateBatch()` 在每轮 iteration 中的局部对象拥有。
- 它们只服务于当前 iteration。
- 当前轮执行完就可以销毁，下一轮重新构造。

### 16.3 谁拥有 `OwnedDecodeAttentionMetadata` / `OwnedPackedPrefillAttentionMetadata`

- 这些通常是模型执行函数内部的临时局部对象。
- 它们先拥有 `std::vector`，再导出 raw pointer view 给 kernel launcher。
- 只在当前调用栈有效，不跨 iteration 复用。

### 16.4 谁拥有 staged device buffers

- `ExecutionMetadataArena` 拥有所有 device buffer。
- `GPUWorker` 和 `ModelRunner` 各自长期持有自己的 arena。
- 这些 buffer 跨 iteration 复用，只是每轮更新内容。

### 16.5 谁拥有 graph cache

- 三类 graph runner 内部长期持有 key/cache/LRU 状态。
- `GPUWorker` 持有 graph runner，因此 graph cache 的寿命与 `GPUWorker` 一致。

也就是说，这个项目的生命周期管理总体遵循：

```text
长生命周期对象：
LLMEngine / GPUWorker / ModelRunner / PagedKVCache / GraphRunner / DeviceBuffer pools

中生命周期对象（每个 batch 或每个 iteration）：
RequestState / BatchMetadata / PredictedDecodeBatchMetadata / BatchExecutionContext

短生命周期对象（每个函数栈）：
OwnedDecodeAttentionMetadata / OwnedPackedPrefillAttentionMetadata / 各类 helper vectors
```

## 17. 对“为什么不是把整块 KV 全量拷回 CPU”的直接回答

这个问题也非常关键，值得在文档里单独说清楚。

当前 paged KV 的主路径是：

- 底层池常驻 GPU
- 每层有 `key_pool_device` / `value_pool_device`
- 每个 sequence 只维护逻辑块到物理块的映射
- decode/prefill kernel 直接在 GPU 上按 block table 访问这些池

因此：

- 生成一个新 token 时，不会把该 token 的 KV 拷回 CPU 再管理
- 也不会每轮把几十 GB 的 `layer_pool_bytes` 全量拉回 host

真正发生的是：

1. 上层只更新 sequence 的逻辑状态和 block table
2. `WriteTokenDevice()` 或 paged KV kernel 直接把新 token 的 K/V 写入 GPU pool
3. attention kernel 通过 block table 从 GPU pool 读取历史 K/V

只有在以下场景才会做 host 观察：

- 调用 `Layer()` 读取 host 视角
- 调用 `MaterializeLayerDense()` 做验证或对照
- 某些测试显式检查 paged 布局

所以，paged 设计的核心不是“把 KV 打碎后再频繁搬来搬去”，而是“在 GPU 内部以物理块方式长期管理，而 host 只维护映射和控制信息”。

## 18. 当前工程的边界

截至当前版本，这套工程已经很完整，但边界也很明确。

### 已经落地的主线

- `Qwen` 主路径
- `Llama` 共享 decoder-only 主干与 toy 验证路径
- `ContinuousKVCache`
- `PagedKVCache`
- `PredictAppendTokenSlot()`
- `continuous batching`
- `chunked prefill`
- `packed prefill`
- `packed-prefill CUDA baseline path`
- `decode CUDA graph`
- `prefill CUDA graph`
- `packed-prefill CUDA graph`
- `metadata staged transfer`
- `local validation / resume metrics / nsys / report rendering`

### 暂未纳入主范围

- quantization
- multi-GPU
- OpenAI-compatible server
- 更激进的整层 fully fused 路径
- 更深入的 kernel 极限优化

## 19. 推荐阅读顺序

如果你要继续读源码，推荐顺序如下：

1. `src/main.cpp`
2. `include/engine/llm_engine.h`
3. `src/engine/llm_engine.cpp`
4. `include/engine/scheduler.h`
5. `src/engine/scheduler.cpp`
6. `include/runtime/batch_metadata.h`
7. `include/runtime/predicted_decode_metadata.h`
8. `include/runtime/batch_execution_context.h`
9. `src/runtime/batch_execution_context.cpp`
10. `src/runtime/execution_metadata_arena.cpp`
11. `src/runtime/gpu_worker.cpp`
12. `include/runtime/model_runner.h`
13. `src/runtime/model_runner.cpp`
14. `include/memory/paged_kv_cache.h`
15. `src/memory/paged_kv_cache.cpp`
16. `include/model/causal_lm_model.h`
17. `include/model/decoder_only_model_base.h`
18. `src/model/decoder_only_model_base.cpp`
19. `include/model/decoder_layer.h`
20. `src/model/decoder_layer.cpp`
21. `include/kernels/launchers.h`
22. `src/kernels/paged_attention.cu`

## 20. 面试或项目汇报的讲解顺序建议

如果你不是给源码维护者讲，而是给面试官、答辩老师、组里同学讲，建议按下面顺序说：

1. 先讲目标
   从零实现一个 C++/CUDA 的 decoder-only LLM 推理框架，兼容 Qwen/Llama，重点复现 vLLM 风格 paged KV 和 continuous batching。
2. 再讲系统主链路
   `Request -> Scheduler -> BatchMetadata -> GPUWorker -> ModelRunner -> DecoderLayer -> CUDA kernels`
3. 再讲两个最难点
   - paged KV 的逻辑块到物理块映射
   - iteration-level 调度和 metadata staged transfer
4. 再讲三种 prefill 和 graph
   full/chunked/packed-prefill，以及 decode/prefill/packed-prefill graph。
5. 最后讲验证与指标
   correctness、benchmark、profiling、report pipeline。

## 21. 核心文件逐文件深挖补充

这一章是在前面“总览版说明”之上，再往下多挖一层。

前面的章节已经回答了：

- 整体链路是什么
- 各模块边界是什么
- 主要类型和主要函数有哪些

这一章重点回答另外三个更细的问题：

1. 这个文件为什么必须单独存在，而不是被并进别的文件。
2. 这个文件里的函数不是孤立的，它们在文件内部是怎样串起来工作的。
3. 调用这个文件时，数据是怎样流入、被修改、再流出的。

也就是说，这一章不是简单重新列一遍函数名，而是把“文件职责”和“函数协作”写得更接近真正读源码时的理解顺序。

### 21.1 `src/main.cpp` 深挖

#### 这个文件为什么要单独存在

`src/main.cpp` 必须独立存在，因为它承担的是“程序入口”和“工程外壳”职责，而不是推理内核职责。它解决的是下面这些和核心算法无关、但程序必须处理的问题：

- 命令行参数怎么解释
- 模型目录和输入文件怎么读取
- 字符串参数怎么映射到强类型枚举
- 单请求模式和批处理模式怎么分流
- 结果如何写回 JSON
- profiling 何时开始、何时停止

如果把这些逻辑塞进 `LLMEngine`，那么 `LLMEngine` 就会同时承担“推理内核”和“CLI 宿主”两种职责，边界会明显变脏。

#### 这个文件里的函数是怎么分层的

这个文件内部的函数大致分成四层：

- 参数解析层
  负责把命令行字符串变成强类型配置。
- 输入反序列化层
  负责把 token 文件、requests JSON 变成内存对象。
- 输出序列化层
  负责把生成结果写回 JSON。
- 总控入口层
  由 `main(...)` 把前面三层和 `LLMEngine` 串起来。

#### 关键函数更细解释

- `ParseKVCacheBackendType(...)`
  作用不是简单返回一个枚举，而是把“字符串配置”提升成“后续运行时分支的唯一真相源”。之后 `GenerateBatch()` 是走 `ContinuousKVCache` 还是 `PagedKVCache`，就靠它决定。
- `ParsePackedPrefillExecutionMode(...)`
  它决定的是 packed-prefill 的高层执行策略，而不是单个 kernel 细节。也就是说，它影响的是 `GPUWorker -> ModelRunner` 的分支选择。
- `ParsePackedPrefillCudaKernelMode(...)`
  它控制的是 packed attention 更底层的 kernel 选择策略，会一路传递到 `DecoderLayer::ForwardPrefillPagedPackedGroupDevice()` 和 `LaunchPagedAttentionPackedPrefill(...)`。
- `ParseDecodeCudaGraphMode(...)` / `ParsePrefillCudaGraphMode(...)` / `ParsePackedPrefillCudaGraphMode(...)`
  这几个函数的作用是把不同 graph 家族的策略分开。这样 decode graph、普通 prefill graph、packed-prefill graph 可以独立开关，不会混成一个含糊的总开关。
- `ReadAllText(...)`
  它是所有文件输入的最底层辅助，意义在于把 I/O 与解析分开：先拿到纯文本，再交给不同解析函数。
- `ParseTokenIds(...)`
  它通常服务于单请求推理场景，把 token 列表输入变成 `std::vector<std::int32_t>`，再直接喂给 `LLMEngine::Generate()`。
- `ParseBatchRequests(...)`
  这是批处理入口的关键文件级函数。它把 JSON 中的 request id、prompt token ids、arrival iteration、max_new_tokens 统一变成 `BatchRequestInput`，后面 `LLMEngine::GenerateBatch()` 就不再关心原始 JSON 结构。
- `WriteStepsJson(...)` / `WriteBatchStepsJson(...)`
  它们不是简单“打印结果”，而是在把内部 trace 结构导出成可验证、可做实验记录、可被脚本继续消费的工件。
- `main(...)`
  它真正做的事情可以概括为：
  1. 解析参数
  2. 构造 `GenerationConfig`
  3. 构造 `LLMEngine`
  4. 根据模式决定调用 `Generate()` 还是 `GenerateBatch()`
  5. 写出结果

#### 这个文件内部函数如何配合

可以把 `main.cpp` 看成一个非常薄的“装配文件”：

```text
Parse* 函数
-> 形成强类型配置
-> main(...) 组装 GenerationConfig
-> 调用 LLMEngine
-> Write*Json 导出结果
```

也就是说，这个文件不保存长期状态，不拥有模型，不拥有请求，只做“入口整流”。

### 21.2 `src/engine/llm_engine.cpp` 深挖

#### 这个文件为什么重要

如果说 `main.cpp` 是工程入口，那么 `llm_engine.cpp` 就是“真正的控制中心”。它的职责不是做底层计算，而是保证：

- 请求能被构造成正确的运行时对象
- 每一轮 iteration 的生命周期完整闭环
- 调度、metadata 构造、执行、状态更新、资源释放按正确顺序发生

它实际上是“控制面主循环”的落地点。

#### 内部辅助函数各自承担什么角色

- `MakeRequest(...)`
  这个函数负责从“外部输入格式”过渡到“内部业务对象”。它完成两个重要初始化：
  - `all_token_ids` 先复制 prompt
  - `cur_seq_len` 初始等于 prompt 长度
  这保证了后续 prefill 和 decode 都能基于一致的初始长度工作。
- `AppendGenerationStep(...)`
  这个函数的价值在于把偏执行层的 `ModelStepOutput` 压缩成对外更友好的 `GenerationStep`。它实际上承担了一次“内部 trace 到外部 trace 的投影”。
- `RequestStateForSlot(...)` / `RequestResultForSlot(...)`
  这两个函数是 request slot 到真实对象的安全映射层。之所以需要它们，是因为执行层返回的是 `request_slot`，而不是直接返回指针，避免跨层持有请求对象。
- `TotalReservedTokens(...)`
  这是一个很容易被忽略但很关键的函数。它不是统计当前 batch 的 token 数，而是统计“本次运行理论上可能需要的最大 token 容量”，用于 `GPUWorker::Prepare()` 提前准备 KV 资源上限。
- `PackedPrefillTokenCount(...)`
  这个函数的存在意义是让 trace 层不必重新理解 packed-prefill 结构，只需要拿到聚合后的 token 数量。
- `RequestHasArrived(...)`
  它把 arrival iteration 机制显式化，支持“并不是所有请求都在第 0 轮进入”的实验场景。
- `ShouldPreferOrdinaryPrefillGraphPlan(...)`
  它的作用是做图模式之间的策略仲裁。不是所有 prefill batch 都应该优先走 packed-prefill graph，它在这里给出一个明确策略。
- `TracePrefillMode(...)`
  它把内部枚举变成外部可读 trace 文本，保证验证脚本和报告层不依赖 C++ 枚举名。
- `NowSteadyMicros()` / `NormalizeEndMicros(...)`
  这两个时间辅助函数是验证层的基础，确保 TTFT、TPOT、batch duration 这些指标都有可比较的时间戳语义。

#### `GenerateBatch(...)` 这一个函数内部到底分成几段

`GenerateBatch(...)` 虽然只有一个对外入口，但内部其实可以分成八个阶段：

1. 输入与配置校验
   先检查 `prefill_chunk_tokens`、`max_running_requests`、`max_batch_tokens`、backend 类型是否合法。
2. 初始化 worker 与调度配置
   包括设置 packed-prefill mode、graph mode，并调用 `Prepare()` 预分配执行资源。
3. 构造 `RequestState` 数组和结果容器
   把每个外部请求转换为内部运行时对象；需要 decode 的请求在这里创建 `sequence_id`。
4. 进入 iteration 主循环
   每轮先筛选“已到达请求”，然后调用 `Scheduler::BuildIterationPlan()`。
5. 构造 metadata
   这一段会依次构造：
   - 当前 sequence 的 block table 快照
   - `BatchMetadata`
   - `PredictedDecodeBatchMetadata`
   - `BatchExecutionContext`
6. 执行 iteration
   调用 `GPUWorker::ExecuteIteration()` 得到 decode/prefill 输出和 telemetry。
7. 更新请求状态
   这一步最关键，因为真正的请求状态提交发生在这里，而不是执行层内部。包括：
   - prompt consumed 更新
   - generated token 追加
   - first-token 时间记录
   - finish 状态与 finish_reason 更新
8. 回收资源并写 trace
   包括：
   - 记录释放的 physical blocks
   - 释放已结束 sequence
   - 刷新 paged KV runtime 统计
   - 记录 metadata bytes / graph telemetry

#### 为什么说它是“唯一状态提交点”

因为 `GPUWorker` 和 `ModelRunner` 只返回执行结果，并不直接修改 `RequestState`。这带来两个好处：

- 调度层和执行层不会同时写请求状态，避免并发语义混乱。
- 请求生命周期的语义被集中在一个地方，便于验证和 trace。

### 21.3 `src/engine/scheduler.cpp` 深挖

#### 这个文件为什么不能再薄了

`scheduler.cpp` 当前实现不算复杂，但它已经承担了 iteration-level 调度的最小闭环。它至少要回答三件事：

- 当前轮哪些请求跑 decode
- 当前轮哪些请求跑 prefill
- prefill 之间怎样形成 packed group

如果这个文件不存在，这些规则就会散落到 `LLMEngine`，导致控制流不可维护。

#### 文件内部只有两个真正核心逻辑

- `BuildPackedPrefillGroups(...)`
- `Scheduler::BuildIterationPlan(...)`

#### `BuildPackedPrefillGroups(...)` 的实际作用

这个辅助函数当前实现并不复杂，但它非常重要，因为它把“多个 prefill chunk”提升为“packed-prefill 可执行布局”。

它逐个 chunk 做这些事：

- 计算 chunk token 数
- 为每个 chunk 分配 packed token 起止位置
- 构造 `PackedPrefillSegment`
- 累计 packed cursor

最终把所有 segment 放入一个 `PackedPrefillGroup`。也就是说，当前版本的 packed 策略是“单轮所有可打包 chunk 合成一个 group”，而不是多组复杂装箱。

#### `BuildIterationPlan(...)` 的真实处理顺序

这个函数不是一口气做所有事，而是按非常明确的顺序分层：

1. 过滤掉空指针和已经 finished 的请求。
2. 按 `arrival_order` 排序，保证 FCFS 语义稳定。
3. 按请求状态把请求分成三类：
   - decode candidates
   - running prefill candidates
   - waiting prefill candidates
4. 先按 `max_running_requests` 从 decode candidates 中截出 active decode 请求。
5. 剩余运行槽位优先给 running prefill，再给 waiting prefill。
6. 先把 decode request ids 放进 `IterationPlan`，并消耗 token budget。
7. 再为 prefill 请求分配 chunk，chunk 大小受三者共同限制：
   - 剩余 prompt token
   - `prefill_chunk_tokens`
   - 当前 batch 剩余 token budget
8. 最后基于本轮 prefill chunks 生成 packed-prefill groups。

#### 这个文件中的函数和状态是怎样配合的

`Scheduler` 本身几乎不持有动态运行时状态，它只持有配置 `cfg_`。真正的动态信息都在 `RequestState` 里。因此：

- `Scheduler` 更像一个纯 planner
- `RequestState` 才是调度上下文的真相源

这也是为什么它的输入是 `std::vector<RequestState*>` 而不是自管队列。

### 21.4 `src/memory/paged_kv_cache.cpp` 深挖

#### 这个文件为什么是 paged 架构的核心

`paged_kv_cache.cpp` 真正承担的是“把逻辑序列映射到物理显存块”的职责。它不是单纯的张量容器，而是一套小型显存管理器。

#### 这个文件内部的函数可以分成五类

- 分配与初始化函数
- sequence 生命周期函数
- token 追加与预测函数
- host/device 访问函数
- 统计与调试函数

#### 分配与初始化函数

- `Allocate(...)`
  作用不是简单分配几个 vector，而是根据：
  - layer 数
  - kv head 数
  - head dim
  - block size
  - max_seq_len
  推导出整个 paged pool 的物理尺寸。它决定了后续每个 physical block 的地址推导规则。
- `ResetFreeBlocks()`
  重建空闲物理块池，是整个 block 分配器的基础。
- `ElementsPerLayerPool()` / `LayerPoolBytes()`
  这两个函数负责计算每层 pool 的元素数和字节数，本质上是在把“模型维度”翻译成“底层存储体积”。

#### sequence 生命周期函数

- `CreateSequence()`
  创建 sequence id，并初始化其 `PagedSequenceState`。
- `ReleaseSequence(sequence_id)`
  做的事情不只是删除 map 项，更关键的是把该 sequence 占用的 physical block 逐个归还到空闲池。
- `GetSequenceState(...)` / `GetMutableSequenceState(...)`
  它们是 sequence 状态访问的唯一入口，保证逻辑块映射只在这个文件中被集中管理。

#### token 追加与预测函数

- `PredictAppendTokenSlot(sequence_id) const`
  这个函数的重点不是写入，而是“预演”。它会基于当前 `seq_len` 和 block table 推导：
  - query position
  - 追加后 kv_seq_len
  - predicted block table
  - 是否会新分配 block
  decode 在真正执行前依赖的就是它。
- `AppendTokenSlot(sequence_id)`
  这是正式提交版本。它会在需要时调用 `AllocatePhysicalBlock()`，然后真正更新 sequence 的：
  - `seq_len`
  - `logical_to_physical_block`
  并返回可写入的 `TokenBlockLocation`。
- `AllocatePhysicalBlock()`
  它是整个 paged 分配器最底层的“取块”操作，如果没有空闲块，就意味着本轮 admission 或执行策略会失败。

#### host/device 访问函数

- `TokenLocation(...)`
  作用是把一个逻辑 token 位置映射成：
  - 落在哪个逻辑块
  - 对应哪个 physical block
  - 在块内偏移是多少
- `physical_block_for_logical_block(...)`
  它是 block table 的点查接口，给上层快速查询逻辑块映射。
- `LayerKeyDeviceTensor(...)` / `LayerValueDeviceTensor(...)`
  这两个函数把底层 device pool 包装成 `TensorView`，供 kernel 直接使用。它们返回的是“GPU 主存储视图”，不是 host 副本。
- `WriteToken(...)`
  host 侧写入版本，通常服务于连续或验证路径。
- `WriteTokenDevice(...)`
  device 侧写入版本，是实际 paged decode / paged prefill 主路径更重要的写入口。
- `EnsureLayerHostSynchronized(layer_idx) const`
  它解决的问题是：如果 device mirror 比 host 视图更新，host 在读取前必须同步，否则 `Layer()` 和 `MaterializeLayerDense()` 看到的是旧数据。

#### 统计与调试函数

- `MaterializeLayerDense(...)`
  它不是主推理路径函数，而是“把 paged 布局摊平成 dense 布局”的调试/对照工具。
- `RuntimeStats()`
  把 block 级真实运行状态汇总出来，便于 trace、benchmark 和验证层观察。

#### 这个文件内部函数的协作主线

可以浓缩成下面一条链：

```text
Allocate
-> CreateSequence
-> PredictAppendTokenSlot / AppendTokenSlot
-> WriteTokenDevice
-> Layer*DeviceTensor 被 attention kernel 读取
-> RuntimeStats / MaterializeLayerDense 供验证层观察
```

### 21.5 `src/runtime/batch_metadata.cpp`、`predicted_decode_metadata.cpp`、`batch_execution_context.cpp` 联合深挖

这三个文件最好放在一起看，因为它们本质上在完成同一件事的三个阶段。

#### 第 1 阶段：`batch_metadata.cpp`

这个文件把 `IterationPlan` 变成“结构化 batch 语义”。

- `InferBatchKind(...)`
  判断本轮是 decode-only、prefill-only、mixed 还是 empty。
- `BatchMetadata::Build(...)`
  关键动作包括：
  - 为每个 decode 请求拷出当前 block table
  - 记录 query position 和 kv seq len
  - 为每个 prefill chunk 记录 chunk 起止和 `kv_seq_len_before_chunk`
  - 为 packed-prefill 构造 group/packed-token 的 indptr

也就是说，这一步的重点是“把 plan 摊平”。

#### 第 2 阶段：`predicted_decode_metadata.cpp`

这个文件把 decode 的“当前 block table”进一步升级为“下一拍 block table”。

- `PredictedDecodeBatchMetadata::Build(...)`
  对每个 decode 请求都要求：
  - 必须能在 `predictions` 中找到对应 sequence
  - predicted block table 不能为空
  - 再把 predicted block table 扁平化写入批量数组
- `MakePredictedDecodeAttentionMetadata(...)`
  提供按 entry 抽取只读 attention view 的能力

这一步的重点是“让 decode 在执行前就看到追加 token 后的未来形状”。

#### 第 3 阶段：`batch_execution_context.cpp`

这个文件把前两步的结果真正组装成执行上下文。

- `BuildBatchExecutionContext(...)`
  它内部按顺序完成：
  1. 复制 `BatchKind`
  2. 把 predicted decode entries 变成真正的 `DecodeExecutionEntry`
  3. 从 `RequestState` 取出 request slot、最后一个生成 token、prompt tokens
  4. 把 prefill entry 变成 `PrefillExecutionEntry`
  5. 判断每条 prefill 是 full 还是 chunked
  6. 把 packed-prefill 的 segment 和 token 全部按执行顺序展开
  7. 统一 `Validate()`

- `Validate()`
  它非常关键，因为它不只做“有没有空指针”这种浅校验，而是在验证：
  - block_table_indptr 是否和 block table 真正一致
  - prefill chunk 是否与 prompt 长度匹配
  - packed-prefill 的 group/segment/token 展开是否自洽

这一步的重点是“把批次语义转换为执行语义，并做最后一道一致性守门”。

### 21.6 `src/runtime/execution_metadata_arena.cpp`、`staged_decode_metadata.cpp`、`staged_prefill_metadata.cpp` 联合深挖

这三份文件一起构成了“metadata staged transfer 子系统”。

#### `execution_metadata_arena.cpp` 的职责

它负责 H2D 批量下发。

- `StageVector(...)`
  是这个文件最关键的底层 helper。它做三件事：
  - 保证 buffer 容量足够
  - 发起异步拷贝
  - 更新统计信息
- `Stage(const BatchExecutionContext&, stream)`
  会分别把 decode / prefill / packed-prefill 的 host 数组 staged 到各自的 `DeviceBuffer`。
- `Stage(const SingleFullPrefillExecutionContext&, stream)`
  是单请求 full-prefill 的轻量版本。

这个文件的价值在于：把零散 metadata 统一压进一批长期复用的 staging buffers，减少频繁小拷贝。

#### `staged_decode_metadata.cpp` 的职责

它负责 D2H 物化 decode metadata，主要服务：

- decode graph 规划
- 测试验证
- trace 检查

核心协作顺序是：

1. 先复制 `block_table_indptr`
2. 由 indptr 确认需要复制多少 `block_tables`
3. 再复制 query positions / kv seq lens / sequence ids / request slots
4. 最终组装成 `StagedDecodeExecutionMetadataBatch`

这保证了 host 观察到的是“与 device 上真正 staged 内容一致的视图”，而不是控制面原始副本。

#### `staged_prefill_metadata.cpp` 的职责

它和 decode 版本类似，但多了一层 packed-prefill 结构化恢复。

- `MaterializePrefillEntries(...)`
  先恢复普通 prefill entries。
- `MaterializePackedGroups(...)`
  再恢复：
  - group indptr
  - packed token indptr
  - token ids / token positions
  - segment request slots / sequence ids / chunk spans

所以这三个文件的完整关系其实是：

```text
BatchExecutionContext
-> ExecutionMetadataArena::Stage()
-> device-side staged buffers
-> MaterializeStaged*Metadata()
-> graph planner / eager executor / tests
```

### 21.7 `src/runtime/cuda_graph_runner.cpp` 与 `prefill_cuda_graph_runner.cpp` 深挖

#### 这两个文件为什么要独立出来

因为 graph 规划不是模型逻辑，也不是调度逻辑，它更像“执行形状缓存策略”。把它们独立出来有两个好处：

- graph 策略变化不会污染模型代码
- decode、prefill、packed-prefill 三种图路径可以独立演化

#### `cuda_graph_runner.cpp` 的关键理解点

- `BuildKey(...)`
  它关心的不是 token 值，而是 decode batch 的结构形状：
  - batch size
  - 每条 entry 的 block table 长度
- `ObserveKey(...)`
  它给出的决策不是“是否一定能成功 capture”，而是“当前从缓存视角看，应该 warmup / capture / replay 哪一种动作”。
- `MarkCaptured(...)`
  只有当外层真的完成 capture 后，才应该调用它，把某个 key 标记为可 replay。

#### `prefill_cuda_graph_runner.cpp` 的关键理解点

这个文件实际上维护了两套 planner：

- `PrefillGraphPlanner`
- `PackedPrefillGraphPlanner`

它们共享的核心思想是一样的：

- 先把 shape 抽象成 key
- 用 `ObserveKey(...)` 做 warmup/capture/replay 决策
- 用 LRU 维护有限的 graph entry 缓存

不同点在于：

- 普通 prefill graph 的 key 关注 entry token 分段和 block_table_indptr
- packed-prefill graph 的 key 还要额外关注 group/segment/token 三层 indptr

### 21.8 `src/runtime/model_runner.cpp` 深挖

#### 为什么说它是“执行编排器”

`ModelRunner` 不直接做调度，也不直接做 kernel 数学实现。它负责的是把不同执行模式翻译成对 `CausalLMModel` 的正确调用。因此它的核心价值是“模式编排”。

#### 文件内部 helper 的分工

- 输入校验类
  - `ValidatePackedPrefillGroupInput(...)`
  - `ValidatePrefillGraphBatchHostInput(...)`
  - `ValidateDecodeGraphBatchHostInput(...)`
  这些函数的意义是把“执行前条件”集中在模型执行层校验，而不是让错误拖到 kernel 内部。
- 形状/容量辅助类
  - `LogicalBlockCountForSeqLen(...)`
  - `EnsureDecodeGraphTestBuffersCapacity(...)`
  它们负责推导资源形状和保证测试缓冲区足够大。
- 直接转发类
  - `RunPrefillDirect(...)`
  - `RunPrefillChunkDirect(...)`
  这两个函数把上层调用很快转成 `CausalLMModel` 调用，减少重复包装代码。
- 错误恢复类
  - `RecoverOwnedPrefillFailureNoThrow()`
  它用于在 prefill 失败后把内部状态尽量恢复到可继续使用的状态。

#### 对外主函数如何分家

- `Load(...)`
  负责读 `config.json` 并实例化正确的模型族实现。
- `Prepare(...)`
  负责实例化正确的 KV backend，并按 max seq len 分配。
- `RunPrefill(...)`
  面向“整条 prompt”的 prefill。
- `RunPrefillChunk(...)`
  面向“prompt 某个片段”的 prefill。
- `RunPrefillGraphBatch(...)`
  面向“多个 prefill entry 合并”的 graph batch。
- `RunPackedPrefillGroup(...)`
  面向“多个 chunk token 被拼接成 packed token 流”的 packed 路径。
- `RunDecodeStep(...)`
  面向 decode 单步，既可以显式给 attention metadata，也可以只给 sequence id 让它内部推断。
- `RunDecodeGraphBatch(...)`
  面向多 entry decode graph 路径。

#### 这个文件内部函数如何衔接

可以把它看成三层：

1. 资源层
   `Load()`、`Prepare()`、`CreateSequence()`、`ReleaseSequence()`
2. 模式分派层
   `RunPrefill*`、`RunPackedPrefillGroup*`、`RunDecode*`
3. 测试/graph 辅助层
   `EnsureDecodeGraphTestBuffersCapacity()`、`StageDecodeGraphHostInput()`、`ReadBackDecodeGraphEntryResult()`

最核心的一点是：不管上层走哪条执行路径，最终都要落到统一的 `CausalLMModel` 接口上。

### 21.9 `src/runtime/gpu_worker.cpp` 深挖

#### 这个文件在系统中的独特位置

`GPUWorker` 是最像“batch 执行导演”的文件。它既看得见：

- `BatchExecutionContext`
- metadata staged buffers
- graph planner
- `ModelRunner`

又不深入模型层细节。因此它是“批执行 orchestrator”。

#### 文件内部辅助函数可以怎么理解

- 一致性校验类
  - `ValidateStagedPrefillEntryIdentity(...)`
  - `ValidateStagedDecodeEntryIdentity(...)`
  它们保证 staged metadata 还原出来的条目和原始 execution entry 一一对应。
- graph 输入构造类
  - `BuildDecodeGraphBatchHostInput(...)`
  - `BuildPrefillGraphShapeInput(...)`
  - `BuildPrefillGraphBatchHostInput(...)`
  - `BuildPackedPrefillGroupInput(...)`
  - `BuildPackedPrefillGraphShapeInput(...)`
  这些函数承担的是“把 execution context 变成 graph planner 或 graph executor 需要的形状/输入”。
- graph 判定类
  - `IsGraphableDecodeOnlyIteration(...)`
  - `IsGraphablePrefillOnlyIteration(...)`
  - `IsGraphablePackedPrefillIteration(...)`
  它们把“哪种 batch 才能走 graph”写成显式规则，避免散落在主流程里。
- 统计聚合类
  - `AggregatePackedPrefillCudaKernelVariant(...)`
  用于把多个 packed group 的 kernel 选择汇总成 iteration 级 trace。

#### `ExecuteIteration(...)` 的建议阅读方式

读这个函数时可以按四段看：

1. staged metadata 阶段
   调用 `ExecutionMetadataArena::Stage()` 并同步 metadata-ready event。
2. materialize 阶段
   把 staged metadata 再物化成 host 结构，便于 graph 规划与调试。
3. 路径选择阶段
   判断：
   - 是 eager 还是 graph
   - 是 decode-only、prefill-only 还是 packed-prefill-only
4. 执行与汇总阶段
   调用 `ModelRunner`，再把结果和 telemetry 汇总进 `IterationExecutionResult`。

#### eager 子函数的作用边界

- `ExecuteDecodeEntriesEager(...)`
  负责普通 decode-only eager 执行，把每个 `DecodeExecutionEntry` 逐条交给 `ModelRunner::RunDecodeStep(...)`。
- `ExecutePrefillEntriesEager(...)`
  负责普通 prefill eager 执行，把每个 `PrefillExecutionEntry` 转成：
  - full prefill
  - chunked prefill
  再交给 `ModelRunner`

这也说明 `GPUWorker` 自己不算 token，不算 attention，不做 KV 写入，它只负责编排。

### 21.10 `src/model/safetensors_reader.cpp` 与 `weight_loader.cpp` 深挖

#### `safetensors_reader.cpp`

这个文件的价值在于把“通用 safetensors 格式”变成工程内可查询对象。

- `ParseShape(...)`
  把 header 中的 shape 文本转成 `std::vector<std::int64_t>`。
- `SafeTensorsReader::SafeTensorsReader(path)`
  真正做的事包括：
  1. 读取整个二进制文件
  2. 解析 header size
  3. 截出 header 文本
  4. 用正则把每个 tensor 的：
     - name
     - dtype
     - shape
     - data offsets
     抽出来
  5. 建立 name -> descriptor 映射
- `Get(...)`
  严格读取指定 tensor，缺失就抛错。
- `Contains(...)`
  用于处理 bias 或 lm_head 这类“可能存在也可能省略”的张量。
- `DataPtr(...)`
  返回指定张量在原始字节缓冲中的数据起始指针。

#### `weight_loader.cpp`

这个文件在 `SafeTensorsReader` 之上再多做一层“工程命名与结构映射”。

- `CopyTensor(...)`
  负责把 reader 中某个 descriptor 真正复制为 `HostTensor`。
- `ExpectFamily(...)`
  做模型族保护，防止把 Qwen loader 用在 Llama config 上。
- `LoadDecoderOnlyWeights(...)`
  是这个文件的主干函数。它按统一 decoder-only 结构去抓取：
  - embedding
  - final norm
  - lm head
  - 每一层的 q/k/v/o、norm、mlp
  也就是说，它在做“原始权重文件 -> 工程内部统一层权重结构”的转换。
- `LoadQwenWeights(...)` / `LoadLlamaWeights(...)`
  在当前工程中它们更多是“模型族入口保护 + 调用通用 decoder-only loader”的壳。

### 21.11 `src/model/qwen_model.cpp` 与 `llama_model.cpp` 深挖

#### 为什么这两个文件看起来很像

因为当前工程对 Qwen 和 Llama 的大部分执行主干是共享的，差异主要体现在：

- 模型族校验
- 权重来源
- 某些配置语义

因此这两个文件的职责非常聚焦：把各自的权重加载到共享的 `DecoderOnlyModelBase` 主干上。

#### 共有 helper 的作用

- `NumElements(...)`
  计算 `HostTensor` 元素总数，后续做 dtype 转换时要用。
- `BFloat16ToFloat(...)`
  把 BF16 原始位模式转成 FP32。
- `Float16ToFloat(...)`
  把 F16 原始位模式转成 FP32。
- `ConvertHostTensorToFloat(...)`
  按 `HostTensor.dtype` 选择具体转换路径，最终统一得到 `std::vector<float>`。

#### `Load(...)` 的实际装配顺序

无论 Qwen 还是 Llama，`Load(...)` 其实都在做同一套装配动作：

1. 读取 `ModelConfig`
2. 读取模型权重结构
3. 转换 embedding tensor 到 float
4. 上传 embedding table 到 device
5. 转换 final norm 权重到 float
6. 上传 final norm 到 device
7. 清空并重建 `layers_`
8. 对每层：
   - 构造 `DecoderLayer`
   - 调用 `layer.Load(...)`
   - 放入 `layers_`
9. 构造 `lm_head_`
   - 如果权重文件中有 lm_head 就直接加载
   - 否则回退为使用 embedding table 构造

这两个文件本质上是“具体模型装配入口”，而不是推理主循环。

### 21.12 `src/model/decoder_only_model_base.cpp` 与 `decoder_layer.cpp` 深挖

#### `decoder_only_model_base.cpp`：为什么它是模型主干

这个文件负责把“很多层”组织成“一个完整 decoder-only 模型”。它真正管理的是：

- embedding 输入如何形成 hidden states
- 每层什么时候走 continuous path，什么时候走 paged path
- prefill、chunk、packed-prefill、decode、graph 这些执行模式如何统一落到共享主干
- 最终 logits 如何 argmax

#### 这一层的函数族如何理解

- 向量/权重辅助
  - `CopyVectorToDeviceBuffer(...)`
  负责把 host 向量复制到长期持有的 device buffer 中。
- prefill 全量族
  - `ForwardPrefillArgmax(...)`
  面向整条 prompt 的 prefill。
- prefill chunk 族
  - `ForwardPrefillChunkArgmax(...)`
  - `ForwardPrefillChunkTokensArgmax(...)`
  面向一段 prompt 或已经被上层切好的 token 子序列。
- graph prefill 族
  - `ForwardPrefillGraphBatchArgmax(...)`
  让多个 prefill entry 共用一套 graph-friendly 批执行路径。
- packed-prefill 族
  - `ForwardPackedPrefillGroupArgmax(...)`
  - `ForwardPackedPrefillGroupArgmaxDevice(...)`
  前者偏 host 组织，后者偏 device-backed。
- decode 族
  - 多个 `ForwardDecodeArgmax(...)`
  负责不同调用形态：
  - 显式 metadata
  - 隐式 sequence lookup
  - 指定或不指定 stream
- graph decode 族
  - `ForwardDecodeGraphEntry(...)`
  把单条 decode graph entry 直接写入 result view。

#### `decoder_layer.cpp`：为什么它是单层计算落地点

这个文件负责把一层 transformer decoder 的完整内部拓扑落下来。它的职责是：

- 管理本层全部投影权重
- 管理 decode 高频临时 buffer
- 根据执行模式选不同 attention 路径

#### `DeviceLinear` 的存在意义

`DeviceLinear` 的作用不是替代 GEMM，而是把“线性层的 device 权重存储”和“如何从 host 权重装载”统一起来。这样：

- `DecoderLayer::Load(...)` 不必关心每个投影如何管理自己的 weight/bias buffer
- 后续扩展新的线性层时也更一致

#### `DecoderLayer` 函数族如何分家

- 连续 KV 路径
  - `ForwardPrefill(...)`
  - `ForwardDecode(...)`
- paged 普通路径
  - `ForwardPrefillPaged(...)`
  - `ForwardDecodePaged(...)`
- paged chunked 路径
  - `ForwardPrefillPagedChunk(...)`
- paged packed-prefill 路径
  - `ForwardPrefillPagedPackedGroup(...)`
  - `ForwardPrefillPagedPackedGroupDevice(...)`
- paged device 指针路径
  - `ForwardDecodePagedDevice(...)`

#### 为什么有这么多重载

因为这个文件同时要支持：

- continuous backend
- paged backend
- host token positions
- staged device positions
- eager 路径
- graph 友好的 device-view 路径

如果全部硬塞进一个函数，接口会非常混乱。拆成多组重载后，每个函数的输入假设更清楚。

### 21.13 `src/kernels/paged_attention.cu` 深挖

#### 这个文件在 kernel 层的独特地位

如果说 `PagedKVCache` 解决的是“数据怎么存”，那 `paged_attention.cu` 解决的就是“这些分块数据怎么高效读”。两者是配套关系。

#### 文件内部 helper 的价值

- `PagedTokenHeadPtr(...)`
  负责把：
  - physical block
  - kv head
  - block offset
  - head dim
  映射成底层 pool 指针。
- `DenseTokenHeadPtr(...)`
  用于 dense 基准布局寻址，对照 paged 地址计算。
- `PagedTokenHeadOffset(...)`
  把地址计算抽成统一偏移逻辑，避免多个 kernel 各写一遍。

#### `WritePagedKVTokenDeviceKernel` 真正在做什么

这个 kernel 并不是写一整个 sequence，而是把“当前轮刚生成的一个 token”的 K/V 写入：

- 先根据 `kv_seq_len_ptr[0]` 推出 token index
- 再推导 logical block idx 和 block offset
- 再通过 `block_table` 找到 physical block idx
- 最后把每个 kv head、每个 dim 的值复制到正确的池位置

所以它的本质是“单 token、按 block table 寻址的设备端写入原语”。

#### `PagedAttentionDecodeDeviceKernel` 的执行流程

这个 kernel 可以拆成三步理解：

1. 读取当前 query head 向量
2. 遍历历史 token，通过 block table 找到每个 key 的物理位置，算 attention score，并求最大值
3. 再次遍历历史 token，归一化 score，并把对应 value 累加成上下文向量

当前实现重点在 correctness 和路径打通，而不是极限优化，所以代码非常直观。

#### packed-prefill 相关逻辑的意义

- `ValidatePackedPrefillMetadataHost(...)`
  提前校验 packed segment 的 block table 和 indptr 合法性，避免 kernel 收到畸形 metadata。
- baseline 与 specialized 两条路径
  表示 packed-prefill attention 既可以走通用实现，也可以在支持条件下走特化实现。

#### 为什么说它是最值得单独精读的 `.cu` 文件

因为它同时把下面四件事串起来了：

- paged pool 的物理寻址方式
- block table 的控制面语义
- decode/prefill 的执行面差异
- packed-prefill 的更高密度批执行方式

## 22. 总结

如果说旧版报告更像“工程概览”，那么这份详细版更像“源码导读地图”。

它真正想说明的是：

- 这套工程不是一堆散落的 kernel 和脚本，而是一套有清晰控制链与执行链的推理系统。
- `engine/` 负责请求生命周期和 iteration 规划。
- `memory/` 负责把逻辑序列投影到 paged 物理块。
- `runtime/` 负责把调度计划压缩成最适合 GPU 的 staged metadata，并处理 graph 规划。
- `model/` 负责把 Qwen/Llama 的共享 decoder-only 主干跑起来。
- `kernels/` 负责把最终 attention、rope、norm、sampling 等计算落到 CUDA。

如果后面你要继续完善项目、写新的总结、做答辩 PPT，或者直接带着这份工程去讲解，这份文件应该能作为主参考材料来用。
