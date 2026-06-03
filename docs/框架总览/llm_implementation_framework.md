# C++/CUDA LLM 推理引擎完整实现框架

## 1. 文档目的

这份文档不是对当前 `vllm-main` 仓库源码的逐文件解释，而是基于你要复现的项目目标，结合 vLLM 的核心设计思想，整理出一套更适合你自己的 **C++/CUDA 轻量级高性能 LLM 推理引擎** 的完整实现框架。

这份框架重点覆盖以下目标：

- 支持 `Llama / Qwen` 这类 decoder-only 模型
- 采用 `C++` 实现主运行时与调度器
- 采用 `CUDA C++` 实现性能关键 kernel
- 重点实现：
  - Paged KV-Cache
  - Paged Attention
  - Continuous Batching
  - Chunked Prefill
  - BatchMetadata 异步批量下发
  - Profiling 驱动的系统级优化

文档中每个模块都会说明：

- 它负责实现什么功能
- 为什么要存在
- 建议如何实现
- 关键文件有哪些
- 每个关键函数的具体作用
- 它和其他模块怎么联系

---

## 2. 项目总体定位

这个项目本质上是一个 **LLM inference runtime**，而不是一个完整的训练框架，也不是一个只会调用现成 API 的上层应用。

如果按系统分层来看，它主要包含四层：

1. **入口层**
   - 配置读取
   - benchmark 或交互入口
   - 请求注入
2. **运行时控制层**
   - 请求管理
   - 调度器
   - KV 分配与回收
   - batch metadata 组织
3. **模型执行层**
   - 模型结构
   - 权重加载
   - prefill / decode 执行逻辑
4. **CUDA 算子层**
   - paged attention
   - reshape and cache
   - RoPE / RMSNorm / sampling 等 kernel

系统中最关键的两条主链是：

- **控制链**：`Engine -> Scheduler -> KVCacheManager -> BatchMetadata`
- **执行链**：`GPUWorker -> ModelRunner -> CUDA Kernels -> Outputs`

---

## 3. 推荐目录结构

```text
llm_infer/
├─ CMakeLists.txt
├─ cmake/
│  ├─ cuda.cmake
│  ├─ deps.cmake
│  └─ flags.cmake
├─ third_party/
│  ├─ cutlass/
│  ├─ json/
│  └─ safetensors/
├─ include/
│  ├─ common/
│  │  ├─ types.h
│  │  ├─ status.h
│  │  ├─ config.h
│  │  ├─ cuda_utils.h
│  │  ├─ pinned_buffer.h
│  │  └─ profiler.h
│  ├─ engine/
│  │  ├─ request.h
│  │  ├─ request_state.h
│  │  ├─ scheduler_output.h
│  │  ├─ llm_engine.h
│  │  └─ scheduler.h
│  ├─ memory/
│  │  ├─ kv_block.h
│  │  ├─ block_pool.h
│  │  ├─ block_table.h
│  │  ├─ kv_cache_manager.h
│  │  └─ gpu_kv_cache.h
│  ├─ runtime/
│  │  ├─ batch_metadata.h
│  │  ├─ attention_metadata.h
│  │  ├─ model_runner.h
│  │  ├─ gpu_worker.h
│  │  └─ cuda_graph_runner.h
│  ├─ model/
│  │  ├─ model_config.h
│  │  ├─ weight_loader.h
│  │  ├─ decoder_layer.h
│  │  ├─ llama_model.h
│  │  └─ qwen_model.h
│  ├─ tokenizer/
│  │  └─ tokenizer.h
│  └─ kernels/
│     ├─ paged_attention.cuh
│     ├─ rope.cuh
│     ├─ rmsnorm.cuh
│     ├─ cache_ops.cuh
│     └─ sampler.cuh
├─ src/
│  ├─ main.cpp
│  ├─ engine/
│  │  ├─ llm_engine.cpp
│  │  ├─ request.cpp
│  │  └─ scheduler.cpp
│  ├─ memory/
│  │  ├─ block_pool.cpp
│  │  ├─ block_table.cpp
│  │  ├─ kv_cache_manager.cpp
│  │  └─ gpu_kv_cache.cpp
│  ├─ runtime/
│  │  ├─ batch_metadata.cpp
│  │  ├─ model_runner.cpp
│  │  ├─ gpu_worker.cpp
│  │  └─ cuda_graph_runner.cpp
│  ├─ model/
│  │  ├─ model_config.cpp
│  │  ├─ weight_loader.cpp
│  │  ├─ decoder_layer.cpp
│  │  ├─ llama_model.cpp
│  │  └─ qwen_model.cpp
│  ├─ tokenizer/
│  │  └─ tokenizer.cpp
│  └─ kernels/
│     ├─ paged_attention.cu
│     ├─ reshape_and_cache.cu
│     ├─ rope.cu
│     ├─ rmsnorm.cu
│     └─ sampler.cu
├─ scripts/
│  ├─ convert_weights.py
│  ├─ benchmark.py
│  └─ profile_nsys.sh
└─ tests/
   ├─ cpp/
   └─ python/
```

补充说明：

- 上面的目录结构还应补上一层**模型执行底座**，否则 `DecoderLayer` 中的 qkv projection、o_proj、gate/up/down proj、workspace 管理都没有实际落点。
- 建议最少新增这几个运行时基础模块：
  - `include/runtime/tensor.h`
  - `include/runtime/device_buffer.h`
  - `include/runtime/workspace_manager.h`
  - `include/runtime/gemm_runner.h`
  - `src/runtime/device_buffer.cpp`
  - `src/runtime/workspace_manager.cpp`
  - `src/runtime/gemm_runner.cpp`
- 如果第一阶段要先跑通“连续 KV 的单请求 baseline”，还需要有一个**非分页 attention 路径**。它可以是：
  - 单独的 `src/kernels/dense_attention.cu`
  - 或先作为 `paged_attention.cu` 中的一个 baseline path

这一层虽然不像 `Paged KV / Scheduler` 那样“显眼”，但没有它，后面的模型结构层无法真正执行起来。

---

## 4. 整体执行流程

整个系统每次处理请求时，推荐按下面的顺序工作：

1. `main.cpp` 启动程序并读取配置
2. `LLMEngine` 初始化模型、调度器、KV cache、worker
3. 外部请求进入，构造成 `Request`
4. `Scheduler` 把请求放入等待队列
5. 每个 iteration：
   - `Scheduler` 根据 token budget 做调度
   - `KVCacheManager` 分配或复用 blocks
   - `BatchMetadata` 模块将调度结果打包
   - `GPUWorker` 将 metadata 和 token ids 下发到 GPU
   - `ModelRunner` 根据 batch 类型选择执行路径（`prefill-only / decode-only / mixed`）
   - `ModelRunner` 组织输入并调用模型 forward
   - 在每一层 `DecoderLayer` 内部：
     - 通过 `GemmRunner` 完成 qkv / o_proj / MLP 相关 GEMM
     - prefill-only 路径可先走连续 KV 的 baseline attention
     - decode / paged 路径通过 `reshape_and_cache.cu` 写入本轮新 token 的 K/V
     - decode / paged 路径通过 `paged_attention.cu` 按 block table 从分页 KV 中读取 K/V 做 attention
   - `sampler.cu` 生成下一个 token
   - `ModelRunner` 返回本轮 `ModelStepOutput`，只包含采样结果、完成标记、统计信息等，不直接修改 `Request`
   - `Scheduler / LLMEngine` 作为请求状态的唯一提交者，统一更新 request 状态并回收已完成请求的 blocks
   - 完成请求回收 blocks，未完成请求继续留在运行队列
6. 当请求全部结束后，返回结果或继续压测

---

## 5. 分模块实现框架

下面开始逐模块说明。

### 5.1 `CMakeLists.txt`

#### 作用

整个项目的总构建入口。负责：

- 定义编译目标
- 打开 C++17/20、CUDA、优化参数
- 链接第三方库
- 区分 debug/release 构建

#### 具体实现要点

- 建一个主库，例如 `llm_runtime`
- 把 `src/kernels/*.cu` 编译进同一个 target
- 单独定义 benchmark 或 demo executable
- 区分：
  - `-O0` 调试
  - `-O3` 发布
  - `-lineinfo` / `-G` 用于 profiling 和 debug

#### 与其他部分的联系

- 所有 `.cpp` 和 `.cu` 都通过它组织起来
- `cmake/flags.cmake`、`cmake/cuda.cmake` 会被它 include

---

### 5.2 `include/common/config.h` 和 `src/model/model_config.cpp`

#### 作用

定义统一配置对象，描述：

- 模型结构参数
- 推理运行时参数
- 显存池参数
- 调度参数
- kernel 参数

#### 建议结构

- `ModelConfig`
- `CacheConfig`
- `SchedulerConfig`
- `EngineConfig`

#### 关键函数及其具体作用

- `ModelConfig load_model_config(const std::string& model_dir)`
  - 从模型目录读取配置文件
  - 解析 hidden size、num layers、num heads、kv heads、rope 参数等
  - 输出统一内部结构，供后续所有模块使用

- `ArchType detect_architecture(const Json& cfg)`
  - 判断当前模型是 `Llama` 还是 `Qwen`
  - 决定后续应该实例化哪个模型类

- `EngineConfig build_engine_config(const CLIArgs& args, const ModelConfig& model_cfg)`
  - 把命令行参数和模型参数合并成运行时统一配置
  - 例如 block size、max batch tokens、chunk size、是否开启 paged kv 等

#### 与其他部分的联系

- `WeightLoader` 依赖它决定如何映射权重
- `Scheduler` 依赖它决定 token budget 和策略
- `GPUWorker` 依赖它分配显存
- `ModelRunner` 依赖它构造输入张量形状

---

### 5.3 `src/main.cpp`

#### 作用

程序入口。

#### 主要职责

- 解析命令行参数
- 读取模型与运行时配置
- 初始化 `LLMEngine`
- 运行 benchmark 或交互式推理

#### 关键函数及其具体作用

- `int main(int argc, char** argv)`
  - 主程序入口
  - 负责把各组件串起来

- `CLIArgs parse_cli_args(int argc, char** argv)`
  - 解析命令行参数
  - 例如模型路径、max_num_batched_tokens、block_size、benchmark 模式等

- `void run_benchmark(LLMEngine& engine, const BenchmarkConfig& cfg)`
  - 生成压测请求并持续喂给 engine
  - 收集吞吐、TTFT、TPOT

- `void run_interactive(LLMEngine& engine)`
  - 简单交互模式

#### 与其他部分的联系

- 上游没有调用方，它是启动点
- 下游主要调用 `LLMEngine`

---

### 5.4 `include/engine/request.h` 和 `src/engine/request.cpp`

#### 作用

定义单个推理请求在系统中的完整状态。

#### 请求中建议保存的信息

- `request_id`
- `prompt_token_ids`
- `generated_token_ids`
- `num_prompt_tokens`
- `num_computed_tokens`
- `num_generated_tokens`
- `RequestStatus`
- `max_new_tokens`
- `arrival_time`
- `BlockTable`

#### 状态写入原则

- `Request` 的可变状态（例如 `num_computed_tokens`、`generated_token_ids`、`RequestStatus`）应由 `Scheduler / LLMEngine` 统一提交。
- `ModelRunner` 和底层模型执行模块只读取请求快照，并返回 `ModelStepOutput`，不要直接修改 `Request`。
- 这样可以避免“调度层和执行层双写请求状态”导致的一致性问题。

#### 关键函数及其具体作用

- `void append_generated_token(int token_id)`
  - 把模型刚采样出的 token 追加到请求输出中
  - 更新 `generated_token_ids` 和相关计数

- `bool is_finished() const`
  - 判断请求是否结束
  - 可依据 `max_new_tokens`、`eos_token`、异常中止等条件

- `int num_total_tokens() const`
  - 返回当前请求的总 token 数
  - 等于 prompt tokens + generated tokens
  - 供调度器与 KV 管理使用

- `int num_decode_tokens_to_schedule() const`
  - 返回 decode 阶段本轮应该处理多少 token
  - 第一版通常返回 1

#### 与其他部分的联系

- `Scheduler` 的调度单位就是 `Request`
- `KVCacheManager` 为 request 分配 block
- `ModelRunner` 根据 request 准备输入

---

### 5.5 `include/engine/request_state.h`

#### 作用

定义请求生命周期状态。

#### 建议枚举

- `WAITING`
- `RUNNING_PREFILL`
- `RUNNING_DECODE`
- `FINISHED`
- `ABORTED`

#### 作用说明

这个文件本身函数不多，但很重要，因为它定义了请求在系统里的状态转换规范。

#### 与其他部分的联系

- `Scheduler` 会频繁读写请求状态
- `LLMEngine` 用它判断还有没有未完成请求

---

### 5.6 `include/engine/scheduler_output.h`

#### 作用

定义一次调度的输出结果。它是调度器和执行器之间的桥梁。

#### 建议结构

- `ScheduledRequest`
- `SchedulerOutput`

其中 `SchedulerOutput` 最好显式带上：

- `batch_kind`
- `total_scheduled_tokens`
- `num_prefill_tokens`
- `num_decode_tokens`

#### 一个 `ScheduledRequest` 应该包含

- request 指针或 ID
- 本轮调度 token 数
- 本轮是 prefill 还是 decode
- 是否 chunked prefill
- block table 视图
- slot mapping 起始位置

#### 关键函数及其具体作用

- `void clear()`
  - 清空上轮调度结果

- `void add_scheduled_request(...)`
  - 将一个请求加入本轮调度结果中

- `int total_scheduled_tokens() const`
  - 统计当前 batch 总 token 数
  - 供后续 `BatchMetadata` 构建和 GPU 执行使用

#### 与其他部分的联系

- `Scheduler` 产生它
- `BatchMetadata` 消费它
- `ModelRunner` 根据它做 forward

---

### 5.7 `include/engine/llm_engine.h` 和 `src/engine/llm_engine.cpp`

#### 作用

系统总调度入口，负责把请求、调度器、worker、输出整合起来。

#### 主要职责

- 初始化各核心子模块
- 接收请求
- 循环执行 iteration
- 将结果返回给调用方

#### 关键函数及其具体作用

- `void init(const EngineConfig& cfg)`
  - 初始化整个推理引擎
  - 创建 `Scheduler`、`GPUWorker`、`KVCacheManager`

- `std::string add_request(const Prompt& prompt, const SamplingConfig& sampling_cfg)`
  - 接收外部请求
  - 完成 tokenization 或读取 token ids
  - 构造 `Request`
  - 放入 scheduler 的等待队列

- `void step()`
  - 执行一次 iteration
  - 内部顺序一般是：
    - `schedule()`
    - `execute_batch()`
    - `update_requests()`
  - `step()` 也是一次 iteration 的唯一状态提交边界
  - 建议在这里统一完成：
    - 请求状态更新
    - 结果收集
    - 完成请求的 block 回收

- `bool has_unfinished_requests() const`
  - 判断是否还有请求未完成
  - benchmark 模式下用于驱动主循环

- `std::vector<Result> collect_finished_results()`
  - 拉取已结束请求的结果

#### 与其他部分的联系

- 上游由 `main.cpp` 调用
- 下游调 `Scheduler` 和 `GPUWorker`
- 它是整个系统的控制中心

---

### 5.8 `include/engine/scheduler.h` 和 `src/engine/scheduler.cpp`

#### 作用

实现整个系统的核心调度逻辑：

- Continuous Batching
- Chunked Prefill
- Decode 优先
- Token budget 控制
- admission control
- decode headroom 预留

#### 主要数据结构

- `waiting_queue`
- `running_requests`
- `finished_request_ids`

#### 关键函数及其具体作用

- `void add_request(Request&& req)`
  - 将新请求放入等待队列
  - 不立刻执行，而是等待下一个 iteration 统一调度

- `SchedulerOutput schedule()`
  - 整个调度器最关键的函数
  - 根据 `max_num_batched_tokens`、`max_num_seqs`、当前等待与运行请求状态，产出本轮可执行 batch
  - 内部通常优先处理 decode，再用剩余 budget 安排 prefill
  - 第一版如果实现复杂度过高，可以先支持：
    - `prefill-only batch`
    - `decode-only batch`
  - 稳定后再升级到真正的 `mixed prefill/decode batch`

- `bool try_schedule_decode(Request& req, SchedulerOutput& out, int& token_budget)`
  - 尝试把一个 decode 请求塞进当前 batch
  - 若能放下，则写入 `SchedulerOutput` 并扣减 token budget

- `bool try_schedule_prefill(Request& req, SchedulerOutput& out, int& token_budget)`
  - 尝试安排 prefill 请求
  - 若 prompt 太长，会触发 chunked prefill，只安排其中一段
  - 这里应基于“本轮 step 需要多少 tokens / blocks”做判断，而不是要求整个序列一次性放下

- `void update_from_model_output(const ModelStepOutput& out)`
  - 根据 worker 的执行结果更新请求状态
  - 例如：
    - 增加 `num_computed_tokens`
    - 追加 generated token
    - 将完成请求移出 running
  - 这是请求状态的**唯一提交入口**

- `void finish_requests(const std::vector<std::string>& req_ids)`
  - 明确结束一批请求
  - 用于正常完成或异常中止

- `void free_request_blocks(Request& req)`
  - 请求结束后回收其占用的 KV blocks
  - 实际会调用 `KVCacheManager::free()`

- `void preempt_request(Request& req)`
  - 当 block 不够时，对请求做抢占或重新计算策略
  - 第一版可以先不做复杂预占，只做 admission control

#### 与其他部分的联系

- 上游是 `LLMEngine`
- 下游依赖 `KVCacheManager`
- 产出 `SchedulerOutput` 给 `BatchMetadata`

#### 实现建议

- 第一版先做 FCFS
- 每个 decode 请求每轮最多 1 token
- decode 优先，prefill 用剩余 budget
- chunked prefill 先做固定 chunk 大小版本
- 如果 block 紧张，第一版优先做 admission control，不必急着实现复杂 preemption
- 不要让执行层直接修改请求状态，所有状态提交都收敛到调度器/引擎侧

---

### 5.9 `include/memory/kv_block.h`

#### 作用

定义一个物理 KV block。

#### 建议字段

- `block_id`
- `ref_count`
- `cached`
- `hash`
- `prev_free`
- `next_free`

#### 为什么重要

分页 KV cache 的最小管理单位就是 block。没有这个对象，你就没法实现：

- block pool
- free list
- block table
- prefix cache 扩展

#### 与其他部分的联系

- `BlockPool` 持有一组 `KVBlock`
- `BlockTable` 引用它们

---

### 5.10 `include/memory/block_pool.h` 和 `src/memory/block_pool.cpp`

#### 作用

管理全局物理 block 池。对应 vLLM 中 [block_pool.py](../vllm/v1/core/block_pool.py) 的职责。

#### 核心职责

- 初始化全部 blocks
- 管理 free queue
- 分配 blocks
- 归还 blocks
- 维护 block 的复用顺序

#### 关键函数及其具体作用

- `void init(size_t num_blocks)`
  - 初始化 block pool
  - 一次性创建所有 block
  - 建立初始 free list

- `std::vector<KVBlock*> alloc_blocks(size_t n)`
  - 从 free queue 里取出 `n` 个可用 blocks
  - 返回给 `KVCacheManager`
  - 如果不够，可触发 eviction 或直接失败

- `void free_blocks(std::span<KVBlock*> blocks)`
  - 将一组不再使用的 block 归还到 free queue
  - 通常按特定顺序插回，以优化复用和驱逐策略

- `void touch_blocks(std::span<KVBlock*> blocks)`
  - 标记某些 block 最近被访问过
  - 如果你后面做 prefix cache，这会影响 LRU 顺序

- `void cache_full_blocks(...)`
  - 当某些 block 被写满后，将其登记为可缓存块
  - 第一版即使不做 prefix caching，也可以保留这个接口

- `bool evict_lru_if_needed()`
  - 当没有足够 free blocks 时，尝试驱逐最久未使用的 cached blocks

- `size_t num_free_blocks() const`
  - 返回当前空闲 blocks 数量

- `float usage() const`
  - 返回 block 使用率

#### 与其他部分的联系

- 上游被 `KVCacheManager` 调用
- 下游没有更底层依赖
- 它只管 block，不管请求和模型

#### 实现建议

- 用 intrusive doubly linked list 实现 free queue
- 尽量避免频繁小对象分配
- 这是 host 侧热点路径之一

---

### 5.11 `include/memory/block_table.h` 和 `src/memory/block_table.cpp`

#### 作用

维护单个请求的逻辑 token 到物理 blocks 的映射关系。

#### 核心职责

- 记录请求有哪些 blocks
- 记录每个 token 对应哪个 block 和哪个 offset
- 生成 device 侧需要的 slot mapping

#### 关键函数及其具体作用

- `void append_slots(int num_tokens, const std::vector<KVBlock*>& new_blocks)`
  - 当请求新增了一些 token 时，把这些 token 映射到新的 block/offset 上
  - 是逻辑 token 序列与物理 blocks 建立关系的核心函数

- `int logical_to_block_id(int token_idx) const`
  - 查询某个逻辑 token 所在的物理 block id

- `int logical_to_block_offset(int token_idx) const`
  - 查询某个逻辑 token 在该 block 中的偏移位置

- `std::vector<int> build_slot_mapping() const`
  - 生成扁平化 slot mapping
  - 供 `reshape_and_cache.cu` 将当前 step 的 K/V 写入正确位置

- `std::vector<int> build_block_table_view() const`
  - 生成扁平化 block table
  - 供 `paged_attention.cu` 按 block 查找 K/V

#### 与其他部分的联系

- `KVCacheManager` 负责更新 block table
- `BatchMetadata` 会把 block table 扁平化
- `paged_attention.cu` 和 `reshape_and_cache.cu` 都依赖它

---

### 5.12 `include/memory/kv_cache_manager.h` 和 `src/memory/kv_cache_manager.cpp`

#### 作用

这是调度器和 block pool 之间的中间层，也是分页 KV 管理的核心模块。职责类似于 vLLM 的 [kv_cache_manager.py](../vllm/v1/core/kv_cache_manager.py)。

#### 核心职责

- 计算 request 需要多少 blocks
- 做 admission control
- 分配和回收 blocks
- 维护 request 到 block table 的关系

#### 关键函数及其具体作用

- `ComputedBlocks get_computed_blocks(Request& req)`
  - 查询请求中已经可复用、已经完成的 blocks
  - 第一版可以先实现成“无缓存命中，直接返回空”
  - 后续支持 prefix caching 时，这个函数会变得非常关键

- `bool can_admit_request(const Request& req)`
  - 判断该请求是否允许进入系统
  - 应基于模型最大长度、系统硬上限、保底 block 预算等条件
  - **不要**要求“当前空闲 block 足以放下完整序列”，否则会和 `Chunked Prefill` 的设计目标冲突

- `bool can_allocate_step(const Request& req, int num_new_tokens)`
  - 判断该请求在本轮 step 中是否还能继续分配 slots
  - 这是调度器在 chunked prefill / decode 阶段更常用的判断接口

- `size_t estimate_new_blocks_needed(const Request& req, int num_new_tokens)`
  - 估算本轮新增 token 会带来多少新 blocks 需求
  - 可用于 scheduler 的 token/block 双预算判断

- `AllocationResult allocate_slots(Request& req, int num_new_tokens)`
  - 整个 KV 管理器最重要的函数
  - 它负责：
    - 计算还需要多少新 blocks
    - 向 block pool 申请 blocks
    - 更新 request 的 block table
    - 生成 slot mapping

- `void free(Request& req)`
  - 请求结束后释放它占用的所有 blocks

- `void cache_blocks(Request& req, int num_computed_tokens)`
  - 将已经写满的 blocks 标记为可缓存
  - 第一版可作为空实现或仅维护元信息

- `void new_step_starts()`
  - 在每轮 iteration 开始时重置一些临时统计
  - 例如记录本轮新增 blocks

- `std::vector<int> take_new_block_ids()`
  - 返回本轮刚分配的 blocks
  - 供 `GPUWorker` 或 `ModelRunner` 做 debug init、lazy init 或特殊 cache dtype 初始化

#### 与其他部分的联系

- 上游是 `Scheduler`
- 下游是 `BlockPool` 和 `BlockTable`
- 产物会进入 `BatchMetadata`

#### 实现建议

- 第一版重点做 `allocate_slots()` 和 `free()`
- `get_computed_blocks()` 可以先简化
- 先实现 stable paged allocation，再做 prefix cache
- admission 判断和 step 级判断分开设计，不要把 `Chunked Prefill` 提前卡死在入口处

---

### 5.13 `include/memory/gpu_kv_cache.h` 和 `src/memory/gpu_kv_cache.cpp`

#### 作用

真正持有 GPU 上的 KV 缓存显存。

#### 核心职责

- 预分配整块 KV cache 显存
- 提供 key/value 的 view
- 支持按 block 访问
- 在 debug 或特殊模式下支持新 block 初始化

#### 关键函数及其具体作用

- `void allocate(const ModelConfig& model_cfg, const CacheConfig& cache_cfg)`
  - 按模型维度和 block size 计算总显存需求
  - 申请整个 paged KV cache

- `KVCacheView split_view()`
  - 返回 key cache 和 value cache 的视图与 stride 信息
  - 用于 kernel 读取和写入

- `void zero_blocks_async(std::span<int> block_ids, cudaStream_t stream)`
  - 对新分配的 block 进行异步初始化
  - 默认不建议在热路径对所有新 block 做全量清零
  - 正常情况下应由 `slot_mapping + seq_len / attention metadata` 保证未写区域不会被读取
  - 这个接口更适合：
    - debug 模式
    - 首次初始化
    - 特殊 cache dtype 或需要显式初始化的场景

- `void* key_ptr()` / `void* value_ptr()`
  - 返回底层指针给 CUDA kernel

#### 与其他部分的联系

- `GPUWorker` 在初始化阶段持有它
- `ModelRunner` 使用它进行写 cache 和 attention 读取

---

### 5.14 `include/runtime/batch_metadata.h` 和 `src/runtime/batch_metadata.cpp`

#### 作用

把调度器的输出整理成一块连续的 host/device metadata。

#### 为什么重要

这是你项目中“减少 host-device 控制流开销”的关键模块。如果没有它，往往会出现：

- 很多小块 `cudaMemcpyAsync`
- host 侧碎片化状态传输
- 小算子场景下 launch-bound 更明显

#### 核心职责

- 扁平化 scheduler output
- 显式标记 batch 类型（`prefill-only / decode-only / mixed`）
- 构建连续 slot mapping、block tables、seq lens
- 区分 query tokens 与 kv-visible tokens 的布局
- 将这些内容一次性或少量几次传到 GPU

#### 关键函数及其具体作用

- `void build_from_schedule(const SchedulerOutput& sched_out)`
  - 根据本轮调度结果构造连续 metadata
  - 相当于 host 侧“批次编排器”
  - 应根据 batch 类型选择不同的 metadata 布局

- `void pack_slot_mapping(const SchedulerOutput& sched_out)`
  - 把每个 request 的 block table 映射转换成扁平 slot mapping
  - 供 `reshape_and_cache` 使用

- `void pack_block_tables(const SchedulerOutput& sched_out)`
  - 生成每个请求在 attention 中要用到的 block table

- `BatchKind batch_kind() const`
  - 返回当前 batch 是 `prefill-only`、`decode-only` 还是 `mixed`
  - 供 `ModelRunner` 和 `AttentionMetadata` 选择执行路径

- `void copy_to_device_async(cudaStream_t stream)`
  - 将本轮 metadata 异步复制到 device
  - 这是减少频繁 H2D copy 的核心函数

- `void reset()`
  - 清理上轮 metadata 内容，准备下一轮构建

#### 与其他部分的联系

- 上游来自 `SchedulerOutput`
- 下游给 `ModelRunner`
- 它是 `Scheduler` 与 `GPUWorker` 之间最关键的桥

---

### 5.15 `include/runtime/attention_metadata.h`

#### 作用

定义注意力 kernel 实际需要的元信息。

#### 主要内容

- batch kind
- query start loc / q indptr
- kv seq lens
- num blocks
- block size
- block table 指针
- slot mapping 指针
- token positions / rope positions
- num heads / kv heads / head size

如果后续要支持 `Chunked Prefill + Decode` 混合批处理，建议从一开始就预留：

- `prefill-only` metadata
- `decode-only` metadata
- `mixed` metadata

第一版可以只完整做前两种，但接口上不要把自己锁死成“只有 decode metadata”。

#### 关键函数及其具体作用

- `AttentionMetadata make_attention_metadata(const BatchMetadata& md, const GpuKVCache& cache)`
  - 将通用 batch metadata 转换成更接近 CUDA kernel 参数的 attention metadata

#### 与其他部分的联系

- `ModelRunner` 在真正 launch paged attention 前构造它

---

### 5.15A `include/runtime/tensor.h`、`include/runtime/device_buffer.h`、`include/runtime/workspace_manager.h` 和 `include/runtime/gemm_runner.h`

#### 作用

为模型执行提供真正的张量、显存、workspace 和 GEMM 底座。

这一层不会直接体现 `Paged KV / Scheduler` 的系统设计亮点，但如果没有它，`DecoderLayer` 中的：

- qkv projection
- o_proj
- gate/up/down proj
- logits projection

都没有明确的实现落点，项目会在第一阶段就卡住。

#### 核心职责

- 统一表示 host / device tensor view
- 封装 device buffer 与 pinned buffer 生命周期
- 管理临时 workspace
- 封装 cuBLAS / CUTLASS GEMM
- 为 `DecoderLayer` 和模型层提供统一的 linear 接口

#### 建议接口

- `TensorView`
  - 保存 shape、stride、dtype、data pointer

- `DeviceBuffer`
  - 负责 GPU 显存申请、释放、resize

- `WorkspaceManager::request(size_t bytes)`
  - 给临时 GEMM、attention、中间激活提供可复用 workspace

- `GemmRunner::gemm(...)`
  - 统一封装 qkv / o_proj / MLP / lm head 所需 GEMM

#### 与其他部分的联系

- `DecoderLayer` 强依赖它完成 projection 和 MLP
- `LlamaModel / QwenModel` 依赖它执行 embedding 后的主干计算
- 它是“模型结构层”和“CUDA kernel 层”之间的底座

---

### 5.16 `include/runtime/model_runner.h` 和 `src/runtime/model_runner.cpp`

#### 作用

将一次调度结果转化成一次模型执行。它相当于 worker 内部的“执行编排器”。

#### 核心职责

- 准备输入 token 和 position
- 构造 attention metadata
- 区分 prefill 与 decode
- 写入 paged KV cache
- 执行模型 forward
- 做 sampling
- 返回本轮执行结果，但不直接提交请求状态

#### 关键函数及其具体作用

- `PreparedInputs prepare_inputs(const SchedulerOutput& sched_out, const BatchMetadata& md)`
  - 将 request 中的 token 数据整理成模型 forward 可用的 batch 输入
  - 应显式处理 `prefill-only / decode-only / mixed` 三种情况

- `AttentionMetadata build_attention_metadata(const SchedulerOutput& sched_out, const BatchMetadata& md)`
  - 构造 attention 所需的所有索引和 shape 信息
  - 不应默认只有 decode paged path

- `void write_kv_cache(const LayerIO& io, const BatchMetadata& md)`
  - 调用 `reshape_and_cache.cu`
  - 将新生成的 K/V 写入对应 blocks 和 slots

- `ModelStepOutput forward_batch(const SchedulerOutput& sched_out, const BatchMetadata& md)`
  - 执行一次完整 batch 的 forward
  - 内部会走 embedding、layers、final norm、lm head
  - 显式接收本轮 `BatchMetadata`，避免 metadata 依赖被隐藏在执行层内部状态里
  - 返回：
    - 每个 request 新采样出的 token
    - 本轮新增的 computed tokens
    - 完成标记 / 停止原因
    - profiling / debug 统计

- `SampleOutput sample(const Tensor& logits)`
  - 对 logits 做 greedy/top-k/top-p 采样

- `ModelStepOutput build_step_output(...)`
  - 将 logits、sample 结果和执行统计整理成调度层可消费的统一输出
  - `ModelRunner` 只生成 step output，不直接写回 `Request`

#### 与其他部分的联系

- 上游是 `GPUWorker`
- 下游是模型与 kernel
- 它不直接决定调度策略，也不负责请求状态提交，只负责执行

---

### 5.17 `include/runtime/gpu_worker.h` 和 `src/runtime/gpu_worker.cpp`

#### 作用

表示一个绑定到 GPU 的执行实例。

#### 核心职责

- 初始化 CUDA device
- 加载模型权重
- 创建并维护 KV cache
- 管理 streams / events / pinned buffers
- 驱动 `ModelRunner`

#### 关键函数及其具体作用

- `void init_device(int device_id)`
  - 绑定当前 worker 到指定 GPU
  - 初始化 CUDA runtime、stream、事件等

- `void load_model(const EngineConfig& cfg)`
  - 读取并上传权重
  - 根据架构实例化 `LlamaModel` 或 `QwenModel`

- `void initialize_kv_cache(const CacheConfig& cfg)`
  - 创建 paged KV cache
  - 预分配显存池

- `ModelStepOutput execute_batch(const SchedulerOutput& sched_out)`
  - 接收一次调度结果并执行
  - 内部一般会：
    - build / 复用本轮 `BatchMetadata`
    - copy H2D
    - 调用 `ModelRunner::forward_batch(...)`
    - 返回 `ModelStepOutput`

- `void warmup()`
  - 做模型热身，触发 cudnn/cublas 和 kernel 初始化

- `void start_profile()` / `void stop_profile()`
  - 开关 profiling
  - 可用来配合 Nsight 和 NVTX

#### 与其他部分的联系

- 上游由 `LLMEngine` 驱动
- 内部持有 `ModelRunner`、`GpuKVCache`
- 下游直接调用 CUDA kernels

---

### 5.18 `include/runtime/cuda_graph_runner.h` 和 `src/runtime/cuda_graph_runner.cpp`

#### 作用

可选模块，用于在稳定 decode shape 下做 cudagraph capture / replay。

#### 第一版建议

- 先设计接口
- 先不做真正 capture
- 第二阶段再补

#### 关键函数及其具体作用

- `bool can_use_graph(const BatchShape& shape) const`
  - 判断当前 batch shape 是否能走 cudagraph

- `void capture(const BatchShape& shape, std::function<void()> fn)`
  - 把一次 forward capture 成图

- `void replay(const BatchShape& shape)`
  - 直接执行之前 capture 的图

#### 与其他部分的联系

- 被 `GPUWorker` 或 `ModelRunner` 使用

---

### 5.19 `include/model/weight_loader.h` 和 `src/model/weight_loader.cpp`

#### 作用

负责读取模型权重并映射为内部 tensor。

#### 核心职责

- 读取 safetensors
- 名称映射
- 权重 reshape
- 上传到 GPU

#### 关键函数及其具体作用

- `WeightMap load_safetensors(const std::string& dir)`
  - 读取整个模型目录下的 safetensors 文件
  - 返回按名称索引的原始权重表

- `Tensor load_tensor(const WeightMap& map, const std::string& name)`
  - 从权重表中拿出指定 tensor

- `InternalWeights map_weights_for_arch(ArchType arch, const WeightMap& raw)`
  - 根据架构差异把原始命名映射到内部统一命名
  - 例如 Llama 和 Qwen 的层命名、RMSNorm 命名可能不同

- `void upload_to_device(InternalWeights& weights, int device_id)`
  - 把 host 侧权重上传到 GPU

#### 与其他部分的联系

- `GPUWorker::load_model()` 调用它
- 下游为 `LlamaModel` / `QwenModel` 提供参数

---

### 5.20 `include/model/decoder_layer.h` 和 `src/model/decoder_layer.cpp`

#### 作用

定义单层 decoder 的执行逻辑。

#### 核心职责

- 输入 hidden states
- 做 norm
- 通过 `GemmRunner` 做 qkv projection / o_proj / MLP projection
- 应用 RoPE
- 执行 attention
- 做 MLP
- 加 residual

#### 关键函数及其具体作用

- `Tensor forward_prefill(...)`
  - 用于 prefill 场景
  - 处理多个 prompt tokens
  - 第一阶段可先走连续 KV 的 baseline attention

- `Tensor forward_decode(...)`
  - 用于 decode 场景
  - 通常每请求只处理当前 iteration 的少量 token
  - 第二阶段重点接入 paged KV 和 paged attention

- `void apply_attention(...)`
  - 根据执行路径调用 attention
  - prefill-only 可先走 dense / baseline attention
  - decode / paged 路径再调用 paged attention
  - 读取 block table 指向的 KV cache

- `void apply_mlp(...)`
  - 执行 gated MLP 或对应架构的前馈层
  - 这部分通常依赖 `GemmRunner` 和简单 pointwise kernel

#### 与其他部分的联系

- 被 `LlamaModel` / `QwenModel` 按层调用
- 内部使用 `rope.cu`、`rmsnorm.cu`、`paged_attention.cu`

---

### 5.21 `include/model/llama_model.h` 和 `src/model/llama_model.cpp`

#### 作用

实现 Llama 模型整体 forward。

#### 核心职责

- embedding
- 多层 decoder 堆叠
- final norm
- lm head

#### 关键函数及其具体作用

- `void build_from_weights(const InternalWeights& weights)`
  - 用加载好的权重构建模型对象

- `Tensor forward(const PreparedInputs& in, const AttentionMetadata& attn_md)`
  - 执行整模 forward
  - 会循环调用每一层 `DecoderLayer`

- `Tensor compute_logits(const Tensor& hidden_states)`
  - 将最后一层 hidden states 投影到 vocab logits

#### 与其他部分的联系

- 被 `ModelRunner` 调用
- 依赖 `DecoderLayer`

---

### 5.22 `include/model/qwen_model.h` 和 `src/model/qwen_model.cpp`

#### 作用

实现 Qwen 模型整体 forward。

#### 核心职责

和 `LlamaModel` 基本一致，但适配：

- 权重命名差异
- RoPE 参数差异
- GQA/head 组织差异

#### 关键函数及其具体作用

- `void build_from_weights(const InternalWeights& weights)`
  - 读取并绑定 Qwen 所需参数

- `Tensor forward(const PreparedInputs& in, const AttentionMetadata& attn_md)`
  - 执行 Qwen 的整模 forward

- `Tensor compute_logits(const Tensor& hidden_states)`
  - 计算 logits

#### 与其他部分的联系

- 与 `LlamaModel` 共用 runtime
- 由 `WeightLoader + ModelConfig` 决定实例化哪个模型类

---

### 5.23 `include/tokenizer/tokenizer.h` 和 `src/tokenizer/tokenizer.cpp`

#### 作用

提供 tokenizer 抽象。

#### 第一版建议

为了更快完成 runtime 核心，第一版可以：

- benchmark 直接输入 token ids
- 或用 Python 脚本提前把文本转成 token ids

如果要做 C++ tokenizer，可实现以下能力。

#### 关键函数及其具体作用

- `std::vector<int> encode(const std::string& text)`
  - 将文本转成 token ids

- `std::string decode(const std::vector<int>& ids)`
  - 将 token ids 转回文本

- `void load_vocab(const std::string& path)`
  - 加载 tokenizer 词表或 merges

#### 与其他部分的联系

- `main.cpp` 和 benchmark 会调用
- 不属于性能关键路径

---

### 5.24 `src/kernels/paged_attention.cu`

#### 作用

整个项目最关键的 CUDA 文件之一，实现 paged attention。

#### 核心职责

- 根据 block table 从 paged KV cache 中读取 K/V
- 在 decode 场景高效完成 attention 计算
- 为 chunked prefill / 带缓存前缀的场景预留接口
- 尽量做到高带宽利用和低访存浪费

#### 关键函数及其具体作用

- `__global__ void paged_attention_fwd_kernel(...)`
  - 真正执行 paged attention 的 GPU kernel
  - 每个线程块/warp 负责部分 head、部分 tokens、部分 blocks 的计算
  - 会读取 block table，找到对应物理 block

- `void launch_paged_attention_fwd(const AttentionMetadata& md, ...)`
  - host 侧 launcher
  - 负责配置 grid/block、shared memory、kernel 参数

- `template<typename T> __device__ ... load_kv_vec(...)`
  - 从分页 KV 中读取向量化数据
  - 目标是让 global memory load 更连续、尽量 coalesced

- `template<typename T> __device__ ... reduce_attention_scores(...)`
  - 做 warp/block 范围内的 attention 分数归约

#### 与其他部分的联系

- 上游由 `DecoderLayer::apply_attention()` 调用
- 下游直接访问 `GpuKVCache`
- 强依赖 `AttentionMetadata`

#### 实现建议

- 第一版先 correctness-first
- 第一版的 `paged_attention` 应聚焦 decode path，不要强行让一个 kernel 同时覆盖 full prefill、decode 和 mixed batch
- full prefill 可以先走连续 KV 的 baseline attention，稳定后再逐步并入统一路径
- 第二版再做 shared memory 和 vectorized load 优化

---

### 5.25 `src/kernels/reshape_and_cache.cu`

#### 作用

把当前 step 生成的 K/V 写入 paged KV cache。

#### 核心职责

- 根据 `slot_mapping` 将每个 token 的 K/V 放到正确的 block 和 offset

#### 关键函数及其具体作用

- `__global__ void reshape_and_cache_kernel(...)`
  - 将 key/value tensor 里的连续输出重新排布写入 paged KV
  - 它是 paged KV 真正落地的写路径

- `void launch_reshape_and_cache(...)`
  - host 侧启动函数

- `__device__ int locate_block_offset(int global_token_idx, const int* slot_mapping)`
  - 将 token 索引映射到 block/offset

#### 与其他部分的联系

- 上游来自 `ModelRunner::write_kv_cache()`
- 下游写入 `GpuKVCache`

---

### 5.26 `src/kernels/rope.cu`

#### 作用

实现 RoPE 位置编码。

#### 关键函数及其具体作用

- `__global__ void rope_kernel(...)`
  - 对 q/k 施加旋转位置编码

- `void launch_rope(...)`
  - kernel 启动入口

#### 与其他部分的联系

- `DecoderLayer` 在 q/k 投影后调用它

---

### 5.27 `src/kernels/rmsnorm.cu`

#### 作用

实现 RMSNorm 及 fused add + RMSNorm。

#### 关键函数及其具体作用

- `__global__ void rmsnorm_kernel(...)`
  - 标准 RMSNorm

- `__global__ void fused_add_rmsnorm_kernel(...)`
  - 把 residual add 和 RMSNorm 融合
  - 减少中间访存和 launch

- `void launch_rmsnorm(...)`
  - host 启动接口

#### 与其他部分的联系

- 被 `DecoderLayer` 调用

---

### 5.28 `src/kernels/sampler.cu`

#### 作用

实现 token 采样。

#### 关键函数及其具体作用

- `__global__ void greedy_sample_kernel(...)`
  - 对每个 request 选择最大 logits 对应 token

- `__global__ void topk_filter_kernel(...)`
  - 筛选 top-k 候选

- `SampleOutput sample_topk_topp(...)`
  - host/device 组合逻辑
  - 实现 top-k/top-p 抽样

#### 与其他部分的联系

- `ModelRunner::sample()` 调用它

---

### 5.29 `scripts/convert_weights.py`

#### 作用

做权重预处理与转换。

#### 关键函数及其具体作用

- `convert_hf_weights_to_internal_layout(...)`
  - 将 Hugging Face 权重转换成项目内部更方便加载的命名或布局

- `export_model_config(...)`
  - 导出简化版配置文件供 C++ 侧读取

#### 与其他部分的联系

- 为 `WeightLoader` 提供更稳定的输入格式

---

### 5.30 `scripts/benchmark.py`

#### 作用

构造 benchmark 工作负载并测量指标。

#### 关键函数及其具体作用

- `generate_mixed_requests(...)`
  - 构造长短文本混合负载

- `run_benchmark(...)`
  - 驱动引擎执行 benchmark

- `report_metrics(...)`
  - 输出吞吐、TTFT、TPOT、显存占用等指标

#### 与其他部分的联系

- 调用 `main.cpp` 暴露的接口或可执行程序

---

### 5.31 `scripts/profile_nsys.sh`

#### 作用

统一 profiling 入口。

#### 关键命令及其作用

- `nsys profile ...`
  - 采集 GPU 执行时间线

- `nsys stats ...`
  - 统计 launch、memcpy、kernel 耗时

#### 与其他部分的联系

- 配合 `common/profiler.h` 中的 NVTX 标记一起使用

---

## 6. 关键数据流与模块关系

### 6.1 请求流

`main.cpp -> LLMEngine -> Scheduler -> Request`

说明：

- 外部请求进入后先变成 `Request`
- `Scheduler` 决定它什么时候运行、每轮跑多少 token

### 6.2 内存流

`Scheduler -> KVCacheManager -> BlockPool -> BlockTable`

说明：

- 调度器根据请求状态向 KV 管理器申请 slots
- KV 管理器向 block pool 申请物理 blocks
- 再把映射关系写入请求的 block table

### 6.3 元数据流

`SchedulerOutput -> BatchMetadata -> AttentionMetadata -> CUDA kernel`

说明：

- 调度器产出逻辑计划
- `BatchMetadata` 模块将计划按 `prefill-only / decode-only / mixed` 打平成连续内存
- attention metadata 将其变成 kernel 更容易消费的结构

### 6.4 执行流

`GPUWorker -> ModelRunner -> Llama/QwenModel -> DecoderLayer -> CUDA Kernels`

说明：

- `GPUWorker` 负责组织整个 GPU 执行
- `ModelRunner` 负责一次 batch 执行编排
- 模型层最终调用具体 kernel

### 6.5 回写流

`Sampler -> ModelStepOutput -> Scheduler Update -> KV Free`

说明：

- 采样出 token 后，执行层先返回 `ModelStepOutput`
- 请求状态由 `Scheduler / LLMEngine` 统一提交
- 若请求完成，调度器会调用 `KVCacheManager::free()`
- block 回到 block pool

---

## 7. 最小可行实现顺序

如果要按实现优先级推进，建议这样写：

### 第一阶段：先能跑

- `main.cpp`
- `config.h`
- `request.h/.cpp`
- `llm_engine.h/.cpp`
- `tensor.h / device_buffer.h / workspace_manager.h / gemm_runner.h`
- `device_buffer.cpp / workspace_manager.cpp / gemm_runner.cpp`
- `weight_loader.h/.cpp`
- `decoder_layer.cpp`
- `llama_model.cpp`
- `qwen_model.cpp`
- 连续 KV 的 baseline attention 路径（可单独文件，也可先内嵌）
- `rmsnorm.cu`
- `rope.cu`
- `sampler.cu`

目标：

- 单请求
- 连续 KV
- 具备最小可用的 GEMM / tensor / workspace 底座
- 不做 paged、不做调度

### 第二阶段：Paged KV

- `kv_block.h`
- `block_pool.h/.cpp`
- `block_table.h/.cpp`
- `kv_cache_manager.h/.cpp`
- `gpu_kv_cache.h/.cpp`
- `reshape_and_cache.cu`
- `paged_attention.cu`

目标：

- 替换连续 KV 为分页 KV
- 先打通 decode paged path，再考虑更复杂的 prefill/mixed path

### 第三阶段：Dynamic Scheduling

- `scheduler_output.h`
- `scheduler.h/.cpp`
- `batch_metadata.h/.cpp`
- `model_runner.h/.cpp`
- `gpu_worker.h/.cpp`

目标：

- continuous batching
- chunked prefill
- 请求状态统一由 `Scheduler / LLMEngine` 提交

### 第四阶段：系统优化

- `cuda_graph_runner`
- `profile_nsys.sh`
- metadata batching 优化

目标：

- 降低 CPU 轮询和碎片化 memcpy 开销

---

## 8. 第一版可以先简化掉什么

第一版建议先不做这些：

- Prefix Caching
- LoRA
- 多模态
- 多卡并行
- OpenAI 兼容服务
- Speculative Decoding
- 复杂的 preemption 策略
- 真正的 mixed prefill/decode 同 batch 执行路径（可以先用 prefill-only 和 decode-only 分开跑通）

这样可以让你把精力集中在真正体现项目价值的主线上：

- 分页 KV
- paged attention
- dynamic scheduler
- chunked prefill
- profiling 优化

---

## 9. 最关键的文件清单

如果只选最关键的一批文件，建议优先写这些：

- `src/engine/request.cpp`
- `src/engine/scheduler.cpp`
- `src/engine/llm_engine.cpp`
- `src/runtime/device_buffer.cpp`
- `src/runtime/gemm_runner.cpp`
- `src/runtime/workspace_manager.cpp`
- `src/memory/block_pool.cpp`
- `src/memory/block_table.cpp`
- `src/memory/kv_cache_manager.cpp`
- `src/memory/gpu_kv_cache.cpp`
- `src/runtime/batch_metadata.cpp`
- `src/runtime/model_runner.cpp`
- `src/runtime/gpu_worker.cpp`
- `src/model/weight_loader.cpp`
- `src/model/llama_model.cpp`
- `src/model/qwen_model.cpp`
- `src/model/decoder_layer.cpp`
- `src/kernels/dense_attention.cu`（如果 baseline attention 拆成独立文件）
- `src/kernels/reshape_and_cache.cu`
- `src/kernels/paged_attention.cu`
- `src/kernels/rope.cu`
- `src/kernels/rmsnorm.cu`
- `src/kernels/sampler.cu`

---

## 10. 总结

这套实现框架的核心思想可以概括为一句话：

**用 C++ 实现运行时、调度器和分页内存管理，用 CUDA 实现 paged attention 和高频算子，用统一 metadata 把控制面和计算面高效连接起来。**

如果后续继续扩展，你最自然的升级路径会是：

1. Prefix Caching
2. 更强的 sampling
3. 更细致的 batch packing
4. CUDA Graph
5. 多卡并行
6. 服务层

但在第一阶段，真正定义项目质量的，仍然是下面五个点：

- `BlockPool`
- `KVCacheManager`
- `PagedAttention`
- `Scheduler`
- `BatchMetadata`

这五个模块一旦设计清楚，整个项目的骨架就已经搭起来了。
