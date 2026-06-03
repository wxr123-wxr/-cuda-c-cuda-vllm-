# Qwen2.5-0.5B 第七阶段 B 设计说明

> 日期：2026-04-29
> 范围：`mytrue_vllm/`
> 主题：`Packed Prefill Execution / Phase 7 Closeout`

## 1. 背景

到 Phase 7A 为止，工程已经完成了 packed-prefill 的控制面收口：

- `Scheduler` 能稳定产出 `packed_prefill_groups`
- `BatchMetadata` / `BatchExecutionContext` 能表达 packed group 边界与 packed token offset
- `LLMEngine trace` 与 batch `dump-steps-json` 能稳定暴露 packed-prefill 形状
- 现有 mixed batching / block reuse / batched full-prefill 回归保持通过

但当前仍有一个决定性缺口：`GPUWorker` 虽然“看见了” packed-prefill group，却仍按 flat `prefill_entries` 逐条执行 `RunPrefill(...)` / `RunPrefillChunk(...)`。这意味着：

- packed-prefill 还不是一个真正的执行入口
- runtime 还没有 device-visible packed prefill metadata
- token packing 还没有形成真实的 runtime path，只是 host-side 可观测契约

因此，如果要把“阶段七”作为一个完整阶段关掉，最后一子阶段必须把 packed-prefill 从“控制面存在”推进到“执行面成立”。

## 2. 阶段目标

Phase 7B 的目标不是一次性重写最终高性能 fused kernel，而是以当前工程为边界，完成下面三件事：

1. 让 `GPUWorker` / `ModelRunner` 能以 `packed_prefill_groups` 为单位进入真实 packed-prefill 执行路径，而不是只沿用 flat `prefill_entries` 串行 fallback。
2. 为 packed-prefill 引入 device-visible metadata 与 device-native packed token layout，使 packed group 不再只是 host-only 记账结构。
3. 在不破坏现有 correctness 的前提下，把阶段七收口为“token packing 执行主链已经成立”，而把更激进的 fused kernel / 极限性能专题留到后续性能阶段。

换句话说，Phase 7B 的完成标准是：

- packed-prefill 已成为 runtime 的一条正式执行路径
- packed token layout 已经进入设备侧
- batch trace / JSON / 测试 / 文档都能证明这条路径真实被执行

而不是：

- 只要有几个新的统计字段就算完成
- 或者必须在同一轮里把所有 fused kernel 和 benchmark 极限都做完

## 3. 方案比较

### 方案 A：继续维持 host-side packed shape，执行仍按 entry fallback

做法：

- 保留 7A 现状
- 只在 trace 里继续增加更多 packed 统计
- 不引入新的执行入口

优点：

- 风险最低
- 改动最小

缺点：

- 阶段七无法诚实地宣称“token packing 已完成”
- 后续任何 packed execution 改动都还要继续拆接口
- 这是 7A 的延长线，不是 7B 的收口

结论：

- 不可接受。它不能作为“阶段七最后一阶段”。

### 方案 B：引入 group-driven packed execution path，但复用现有 decode/prefill 数学实现

做法：

- `GPUWorker` 按 `packed_prefill_groups` 组织执行
- `ExecutionMetadataArena` 为 packed-prefill 补 device-visible metadata
- `ModelRunner` 新增 packed-prefill 入口，接收 packed group 和 packed token layout
- 执行时尽量复用现有 `ForwardDecodeArgmax(...)` / `RunPrefillChunk(...)` / paged cache 写入语义，不在这一轮重写大块数学与 kernel

优点：

- packed-prefill 终于成为真实执行主链
- 风险可控，仍可沿用现有 correctness-first 数学语义
- 为后续 fused kernel 保留稳定接口，不会白做

缺点：

- 吞吐提升不会达到最终理想上限
- 仍需要维护 packed group 与 legacy `prefill_entries` 的兼容关系

结论：

- 推荐。这是当前工程状态下最合理、也最诚实的“阶段七收口方案”。

### 方案 C：直接把 7B 做成最终 fused multi-request prefill kernel 阶段

做法：

- 新设计 packed token buffer
- 新增 packed multi-request prefill kernel
- 重写 `QwenModel` / `DecoderLayer` 的多请求 prefill 主链
- 同一轮吃下执行入口、device layout、kernel 融合、profiling、benchmark

优点：

- 最接近简历里的理想性能表述

缺点：

- 范围过大
- 当前工程的 runtime 抽象还没有为“大跨度 kernel 融合”做完稳定缓冲层
- 很容易把 correctness、可观测性、接口演化和性能优化四类风险叠在一起

结论：

- 这更像后续性能专题，不适合作为阶段七最后一阶段。

## 4. 采用方案

本阶段采用 **方案 B：group-driven packed execution + device-visible packed metadata + 复用现有数学路径**。

这也意味着：

- **阶段七的完成定义** 是“token packing 执行主链成立”
- **不是** “所有 fused kernel 都在本阶段一次性做完”

后续如果还要继续追性能，那应该被归入下一阶段，例如 `Phase 8` 的 fused kernel / profiling / benchmark 深化，而不是继续占用阶段七的边界。

## 5. 核心设计

### 5.1 设计原则

本阶段坚持四条原则：

1. **执行入口真实性优先于表面性能数字**
   - 必须让 packed-prefill 进入真实 runtime path，而不是只存在于 trace。
2. **复用现有正确数学路径**
   - 只要 `QwenModel` 当前单 token decode / chunked prefill 语义已经正确，就优先复用，不在本轮随意扩散模型改造面。
3. **设备侧契约要先于激进 kernel**
   - 没有稳定的 device metadata / packed token layout，就不应该急着写 fused kernel。
4. **兼容性必须可回退**
   - `prefill_entries` 不能立刻删掉，它要作为 fallback 与对照路径保留到 closeout 完成。

### 5.2 Scheduler 层

`Scheduler` 在 7A 中已经能生成 `packed_prefill_groups`。7B 不重写 admission 策略，只补两点：

- 保持 `prefill_chunks` 作为兼容视图
- 明确 `packed_prefill_groups` 才是 packed execution 的主输入

分组策略继续克制：

- 默认仍是一轮 iteration 中一个 packed group
- 暂不引入多 group bin-packing、长度桶化、复杂 best-fit

这样能把本阶段重心集中在执行主链，而不是重新打开调度算法战线。

### 5.3 BatchMetadata / ExecutionMetadataArena 层

这是 7B 最关键的新边界之一：把 packed-prefill 从 host-only 视图推进到 device-visible metadata。

建议新增一套 packed-prefill metadata 结构，至少包含：

- group 边界信息
  - `group_indptr`
  - `packed_token_indptr`
- segment 粒度信息
  - `sequence_ids`
  - `request_slots`
  - `chunk_starts`
  - `chunk_ends`
- packed token layout 信息
  - `token_ids`
  - `token_positions`
  - segment 到 packed token span 的映射

这里的关键不是一次性追求最紧凑内存表示，而是先满足两个条件：

- `ExecutionMetadataArena::Stage()` 能真实把 packed execution 所需信息下发到设备侧
- `SerializedMetadataBytes()` / `metadata_copy_count` 的语义仍清晰可解释

也就是说，7B 可以让 packed metadata 进入 device staging，但必须把“哪些字段真的下发到 device、哪些仍是 host-side 辅助视图”说清楚，不能再次出现统计语义漂移。

### 5.4 Packed Token Layout

本阶段需要一个明确的 device-native packed token layout，但它不要求一开始就极致优化。

推荐的布局是：

- 每个 packed group 生成一段连续的 packed token buffer
- buffer 中 token 按 `packed_prefill_groups[*].segments[*]` 的顺序拼接
- 同步生成一段 position buffer，记录每个 packed token 对应的原始 sequence position
- 保留 segment 到 `[packed_token_begin, packed_token_end)` 的映射

这个布局的价值在于：

- 设备侧第一次真正拥有 packed-prefill 的 token 视图
- `GPUWorker` / `ModelRunner` 不再需要仅依赖 host 端拆开的 `prompt_token_ids + chunk_start + chunk_end`
- 后续若要上 fused kernel，这个 layout 可以直接作为输入契约

本阶段不追求：

- 复杂压缩格式
- 多 group 共享大 buffer
- 更激进的 pinned host / overlap 微调

### 5.5 GPUWorker 层

`GPUWorker::ExecuteIteration(...)` 将从“按 `prefill_entries` 逐条执行”演进为“双路径执行”：

- decode 仍按现有路径执行
- prefill 改为：
  - 如果 iteration 含 packed-prefill group，则优先走 `ExecutePackedPrefillGroups(...)`
  - 否则保持原有 `prefill_entries` fallback

`ExecutePackedPrefillGroups(...)` 的职责是：

- 从 staged packed metadata / packed token layout materialize 设备侧视图
- 逐个 group 调用 `ModelRunner` 的 packed-prefill 入口
- 产出 group 级与 segment 级执行结果
- 再把结果回填为当前系统仍需要的 per-request / per-span 结果形式

这里要特别注意：

- 7B 的 packed execution 是“以 group 为主语进入执行”，不是“最终一定一次 kernel 处理完整 group”
- 即使底层暂时仍复用现有 token 级/segment 级数学路径，只要 packed group 成为真实执行入口，本阶段目标就成立

### 5.6 ModelRunner 层

`ModelRunner` 新增一条 packed-prefill 入口，例如：

- `RunPackedPrefillGroup(...)`

它的输入应当围绕 packed group，而不是围绕 legacy flat entry：

- packed token ids
- packed token positions
- segment / group 边界
- sequence ids / request slots
- compute stream

这条入口的第一版可以采用“group-driven orchestration + existing math reuse”策略：

- 在 group 维度统一接管执行组织
- 内部仍复用现有 `RunPrefillChunk(...)` 或 token 级 decode 逻辑推进 KV 写入与输出生成

这样做的好处是：

- `GPUWorker` 不再自己拼装 packed 执行细节
- 后续若要上 fused kernel，只需要把 `RunPackedPrefillGroup(...)` 的内部实现替换掉，而不是再改外层接口

### 5.7 QwenModel / DecoderLayer 层

7B 不建议在这一轮直接重写 `QwenModel::ForwardPrefillChunkArgmax(...)` 或 `DecoderLayer` 数学主链，但可以为后续扩展补一个清晰边界：

- 当前 packed execution 第一版允许复用已有单 token decode / chunked prefill 语义
- 不要求新增多请求 fused attention 或多序列联合 GEMM
- 如有必要，可新增轻量辅助接口来接受 packed token layout，但不要把模型层改成难以验证的大跃迁版本

这保证：

- correctness 风险主要集中在 runtime orchestration 与 metadata，而不是整条模型数学链

### 5.8 Trace / JSON / Observability

7A 已经补齐了“packed shape 可观测性”，7B 需要把“packed execution 是否真的发生”也记录出来。

建议新增或强化以下字段：

- iteration 级：
  - `packed_prefill_execution_used`
  - `packed_prefill_group_execution_count`
  - `packed_prefill_token_count`
- group 级：
  - 是否走 packed path
  - 实际执行 token 数
  - group 内 segment 数
- fallback 级：
  - 如果某个 iteration 没走 packed path，要能看出原因

这样 closeout 时我们能证明的就不再只是“group shape 存在”，而是“group execution 已真实接管主链”。

## 6. 错误处理与回退策略

Phase 7B 比 7A 更靠近执行面，因此必须明确回退策略。

建议：

1. packed metadata 校验失败时，直接抛出结构错误
   - 不允许 silently 修正
2. packed token layout 与 segment span 不一致时，直接失败
   - 这是强 invariant
3. 若 packed execution 入口尚不支持某类 batch 形态，可显式 fallback 到 legacy `prefill_entries`
   - 但必须在 trace 中写出 fallback 原因
4. 运行时不得悄悄“看起来像 packed，实际还是 legacy path”
   - 否则 closeout 会失真

## 7. 验证策略

本阶段验证重点从“shape 是否存在”升级为“packed execution 是否真实接管”。

### 7.1 C++ 单测

至少覆盖：

- `scheduler`
  - packed group 形状回归不倒退
- `batch_metadata`
  - packed device-visible metadata 构造正确
- `execution_metadata_arena`
  - packed metadata staging 统计语义正确
- `batch_execution_context`
  - packed token layout / indptr / segment span invariant
- `gpu_worker`
  - packed group 优先走新执行入口
- `model_runner`
  - `RunPackedPrefillGroup(...)` 的最小正确性与 fallback 逻辑

### 7.2 Python 集成

至少覆盖：

- packed-prefill trace integration
  - 不仅检查 shape，还要检查 execution flag
- mixed requests integration
  - packed path 接入后 mixed batching 仍与参考结果一致
- batched full-prefill path integration
  - full / chunked / packed 共存时主链不回退错误
- request block reuse integration
  - packed path 不破坏 block 生命周期

### 7.3 Closeout 验证

阶段七收口时，必须同时证明三件事：

1. `packed_prefill_groups` 仍然正确存在
2. packed execution 确实被触发
3. carried-forward correctness regression 全部保持通过

如有基础 benchmark，则只做“方向性验证”：

- packed execution 不应比 legacy fallback 明显更差

但本阶段不把最终吞吐数字作为阻塞条件。

## 8. 通过标准

当下面几件事同时成立时，Phase 7B 可视为完成，且整个阶段七可以正式关闭：

- `GPUWorker` 不再只把 `packed_prefill_groups` 当 trace 数据，而是真正按 group 进入执行路径
- packed-prefill 所需核心 metadata 与 packed token layout 已真实进入 device-visible staging
- `ModelRunner` 已具备稳定的 packed-prefill 执行入口
- batch `dump-steps-json` 能明确证明 packed execution 被触发，而不是只有 packed shape
- 现有 mixed batching / full-prefill / request block reuse / metadata trace 回归全部保持通过
- 文档中明确写清：
  - 阶段七已完成的是 runtime-level packed-prefill execution
  - 尚未完成的是更激进的 fused multi-request prefill kernel 与极限性能专题

## 9. 明确非目标

Phase 7B 不做：

- 全新大规模 fused multi-request prefill kernel
- 复杂多 group bin-packing admission
- CUDA Graph
- 多 GPU / 多 worker
- Llama 支持
- 以 benchmark 数字作为阶段关闭的唯一依据

这些应被视为后续性能深化阶段的主题，而不是继续塞在阶段七里。

## 10. 为什么这一步就足以完成整个阶段七

阶段七的主线主题本质上是：

- 从 `chunked prefill + mixed batching` 进一步推进到 `token packing`

而 token packing 要想成立，最少需要三层能力：

1. packed 形状
2. packed metadata / packed token layout
3. packed execution 主链

Phase 7A 已经完成第 1 层；Phase 7B 将完成第 2、3 层。

因此，只要 7B 落地，阶段七就已经完成了“从控制面 token packing 到执行面 token packing”的完整闭环。后续再做 fused kernel，属于“把这条链做到更快”，而不是“让这条链第一次成立”。
