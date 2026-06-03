# Qwen2.5-0.5B 第四阶段 B 设计说明：Predicted Decode Metadata

> 日期：2026-04-24
> 范围：`mytrue_vllm/`
> 主题：`BatchMetadata -> execution` 打通、decode slot reservation / prediction、trace/debug 可观测性增强

## 1. 背景与问题

第四阶段 A 已经完成了两件关键事情：

- 调度层具备显式的 `BatchMetadata`
- decode 热路径已经开始消费 `DecodeAttentionMetadata`

但当前架构仍然存在一个明确断点：

- `LLMEngine` 虽然会在 iteration 开始时构造 `BatchMetadata`
- 真正执行 decode 时，`QwenModel` 仍然会在 `AppendTokenSlot(...)` 之后，基于最新 `PagedKVCache` sequence state 重新临时构造 `OwnedDecodeAttentionMetadata`

这意味着当前执行层消费的 metadata，并不是 iteration 开始时就稳定下来的控制面产物，而是执行阶段即时从真实状态重新推导出的结果。

这个断点带来两个问题：

1. `BatchMetadata -> execution` 还没有真正打通
2. 在 block boundary 场景下，我们缺少“预测值”和“实际值”的并排观测能力，后续一旦推进 metadata batching 或更强调度优化，调试成本会明显上升

## 2. 本阶段目标

第四阶段 B 的目标是：

1. 在 iteration 开始时，为每个 decode request 预测“本轮执行时应该消费的 attention metadata”
2. 让执行层直接消费这份预测后的 decode metadata，而不是在 `QwenModel` 内即时组装
3. 在 trace/debug 输出中同时暴露预测值与实际值，确保 block boundary 行为可观测、可校验

本阶段是 correctness-first + observability-first 的过渡阶段，不追求最终性能最优，而是优先把接口和正确性风险收住。

## 3. 明确不做的内容

本阶段明确不包含：

- `GPUWorker`
- 真正异步 `cudaMemcpyAsync` metadata batching
- device 侧连续 metadata buffer 下发
- token packing
- fused multi-request CUDA kernel
- 单轮追加多个 decode token 的 reservation / prediction

也就是说，本阶段只解决“每个 decode request 在本轮追加 1 个 token”时的 metadata 预测与执行一致性问题。

## 4. 方案比较与选型

### 4.1 方案 1：最小正确性闭环

只做 decode slot reservation / prediction，让 `BatchMetadata -> execution` 打通，不做更多可观测性增强。

优点：

- 改动最小
- 风险最低

缺点：

- block boundary 出错时，很难快速定位是预测错了、执行错了，还是 trace 本身信息不足

### 4.2 方案 2：正确性 + 可观测性增强

在方案 1 基础上，增加 prediction vs actual 的 trace/debug 输出，并在执行后做一致性校验。

优点：

- 既能把接口打通，又能保留后续调试所需证据
- 特别适合当前还处于 correctness-first 演进期的项目状态

缺点：

- 比方案 1 多一层结构与输出字段设计

### 4.3 方案 3：继续向异步 batching 预铺接口

在方案 2 基础上，再把 host 侧 metadata 组织成连续 buffer，为后续异步 H2D batching 铺路。

优点：

- 能让后续 Phase 4C/5 的接口更顺

缺点：

- 会把“正确性改造”和“性能接口改造”叠到一轮里，增加耦合和风险

### 4.4 选型结论

本阶段选择方案 2。

原因很直接：

- 方案 1 的正确性收益是必要的，但单独做还不够
- 方案 3 对当前阶段来说推进过深，风险不成比例
- 方案 2 在工程风险、调试收益和演进连续性之间最平衡

## 5. 设计原则

本阶段设计遵循四条原则：

1. `预测先于执行`
   iteration 开始时就把 decode metadata 预测出来，执行层只消费预测结果

2. `控制面与执行面分层`
   `LLMEngine` 负责基于调度计划和当前 cache 状态构造预测 metadata；`QwenModel` 不再承担 block table 推导职责

3. `预测与实际双轨可观测`
   预测 metadata 与执行后实际 metadata 都能在 trace/debug 中看到，并能自动比较

4. `只覆盖单 token decode reservation`
   本阶段不提前设计多 token reservation，避免过度抽象

## 6. 总体架构

Phase 4B 完成后的 decode 主路径应变为：

`Scheduler -> LLMEngine -> BatchMetadata -> PredictedDecodeBatchMetadata -> ModelRunner -> QwenModel -> DecoderLayer -> CUDA kernels`

各层职责如下：

### 6.1 Scheduler

- 继续产出 `IterationPlan`
- 不负责 metadata 预测逻辑

### 6.2 LLMEngine

- 基于 `IterationPlan` 和当前 `PagedKVCache` sequence state 构造 `BatchMetadata`
- 对本轮所有 decode request 构造 `PredictedDecodeBatchMetadata`
- 把预测 metadata 传给执行层
- 收集执行后实际 metadata，并写入 iteration trace

### 6.3 PagedKVCache / ModelRunner

- 提供 host 侧 sequence 状态查询与“追加 1 token 后的逻辑块布局预测”能力
- 不做 device 侧 batching，不引入异步传输

### 6.4 QwenModel

- 不再自行从 `PagedKVCache` 当前状态临时拼装 decode block table
- 直接消费上层提供的 predicted decode metadata
- 在真实 `AppendTokenSlot(...)` 后生成 actual metadata，用于 debug 校验和 trace 回写

## 7. 新增数据结构

本阶段不把现有 `BatchMetadata` 做成超重对象，而是新增一组轻量结构，专门服务 decode reservation / prediction。

### 7.1 `PredictedDecodeEntry`

建议字段：

- `request_id`
- `sequence_id`
- `query_position`
- `kv_seq_len`
- `block_table_begin`
- `block_table_end`
- `reservation_added_block`

职责：

- 表示单个 decode request 在“本轮追加 1 token 之后”应当消费的 metadata 视图

### 7.2 `PredictedDecodeBatchMetadata`

建议字段：

- `std::vector<PredictedDecodeEntry> decode_entries`
- `std::vector<std::int32_t> block_table_storage`

职责：

- 持有整轮 decode request 的扁平预测 block table
- 允许按 entry 索引切出 `DecodeAttentionMetadata` 视图

### 7.3 `ActualDecodeMetadataTrace`

建议字段：

- `request_id`
- `predicted_num_blocks`
- `predicted_block_table`
- `actual_num_blocks`
- `actual_block_table`
- `reservation_added_block`
- `prediction_matches_actual`

职责：

- 只用于 trace/debug 输出，不直接参与 kernel 执行

## 8. 关键接口变化

### 8.1 `PagedKVCache`

新增 host 侧预测接口，语义为：

- 输入：`sequence_id`
- 输出：
  - 当前 sequence 的物理 block table
  - 如果本轮再 append 1 token，预测后的物理 block table
  - 是否新增 physical block

这个接口必须是纯 host 侧、只读预测接口，不能真的修改 cache 状态。

### 8.2 `BatchMetadata / AttentionMetadata`

保留现有 `BatchMetadata` 作为控制面基础信息来源。

新增一组从预测结果派生的 helper：

- 从 `PredictedDecodeBatchMetadata` 切出单 request 的 `DecodeAttentionMetadata`

这样 `DecodeAttentionMetadata` 仍然是执行层最终消费的最小视图，但其来源从“执行时即时组装”变成“iteration 开始时预测后切片”。

### 8.3 `ModelRunner / QwenModel`

decode 相关接口需要接受“由上层准备好的 metadata 视图”。

语义变化：

- 旧语义：执行层接收 token、position、sequence_id，然后自己从 cache 状态拼装 metadata
- 新语义：执行层接收 token、position、sequence_id，以及上层已经准备好的 `DecodeAttentionMetadata`

执行后，再由执行层产出 actual metadata 供 trace/debug 使用。

## 9. 执行时序

每轮 iteration 的推荐执行顺序如下：

1. `Scheduler` 产出 `IterationPlan`
2. `LLMEngine` 基于当前 active requests 构造 `BatchMetadata`
3. `LLMEngine` 为所有 decode requests 构造 `PredictedDecodeBatchMetadata`
4. `LLMEngine` 将每个 decode request 对应的 predicted `DecodeAttentionMetadata` 传给 `ModelRunner`
5. `QwenModel` 在 decode 执行前不再自行拼装 block table
6. `QwenModel` 执行真实 `AppendTokenSlot(...)`
7. `QwenModel` 读取执行后的 actual block table，形成 actual metadata
8. `LLMEngine` 把 predicted vs actual 写入 iteration trace
9. 若 prediction 与 actual 不一致，则在 debug 校验路径上直接报错

## 10. 错误处理与校验策略

本阶段必须加入显式的一致性保护，避免错误 silently pass。

### 10.1 预测前检查

若出现以下情况，应直接报错：

- sequence 不存在
- decode request 的 `position` 与当前 `SequenceSeqLen(sequence_id)` 不一致
- `kv_seq_len <= 0`
- 预测出的 block table 为空

### 10.2 执行后校验

对于每个 decode request，执行后必须校验：

- `predicted query_position == actual query_position`
- `predicted kv_seq_len == actual kv_seq_len`
- `predicted block_table == actual block_table`

若不一致：

- C++ 单测应捕获该情况
- debug / integration 路径下应抛出明确错误，包含 request id、predicted block table 与 actual block table

### 10.3 可观测性要求

iteration trace 至少要能暴露：

- request 级 prediction vs actual 对照
- 本轮是否新增 block
- 本轮预测 block 数与实际 block 数

## 11. 测试设计

本阶段继续严格采用 TDD。

### 11.1 C++ 单元测试

至少新增或扩展以下测试：

1. `非 block boundary 的 decode 预测`
   - 当前 sequence 已有剩余空间
   - 预测追加 1 token 后 block table 不变

2. `block boundary 的 decode 预测`
   - 当前 sequence 正好写满当前 block
   - 预测追加 1 token 后 block table 新增一个 physical block

3. `prediction -> execution 一致性`
   - 执行层消费 predicted metadata 后
   - actual metadata 与 predicted metadata 一致

4. `trace 可观测性`
   - `LLMEngine` iteration trace 中能看到 predicted/actual 对照字段

### 11.2 Python 集成测试

至少验证：

1. `mixed requests` 场景下生成结果不变
2. `block reuse` 场景下 prediction 与 actual 始终一致
3. `paged block boundary` 场景下 prediction 正确反映 block 增长

## 12. 分阶段落地建议

为了降低风险，Phase 4B 建议再拆成三个小步：

### 12.1 第一步：host 侧预测能力

- 给 `PagedKVCache` 增加预测追加 1 token 后 block table 的只读接口
- 先用 C++ 单测把边界行为锁住

### 12.2 第二步：执行层改为消费 predicted metadata

- 由 `LLMEngine` 构造 `PredictedDecodeBatchMetadata`
- `QwenModel` / `ModelRunner` 改为消费 predicted `DecodeAttentionMetadata`

### 12.3 第三步：trace/debug 对照落地

- 记录 actual metadata
- 回写 predicted vs actual 对照
- 补齐 C++ / Python 回归

## 13. 预期产出

Phase 4B 收口后，项目应具备以下新能力：

- `BatchMetadata -> execution` 真正打通
- decode block table 在 iteration 开始时就可预测、可传递、可消费
- block boundary 行为具备 prediction vs actual 双轨可观测性
- 后续推进 metadata batching 与 `GPUWorker` 时，控制面接口将更稳定

## 14. 风险与后续影响

本阶段的主要风险有两个：

1. 预测逻辑和真实 `AppendTokenSlot(...)` 逻辑不一致
2. trace 输出字段过多，导致调试信息与生产输出边界混乱

对应控制手段：

- 用 block boundary 单测和 integration 回归锁死预测正确性
- 将 prediction vs actual 追踪字段限定在 batch trace / debug 输出，不扩散到最小生成结果协议

Phase 4B 完成后，下一阶段可以继续推进：

- host 侧 metadata buffer 连续化
- `cudaMemcpyAsync` batching
- 更接近 `GPUWorker` 的控制面接口

但这些都应建立在 Phase 4B 的预测正确性已经稳定通过回归的前提上。
