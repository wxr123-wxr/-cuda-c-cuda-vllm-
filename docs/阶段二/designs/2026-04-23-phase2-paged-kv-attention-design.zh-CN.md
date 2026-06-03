# Qwen2.5-0.5B 第二阶段设计：Paged KV-Cache 与 Decode Paged Attention

> 日期：2026-04-23
> 当前状态：第一阶段 correctness-first 基线已完成并通过全量验证
> 第二阶段范围：仅覆盖 `Paged KV-Cache + Paged Attention`，不提前引入 batching 和 scheduler

## 1. 背景

第一阶段已经证明以下链路是正确的：

- 真实 Qwen 权重加载
- `prefill`
- `continuous KV cache`
- `decode`
- 多步生成
- HuggingFace `argmax next token` 对齐

但当前 cache 仍然是连续布局，存在两个明显问题：

- 序列增长依赖连续空间，不适合扩展到高并发和长上下文
- decode 仍以“逻辑连续 token 序列”视角读取 K/V，无法自然演进到分页调度架构

所以第二阶段的核心任务，不是继续堆功能，而是把第一阶段的连续式缓存，升级成后续高性能架构真正可扩展的分页基础设施。

## 2. 目标

第二阶段的目标是：

1. 将当前 `ContinuousKVCache` 演进为块式分页的 `PagedKVCache`
2. 在 decode 热路径引入 `Paged Attention`
3. 保持单请求语义不变，继续与 HuggingFace reference 逐步对齐
4. 为后续 `Continuous Batching / Chunked Prefill / Scheduler` 提供可直接复用的底层内存与元数据结构

## 3. 非目标

第二阶段明确不做：

- `Continuous Batching`
- `Chunked Prefill`
- 多请求调度器
- `BatchMetadata` 异步批量下发
- `GPUWorker`
- 量化
- 服务化
- 端到端性能极限优化

换句话说，第二阶段只解决“分页缓存”和“分页读取”这两个核心底座，不把调度层混进来。

## 4. 方案比较

### 方案 A：直接把当前 continuous cache 替换成 paged cache

优点：

- 改动路径最短
- 可以尽快让运行时进入分页模式

缺点：

- 回归定位困难
- 一旦 paged 语义实现有误，没有现成的旧后端可对照
- 不利于后续做单元测试与灰度切换

### 方案 B：先抽象 KV cache backend，再新增 paged backend，然后切换默认后端

优点：

- 保留 `ContinuousKVCache` 作为对照基线
- 更容易做逐步替换和回归验证
- 后续接 batching/scheduler 时，接口更清晰

缺点：

- 前期接口重构略多
- 文件数会增加一点

### 方案 C：直接把 Paged KV、Paged Attention、Continuous Batching 一起做

优点：

- 一次性更接近最终高性能架构

缺点：

- 变量过多
- 一旦结果错位，定位成本极高
- 对当前基线来说风险太大

## 5. 选型结论

第二阶段采用 **方案 B**。

也就是：

- 先把 KV cache 抽象成统一 backend 接口
- 保留第一阶段的 `ContinuousKVCache` 作为回归后端
- 新增 `PagedKVCache`
- decode 路径优先切到 `Paged Attention`

这是当前代码状态下风险最低、收益最高的演进路线。

## 6. 关键设计决策

### 6.1 分页粒度

第二阶段采用固定大小的 token block。

建议初始值：

- `block_tokens = 16`

原因：

- 与常见 paged attention 设计一致，便于后续优化
- 粒度足够小，能显著降低内部碎片
- 对单请求调试也更容易观察 block 边界行为

第二阶段先固定为常量，不立即做成复杂可配置项。

### 6.2 物理存储布局

分页后的 K/V 池按 layer 分离，每层维护独立物理块池。

建议逻辑布局：

- `key_pool[layer][physical_block][kv_head][block_token][head_dim]`
- `value_pool[layer][physical_block][kv_head][block_token][head_dim]`

这样做的好处：

- block 是天然调度单位
- 后续多请求场景下，每个序列只需维护 block table，不需要整体搬迁缓存

### 6.3 逻辑到物理的映射

每个序列维护逻辑 block table：

- `logical_block_idx -> physical_block_idx`

同时维护：

- 当前序列长度
- 当前最后一个 block 内的写入偏移

decode 追加 1 个 token 时：

- 若最后一个 block 未满，直接写入
- 若最后一个 block 已满，向 block manager 申请新物理块并追加到 block table

### 6.4 Block 管理策略

第二阶段采用最小可用的空闲块管理器：

- 初始化时一次性分配整层物理块池
- 维护 freelist
- 支持 `AllocateBlock()` / `FreeBlock()`
- 单请求阶段也必须保留 `FreeBlock()`，因为这是后续多请求场景必须复用的能力

### 6.5 Prefill 路径策略

第二阶段的 prefill 路径 **不强制切换成 paged attention**。

建议做法：

- prefill 仍使用当前已验证通过的 dense causal attention
- 但 prefill 完成后，K/V 必须直接写入 `PagedKVCache`

这样做的原因：

- 第一阶段 dense prefill 已稳定正确
- 真正的分页收益主要体现在 decode 热路径和缓存管理
- 把 prefill 也立刻切到 paged attention 会显著放大调试面

因此第二阶段的“Paged Attention”范围，明确聚焦在 **decode attention hot path**。

### 6.6 Decode 路径策略

decode 时：

1. 只对当前 1 个 query token 做 `q_proj`
2. 从 paged cache 中通过 block table 收集所有历史 K/V
3. `PagedAttention` 按逻辑 token 顺序完成 attention
4. 输出当前 token 的 context

第二阶段先保证：

- 单请求
- 单 query decode
- 数值正确

不提前引入 fused kernel、warp-level 特化或 batching 优化。

## 7. 代码结构调整

第二阶段建议新增/调整的模块边界如下。

### 7.1 Memory 层

新增：

- `include/memory/kv_cache_backend.h`
- `include/memory/paged_kv_cache.h`
- `src/memory/paged_kv_cache.cpp`

保留并适配：

- `include/memory/continuous_kv_cache.h`
- `src/memory/continuous_kv_cache.cpp`

职责：

- 统一 cache backend 接口
- 提供 continuous / paged 两种实现

### 7.2 Kernel 层

新增：

- `src/kernels/paged_attention.cu`

调整：

- `include/kernels/launchers.h`

职责：

- 新增 decode-time paged attention launcher
- 保留 dense prefill attention 路径

### 7.3 Model / Runtime 层

修改：

- `include/model/decoder_layer.h`
- `src/model/decoder_layer.cpp`
- `include/model/qwen_model.h`
- `src/model/qwen_model.cpp`
- `include/runtime/model_runner.h`
- `src/runtime/model_runner.cpp`

职责：

- 将 cache 依赖从具体 continuous 实现，升级为抽象 backend
- prefill 写 paged cache
- decode 走 paged attention

## 8. 测试策略

第二阶段继续沿用第一阶段的“先对齐再谈优化”策略。

测试分三层：

### 8.1 Memory 单测

验证：

- block 分配/释放
- block table 映射
- block 边界追加写入
- reset 后资源回收

### 8.2 Kernel / Runtime 单测

验证：

- paged attention 对 block table 的读取顺序正确
- block boundary 不影响输出
- paged backend 与 continuous backend 在小规模样例上结果一致

### 8.3 Python 集成测试

新增重点：

- prompt 长度跨 block 边界
- decode 至少覆盖多个 block
- 与 HuggingFace reference 的逐步 `argmax token` 对齐

## 9. 阶段完成标准

第二阶段完成时，应满足：

1. 运行时默认可切到 `PagedKVCache`
2. decode 路径走 `PagedAttention`
3. 第一阶段全部测试继续通过
4. 新增 block-boundary / paged-cache / paged-attention 测试全部通过
5. 逐步 `argmax token` 结果仍与 HuggingFace reference 对齐

## 10. 与第三阶段的衔接

第二阶段完成后，就具备了第三阶段真正需要的两个关键底座：

- 可复用的分页缓存结构
- 能消费 block table 的 decode attention 路径

这时再继续做：

- `Continuous Batching`
- `Chunked Prefill`
- `Scheduler / BatchMetadata`

会自然很多，也更接近你项目描述里的高性能演进路线。
