# Phase 5C 设计说明：Decode-Only Internal Stream-Aware

> 日期：2026-04-25  
> 范围：`mytrue_vllm/`  
> 主题：在不改外部语义、不扩展到 prefill 的前提下，把 decode-only 路径演进为内部真正具备 `stream-aware` 语义的执行链

## 1. 背景

截至 Phase 5B，项目已经完成了两件关键演进：

- `ExecutionMetadataArena` 可以把 decode metadata 批量 stage 到 device
- `GPUWorker` 的 decode 路径已经切换为以 staged device metadata 为 source of truth

但当前 decode 执行链仍然停留在一个“半成品多流结构”：

- [gpu_worker.cpp](E:/VLLM_program/vllm/vllm-main/mytrue_vllm/src/runtime/gpu_worker.cpp) 中已经存在 `metadata_stream_`、`compute_stream_` 与 `metadata_ready_event_`
- `GPUWorker` 已经会让 `compute_stream_` 等待 metadata-ready event
- 但在真正进入 decode 执行前，仍然使用 `cudaStreamSynchronize(metadata_stream_)` 做粗粒度硬同步
- `ModelRunner`、`QwenModel`、`DecoderLayer` 内部 decode 链路还没有显式接收或传递 `cudaStream_t`
- decode 中真正依赖 CUDA stream 的子路径主要集中在：
  - `cudaMemcpy` / `cudaMemcpyAsync`
  - `GemmRunner` 内的 cuBLAS GEMM

与此同时，当前代码里仍有一批明确的 host-only 路径：

- [embedding.cu](E:/VLLM_program/vllm/vllm-main/mytrue_vllm/src/kernels/embedding.cu)
- [rmsnorm.cu](E:/VLLM_program/vllm/vllm-main/mytrue_vllm/src/kernels/rmsnorm.cu)
- [rope.cu](E:/VLLM_program/vllm/vllm-main/mytrue_vllm/src/kernels/rope.cu)
- [paged_attention.cu](E:/VLLM_program/vllm/vllm-main/mytrue_vllm/src/kernels/paged_attention.cu)
- [paged_kv_cache.cpp](E:/VLLM_program/vllm/vllm-main/mytrue_vllm/src/memory/paged_kv_cache.cpp) 中的 `WriteToken(...)`

因此，下一阶段最合理的目标不是“把整个 decode 直接变成 device-native 异步流水线”，而是先把当前已经出现的 `compute_stream_` 真正收口成 decode 内部 CUDA-backed 子执行链的所有者。

## 2. 本阶段目标

Phase 5C 的目标是：

1. 仅针对 `decode-only` 路径，把内部执行链演进为真正具备 `stream-aware` 语义
2. 保持 `LLMEngine` 对外语义不变，不引入新的外部 stream 参数
3. 让 decode 中所有 CUDA-backed copy 与 cuBLAS GEMM 显式归属 `compute_stream_`
4. 去掉当前 decode 前对 `metadata_stream_` 的粗粒度 `cudaStreamSynchronize(...)` 依赖
5. 保持 Phase 5B 已建立的 device-backed decode metadata source-of-truth 不退化

## 3. 本阶段明确不做的内容

Phase 5C 不包含以下范围：

- 不扩展到 prefill 路径
- 不修改 `LLMEngine` 的外部调用接口
- 不把 `paged_attention.cu` 改造成直接消费 device metadata pointer
- 不把 `embedding.cu`、`rmsnorm.cu`、`rope.cu` 从 CPU tensor 语义改成 device tensor 语义
- 不把 `PagedKVCache::WriteToken(...)` 改造成 device-side cache write path
- 不做 CUDA Graph
- 不做 token packing、fused multi-request kernel 或更大范围的 runtime ownership 重构

因此，本阶段成功的定义是：

- decode-only 的内部 CUDA-backed 子链路真正绑定 `compute_stream_`
- 不是把 decode 全链改造成纯 GPU/device-native

## 4. 方案比较

### 4.1 方案一：Leaf-First 显式下传 `compute_stream`

做法：

- 先让 `GemmRunner` 支持显式绑定 `cudaStream_t`
- 再把 decode 内部链路逐层下传 `compute_stream`
- `GPUWorker` 内部调用 stream-aware decode 版本，但外部接口保持不变

优点：

- 改动边界清晰
- 与当前项目阶段最匹配
- 适合 TDD 和分层回归
- 后续向 prefill 扩展时路径自然

缺点：

- 会引入一批内部重载或 helper
- 需要细致回归，防止“签名改了但默认流行为未真正消失”

### 4.2 方案二：内部引入统一 `DecodeExecutionContext`

做法：

- 新建内部上下文对象，封装 `compute_stream`、未来 decode scratch、trace 句柄等
- 从 `GPUWorker -> ModelRunner -> QwenModel -> DecoderLayer` 逐层传下去

优点：

- 长期结构更整齐
- 未来扩到 prefill、CUDA Graph、多流执行时更统一

缺点：

- 对当前阶段而言偏重
- 很容易把本阶段从“打通内部 stream 语义”膨胀成“设计通用执行上下文框架”

### 4.3 方案三：保留现有接口，只用隐式内部状态管理当前 stream

做法：

- `GPUWorker` 先设置内部状态
- 下游通过成员变量或隐式状态读取当前 stream

优点：

- 表面上改动最少

缺点：

- 隐式耦合重
- 很难测
- 长期维护成本最高

### 4.4 选型结论

本阶段采用方案一。

原因：

- 它最适合当前“decode-only、内部 stream-aware、不改外部语义”的约束
- 能真实解决当前 `compute_stream_` 仅停留在 readiness fence 层面的结构问题
- 又不会提前引入过重的抽象框架

## 5. 设计结论

### 5.1 本阶段对“stream-aware”的准确定义

Phase 5C 中，“decode-only internal stream-aware” 的含义定义为：

- `metadata_stream_` 继续负责 metadata staging
- `metadata_ready_event_` 继续作为 metadata-ready 边界
- `compute_stream_` 负责 decode 路径中所有 CUDA-backed copy 与 cuBLAS GEMM
- decode 内部链路显式向下传递 `compute_stream_`
- CPU-only 的 launchers 与 host-side KV write path 先保持不变

这意味着本阶段完成后，decode 仍然是“CPU + CUDA 混合路径”，但 CUDA-backed 子链路的流归属已经明确。

### 5.2 整体执行流

Phase 5C 之后，decode-only 推荐执行流如下：

1. `GPUWorker` 调用 `ExecutionMetadataArena::Stage(context, metadata_stream_)`
2. `metadata_stream_` 记录 `metadata_ready_event_`
3. `compute_stream_` 等待 `metadata_ready_event_`
4. `GPUWorker` 在 decode 路径中不再对 `metadata_stream_` 做整流式 `cudaStreamSynchronize(...)`
5. decode metadata materialization 改为内部 stream-aware 版本：
   - D2H 复制归属 `compute_stream_`
   - 只在 host 真正需要消费 materialized metadata 的边界上做最小同步
6. `GPUWorker` 调用 `ModelRunner` 的 decode-only internal stream-aware 重载
7. `ModelRunner -> QwenModel -> DecoderLayer` 逐层向下传递 `compute_stream_`
8. decode 中所有 CUDA-backed copy 与 cuBLAS GEMM 显式归属 `compute_stream_`
9. 现有 CPU-only launchers 与 host-side KV write 仍然按当前语义执行

## 6. 文件边界

### 6.1 推荐修改

- `mytrue_vllm/src/runtime/gpu_worker.cpp`
- `mytrue_vllm/include/runtime/model_runner.h`
- `mytrue_vllm/src/runtime/model_runner.cpp`
- `mytrue_vllm/include/model/qwen_model.h`
- `mytrue_vllm/src/model/qwen_model.cpp`
- `mytrue_vllm/include/model/decoder_layer.h`
- `mytrue_vllm/src/model/decoder_layer.cpp`
- `mytrue_vllm/include/runtime/gemm_runner.h`
- `mytrue_vllm/src/runtime/gemm_runner.cpp`
- `mytrue_vllm/tests/cpp/test_gpu_worker.cpp`
- `mytrue_vllm/tests/cpp/test_runtime_base.cpp` 或新增一个更聚焦的 runtime stream-aware 测试
- `mytrue_vllm/README.md`

### 6.2 明确不动

- `mytrue_vllm/src/engine/llm_engine.cpp`
- `mytrue_vllm/src/runtime/execution_metadata_arena.cpp`
- `mytrue_vllm/src/runtime/staged_decode_metadata.cpp`
- `mytrue_vllm/src/kernels/paged_attention.cu`
- `mytrue_vllm/src/kernels/embedding.cu`
- `mytrue_vllm/src/kernels/rmsnorm.cu`
- `mytrue_vllm/src/kernels/rope.cu`
- prefill 主路径

## 7. 核心模块设计

### 7.1 `GemmRunner`

`GemmRunner` 是本阶段最底层、最真实的 stream-aware 叶子节点。

推荐演进方式：

- 为 cuBLAS handle 增加显式 stream 绑定能力
- decode 路径中的 GEMM 调用在执行前绑定 `compute_stream_`
- 避免继续依赖默认流

推荐接口方向：

- 保留现有 `MatMulFp32(...)`
- 增加内部或重载形式的 stream-aware 版本，例如：
  - `SetStream(cudaStream_t stream)`
  - 或 `MatMulFp32(..., cudaStream_t stream)`

选型建议：

- 优先使用显式参数或显式 `SetStream(...)`，避免隐式内部状态漂移

### 7.2 `RunLinearHost` 与 decode 内部 copy 边界

当前 `RunLinearHost(...)` 中存在：

- H2D `cudaMemcpy`
- cuBLAS GEMM
- D2H `cudaMemcpy`

本阶段中它应当成为 decode-only stream-aware 的关键抓手。

推荐演进方式：

- 给 decode 路径专用的 `RunLinearHost` 增加 stream-aware 版本
- H2D / D2H 改成 `cudaMemcpyAsync(..., stream)`
- 在 CPU 真正需要读取结果前做最小同步

注意：

- prefill 路径先不强制切换
- 不建议一次性把所有 `RunLinearHost` 调用都改成统一 stream-aware

### 7.3 `ModelRunner`

`ModelRunner` 在本阶段的职责是：

- 保持外部 public 语义稳定
- 新增 decode-only internal stream-aware 重载

推荐方式：

- 保留现有 public `RunDecodeStep(...)`
- 新增内部 stream-aware 版本，供 `GPUWorker` decode 路径调用

这样可以保证：

- `LLMEngine` 和其它外部上层不受影响
- 改造集中在 decode-only 内部链路

### 7.4 `QwenModel`

`QwenModel` 的 decode 路径应增加 internal stream-aware 重载。

目标不是重构模型语义，而是把 stream 透传到 decode 中真正依赖 CUDA-backed copy 与 GEMM 的地方。

推荐方式：

- 保留现有 `ForwardDecodeArgmax(...)`
- 新增 decode-only internal stream-aware 版本
- prefill 保持不变

### 7.5 `DecoderLayer`

`DecoderLayer::ForwardDecodePaged(...)` 是 decode 路径里最合适的内部 stream-aware 收敛点。

本阶段目标：

- 让 decode 中用到的 `RunLinearHost` 与 `GemmRunner` 真正接收 `compute_stream_`
- 不改变 `LaunchPagedAttentionDecode(...)` 的现有 CPU tensor 语义
- 不改变 `PagedKVCache::WriteToken(...)` 的 host-side 写入语义

## 8. `GPUWorker` 的变更

`GPUWorker` 是本阶段最关键的边界收口点。

当前问题：

- `compute_stream_` 已存在
- 但 decode 前依然使用 `cudaStreamSynchronize(metadata_stream_)`
- 这会把 metadata staging 与 decode 执行之间的边界粗暴收平

Phase 5C 中推荐改造：

- 保留 `cudaEventRecord(metadata_ready_event_, metadata_stream_)`
- 保留 `cudaStreamWaitEvent(compute_stream_, metadata_ready_event_, 0)`
- 去掉 decode 路径前的 `cudaStreamSynchronize(metadata_stream_)`
- 改为让 decode metadata materialization 与后续 CUDA-backed decode 子执行统一站在 `compute_stream_` 一侧

这样 `GPUWorker` 的角色将从“有两个 stream，但真正执行边界不清晰”演进为：

- `metadata_stream_`：metadata staging ownership
- `compute_stream_`：decode CUDA-backed execution ownership

## 9. 测试策略

### 9.1 叶子层测试

先验证 `GemmRunner` 或 decode-only runtime helper 在显式 stream 下仍然工作正确。

目标：

- 防止“签名改了但默认流行为还在”
- 先锁住最底层 stream-aware 叶子节点

### 9.2 `GPUWorker` 黑盒回归

必须继续保留并补强 `GPUWorker` 黑盒测试，验证：

- decode-only correctness 不退化
- staged decode metadata source-of-truth 不退化
- internal stream-aware 改造后，decode 结果与 Phase 5B 保持一致

### 9.3 不把 stream-aware 测试写成白盒内部状态测试

本阶段测试应尽量避免：

- 直接依赖内部成员值是否被设置
- 仅检查“有 stream 参数”

更好的方向是：

- 检查 decode-only 的执行行为、边界同步和结果正确性
- 用小而真实的 runtime test 覆盖 stream-aware 叶子节点

## 10. 验收标准

Phase 5C 的验收标准如下：

1. `GPUWorker` decode 路径移除对 `metadata_stream_` 的粗粒度 `cudaStreamSynchronize(...)`
2. decode 内部链路显式把 `compute_stream_` 传递到 `ModelRunner / QwenModel / DecoderLayer / GemmRunner`
3. decode 中所有 CUDA-backed copy 与 cuBLAS GEMM 显式归属 `compute_stream_`
4. `LLMEngine` 对外接口不变
5. prefill 主路径不变
6. Phase 5B 的 C++/Python 回归不退化
7. README 明确记录：
   - 本阶段是 internal stream-aware
   - 不是 kernel device-native

## 11. 风险与缓解

### 风险 1：改出很多 `stream` 参数，但实际 CUDA 工作仍落在默认流

缓解：

- 从 `GemmRunner` 叶子层先做验证
- 优先验证 cuBLAS handle stream 绑定是否生效

### 风险 2：把 prefill 一起卷入

缓解：

- 只为 decode-only 新增内部重载
- prefill 不动

### 风险 3：误把 CPU-only 路径也纳入“本阶段必须 stream-aware”

缓解：

- 在设计与验收中明确：
  - `embedding/rmsnorm/rope/paged_attention/WriteToken` 的 device 语义不在本阶段

### 风险 4：把 `GPUWorker` 改成更难懂的隐式状态机

缓解：

- 坚持显式下传 `compute_stream_`
- 不采用隐式全局/成员状态传播 stream

## 12. 后续衔接

Phase 5C 完成后，后续更自然的承接顺序是：

1. 把 prefill 路径做成等价的 internal stream-aware
2. 再考虑把 `paged_attention` 演进为真正直接消费 device metadata
3. 再向 CUDA Graph、token packing、更多执行合并继续推进

因此，Phase 5C 的价值是：

- 先把 decode-only 的内部执行 ownership 做对
- 为后续更激进的 device-native/runtime-aware 演进打下清晰边界

## 13. 设计自检

### 13.1 Placeholder scan

- 本文档不包含 `TODO / TBD / implement later`
- 各目标、非目标、文件边界、验收标准均已明确写出

### 13.2 Internal consistency

- 目标限定为 decode-only internal stream-aware
- 非目标明确排除了 prefill、kernel device-native 与外部接口改造
- 文件边界、测试策略与验收标准与目标一致

### 13.3 Scope check

- 本阶段范围聚焦，可以被一份 implementation plan 覆盖
- 不需要继续拆成更小设计子阶段

### 13.4 Ambiguity check

- “stream-aware” 在本文中被明确限定为：
  - metadata staging 继续在 `metadata_stream_`
  - decode CUDA-backed copy 与 cuBLAS GEMM 归属 `compute_stream_`
  - 不是 decode 全链 device-native

