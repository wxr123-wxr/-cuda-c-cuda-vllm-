# Phase 6A 设计说明：Paged Full-Prefill Internal Stream-Aware

> 日期：2026-04-27  
> 范围：`mytrue_vllm/`  
> 主题：在保持现有外部调用语义不变的前提下，补齐 paged backend 下 `full prefill` 主链的 internal stream-aware 执行语义

## 1. 背景

截至 Phase 5D，项目已经完成了以下能力：

- `decode-only internal stream-aware`
- `paged chunked-prefill internal stream-aware`
- `GPUWorker` 侧 `metadata_stream_ -> metadata_ready_event_ -> compute_stream_` 的 staged metadata 执行边界
- `paged decode` 与 `chunked prefill` 在 mixed workload 下的主路径闭环

当前仍然没有补齐的是 `single-request paged full-prefill` 这条主链。

从真实代码结构看，这条链路并不经过 `GPUWorker`，而是主要由以下几层组成：

- [model_runner.cpp](E:/VLLM_program/vllm/vllm-main/mytrue_vllm/src/runtime/model_runner.cpp) 中的 `ModelRunner::RunPrefill(...)`
- [qwen_model.cpp](E:/VLLM_program/vllm/vllm-main/mytrue_vllm/src/model/qwen_model.cpp) 中的 `QwenModel::ForwardPrefillArgmax(...)`
- [decoder_layer.cpp](E:/VLLM_program/vllm/vllm-main/mytrue_vllm/src/model/decoder_layer.cpp) 中的 `DecoderLayer::ForwardPrefillPaged(...)`
- [llm_engine.cpp](E:/VLLM_program/vllm/vllm-main/mytrue_vllm/src/engine/llm_engine.cpp) 中 `Generate(...)` 对非 chunked prefill 的调用

这意味着下一阶段如果要继续沿着 “paged 架构逐步补齐 internal stream-aware 语义” 的路线推进，最自然的切入点不是继续改 batch path，而是把 `full prefill` 这条单请求主路径补齐。

## 2. 当前问题

当前 `paged full-prefill` 的行为存在以下问题：

1. `RunPrefill(...)` 没有 internal `compute_stream` 执行语义，默认整条 full-prefill 路径都走 `nullptr`
2. `QwenModel::ForwardPrefillArgmax(...)` 没有 paged full-prefill 的 stream-aware 重载
3. `DecoderLayer::ForwardPrefillPaged(...)` 没有 `compute_stream` 透传版本
4. full-prefill 内部的 `RunLinearHost(...) + GEMM` 子链路没有像 decode / chunked-prefill 一样显式归属到一条计算流
5. 项目中已经补好的 decode / chunked-prefill ownership 语义，还没有延伸到单请求 full-prefill 主链

更重要的是，这个问题不是简单 “补一个参数” 就能完成的。当前 full-prefill 使用的是 batched multi-token 路径，而不是像 chunked-prefill 那样逐 token 复用 decode 路线，所以它必须沿着 `ModelRunner -> QwenModel -> DecoderLayer::ForwardPrefillPaged(...)` 这一整条多 token 主链来补齐。

## 3. 本阶段目标

Phase 6A 的目标是：

1. 为 paged backend 下的 `full prefill` 主链补齐 internal stream-aware 语义
2. 保持现有外部接口与用户调用方式不变
3. 让 `full prefill` 内部 CUDA-backed `RunLinearHost + GEMM` 子链路显式归属到 `compute_stream`
4. 让 paged full-prefill 与 Phase 5C/5D 已有的 decode / chunked-prefill 在 ownership 语义上更一致
5. 不破坏 continuous backend、decode path、chunked-prefill path 的现有正确性

## 4. 本阶段明确不做的内容

Phase 6A 明确不包含以下范围：

- 不改 `GPUWorker` 的 batch 执行主路径
- 不引入新的 prefill metadata staging 机制
- 不做 `token packing`
- 不做 `CUDA Graph`
- 不做 `fused multi-request kernel`
- 不把 `ContinuousKVCache` 的 full-prefill 路径一起改成 internal stream-aware
- 不把 `embedding.cu`、`rmsnorm.cu`、`rope.cu`、`dense_attention.cu` 改成 device-native stream-aware 算子
- 不改 `PagedKVCache::WriteToken(...)` 为 device-side write path

因此，本阶段成功的定义不是 “full-prefill 已经完全 device-native”，而是：

- paged full-prefill 主链已经具备 internal stream-aware 语义
- 其内部 CUDA-backed GEMM/linear 子链路已经挂到显式的 `compute_stream`
- 项目整体结构为下一个性能阶段打好了边界

## 5. 关键现实约束

这一阶段必须正视当前工程里的一个现实约束：

- [launchers.h](E:/VLLM_program/vllm/vllm-main/mytrue_vllm/include/kernels/launchers.h) 中的 `LaunchEmbeddingGather(...)`
- `LaunchRmsNorm(...)`
- `LaunchRoPE(...)`
- `LaunchDenseAttentionPrefill(...)`

目前都没有 `stream` 参数，而且其实现仍然是 CPU tensor 语义。

因此，Phase 6A 里 “internal stream-aware” 的准确定义必须是：

- 扩大 `compute_stream` 对 CUDA-backed `RunLinearHost + GEMM` 子链路的覆盖
- 把 paged full-prefill 的执行 ownership 与已有 decode / chunked-prefill 语义对齐
- 为未来真正的算子级 stream 化与 device-native prefill 铺路

而不是夸大为：

- embedding、norm、rope、dense attention 已经全部成为 stream-native CUDA kernel

这两者必须在文档和实现里明确区分。

## 6. 方案比较

### 6.1 方案一：补齐 paged full-prefill 主链的 internal stream-aware 语义

做法：

- 给 `ModelRunner::RunPrefill(...)` 增加 internal stream-aware 重载
- 给 `QwenModel::ForwardPrefillArgmax(...)` 增加 paged full-prefill stream-aware 重载
- 给 `DecoderLayer::ForwardPrefillPaged(...)` 增加 `compute_stream` 透传版本
- 让 full-prefill 内部 `q/k/v/o/gate/up/down` 等 `RunLinearHost(...)` 调用显式走 `compute_stream`

优点：

- 范围收敛，和当前阶段成熟度匹配
- 直接命中目前尚未闭环的真实主路径
- 不需要重写 full-prefill 数学语义
- 不会把 batch path、token packing、算子级 device-native 改造一次性拉进来

缺点：

- 这一阶段的收益更偏结构补齐，而不是立即放大吞吐
- 由于 launcher 层仍是 CPU tensor 语义，stream-aware 覆盖仍然是部分覆盖

### 6.2 方案二：直接把 full-prefill 改写成逐 token 复用 decode 路径

做法：

- 让 non-chunked full-prefill 直接退化为一整段 chunked-prefill 风格的 token-step 执行
- 复用现有 `ForwardDecodeArgmax(..., compute_stream, ...)`

优点：

- 代码改动表面上更少
- 可以快速复用 Phase 5D 已有链路

缺点：

- 会弱化项目中原本存在的 batched full-prefill 主链
- 不利于后续继续演进真正的 multi-token prefill
- 本质上是在绕开 full-prefill 主链，而不是补齐它

### 6.3 方案三：同时推进 full-prefill stream-aware 与算子级 stream 化

做法：

- 除了上层接口透传，还同时改 `embedding/rmsnorm/rope/dense attention` 接口
- 在 launcher 层引入 stream 参数并改算子语义

优点：

- 长期看最完整
- 更接近真正的 device-native prefill

缺点：

- 阶段范围过大
- 风险明显高于当前项目成熟度
- 很容易把本阶段从 “补齐 full-prefill 主链” 膨胀成一次大型重构

### 6.4 选型结论

本阶段采用方案一。

原因：

- 它精确命中当前未完成的 paged full-prefill 主链
- 改动边界清晰
- 不会破坏后续 token packing / CUDA Graph / fused kernel 的展开顺序
- 最符合 correctness-first 的当前工程路线

## 7. 设计结论

### 7.1 `ModelRunner` 设计

`ModelRunner` 在本阶段负责：

- 保持 public `RunPrefill(prompt_token_ids, sequence_id)` 接口不变
- 新增 internal `RunPrefill(prompt_token_ids, cudaStream_t compute_stream, sequence_id)` 重载
- 为 single-request paged full-prefill 提供稳定的 internal `compute_stream` 生命周期

推荐做法：

- 在 `ModelRunner` 内部新增专用 `compute_stream_`
- 在 `Prepare(...)` 或构造/析构边界中管理该 stream 生命周期
- 现有外部调用继续走无 stream 版本
- 无 stream 版本内部再委派到 stream-aware 版本

这样可以保证：

- [llm_engine.cpp](E:/VLLM_program/vllm/vllm-main/mytrue_vllm/src/engine/llm_engine.cpp) 不需要改变外部调用方式
- internal stream-aware 语义可以进入 single-request full-prefill 主链

### 7.2 `QwenModel` 设计

`QwenModel` 在本阶段不重写 full-prefill 数学语义，而是保留现有 batched full-prefill 结构。

也就是说：

- `ForwardPrefillArgmax(...)` 仍然保留当前的 multi-token batched prefill 语义
- 在 paged 分支中新增可接收 `compute_stream` 的重载
- continuous backend 仍然保持原有行为，不强行一起改

这样做的目的不是偷懒，而是保证：

- `full prefill` 仍然是一条独立的 batched 路径
- 后续如果要继续优化 full-prefill，本阶段的结构不会成为阻碍

### 7.3 `DecoderLayer::ForwardPrefillPaged(...)` 设计

本阶段会为 `DecoderLayer::ForwardPrefillPaged(...)` 增加 `compute_stream` 版本。

其职责是：

- 保留现有输入输出语义
- 保留当前 paged KV 写入逻辑
- 仅把 `RunLinearHost(...)` 驱动的 CUDA-backed GEMM/linear 子链路切到显式 `compute_stream`

预期透传的地方包括：

- `q_proj`
- `k_proj`
- `v_proj`
- `o_proj`
- `gate_proj`
- `up_proj`
- `down_proj`

明确不在本阶段改变的地方：

- `LaunchRmsNorm(...)`
- `LaunchRoPE(...)`
- `LaunchDenseAttentionPrefill(...)`
- `kv_cache.WriteToken(...)`

### 7.4 `LLMEngine` 设计

[llm_engine.cpp](E:/VLLM_program/vllm/vllm-main/mytrue_vllm/src/engine/llm_engine.cpp) 中单请求非 chunked prefill 的外部调用语义保持不变。

也就是说：

- `Generate(...)` 在 `use_chunked_prefill == false` 时，仍然调用 `model_runner_->RunPrefill(...)`
- 只是 `RunPrefill(...)` 内部不再始终走 `nullptr`
- 对调用者而言，接口、参数和结果格式不发生变化

## 8. 文件边界

### 8.1 预计修改

- `mytrue_vllm/include/runtime/model_runner.h`
- `mytrue_vllm/src/runtime/model_runner.cpp`
- `mytrue_vllm/include/model/qwen_model.h`
- `mytrue_vllm/src/model/qwen_model.cpp`
- `mytrue_vllm/include/model/decoder_layer.h`
- `mytrue_vllm/src/model/decoder_layer.cpp`
- `mytrue_vllm/src/engine/llm_engine.cpp`
- `mytrue_vllm/CMakeLists.txt`
- `mytrue_vllm/README.md`

### 8.2 预计新增

- 至少一个 C++ 聚焦测试文件，验证 paged full-prefill stream-aware 路径
- 必要时补一个 Python 集成测试，覆盖单请求 paged full-prefill 默认行为

### 8.3 明确不动

- `mytrue_vllm/src/runtime/gpu_worker.cpp`
- `mytrue_vllm/src/runtime/execution_metadata_arena.cpp`
- `mytrue_vllm/src/runtime/staged_decode_metadata.cpp`
- `mytrue_vllm/src/runtime/staged_prefill_metadata.cpp`
- `mytrue_vllm/src/memory/paged_kv_cache.cpp`
- `mytrue_vllm/src/kernels/embedding.cu`
- `mytrue_vllm/src/kernels/rmsnorm.cu`
- `mytrue_vllm/src/kernels/rope.cu`
- `mytrue_vllm/src/kernels/dense_attention.cu`
- `mytrue_vllm/src/kernels/paged_attention.cu`

## 9. 测试策略

### 9.1 C++ 聚焦测试

本阶段至少补以下验证：

1. paged backend 下 `RunPrefill(...)` 的 stream-aware 路径仍然返回正确的 argmax token
2. full-prefill 完成后，后续 decode 仍然能够正常承接
3. sequence 长度和 logical block 数在 full-prefill 后保持正确
4. paged full-prefill 不会破坏已有 chunked-prefill 与 decode 的状态语义

### 9.2 Python 集成测试

本阶段建议补以下集成验证：

1. 单请求 paged backend、不开 chunk 时的 `Generate(...)` 仍然行为正确
2. full-prefill 路径与 chunked-prefill 路径在相同 prompt 上保持一致的 next-token 行为
3. 默认 README 命令与已有 paged 集成测试不回退

### 9.3 验收标准

Phase 6A 完成的验收标准是：

- paged full-prefill 主链已补齐 internal stream-aware 语义
- CUDA-backed GEMM/linear 子链路已显式归属 `compute_stream`
- 现有 C++ / Python 正确性基线不回退
- 文档明确说明：这仍不是 full device-native prefill

## 10. 后续衔接

Phase 6A 完成后，项目会进入一个更稳定的状态：

- single-request full-prefill
- chunked-prefill
- decode

这三条 paged 主路径在 execution ownership 上会更接近统一。

这样下一阶段再进入以下方向时，风险会更低：

- `token packing`
- 更强的 batch metadata 合并/异步提交
- `CUDA Graph`
- fused multi-request kernel
- 更激进的性能压榨与 Nsight 驱动优化

因此，Phase 6A 的价值不是直接冲击最终吞吐数字，而是为真正的性能阶段补齐结构前提。
