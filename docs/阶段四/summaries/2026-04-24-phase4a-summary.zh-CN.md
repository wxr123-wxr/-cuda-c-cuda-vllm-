# Qwen2.5-0.5B 第四阶段 A 子阶段成果记录

> 日期：2026-04-24
> 范围：`mytrue_vllm/`
> 主题：`BatchMetadata + AttentionMetadata`

## 1. 子阶段目标

第四阶段 A 的目标，是把第三阶段已经跑通的多请求调度语义，继续向模型执行层推进一层，补齐显式的控制面 metadata 抽象：

- 从 `Scheduler / LLMEngine` 侧抽离稳定的批次描述
- 为 decode attention 提供最小可消费 metadata 视图
- 让 iteration trace 能直接暴露本轮批次类型
- 为后续 metadata batching、token packing 与 `GPUWorker` 预留接口形态

本子阶段仍然坚持 correctness-first，不追求最终吞吐优化，也不提前把异步 H2D 拷贝、slot reservation 和 fused kernel 混在一起。

## 2. 已完成实现

### 2.1 控制面 metadata 抽象

已新增并接入：

- `BatchKind`
  - 覆盖 `prefill-only / decode-only / mixed`
- `BatchMetadata`
  - 记录 decode request 的扁平 block table
  - 记录 prefill chunk 的 chunk 级元信息
- `DecodeAttentionMetadata`
  - 提供 decode attention 所需最小只读视图
- `OwnedDecodeAttentionMetadata`
  - 提供生命周期自管理的 host 侧 metadata 封装

对应文件：

- `include/runtime/batch_metadata.h`
- `include/runtime/attention_metadata.h`
- `src/runtime/batch_metadata.cpp`
- `tests/cpp/test_batch_metadata.cpp`

### 2.2 Decode 热路径的 metadata 消费方式

本轮进一步把 decode 路径对 block table 的依赖，从 `DecoderLayer` 内部临时拼装，前移成显式 metadata 消费：

- `LaunchPagedAttentionDecode(...)` 现在直接接收 `DecodeAttentionMetadata`
- `DecoderLayer::ForwardDecodePaged(...)` 不再自己组装 block table
- `QwenModel` 在 `AppendTokenSlot(...)` 之后构造 `OwnedDecodeAttentionMetadata`
- decode kernel launcher 使用统一 metadata 视图读取 `block_table / query_position / kv_seq_len`

这意味着 decode 热路径已经开始消费 `AttentionMetadata`，执行层与调度层之间的接口形态更清晰了。

### 2.3 Iteration Trace 可观测性

`LLMEngine` 的 iteration trace 已新增：

- `batch_kind`

配合第三阶段已有字段，现在批处理输出可以同时观察：

- 本轮是 `prefill-only / decode-only / mixed`
- 哪些请求在 decode
- 哪些请求在做 prefill chunk
- 哪些物理 block 在本轮被释放

## 3. 关键设计决策

### 3.1 为什么没有把 `BatchMetadata` 直接一路喂到执行层

当前实现刻意没有把 “`BatchMetadata -> execution`” 做成最终版直连，原因是：

- 现有 `BatchMetadata` 的构造时机早于真实 decode append
- 在 block boundary 场景下，如果 decode 本轮正好触发新 block 分配，预先拍平的 block table 可能变旧
- 如果此时强行把 `BatchMetadata` 直接作为执行输入，会把“正确性问题”和“接口抽象升级”耦合在一起

因此，本子阶段选择了更稳妥的中间形态：

- 保留 `BatchMetadata` 作为控制面抽象与 trace 数据源
- 在真正执行 decode 前，由 `QwenModel` 基于最新 sequence state 构造 `OwnedDecodeAttentionMetadata`

这样既完成了 metadata 抽象分层，也避免了 block 边界上的陈旧 metadata 风险。

### 3.2 延后到下一阶段的内容

本子阶段明确没有实现：

- `GPUWorker`
- 真正的异步 `cudaMemcpyAsync` metadata batching
- prefill slot reservation
- fused multi-request CUDA kernel
- token packing

## 4. 关键验证结果

以下命令已在当前环境中实际重新运行并通过。

### 4.1 构建

```powershell
uv tool run --from cmake cmake --build mytrue_vllm/build --config Release
```

结果：

- `qwen_infer` 与全部测试目标构建成功

### 4.2 C++ 测试

```powershell
uv tool run --from cmake ctest --test-dir mytrue_vllm/build -V -C Release
```

结果：

- `12 / 12` 通过

### 4.3 Python 测试

```powershell
uv run --python 3.12 --no-project --with pytest pytest mytrue_vllm/tests/python -v
```

结果：

- `14 / 14` 通过

### 4.4 对并发失败噪音的复核结论

此前出现过两项 Python 集成测试失败，但复核后确认那不是代码回归，而是 Windows 环境下并行加载多个 HuggingFace 参考模型时触发的系统资源问题：

- 典型报错为 `os error 1455`
- 将重负载集成测试改为串行运行后恢复通过

本次单独复核通过的重点测试包括：

- `test_continuous_batching_mixed_requests.py`
- `test_request_block_reuse_integration.py`

因此，当前可以确认本轮 metadata 重构没有破坏第三阶段的调度与分页块复用语义。

## 5. 本子阶段的实际产物

本轮新增或重点修改的文件包括：

- `include/runtime/batch_metadata.h`
- `include/runtime/attention_metadata.h`
- `include/kernels/launchers.h`
- `include/model/decoder_layer.h`
- `include/engine/llm_engine.h`
- `src/runtime/batch_metadata.cpp`
- `src/kernels/paged_attention.cu`
- `src/model/decoder_layer.cpp`
- `src/model/qwen_model.cpp`
- `src/engine/llm_engine.cpp`
- `src/main.cpp`
- `tests/cpp/test_batch_metadata.cpp`
- `tests/cpp/test_paged_attention.cpp`
- `tests/cpp/test_scheduler.cpp`
- `tests/python/test_paged_decode_step.py`
- `tests/python/test_paged_block_boundary_integration.py`
- `README.md`

## 6. 当前阶段边界

到第四阶段 A 收口时，项目状态可以概括为：

- 调度层已经具备显式 `BatchMetadata`
- decode 执行层已经消费 `DecodeAttentionMetadata`
- 运行时 trace 已能观测批次类型
- 第三阶段的多请求调度、chunked prefill、块释放复用语义仍保持稳定

但当前还没有做到：

- 用一次构造的 `BatchMetadata` 直接驱动最终 decode 执行
- 把 metadata 做成真正异步、批量、面向 device 的传输单元

## 7. 下一阶段建议

建议下一步进入 `Phase 4B`，重点推进：

1. `BatchMetadata -> execution` 真正打通
2. 引入 decode slot reservation / prediction，解决 block boundary 下 metadata 可能陈旧的问题
3. 在 trace / debug 输出中补充更丰富的 decode metadata 可观测性
4. 为未来的 metadata batching 和 `GPUWorker` 接口做更稳定的 host 侧封装

建议暂时仍不要把 token packing 与 fused multi-request kernel 提前并入，避免把 correctness 风险与性能优化风险叠加到同一轮里。
