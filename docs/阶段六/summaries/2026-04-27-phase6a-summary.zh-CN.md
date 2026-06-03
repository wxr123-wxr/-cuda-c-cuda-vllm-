# Qwen2.5-0.5B 第六阶段 A 成果记录

> 日期：2026-04-27
> 范围：`mytrue_vllm/`
> 主题：`Paged Full Prefill Internal Stream Aware`

## 1. 已完成能力

- `ModelRunner` 新增自持有 `compute_stream_`，full prefill 默认走内部 CUDA stream 执行。
- paged full prefill 路径已打通 `ModelRunner -> QwenModel -> DecoderLayer::ForwardPrefillPaged(...)` 的 stream-aware 调用链。
- `DecoderLayer::ForwardPrefillPaged(...)` 已支持显式 `cudaStream_t` 重载，并仅将 stream 透传到 `RunLinearHost(...) + GEMM` 相关计算路径。
- full prefill 仍保持“整段 prompt 一次性 paged prefill”的语义，没有退化回 token-step decode 复用实现。
- continuous backend 的最终 LM head 路径保持原有 null-stream 行为，避免无边界扩大 stream 改动范围。
- 清理了 `ForwardPrefillChunkPaged(...)` 的悬空头文件声明，移除遗留接口噪声。

## 2. 本阶段新增验证

- 新增 C++ 回归测试：`tests/cpp/test_model_runner_full_prefill_stream.cpp`
- 新增 Python 集成回归：`tests/python/test_full_prefill_matches_chunked_prefill.py`

其中 C++ 回归覆盖：

- 显式 null-stream baseline
- 默认内部 owned-stream full prefill
- 显式 external-stream full prefill
- prefill 后 `PredictAppendTokenSlot(...)` 驱动的单步 decode metadata 衔接一致性

其中 Python 集成回归覆盖：

- full prefill 与 chunked prefill 在 paged backend 下的结果一致性

## 3. 关键验证命令

```powershell
uv tool run --from cmake cmake --build mytrue_vllm/build --config Release
uv tool run --from cmake ctest --test-dir mytrue_vllm/build -C Release -V

$env:UV_OFFLINE='1'
$env:MYTRUE_VLLM_HF_REFERENCE_DEVICE='cpu'
uv run --python 3.12 --no-project --with pytest pytest mytrue_vllm/tests/python/test_default_paged_backend.py -v -m integration
uv run --python 3.12 --no-project --with pytest pytest mytrue_vllm/tests/python/test_chunked_prefill_integration.py -v -m integration
uv run --python 3.12 --no-project --with pytest pytest mytrue_vllm/tests/python/test_paged_decode_step.py -v -m integration
uv run --python 3.12 --no-project --with pytest pytest mytrue_vllm/tests/python/test_full_prefill_matches_chunked_prefill.py -v -m integration
```

## 4. 验证结果

- C++ 构建：通过
- C++ 测试：`21 / 21` 通过
- Python 集成测试：`5 / 5` 通过

## 5. 本阶段明确未做的内容

- 未修改 `GPUWorker`
- 未重写 kernel launcher 接口
- 未把 full prefill 改成 device-native metadata 管线
- 未改动 `PagedKVCache::WriteToken(...)`
- 未把 full prefill 扩展成多请求 continuous batching 入口

## 6. 建议的下一步

- Phase 6B：把 full prefill 的 host-side metadata / 控制流进一步 device 化，继续压缩 CPU 参与度。
- Phase 6C：在不破坏当前回归面的前提下，把 full prefill 正式接入更完整的多请求调度路径。
