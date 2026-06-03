# Qwen2.5-0.5B 第四阶段 B 成果记录

> 日期：2026-04-24
> 范围：`mytrue_vllm/`
> 主题：`Predicted Decode Metadata`

## 1. 已完成能力

- `PagedKVCache` 已支持只读单 token reservation / prediction。
- `PredictedDecodeBatchMetadata` 已能从 `BatchMetadata + PredictAppendTokenSlot(...)` 构造 iteration 级 decode metadata。
- paged decode 执行路径已支持直接消费 predicted `DecodeAttentionMetadata`。
- `LLMEngine` 的 batch iteration trace 已暴露 prediction vs actual 的 request 级对照。
- batch JSON 已新增 `decode_metadata_traces`、`predicted_block_table`、`actual_block_table`、`reservation_added_block` 与 `prediction_matches_actual`。

## 2. 关键验证命令

```powershell
uv tool run --from cmake cmake --build mytrue_vllm/build --config Release
uv tool run --from cmake ctest --test-dir mytrue_vllm/build -V -C Release
$env:UV_OFFLINE='1'
$env:MYTRUE_VLLM_HF_REFERENCE_DEVICE='cpu'
uv run --python 3.12 --no-project --with pytest pytest mytrue_vllm/tests/python -v
```

## 3. 关键验证结果

- 构建：成功
- C++ 测试：`13 / 13` 通过
- Python 测试：`15 / 15` 通过

补充说明：

- Python 全量回归是在 `UV_OFFLINE=1` 与 `MYTRUE_VLLM_HF_REFERENCE_DEVICE=cpu` 条件下完成的。
- 这样做是为了避开本机 Windows 环境下 `uv` 临时依赖拉取的网络波动，以及 HuggingFace 参考模型在 GPU 路径上的偶发加载崩溃。
- `qwen_infer` 本体仍按原始 CUDA 路径运行，CPU 强制只作用于 HuggingFace reference helper。

## 4. 重点回归面

- `test_predicted_decode_metadata`
- `test_batch_metadata`
- `test_predicted_decode_trace_integration.py`
- `test_paged_block_boundary_integration.py`
- `test_request_block_reuse_integration.py`
- `test_continuous_batching_mixed_requests.py`
