# Qwen2.5-0.5B 第二阶段结果记录模板

> 日期：2026-04-23
> 范围：`mytrue_vllm/`
> 主题：`Paged KV-Cache + Decode Paged Attention`

## 1. 阶段目标

- 本阶段目标：
- 本阶段不包含：

## 2. 实现范围

### 2.1 核心能力

- `KVCacheBackend` 抽象：
- `PagedKVCache`：
- `Decode-time Paged Attention`：
- 默认后端切换：

### 2.2 保留的回归路径

- `ContinuousKVCache`：
- dense prefill：
- continuous fallback：

## 3. 关键设计决策

- 固定 `block_tokens = 16`
- 单请求 correctness-first
- prefill 保持 dense attention
- decode 切换为 paged attention

## 4. 关键文件

### 新增文件

- 

### 修改文件

- 

## 5. 验证命令

### 5.1 构建

```powershell
uv tool run --from cmake cmake --build mytrue_vllm/build --config Release
```

结果：

- 

### 5.2 C++ 测试

```powershell
uv tool run --from cmake ctest --test-dir mytrue_vllm/build -V -C Release
```

结果：

- 

### 5.3 Python 测试

```powershell
uv run --no-project pytest mytrue_vllm/tests/python -v
```

结果：

- 

## 6. 对齐结果

### 6.1 paged decode 对齐

- 使用 prompt：
- `max_new_tokens=2`：
- `max_new_tokens=4`：

### 6.2 默认 paged 后端回归

- 默认路径：
- continuous fallback：

## 7. block boundary 观察

- prompt token 长度：
- prefill 后 logical block 数：
- decode 追加后的 logical block 数：
- 观察结论：

## 8. 性能观察

- 当前重点仍是 correctness-first / architecture-first
- 已观察到的现象：
- 尚未系统量化的部分：

## 9. 已知限制

- 单请求执行
- 未引入 continuous batching
- 未引入 chunked prefill
- 未引入 scheduler / batch metadata

## 10. 下一阶段建议

- 先做：
- 再做：
- 风险点：
