# mytrue_vllm 最小使用手册

这份手册只覆盖当前项目最常用、最稳定的使用路径：

- 加载本地 Qwen 模型
- 做一次单请求推理
- 把生成出的 token id 反解码成文本
- 做一次多请求 batch 推理
- 跑项目自带的本地验证/指标脚本

当前工程更像一个“研究型推理 runtime”，而不是现成的聊天服务。它已经能做真实推理，但主入口是 `qwen_infer.exe + JSON 输入 + 辅助脚本`。

## 1. 当前推荐模型

优先顺序建议如下：

- 首次跑通链路：`Qwen2.5-0.5B-Instruct`
- 做更接近项目描述的本地实验：`Qwen2.5-1.5B-Instruct`

当前本机已存在的模型目录：

- `E:\VLLM_program\vllm\vllm-main\mytrue_vllm\models\Qwen2.5-0.5B-Instruct`
- `E:\VLLM_program\vllm\vllm-main\mytrue_vllm\models\Qwen2.5-1.5B-Instruct`

## 2. 关键入口

主程序：

- `E:\VLLM_program\vllm\vllm-main\mytrue_vllm\build\Release\qwen_infer.exe`

常用辅助脚本：

- 分词：`mytrue_vllm/scripts/tokenize_qwen.py`
- HuggingFace 参考对比：`mytrue_vllm/scripts/hf_reference_generate.py`
- next-token 对比：`mytrue_vllm/scripts/compare_next_token.py`
- 本地验证套件：`mytrue_vllm/scripts/run_local_validation.ps1`
- 指标套件：`mytrue_vllm/scripts/run_resume_metrics.ps1`

## 3. 单请求推理

### 3.1 从文本 prompt 生成 `token_ids`

```powershell
$model = "E:\VLLM_program\vllm\vllm-main\mytrue_vllm\models\Qwen2.5-0.5B-Instruct"

uv run --no-project --with transformers python mytrue_vllm/scripts/tokenize_qwen.py `
  --model-dir $model `
  --prompt-file mytrue_vllm/tests/fixtures/prompts/hello_cuda.txt `
  --output-json mytrue_vllm/tmp_tokens.json
```

输出文件 `mytrue_vllm/tmp_tokens.json` 中会包含：

- `prompt`
- `token_ids`
- `num_prompt_tokens`

### 3.2 调用 runtime 做推理

```powershell
mytrue_vllm/build/Release/qwen_infer.exe `
  --model-dir $model `
  --tokens-json mytrue_vllm/tmp_tokens.json `
  --max-new-tokens 16 `
  --dump-steps-json mytrue_vllm/tmp_actual.json
```

这里需要注意：

- `qwen_infer.exe` 不直接吃自然语言文本
- 它吃的是 `tokens-json`
- 默认结果写到 `--dump-steps-json` 指定的文件

### 3.3 输出里能看到什么

单请求输出 JSON 里最关键的是：

- `generated_token_ids`
- `steps`

其中每个 step 会记录：

- `mode`
- `argmax_token_id`
- `processed_tokens`
- `kv_cache_seq_len`
- `kv_cache_logical_block_count`
- `attention_backend`

这意味着当前主生成路径本质上是 `greedy/argmax` 推理。

### 3.4 把生成的 token id 反解码成文本

项目当前没有单独的“文本反解码脚本”，最简单的方式是直接跑一段内联 Python：

```powershell
@'
import json
from transformers import AutoTokenizer

model_dir = r"E:\VLLM_program\vllm\vllm-main\mytrue_vllm\models\Qwen2.5-0.5B-Instruct"
result_json = r"E:\VLLM_program\vllm\vllm-main\mytrue_vllm\tmp_actual.json"

tok = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)
payload = json.load(open(result_json, "r", encoding="utf-8"))
print("generated_token_ids =", payload["generated_token_ids"])
print("decoded_text =")
print(tok.decode(payload["generated_token_ids"], skip_special_tokens=False))
'@ | uv run --no-project --with transformers python -
```

如果你后面经常需要这一步，可以再把它单独封装成脚本。

## 4. 多请求 batch 推理

### 4.1 最省事的现成输入

项目里已经有一份可直接使用的 batch 输入：

- 原始请求：`mytrue_vllm/tests/fixtures/requests/mixed_short_long.json`
- 归一化后请求：`mytrue_vllm/tests/fixtures/requests/normalized_requests.json`

对于日常运行，建议直接先用已经物化好的 `normalized_requests.json`。

### 4.2 执行 batch 推理

```powershell
$model = "E:\VLLM_program\vllm\vllm-main\mytrue_vllm\models\Qwen2.5-0.5B-Instruct"

mytrue_vllm/build/Release/qwen_infer.exe `
  --model-dir $model `
  --requests-json mytrue_vllm/tests/fixtures/requests/normalized_requests.json `
  --kv-cache-backend paged `
  --max-running-requests 2 `
  --max-batch-tokens 16 `
  --prefill-chunk-tokens 8 `
  --packed-prefill-execution-mode cuda `
  --packed-prefill-cuda-kernel-mode auto `
  --dump-steps-json mytrue_vllm/tmp_batch.json
```

### 4.3 batch 输出里重点看什么

多请求输出 JSON 的重点字段有三层：

每个 request：

- `generated_token_ids`
- `steps`
- `validation.ttft_us`
- `validation.tpot_us`

每个 iteration：

- `batch_kind`
- `decode_request_ids`
- `prefill_chunks`
- `packed_prefill_execution_backend`
- `decode_cuda_graph_used`
- `prefill_cuda_graph_used`
- `packed_prefill_cuda_graph_used`

全局汇总：

- `validation_summary.batch_duration_us`
- `validation_summary.peak_active_physical_block_count`
- `validation_summary.peak_live_token_count`
- `validation_summary.peak_slack_token_count`
- `validation_summary.runtime_block_allocation_count`

## 5. 常用运行模式

### 5.1 连续内存回归后端

只建议用于对比，不建议作为主运行模式：

```powershell
mytrue_vllm/build/Release/qwen_infer.exe `
  --model-dir $model `
  --tokens-json mytrue_vllm/tmp_tokens.json `
  --max-new-tokens 16 `
  --kv-cache-backend continuous `
  --dump-steps-json mytrue_vllm/tmp_actual_continuous.json
```

### 5.2 观察 chunked prefill

```powershell
mytrue_vllm/build/Release/qwen_infer.exe `
  --model-dir $model `
  --tokens-json mytrue_vllm/tmp_tokens.json `
  --max-new-tokens 16 `
  --prefill-chunk-tokens 8 `
  --dump-steps-json mytrue_vllm/tmp_chunked.json
```

### 5.3 观察 decode/prefill CUDA graph

```powershell
mytrue_vllm/build/Release/qwen_infer.exe `
  --model-dir mytrue_vllm/tests/fixtures/toy_qwen `
  --requests-json mytrue_vllm/tests/fixtures/requests/normalized_requests.json `
  --kv-cache-backend paged `
  --max-running-requests 2 `
  --max-batch-tokens 16 `
  --prefill-chunk-tokens 8 `
  --decode-cuda-graph-mode auto `
  --prefill-cuda-graph-mode auto `
  --packed-prefill-cuda-graph-mode auto `
  --dump-steps-json mytrue_vllm/tmp_graph.json
```

## 6. 跑项目自带验证

### 6.1 本地验证套件

适合快速确认当前机器上的本地能力边界：

```powershell
powershell -ExecutionPolicy Bypass -File mytrue_vllm/scripts/run_local_validation.ps1 `
  -ModelDir E:\VLLM_program\vllm\vllm-main\mytrue_vllm\models\Qwen2.5-0.5B-Instruct `
  -SkipNsys
```

输出目录位于：

- `mytrue_vllm/reports/local_validation/<timestamp>/`

主要产物：

- `summary.json`
- `summary.md`
- `memory_samples.json`

### 6.2 指标套件

适合做更接近简历描述的本地指标实验：

```powershell
powershell -ExecutionPolicy Bypass -File mytrue_vllm/scripts/run_resume_metrics.ps1 `
  -ModelDir E:\VLLM_program\vllm\vllm-main\mytrue_vllm\models\Qwen2.5-1.5B-Instruct `
  -SkipNsys
```

输出目录位于：

- `mytrue_vllm/reports/resume_metrics/<timestamp>/`

主要产物：

- `summary.json`
- `summary.md`
- `stability_sweep.json`
- `paged_vs_continuous.json`
- `continuous_vs_static.json`
- `packed_prefill_modes.json`

## 7. 最常见的三个注意点

### 7.1 `qwen_infer` 的输入不是文本

单请求要传 `--tokens-json`，多请求要传 `--requests-json`，而且 batch 场景里最好先用已经归一化好的 `token_ids` 请求。

### 7.2 结果默认是 JSON，不是直接打印文本

当前项目重点是 runtime 正确性、调度与性能轨迹，不是交互式聊天外壳，所以你需要额外做一次 token 反解码。

### 7.3 日常推荐先跑 `0.5B`，实验再切 `1.5B`

`0.5B` 更适合快速验证链路；`1.5B` 更适合做本地指标、resume metrics 和更接近项目描述的实验。

## 8. 建议的日常使用顺序

如果你只是想快速进入“会用这个项目”的状态，推荐按这个顺序：

1. 用 `Qwen2.5-0.5B-Instruct` 跑一次单请求推理
2. 把 `generated_token_ids` 反解码成文本，确认输出链路完整
3. 跑一次 `normalized_requests.json` 的 batch 推理
4. 打开 `tmp_batch.json` 看 `iterations` 和 `validation_summary`
5. 最后再跑 `run_local_validation.ps1`

这样你就同时掌握了：

- 正确性入口
- runtime 入口
- batch 调度入口
- 本地验证入口
