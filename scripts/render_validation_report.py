from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def build_resume_mapping(summary: dict[str, Any]) -> dict[str, list[str]]:
    environment = summary.get("environment", {})
    workloads = summary.get("workloads", {})
    memory_summary = summary.get("memory", {}).get("summary", {})

    gpu_name = environment.get("gpu_name", "本机 GPU")
    model_name = workloads.get("model", "Qwen2.5-0.5B-Instruct")
    tokens_per_s = workloads.get("tokens_per_s", "N/A")
    ttft_ms = workloads.get("ttft_ms", "N/A")
    tpot_ms = workloads.get("tpot_ms", "N/A")
    peak_memory_mb = memory_summary.get("peak_memory_mb", "N/A")

    return {
        "verified_locally": [
            f"{model_name} 在 {gpu_name} 上的本地 tokens/s、TTFT、TPOT 与峰值显存可直接验证，当前摘要记录为 {tokens_per_s} tokens/s、TTFT {ttft_ms} ms、TPOT {tpot_ms} ms、峰值显存 {peak_memory_mb} MB。",
            "Paged KV-Cache、Continuous Batching、Chunked Prefill、Packed-Prefill、CUDA Graph 已形成可本地执行证据。",
        ],
        "adjusted_wording": [
            "分页 KV 的结论应改写为本机观察到的块利用率改善与运行期调度行为，而不是跨设备泛化表述。",
            "graph capture/replay 与 metadata batching 降低部分控制流开销，应明确写成本机验证结论。",
        ],
        "not_verifiable_as_written": [
            "A100 80G 吞吐结果不能按原句由本机直接认领。",
            "Llama-2-7B 的特定单算子时延或带宽数字不能按原句认领。",
            "47GB 连续显存池不能按原句认领。",
        ],
    }


def build_summary_payload(
    *,
    environment: dict[str, Any],
    workloads: dict[str, Any],
    memory: dict[str, Any],
    nsys: dict[str, Any],
) -> dict[str, Any]:
    summary = {
        "environment": environment,
        "workloads": workloads,
        "memory": memory,
        "nsys": nsys,
    }
    summary["resume_mapping"] = build_resume_mapping(summary)
    return summary


def render_summary_markdown(summary: dict[str, Any]) -> str:
    environment = summary.get("environment", {})
    workloads = summary.get("workloads", {})
    memory_summary = summary.get("memory", {}).get("summary", {})
    resume_mapping = summary.get("resume_mapping", {})

    sections = [
        "# 本地验证摘要",
        "",
        "## 环境摘要",
        f"- GPU: {environment.get('gpu_name', 'unknown')}",
        f"- 模型: {workloads.get('model', 'unknown')}",
        "",
        "## 核心结果",
        f"- tokens/s: {workloads.get('tokens_per_s', 'N/A')}",
        f"- TTFT(ms): {workloads.get('ttft_ms', 'N/A')}",
        f"- TPOT(ms): {workloads.get('tpot_ms', 'N/A')}",
        f"- 峰值显存(MB): {memory_summary.get('peak_memory_mb', 'N/A')}",
        "",
        "## 项目表述映射建议",
        "### verified_locally",
        *[f"- {item}" for item in resume_mapping.get("verified_locally", [])],
        "### adjusted_wording",
        *[f"- {item}" for item in resume_mapping.get("adjusted_wording", [])],
        "### not_verifiable_as_written",
        *[f"- {item}" for item in resume_mapping.get("not_verifiable_as_written", [])],
        "",
    ]
    return "\n".join(sections)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--environment-json", required=True)
    parser.add_argument("--workloads-json", required=True)
    parser.add_argument("--memory-json", required=True)
    parser.add_argument("--nsys-json", required=True)
    parser.add_argument("--summary-json", required=True)
    parser.add_argument("--summary-md", required=True)
    args = parser.parse_args()

    summary = build_summary_payload(
        environment=_read_json(Path(args.environment_json)),
        workloads=_read_json(Path(args.workloads_json)),
        memory=_read_json(Path(args.memory_json)),
        nsys=_read_json(Path(args.nsys_json)),
    )
    _write_json(Path(args.summary_json), summary)
    Path(args.summary_md).write_text(
        render_summary_markdown(summary),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
