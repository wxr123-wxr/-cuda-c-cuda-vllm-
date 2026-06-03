from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def build_resume_mapping(summary: dict[str, Any]) -> dict[str, list[str]]:
    environment = summary.get("environment", {})
    workload_summary = summary.get("workload_summary", {})
    service_metrics = summary.get("service_metrics", {})

    gpu_name = environment.get("gpu_name", "unknown GPU")
    model_name = Path(str(environment.get("model_dir", "unknown-model"))).name
    tokens_per_s = workload_summary.get("output_tokens_per_s", "N/A")
    throughput_rps = workload_summary.get("request_throughput_rps", "N/A")
    latency_p50 = workload_summary.get("latency_ms_p50", "N/A")
    stream_ttft_p50 = workload_summary.get("stream_ttft_ms_p50", "N/A")
    completed = service_metrics.get("requests_completed", 0)

    return {
        "verified_locally": [
            (
                f"服务原型在 {gpu_name} + {model_name} 环境下已经具备可回放的 HTTP "
                f"混合请求压测入口，可直接给出 request throughput {throughput_rps} req/s、"
                f"output tokens/s {tokens_per_s}、latency p50 {latency_p50} ms。"
            ),
            (
                f"流式请求的客户端首事件时延已可统计，当前 stream TTFT p50 为 "
                f"{stream_ttft_p50} ms，且服务端 requests_completed={completed}。"
            ),
        ],
        "adjusted_wording": [
            "服务级报告更适合表述为“企业内部文本生成服务原型的接入与验证闭环”，而不是直接表述为公网生产平台。",
            "当前服务验证强调单机单卡、单实例、固定负载下的可复现服务行为，不应泛化为大规模线上 SLA 结论。",
        ],
        "not_verifiable_as_written": [
            "当前服务级压测不能直接认领多租户、分布式、多卡并行或公网高可用结论。",
            "运行中 decode/prefill 请求仍不可抢占，因此不能写成完整在线抢占式调度平台。",
        ],
    }


def build_summary_payload(
    *,
    environment: dict[str, Any],
    workload_summary: dict[str, Any],
    service_metrics: dict[str, Any],
    request_results: list[dict[str, Any]],
) -> dict[str, Any]:
    summary = {
        "environment": environment,
        "workload_summary": workload_summary,
        "service_metrics": service_metrics,
        "request_results": request_results,
    }
    summary["resume_mapping"] = build_resume_mapping(summary)
    return summary


def render_summary_markdown(summary: dict[str, Any]) -> str:
    environment = summary.get("environment", {})
    workload_summary = summary.get("workload_summary", {})
    service_metrics = summary.get("service_metrics", {})
    request_results = summary.get("request_results", [])
    resume_mapping = summary.get("resume_mapping", {})

    sample_lines = []
    for item in request_results[:5]:
        sample_lines.append(
            "- "
            f"{item.get('request_id', 'unknown')}: stream={item.get('stream', False)}, "
            f"success={item.get('success', False)}, "
            f"latency_ms={item.get('total_latency_ms', 'N/A')}, "
            f"stream_ttft_ms={item.get('stream_ttft_ms', 'N/A')}, "
            f"generated_tokens={item.get('generated_token_count', 0)}"
        )

    lines = [
        "# Service Validation Summary",
        "",
        "## 环境摘要",
        f"- Base URL: {environment.get('base_url', 'unknown')}",
        f"- 模型: {Path(str(environment.get('model_dir', 'unknown-model'))).name}",
        f"- GPU: {environment.get('gpu_name', 'unknown')}",
        f"- 执行模式: {environment.get('service_engine_mode', 'unknown')}",
        "",
        "## 服务级核心结果",
        f"- requests_total: {workload_summary.get('requests_total', 'N/A')}",
        f"- requests_succeeded: {workload_summary.get('requests_succeeded', 'N/A')}",
        f"- requests_failed: {workload_summary.get('requests_failed', 'N/A')}",
        f"- request_throughput_rps: {workload_summary.get('request_throughput_rps', 'N/A')}",
        f"- output_tokens_per_s: {workload_summary.get('output_tokens_per_s', 'N/A')}",
        f"- latency_ms_p50: {workload_summary.get('latency_ms_p50', 'N/A')}",
        f"- latency_ms_p95: {workload_summary.get('latency_ms_p95', 'N/A')}",
        f"- stream_ttft_ms_p50: {workload_summary.get('stream_ttft_ms_p50', 'N/A')}",
        "",
        "## 服务端计数器",
        f"- requests_total: {service_metrics.get('requests_total', 'N/A')}",
        f"- requests_inflight: {service_metrics.get('requests_inflight', 'N/A')}",
        f"- requests_completed: {service_metrics.get('requests_completed', 'N/A')}",
        f"- requests_failed: {service_metrics.get('requests_failed', 'N/A')}",
        f"- requests_cancelled: {service_metrics.get('requests_cancelled', 'N/A')}",
        f"- requests_timeout: {service_metrics.get('requests_timeout', 'N/A')}",
        f"- requests_rejected: {service_metrics.get('requests_rejected', 'N/A')}",
        "",
        "## 请求级摘要",
        *sample_lines,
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
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Render service benchmark report artifacts.")
    parser.add_argument("--environment-json", required=True)
    parser.add_argument("--workload-summary-json", required=True)
    parser.add_argument("--service-metrics-json", required=True)
    parser.add_argument("--requests-json", required=True)
    parser.add_argument("--summary-json", required=True)
    parser.add_argument("--summary-md", required=True)
    args = parser.parse_args()

    request_payload = read_json(Path(args.requests_json))
    summary = build_summary_payload(
        environment=read_json(Path(args.environment_json)),
        workload_summary=read_json(Path(args.workload_summary_json)),
        service_metrics=read_json(Path(args.service_metrics_json)),
        request_results=list(request_payload.get("requests", [])),
    )
    write_json(Path(args.summary_json), summary)
    Path(args.summary_md).write_text(
        render_summary_markdown(summary),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
