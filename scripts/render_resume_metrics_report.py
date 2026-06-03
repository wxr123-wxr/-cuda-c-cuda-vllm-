from __future__ import annotations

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
    metrics = summary.get("summary_metrics", {})
    stability_best = summary.get("stability_sweep", {}).get("best", {})
    paged_vs_continuous = summary.get("paged_vs_continuous", {})

    model_name = metrics.get("model", "unknown model")
    gpu_name = environment.get("gpu_name", "unknown GPU")
    stable_concurrency = stability_best.get("concurrency", "N/A")
    tokens_per_s = metrics.get("tokens_per_s", "N/A")
    ttft_ms = metrics.get("ttft_ms", "N/A")
    tpot_ms = metrics.get("tpot_ms", "N/A")
    peak_memory_mb = metrics.get("peak_memory_mb", "N/A")

    adjusted_wording = [
        (
            "Llama \u76f8\u5173\u8868\u8ff0\u5f53\u524d\u5e94\u4fdd\u7559\u4e3a\u67b6\u6784"
            "\u517c\u5bb9\u4e0e\u7edf\u4e00 runtime \u8bbe\u8ba1\u8bf4\u660e\uff0c"
            "\u4e0d\u5e94\u76f4\u63a5\u5199\u6210\u8fd9\u53f0 3080 Ti \u4e0a\u7684\u4e3b\u6027\u80fd\u7ed3\u8bba\u3002"
        ),
        (
            "Paged KV \u7684\u6536\u76ca\u5e94\u5199\u6210\u672c\u673a\u89c2\u6d4b\u5230\u7684"
            "\u5757\u5229\u7528\u7387\u3001\u8c03\u5ea6\u6536\u76ca\u4e0e\u8fd0\u884c\u671f\u663e\u5b58\u884c\u4e3a\u6539\u8fdb\uff0c"
            "\u800c\u4e0d\u662f\u6cdb\u5316\u4e3a\u6240\u6709\u8bbe\u5907\u4e0a\u7684\u7edf\u4e00\u6570\u5b57\u3002"
        ),
    ]
    if paged_vs_continuous.get("comparison_mode") == "single_request_proxy":
        adjusted_wording.append(
            "\u5f53\u524d paged vs continuous \u7684\u5bf9\u6bd4\u53e3\u5f84\u662f"
            "\"paged \u6279\u91cf\u4e3b\u8def\u5f84 + continuous \u5355\u8bf7\u6c42 regression proxy\"\uff0c"
            "\u64b0\u5199\u9879\u76ee\u63cf\u8ff0\u65f6\u5e94\u660e\u786e\u8fd9\u662f\u56de\u5f52\u5bf9\u7167\uff0c"
            "\u4e0d\u5e94\u8868\u8ff0\u4e3a\u540c\u53e3\u5f84\u591a\u8bf7\u6c42\u6279\u5904\u7406\u5bf9\u6bd4\u3002"
        )

    return {
        "verified_locally": [
            (
                f"{model_name} \u5728 {gpu_name} \u4e0a\u5df2\u5b8c\u6210\u672c\u5730\u9a8c\u8bc1\uff1a"
                f"tokens/s {tokens_per_s}\uff0cTTFT {ttft_ms} ms\uff0cTPOT {tpot_ms} ms\uff0c"
                f"\u5cf0\u503c\u663e\u5b58 {peak_memory_mb} MB\u3002"
            ),
            (
                f"\u7a33\u5b9a\u5e76\u53d1 sweep \u7684\u5f53\u524d\u6700\u4f73\u5e76\u53d1\u5ea6\u4e3a "
                f"{stable_concurrency}\u3002"
            ),
            (
                "Qwen2.5-1.5B-Instruct + RTX 3080 Ti + FP16 "
                "\u5df2\u5f62\u6210\u53ef\u590d\u6838\u7684\u672c\u5730\u5b9e\u9a8c\u4ea7\u7269\u3002"
            ),
        ],
        "adjusted_wording": adjusted_wording,
        "not_verifiable_as_written": [
            "A100 80G \u4e0a\u7684\u539f\u59cb\u541e\u5410\u7ed3\u679c\u4e0d\u80fd\u76f4\u63a5\u7531\u5f53\u524d 3080 Ti "
            "\u7684\u672c\u5730\u6570\u636e\u8ba4\u9886\u3002",
            "\u5982\u679c\u6ca1\u6709\u5728\u540c\u4e00\u5957\u8f93\u5165\u4e0e\u73af\u5883\u4e0b\u8865\u9f50 Llama "
            "\u57fa\u7ebf\uff0c\u5c31\u4e0d\u80fd\u76f4\u63a5\u5199\u5165 Llama-2-7B \u7684\u539f\u59cb\u6570\u5b57\u7ed3\u8bba\u3002",
        ],
    }


def build_summary_payload(
    *,
    environment: dict[str, Any],
    stability_sweep: dict[str, Any],
    paged_vs_continuous: dict[str, Any],
    continuous_vs_static: dict[str, Any],
    packed_prefill_modes: dict[str, Any],
    nsys_summary: dict[str, Any],
) -> dict[str, Any]:
    summary_metrics = {
        "model": Path(environment["model_dir"]).name,
        "tokens_per_s": paged_vs_continuous["paged"]["tokens_per_s"],
        "ttft_ms": paged_vs_continuous["paged"]["ttft_ms"],
        "tpot_ms": paged_vs_continuous["paged"]["tpot_ms"],
        "peak_memory_mb": stability_sweep["best"].get("peak_memory_mb", 0),
    }
    summary = {
        "environment": environment,
        "summary_metrics": summary_metrics,
        "stability_sweep": stability_sweep,
        "paged_vs_continuous": paged_vs_continuous,
        "continuous_vs_static": continuous_vs_static,
        "packed_prefill_modes": packed_prefill_modes,
        "nsys_summary": nsys_summary,
    }
    summary["resume_mapping"] = build_resume_mapping(summary)
    return summary


def render_summary_markdown(summary: dict[str, Any]) -> str:
    environment = summary.get("environment", {})
    metrics = summary.get("summary_metrics", {})
    mapping = summary.get("resume_mapping", {})
    paged_vs_continuous = summary.get("paged_vs_continuous", {})
    nsys_summary = summary.get("nsys_summary", {})

    lines = [
        "# Phase 13 Resume Metrics Summary",
        "",
        "## \u73af\u5883\u6458\u8981",
        f"- GPU: {environment.get('gpu_name', 'unknown')}",
        f"- \u6a21\u578b: {metrics.get('model', 'unknown')}",
        "",
        "## \u6838\u5fc3\u7ed3\u679c",
        f"- tokens/s: {metrics.get('tokens_per_s', 'N/A')}",
        f"- TTFT(ms): {metrics.get('ttft_ms', 'N/A')}",
        f"- TPOT(ms): {metrics.get('tpot_ms', 'N/A')}",
        f"- \u5cf0\u503c\u663e\u5b58(MB): {metrics.get('peak_memory_mb', 'N/A')}",
    ]

    comparison_mode = paged_vs_continuous.get("comparison_mode")
    if comparison_mode:
        lines.extend(
            [
                "",
                "## Paged vs Continuous",
                f"- comparison_mode: {comparison_mode}",
            ]
        )
        if comparison_mode == "single_request_proxy":
            lines.append(
                f"- proxy_request_id: {paged_vs_continuous.get('proxy_request_id', 'N/A')}"
            )
            fallback_reason = paged_vs_continuous.get("fallback_reason")
            if fallback_reason:
                lines.append(f"- fallback_reason: {fallback_reason}")

    profiles = nsys_summary.get("profiles", [])
    if profiles:
        first_profile = profiles[0]
        analysis = first_profile.get("analysis", {})
        cuda_api = analysis.get("cuda_api", {})
        cuda_mem_time = analysis.get("cuda_mem_time", {})
        kernel_exec = analysis.get("kernel_exec", {})
        osrt = analysis.get("osrt", {})
        launch_bound_examples = kernel_exec.get("launch_bound_examples", [])

        lines.extend(
            [
                "",
                "## Nsight Systems",
                f"- status: {nsys_summary.get('status', 'N/A')}",
                f"- profile: {first_profile.get('name', 'N/A')}",
            ]
        )

        memcpy_async = cuda_api.get("cudaMemcpyAsync", {})
        if memcpy_async:
            lines.append(
                f"- cudaMemcpyAsync Time(%): {memcpy_async.get('time_pct', 'N/A')}"
            )

        host_to_device_pct = cuda_mem_time.get("host_to_device_pct")
        if host_to_device_pct not in (None, ""):
            lines.append(f"- H2D memcpy Time(%): {host_to_device_pct}")

        if launch_bound_examples:
            top_example = launch_bound_examples[0]
            lines.append(
                "- launch_bound_example: "
                f"{top_example.get('kernel_name', 'N/A')} "
                f"(api_to_kernel_ratio={top_example.get('api_to_kernel_ratio', 'N/A')})"
            )

        if not osrt.get("available", False):
            lines.append(
                f"- osrt: unavailable ({osrt.get('reason', 'unknown_reason')})"
            )

    lines.extend(
        [
            "",
            "## \u9879\u76ee\u8868\u8ff0\u6620\u5c04\u5efa\u8bae",
            "### verified_locally",
            *[f"- {item}" for item in mapping.get("verified_locally", [])],
            "### adjusted_wording",
            *[f"- {item}" for item in mapping.get("adjusted_wording", [])],
            "### not_verifiable_as_written",
            *[f"- {item}" for item in mapping.get("not_verifiable_as_written", [])],
            "",
        ]
    )
    return "\n".join(lines)
