from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path
from typing import Any


SCRIPT_DIR = Path(__file__).resolve().parent
MYTRUE_VLLM_ROOT = SCRIPT_DIR.parent
PROJECT_ROOT = MYTRUE_VLLM_ROOT.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from runtime_validation_common import (  # noqa: E402
    command_exists,
    materialize_request_tokens,
    read_json,
    write_json,
)
from render_validation_report import (  # noqa: E402
    build_summary_payload,
    render_summary_markdown,
)
from sample_gpu_memory import MemorySampler, summarize_samples  # noqa: E402


def run_workload(
    *,
    name: str,
    command: list[str],
    output_json: Path,
) -> dict[str, Any]:
    subprocess.run(command, check=True)
    payload = read_json(output_json)
    generated_token_count = sum(
        len(request["generated_token_ids"]) for request in payload["requests"]
    )
    batch_duration_us = payload["validation_summary"]["batch_duration_us"]
    first_request = payload["requests"][0]["validation"]
    return {
        "name": name,
        "output_json": str(output_json),
        "generated_token_count": generated_token_count,
        "tokens_per_s": (
            0.0
            if batch_duration_us <= 0
            else generated_token_count * 1_000_000.0 / batch_duration_us
        ),
        "ttft_ms": first_request["ttft_us"] / 1000.0,
        "tpot_ms": first_request["tpot_us"] / 1000.0,
        "decode_cuda_graph_used": any(
            bool(item.get("decode_cuda_graph_used", False))
            for item in payload["iterations"]
        ),
        "prefill_cuda_graph_used": any(
            bool(item.get("prefill_cuda_graph_used", False))
            for item in payload["iterations"]
        ),
        "packed_prefill_cuda_graph_used": any(
            bool(item.get("packed_prefill_cuda_graph_used", False))
            for item in payload["iterations"]
        ),
        "packed_prefill_execution_backend": next(
            (
                item.get("packed_prefill_execution_backend", "")
                for item in payload["iterations"]
                if item.get("packed_prefill_execution_backend")
            ),
            "",
        ),
    }


def sample_memory_summary(
    *,
    output_dir: Path,
    sampler: MemorySampler,
) -> dict[str, Any]:
    samples = sampler.stop()
    payload = {
        "samples": samples,
        "summary": summarize_samples(samples),
    }
    write_json(output_dir / "memory_samples.json", payload)
    return payload


def resolve_gpu_name(memory_payload: dict[str, Any]) -> str:
    samples = memory_payload.get("samples", [])
    if samples:
        gpu_name = str(samples[0].get("gpu_name", "")).strip()
        if gpu_name:
            return gpu_name

    gpu_name = os.environ.get("MYTRUE_VLLM_GPU_NAME", "").strip()
    if gpu_name:
        return gpu_name

    return "unknown"


def materialize_request_tokens_from_project_root(
    *,
    model_dir: str,
    requests_json: Path,
    tokenize_script: Path,
) -> Path:
    previous_cwd = Path.cwd()
    try:
        os.chdir(PROJECT_ROOT)
        return materialize_request_tokens(
            model_dir=model_dir,
            requests_json=requests_json,
            tokenize_script=tokenize_script,
        )
    finally:
        os.chdir(previous_cwd)


def write_summary_artifacts(
    *,
    output_dir: Path,
    environment: dict[str, Any],
    results: list[dict[str, Any]],
    memory_payload: dict[str, Any],
    nsys_summary: dict[str, Any],
    model_dir: str,
) -> None:
    write_json(output_dir / "environment.json", environment)

    preferred_workload = next(
        (item for item in results if item["name"] == "single_request_decode"),
        results[0] if results else {},
    )
    workloads_summary = {
        "model": Path(model_dir).resolve().name,
        "tokens_per_s": preferred_workload.get("tokens_per_s", 0.0),
        "ttft_ms": preferred_workload.get("ttft_ms", 0.0),
        "tpot_ms": preferred_workload.get("tpot_ms", 0.0),
        "items": results,
    }
    summary = build_summary_payload(
        environment=environment,
        workloads=workloads_summary,
        memory=memory_payload,
        nsys=nsys_summary,
    )
    write_json(output_dir / "summary.json", summary)
    (output_dir / "summary.md").write_text(
        render_summary_markdown(summary),
        encoding="utf-8",
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", required=True)
    parser.add_argument(
        "--qwen-infer-bin",
        default=str(MYTRUE_VLLM_ROOT / "build/Release/qwen_infer.exe"),
    )
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--skip-nsys", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    raw_steps_dir = output_dir / "raw_steps"
    raw_steps_dir.mkdir(parents=True, exist_ok=True)
    tokenize_script = (SCRIPT_DIR / "tokenize_qwen.py").resolve()
    qwen_infer_bin = Path(args.qwen_infer_bin).resolve()

    workload_specs: list[dict[str, Any]] = [
        {
            "name": "single_request_decode",
            "requests_json": (
                PROJECT_ROOT
                / "mytrue_vllm/tests/fixtures/validation/medium_single_decode.json"
            ),
            "extra_args": ["--prefill-chunk-tokens", "8", "--kv-cache-backend", "paged"],
        },
        {
            "name": "single_request_prefill",
            "requests_json": (
                PROJECT_ROOT
                / "mytrue_vllm/tests/fixtures/validation/medium_single_prefill.json"
            ),
            "extra_args": ["--prefill-chunk-tokens", "4", "--kv-cache-backend", "paged"],
        },
        {
            "name": "mixed_short_long_batch",
            "requests_json": (
                PROJECT_ROOT / "mytrue_vllm/tests/fixtures/requests/mixed_short_long.json"
            ),
            "extra_args": ["--prefill-chunk-tokens", "8", "--kv-cache-backend", "paged"],
        },
        {
            "name": "packed_prefill_ablation",
            "requests_json": (
                PROJECT_ROOT / "mytrue_vllm/tests/fixtures/requests/mixed_short_long.json"
            ),
            "extra_args": [
                "--prefill-chunk-tokens",
                "8",
                "--kv-cache-backend",
                "paged",
                "--packed-prefill-execution-mode",
                "cuda",
                "--packed-prefill-cuda-kernel-mode",
                "auto",
            ],
        },
        {
            "name": "graph_off_vs_auto",
            "requests_json": (
                PROJECT_ROOT
                / "mytrue_vllm/tests/fixtures/validation/medium_single_prefill.json"
            ),
            "extra_args": [
                "--prefill-chunk-tokens",
                "4",
                "--kv-cache-backend",
                "paged",
                "--decode-cuda-graph-mode",
                "auto",
                "--prefill-cuda-graph-mode",
                "auto",
            ],
        },
        {
            "name": "paged_eager_reference",
            "requests_json": (
                PROJECT_ROOT
                / "mytrue_vllm/tests/fixtures/validation/medium_single_decode.json"
            ),
            "extra_args": [
                "--prefill-chunk-tokens",
                "8",
                "--kv-cache-backend",
                "paged",
                "--decode-cuda-graph-mode",
                "off",
                "--prefill-cuda-graph-mode",
                "off",
                "--packed-prefill-cuda-graph-mode",
                "off",
            ],
        },
    ]

    results: list[dict[str, Any]] = []
    workload_commands: dict[str, list[str]] = {}
    sampler = MemorySampler(interval_ms=100)
    sampler.start()
    try:
        for spec in workload_specs:
            normalized_requests_json = materialize_request_tokens_from_project_root(
                model_dir=args.model_dir,
                requests_json=Path(spec["requests_json"]).resolve(),
                tokenize_script=tokenize_script,
            )
            output_json = raw_steps_dir / f"{spec['name']}.json"
            command = [
                str(qwen_infer_bin),
                "--model-dir",
                args.model_dir,
                "--requests-json",
                str(normalized_requests_json),
                "--max-running-requests",
                "2",
                "--max-batch-tokens",
                "32",
                "--dump-steps-json",
                str(output_json),
                *spec["extra_args"],
            ]
            workload_commands[spec["name"]] = command
            results.append(
                run_workload(
                    name=spec["name"],
                    command=command,
                    output_json=output_json,
                )
            )
    finally:
        memory_payload = sample_memory_summary(
            output_dir=output_dir,
            sampler=sampler,
        )

    write_json(output_dir / "workloads.json", {"workloads": results})

    if command_exists("nsys") and not args.skip_nsys:
        nsys_summary = {
            "available": True,
            "status": "ready",
            "profiles": [
                {
                    "name": "single_request_decode",
                    "command": [
                        "nsys",
                        "profile",
                        "-o",
                        str(output_dir / "profiles" / "single_request_decode"),
                        *workload_commands["single_request_decode"],
                    ],
                },
                {
                    "name": "packed_prefill_ablation",
                    "command": [
                        "nsys",
                        "profile",
                        "-o",
                        str(output_dir / "profiles" / "packed_prefill_ablation"),
                        *workload_commands["packed_prefill_ablation"],
                    ],
                },
            ],
        }
    else:
        nsys_summary = {
            "available": False,
            "status": "partial_verification",
            "profiles": [],
        }
    write_json(output_dir / "nsys_summary.json", nsys_summary)

    environment = {
        "model_dir": str(Path(args.model_dir).resolve()),
        "precision": "FP16",
        "gpu_name": resolve_gpu_name(memory_payload),
    }
    write_summary_artifacts(
        output_dir=output_dir,
        environment=environment,
        results=results,
        memory_payload=memory_payload,
        nsys_summary=nsys_summary,
        model_dir=args.model_dir,
    )


if __name__ == "__main__":
    main()
