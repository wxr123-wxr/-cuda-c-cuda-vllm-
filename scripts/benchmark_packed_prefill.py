from __future__ import annotations

import argparse
import json
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any


DEFAULT_BIN = Path("mytrue_vllm/build/Release/qwen_infer.exe")
TOKENIZE_SCRIPT = Path("mytrue_vllm/scripts/tokenize_qwen.py")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--requests-json", required=True)
    parser.add_argument("--output-json", required=True)
    parser.add_argument(
        "--packed-prefill-execution-mode",
        choices=("serial", "group", "cuda", "all"),
        default="all",
    )
    parser.add_argument(
        "--packed-prefill-cuda-kernel-mode",
        choices=("baseline", "auto", "specialized", "all"),
        default="baseline",
    )
    parser.add_argument("--qwen-infer-bin", default=str(DEFAULT_BIN))
    parser.add_argument("--max-running-requests", type=int, default=2)
    parser.add_argument("--max-batch-tokens", type=int, default=16)
    parser.add_argument("--prefill-chunk-tokens", type=int, default=8)
    parser.add_argument("--kv-cache-backend", default="paged")
    return parser.parse_args()


def _load_requests_payload(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _tokenize_prompt(model_dir: str, prompt_file: str, output_json: Path) -> list[int]:
    subprocess.run(
        [
            "uv",
            "run",
            "--no-project",
            "--with",
            "transformers",
            "python",
            str(TOKENIZE_SCRIPT),
            "--model-dir",
            model_dir,
            "--prompt-file",
            prompt_file,
            "--output-json",
            str(output_json),
        ],
        check=True,
    )
    payload = json.loads(output_json.read_text(encoding="utf-8"))
    return [int(token_id) for token_id in payload["token_ids"]]


def _materialize_request_tokens(
    model_dir: str,
    requests_path: Path,
    temp_dir: Path,
) -> Path:
    payload = _load_requests_payload(requests_path)
    if "requests" not in payload or not isinstance(payload["requests"], list):
        raise ValueError("requests json must contain a top-level 'requests' list")

    normalized_requests: list[dict[str, Any]] = []
    for idx, request in enumerate(payload["requests"]):
        if "request_id" not in request or "max_new_tokens" not in request:
            raise ValueError("each request must contain request_id and max_new_tokens")

        if "token_ids" in request:
            token_ids = [int(token_id) for token_id in request["token_ids"]]
        elif "prompt_file" in request:
            prompt_file = Path(request["prompt_file"])
            token_ids = _tokenize_prompt(
                model_dir,
                str(prompt_file),
                temp_dir / f"tokenized_request_{idx}.json",
            )
        else:
            raise ValueError(
                "each request must contain either token_ids or prompt_file"
            )

        normalized_request = {
            "request_id": request["request_id"],
            "token_ids": token_ids,
            "max_new_tokens": int(request["max_new_tokens"]),
        }
        if "arrival_iteration" in request:
            normalized_request["arrival_iteration"] = int(request["arrival_iteration"])
        normalized_requests.append(normalized_request)

    normalized_path = temp_dir / "normalized_requests.json"
    normalized_path.write_text(
        json.dumps({"requests": normalized_requests}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return normalized_path


def _mode_list(mode: str) -> list[str]:
    if mode == "all":
        return ["serial", "group", "cuda"]
    return [mode]


def _cuda_kernel_mode_list(execution_mode: str, cuda_kernel_mode: str) -> list[str]:
    if execution_mode != "cuda":
        return ["baseline"]
    if cuda_kernel_mode == "all":
        return ["baseline", "auto", "specialized"]
    return [cuda_kernel_mode]


def _default_backend_for_mode(mode: str) -> str:
    if mode == "serial":
        return "serial_chunk_reuse"
    if mode == "group":
        return "group_prefill_math"
    if mode == "cuda":
        return "group_cuda_baseline"
    raise ValueError(f"unsupported packed prefill execution mode: {mode}")


def _aggregate_cuda_kernel_variant(iterations: list[dict[str, Any]]) -> str:
    variant = "not_applicable"
    for iteration in iterations:
        candidate = str(
            iteration.get("packed_prefill_cuda_kernel_variant", "not_applicable")
        )
        if candidate == "baseline_fallback":
            return candidate
        if candidate == "specialized":
            variant = candidate
        elif candidate == "baseline" and variant == "not_applicable":
            variant = candidate
    return variant


def _aggregate_cuda_kernel_fallback_reason(iterations: list[dict[str, Any]]) -> str:
    for iteration in iterations:
        reason = str(iteration.get("packed_prefill_cuda_kernel_fallback_reason", ""))
        if reason:
            return reason
    return ""


def _run_single_benchmark(
    *,
    model_dir: str,
    requests_json: Path,
    output_json: Path,
    qwen_infer_bin: str,
    max_running_requests: int,
    max_batch_tokens: int,
    prefill_chunk_tokens: int,
    kv_cache_backend: str,
    packed_prefill_execution_mode: str,
    packed_prefill_cuda_kernel_mode: str,
) -> dict[str, Any]:
    dump_steps_json = output_json.with_suffix(
        f".{packed_prefill_execution_mode}.{packed_prefill_cuda_kernel_mode}.steps.json"
    )
    command = [
        qwen_infer_bin,
        "--model-dir",
        model_dir,
        "--requests-json",
        str(requests_json),
        "--kv-cache-backend",
        kv_cache_backend,
        "--max-running-requests",
        str(max_running_requests),
        "--max-batch-tokens",
        str(max_batch_tokens),
        "--prefill-chunk-tokens",
        str(prefill_chunk_tokens),
        "--packed-prefill-execution-mode",
        packed_prefill_execution_mode,
        "--packed-prefill-cuda-kernel-mode",
        packed_prefill_cuda_kernel_mode,
        "--dump-steps-json",
        str(dump_steps_json),
    ]

    start_time = time.perf_counter()
    subprocess.run(command, check=True)
    elapsed_s = time.perf_counter() - start_time

    payload = json.loads(dump_steps_json.read_text(encoding="utf-8"))
    iterations = payload.get("iterations", [])
    generated_token_count = sum(
        len(request["generated_token_ids"]) for request in payload.get("requests", [])
    )
    packed_iterations = [
        iteration
        for iteration in iterations
        if iteration["packed_prefill_execution_used"] is True
    ]
    backend = (
        packed_iterations[0]["packed_prefill_execution_backend"]
        if packed_iterations
        else _default_backend_for_mode(packed_prefill_execution_mode)
    )

    return {
        "requested_packed_prefill_cuda_kernel_mode": packed_prefill_cuda_kernel_mode,
        "packed_prefill_execution_backend": backend,
        "packed_prefill_cuda_kernel_variant": _aggregate_cuda_kernel_variant(iterations),
        "packed_prefill_cuda_kernel_fallback_reason": _aggregate_cuda_kernel_fallback_reason(
            iterations
        ),
        "packed_prefill_device_path_enabled": any(
            bool(iteration.get("packed_prefill_device_path_enabled", False))
            for iteration in iterations
        ),
        "kv_cache_device_mirror_used": any(
            bool(iteration.get("kv_cache_device_mirror_used", False))
            for iteration in iterations
        ),
        "device_bytes_h2d": sum(
            int(iteration.get("device_bytes_h2d", 0)) for iteration in iterations
        ),
        "device_bytes_d2h": sum(
            int(iteration.get("device_bytes_d2h", 0)) for iteration in iterations
        ),
        "device_transfer_bytes_are_lower_bounds": any(
            bool(iteration.get("device_transfer_bytes_are_lower_bounds", False))
            for iteration in iterations
        ),
        "elapsed_ms": elapsed_s * 1000.0,
        "generated_token_count": generated_token_count,
        "tokens_per_s": 0.0 if elapsed_s <= 0.0 else generated_token_count / elapsed_s,
        "iteration_count": len(iterations),
        "packed_prefill_iteration_count": len(packed_iterations),
        "packed_prefill_token_count": sum(
            int(iteration.get("packed_prefill_token_count", 0)) for iteration in iterations
        ),
        "packed_prefill_group_execution_count": sum(
            int(iteration.get("packed_prefill_group_execution_count", 0))
            for iteration in iterations
        ),
        "dump_steps_json": str(dump_steps_json),
    }


def main() -> None:
    args = parse_args()
    output_json = Path(args.output_json).resolve()
    output_json.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="phase9a_benchmark_") as temp_dir_str:
        temp_dir = Path(temp_dir_str)
        normalized_requests_json = _materialize_request_tokens(
            args.model_dir,
            Path(args.requests_json),
            temp_dir,
        )

        runs = []
        for packed_prefill_execution_mode in _mode_list(
            args.packed_prefill_execution_mode
        ):
            for packed_prefill_cuda_kernel_mode in _cuda_kernel_mode_list(
                packed_prefill_execution_mode,
                args.packed_prefill_cuda_kernel_mode,
            ):
                runs.append(
                    _run_single_benchmark(
                        model_dir=args.model_dir,
                        requests_json=normalized_requests_json,
                        output_json=output_json,
                        qwen_infer_bin=args.qwen_infer_bin,
                        max_running_requests=args.max_running_requests,
                        max_batch_tokens=args.max_batch_tokens,
                        prefill_chunk_tokens=args.prefill_chunk_tokens,
                        kv_cache_backend=args.kv_cache_backend,
                        packed_prefill_execution_mode=packed_prefill_execution_mode,
                        packed_prefill_cuda_kernel_mode=
                            packed_prefill_cuda_kernel_mode,
                    )
                )

    payload = {
        "model_dir": str(Path(args.model_dir).resolve()),
        "requests_json": str(Path(args.requests_json).resolve()),
        "max_running_requests": args.max_running_requests,
        "max_batch_tokens": args.max_batch_tokens,
        "prefill_chunk_tokens": args.prefill_chunk_tokens,
        "runs": runs,
    }
    output_json.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
