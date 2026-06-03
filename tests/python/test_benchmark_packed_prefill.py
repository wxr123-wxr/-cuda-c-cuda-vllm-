from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path


def _load_benchmark_module():
    module_path = Path("mytrue_vllm/scripts/benchmark_packed_prefill.py").resolve()
    spec = importlib.util.spec_from_file_location(
        "benchmark_packed_prefill_test_module", module_path
    )
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_benchmark_all_mode_expands_cuda_kernel_modes_and_writes_runs(
    tmp_path: Path, monkeypatch
) -> None:
    benchmark = _load_benchmark_module()

    requests_json = tmp_path / "requests.json"
    output_json = tmp_path / "benchmark.json"
    requests_json.write_text(
        json.dumps(
            {
                "requests": [
                    {
                        "request_id": "req-0",
                        "token_ids": [1, 2, 3, 4],
                        "max_new_tokens": 1,
                    }
                ]
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    captured_runs: list[tuple[str, str]] = []

    def fake_run_single_benchmark(**kwargs):
        captured_runs.append(
            (
                kwargs["packed_prefill_execution_mode"],
                kwargs["packed_prefill_cuda_kernel_mode"],
            )
        )
        return {
            "requested_packed_prefill_cuda_kernel_mode": kwargs[
                "packed_prefill_cuda_kernel_mode"
            ],
            "packed_prefill_execution_backend": "group_cuda_baseline",
            "packed_prefill_cuda_kernel_variant": kwargs[
                "packed_prefill_cuda_kernel_mode"
            ],
            "packed_prefill_cuda_kernel_fallback_reason": "",
            "packed_prefill_device_path_enabled": True,
            "kv_cache_device_mirror_used": True,
            "device_bytes_h2d": 1,
            "device_bytes_d2h": 1,
            "device_transfer_bytes_are_lower_bounds": True,
            "elapsed_ms": 1.0,
            "generated_token_count": 1,
            "tokens_per_s": 1.0,
            "iteration_count": 1,
            "packed_prefill_iteration_count": 1,
            "packed_prefill_token_count": 4,
            "packed_prefill_group_execution_count": 1,
            "dump_steps_json": str(output_json.with_suffix(".steps.json")),
        }

    monkeypatch.setattr(benchmark, "_run_single_benchmark", fake_run_single_benchmark)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "benchmark_packed_prefill.py",
            "--model-dir",
            "mytrue_vllm/models/Qwen2.5-0.5B-Instruct",
            "--requests-json",
            str(requests_json),
            "--output-json",
            str(output_json),
            "--packed-prefill-execution-mode",
            "cuda",
            "--packed-prefill-cuda-kernel-mode",
            "all",
        ],
    )

    benchmark.main()

    payload = json.loads(output_json.read_text(encoding="utf-8"))
    assert captured_runs == [
        ("cuda", "baseline"),
        ("cuda", "auto"),
        ("cuda", "specialized"),
    ]
    assert [run["requested_packed_prefill_cuda_kernel_mode"] for run in payload["runs"]] == [
        "baseline",
        "auto",
        "specialized",
    ]
    assert [run["packed_prefill_cuda_kernel_variant"] for run in payload["runs"]] == [
        "baseline",
        "auto",
        "specialized",
    ]


def test_benchmark_all_execution_modes_expand_into_expected_run_matrix(
    tmp_path: Path, monkeypatch
) -> None:
    benchmark = _load_benchmark_module()

    requests_json = tmp_path / "requests.json"
    output_json = tmp_path / "benchmark_all.json"
    requests_json.write_text(
        json.dumps(
            {
                "requests": [
                    {
                        "request_id": "req-0",
                        "token_ids": [1, 2, 3, 4],
                        "max_new_tokens": 1,
                    }
                ]
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    captured_runs: list[tuple[str, str]] = []

    def fake_run_single_benchmark(**kwargs):
        run_pair = (
            kwargs["packed_prefill_execution_mode"],
            kwargs["packed_prefill_cuda_kernel_mode"],
        )
        captured_runs.append(run_pair)
        return {
            "requested_packed_prefill_cuda_kernel_mode": kwargs[
                "packed_prefill_cuda_kernel_mode"
            ],
            "packed_prefill_execution_backend": kwargs[
                "packed_prefill_execution_mode"
            ],
            "packed_prefill_cuda_kernel_variant": kwargs[
                "packed_prefill_cuda_kernel_mode"
            ],
            "packed_prefill_cuda_kernel_fallback_reason": "",
            "packed_prefill_device_path_enabled": True,
            "kv_cache_device_mirror_used": True,
            "device_bytes_h2d": 1,
            "device_bytes_d2h": 1,
            "device_transfer_bytes_are_lower_bounds": True,
            "elapsed_ms": 1.0,
            "generated_token_count": 1,
            "tokens_per_s": 1.0,
            "iteration_count": 1,
            "packed_prefill_iteration_count": 1,
            "packed_prefill_token_count": 4,
            "packed_prefill_group_execution_count": 1,
            "dump_steps_json": str(output_json.with_suffix(".steps.json")),
        }

    monkeypatch.setattr(benchmark, "_run_single_benchmark", fake_run_single_benchmark)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "benchmark_packed_prefill.py",
            "--model-dir",
            "mytrue_vllm/models/Qwen2.5-0.5B-Instruct",
            "--requests-json",
            str(requests_json),
            "--output-json",
            str(output_json),
            "--packed-prefill-execution-mode",
            "all",
            "--packed-prefill-cuda-kernel-mode",
            "all",
        ],
    )

    benchmark.main()

    payload = json.loads(output_json.read_text(encoding="utf-8"))
    assert captured_runs == [
        ("serial", "baseline"),
        ("group", "baseline"),
        ("cuda", "baseline"),
        ("cuda", "auto"),
        ("cuda", "specialized"),
    ]
    assert [
        (
            run["packed_prefill_execution_backend"],
            run["requested_packed_prefill_cuda_kernel_mode"],
        )
        for run in payload["runs"]
    ] == captured_runs


def test_benchmark_cuda_kernel_helpers_cover_all_and_aggregation() -> None:
    benchmark = _load_benchmark_module()

    assert benchmark._cuda_kernel_mode_list("serial", "all") == ["baseline"]
    assert benchmark._cuda_kernel_mode_list("group", "specialized") == ["baseline"]
    assert benchmark._cuda_kernel_mode_list("cuda", "all") == [
        "baseline",
        "auto",
        "specialized",
    ]

    assert benchmark._aggregate_cuda_kernel_variant(
        [
            {"packed_prefill_cuda_kernel_variant": "not_applicable"},
            {"packed_prefill_cuda_kernel_variant": "baseline"},
            {"packed_prefill_cuda_kernel_variant": "specialized"},
        ]
    ) == "specialized"
    assert benchmark._aggregate_cuda_kernel_variant(
        [
            {"packed_prefill_cuda_kernel_variant": "baseline"},
            {"packed_prefill_cuda_kernel_variant": "baseline_fallback"},
            {"packed_prefill_cuda_kernel_variant": "specialized"},
        ]
    ) == "baseline_fallback"
    assert benchmark._aggregate_cuda_kernel_fallback_reason(
        [
            {"packed_prefill_cuda_kernel_fallback_reason": ""},
            {
                "packed_prefill_cuda_kernel_fallback_reason": "unsupported_head_dim"
            },
            {"packed_prefill_cuda_kernel_fallback_reason": "later_reason"},
        ]
    ) == "unsupported_head_dim"
