from __future__ import annotations

import importlib.util
import json
import subprocess
from pathlib import Path

import pytest


def _load_resume_metrics_module():
    module_path = Path("mytrue_vllm/scripts/benchmark_resume_metrics.py").resolve()
    spec = importlib.util.spec_from_file_location(
        "benchmark_resume_metrics_suite_module",
        module_path,
    )
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_run_stability_sweep_and_paged_vs_continuous_write_expected_json(
    tmp_path: Path,
    monkeypatch,
) -> None:
    module = _load_resume_metrics_module()
    paged_eight_call_count = 0

    def fake_run_single_engine_benchmark(**kwargs):
        nonlocal paged_eight_call_count
        backend = kwargs["kv_cache_backend"]
        concurrency = kwargs.get("concurrency", 0)
        if backend == "paged" and concurrency == 8:
            paged_eight_call_count += 1
            if paged_eight_call_count == 1:
                return {"status": "passed", "concurrency": 8, "peak_memory_mb": 9216}
        if backend == "paged" and concurrency == 10:
            return {"status": "oom", "concurrency": 10, "peak_memory_mb": 12288}
        return {
            "status": "passed",
            "concurrency": concurrency,
            "peak_memory_mb": 8192,
            "tokens_per_s": 11.0 if backend == "paged" else 9.5,
            "ttft_ms": 210.0 if backend == "paged" else 260.0,
            "tpot_ms": 40.0 if backend == "paged" else 48.0,
            "runtime_block_allocation_count": 3,
            "peak_active_physical_block_count": 5,
            "peak_live_token_count": 64,
            "peak_slack_token_count": 16,
            "decode_iteration_p50_us": 120.0,
            "decode_iteration_p95_us": 180.0,
        }

    monkeypatch.setattr(module, "run_single_engine_benchmark", fake_run_single_engine_benchmark)

    sweep = module.run_stability_sweep(
        output_dir=tmp_path,
        model_dir="model",
        qwen_infer_bin="bin",
        concurrency_candidates=[4, 8, 10],
    )
    comparison = module.run_paged_vs_continuous_benchmark(
        output_dir=tmp_path,
        model_dir="model",
        qwen_infer_bin="bin",
        stable_concurrency=sweep["best"]["concurrency"],
    )

    assert sweep["best"]["concurrency"] == 8
    assert comparison["comparison_mode"] == "batch_direct"
    assert comparison["paged"]["tokens_per_s"] == 11.0
    assert comparison["continuous"]["tokens_per_s"] == 9.5
    assert round(comparison["tokens_per_s_gain_pct"], 2) == round(((11.0 - 9.5) / 9.5) * 100, 2)

    stability_written = json.loads((tmp_path / "stability_sweep.json").read_text(encoding="utf-8"))
    assert stability_written["candidates"] == [4, 8, 10]
    assert [result["concurrency"] for result in stability_written["results"]] == [4, 8, 10]
    assert stability_written["best"]["concurrency"] == 8
    assert stability_written["best"]["status"] == "passed"

    comparison_written = json.loads(
        (tmp_path / "paged_vs_continuous.json").read_text(encoding="utf-8")
    )
    assert comparison_written["stable_concurrency"] == 8
    assert comparison_written["comparison_mode"] == "batch_direct"
    assert comparison_written["paged"]["tokens_per_s"] == 11.0
    assert comparison_written["continuous"]["tokens_per_s"] == 9.5
    assert round(comparison_written["tokens_per_s_gain_pct"], 2) == round(
        ((11.0 - 9.5) / 9.5) * 100,
        2,
    )


def test_run_paged_vs_continuous_falls_back_to_single_request_proxy_when_batch_continuous_is_unsupported(
    tmp_path: Path,
    monkeypatch,
) -> None:
    module = _load_resume_metrics_module()
    batch_calls: list[tuple[str, int, int]] = []
    single_calls: list[tuple[str, str]] = []

    def fake_run_single_engine_benchmark(**kwargs):
        batch_calls.append(
            (
                kwargs["kv_cache_backend"],
                kwargs["concurrency"],
                len(kwargs["requests_payload"]["requests"]),
            )
        )
        if kwargs["kv_cache_backend"] == "paged":
            return {
                "status": "passed",
                "concurrency": kwargs["concurrency"],
                "tokens_per_s": 11.0,
                "ttft_ms": 210.0,
                "tpot_ms": 40.0,
            }
        raise subprocess.CalledProcessError(
            returncode=1,
            cmd=["bin"],
            stderr="GenerateBatch currently requires the paged kv cache backend",
        )

    def fake_run_single_request_regression_benchmark(**kwargs):
        request_payload = kwargs["request_payload"]
        single_calls.append((kwargs["kv_cache_backend"], request_payload["request_id"]))
        return {
            "status": "passed",
            "request_id": request_payload["request_id"],
            "tokens_per_s": 8.0 if kwargs["kv_cache_backend"] == "paged" else 6.0,
            "ttft_ms": 125.0 if kwargs["kv_cache_backend"] == "paged" else 145.0,
            "tpot_ms": 22.0 if kwargs["kv_cache_backend"] == "paged" else 29.0,
        }

    monkeypatch.setattr(module, "run_single_engine_benchmark", fake_run_single_engine_benchmark)
    monkeypatch.setattr(
        module,
        "run_single_request_regression_benchmark",
        fake_run_single_request_regression_benchmark,
    )

    payload = module.run_paged_vs_continuous_benchmark(
        output_dir=tmp_path,
        model_dir="model",
        qwen_infer_bin="bin",
        stable_concurrency=4,
    )

    assert batch_calls == [("paged", 4, 4), ("continuous", 4, 4)]
    assert single_calls == [("paged", "resume-00"), ("continuous", "resume-00")]
    assert payload["comparison_mode"] == "single_request_proxy"
    assert payload["proxy_request_id"] == "resume-00"
    assert "paged kv cache backend" in payload["fallback_reason"]
    assert payload["paged"]["tokens_per_s"] == 11.0
    assert payload["paged_proxy"]["tokens_per_s"] == 8.0
    assert payload["continuous"]["tokens_per_s"] == 6.0
    assert round(payload["tokens_per_s_gain_pct"], 2) == round(
        ((8.0 - 6.0) / 6.0) * 100.0,
        2,
    )

    written = json.loads((tmp_path / "paged_vs_continuous.json").read_text(encoding="utf-8"))
    assert written["comparison_mode"] == "single_request_proxy"
    assert written["proxy_request_id"] == "resume-00"
    assert written["paged_proxy"]["tokens_per_s"] == 8.0


def test_run_continuous_vs_static_replay_writes_expected_gain_payload(
    tmp_path: Path,
    monkeypatch,
) -> None:
    module = _load_resume_metrics_module()

    monkeypatch.setattr(
        module,
        "run_single_engine_benchmark",
        lambda **kwargs: {
            "status": "passed",
            "concurrency": kwargs["concurrency"],
            "tokens_per_s": 12.0,
            "ttft_ms": 180.0,
            "tpot_ms": 44.0,
            "requests": [
                {
                    "validation": {
                        "generated_token_count": 2,
                        "ttft_us": 100_000,
                        "tpot_us": 40_000,
                    }
                },
                {
                    "validation": {
                        "generated_token_count": 3,
                        "ttft_us": 150_000,
                        "tpot_us": 48_000,
                    }
                },
            ],
        },
    )
    monkeypatch.setattr(
        module,
        "run_static_replay_groups",
        lambda **kwargs: [
            {
                "elapsed_ms": 220.0,
                "requests": [
                    {
                        "validation": {
                            "generated_token_count": 1,
                            "ttft_us": 90_000,
                            "tpot_us": 38_000,
                        }
                    }
                ],
            },
            {
                "elapsed_ms": 260.0,
                "requests": [
                    {
                        "validation": {
                            "generated_token_count": 3,
                            "ttft_us": 80_000,
                            "tpot_us": 42_000,
                        }
                    }
                ],
            },
        ],
    )

    payload = module.run_continuous_vs_static_benchmark(
        output_dir=tmp_path,
        model_dir="model",
        qwen_infer_bin="bin",
        concurrency=8,
    )

    assert payload["concurrency"] == 8
    assert payload["continuous"]["tokens_per_s"] == 12.0
    assert payload["static"]["total_elapsed_ms"] == 480.0
    assert round(payload["static"]["tokens_per_s"], 2) == round((1 + 3) * 1000 / 480.0, 2)
    assert payload["static"]["avg_ttft_ms"] > payload["continuous"]["ttft_ms"]
    assert round(payload["tokens_per_s_gain_pct"], 2) == round(
        ((12.0 - payload["static"]["tokens_per_s"]) / payload["static"]["tokens_per_s"])
        * 100.0,
        2,
    )

    written = json.loads((tmp_path / "continuous_vs_static.json").read_text(encoding="utf-8"))
    assert written == payload


def test_run_packed_prefill_modes_invokes_existing_phase10a_benchmark(
    tmp_path: Path,
    monkeypatch,
) -> None:
    module = _load_resume_metrics_module()
    calls = []
    materialized_requests = []

    def fake_subprocess_run(command, check):
        calls.append(command)
        output_json = Path(command[command.index("--output-json") + 1])
        output_json.write_text(
            json.dumps(
                {
                    "runs": [
                        {
                            "packed_prefill_execution_backend": "serial_chunk_reuse",
                            "tokens_per_s": 10.0,
                        },
                        {
                            "packed_prefill_execution_backend": "group_prefill_math",
                            "tokens_per_s": 11.2,
                        },
                        {
                            "packed_prefill_execution_backend": "group_cuda_baseline",
                            "tokens_per_s": 11.9,
                        },
                    ]
                }
            ),
            encoding="utf-8",
        )

    def fake_materialize_request_tokens(*, model_dir, requests_json, tokenize_script):
        payload = json.loads(requests_json.read_text(encoding="utf-8"))
        materialized_requests.append(payload)
        assert model_dir == "model"
        assert tokenize_script == (module.SCRIPT_DIR / "tokenize_qwen.py").resolve()
        assert all(
            Path(request["prompt_file"]).is_absolute()
            for request in payload["requests"]
            if "prompt_file" in request
        )
        normalized_requests_json = requests_json.with_name("normalized_requests.json")
        normalized_requests_json.write_text(
            json.dumps(
                {
                    "requests": [
                        {
                            "request_id": request["request_id"],
                            "token_ids": [1, 2, 3],
                            "max_new_tokens": request["max_new_tokens"],
                            **(
                                {"arrival_iteration": request["arrival_iteration"]}
                                if "arrival_iteration" in request
                                else {}
                            ),
                        }
                        for request in payload["requests"]
                    ]
                }
            ),
            encoding="utf-8",
        )
        return normalized_requests_json

    monkeypatch.setattr(module.subprocess, "run", fake_subprocess_run)
    monkeypatch.setattr(module, "materialize_request_tokens", fake_materialize_request_tokens)

    payload = module.run_packed_prefill_modes(
        output_dir=tmp_path,
        model_dir="model",
        requests_json=Path("mytrue_vllm/tests/fixtures/requests/mixed_short_long.json"),
        qwen_infer_bin=Path("C:/tools/qwen_infer.exe"),
    )

    assert calls
    assert any(
        isinstance(part, str) and part.endswith("benchmark_packed_prefill.py")
        for part in calls[0]
    )
    assert any(part == "--qwen-infer-bin" for part in calls[0])
    assert any(
        isinstance(part, str)
        and str(part).replace("\\", "/") == "C:/tools/qwen_infer.exe"
        for part in calls[0]
    )
    assert materialized_requests
    assert payload["group_vs_serial_gain_pct"] > 0.0
    assert payload["cuda_vs_serial_gain_pct"] > payload["group_vs_serial_gain_pct"]

    written = json.loads((tmp_path / "packed_prefill_modes.json").read_text(encoding="utf-8"))
    assert [run["packed_prefill_execution_backend"] for run in written["runs"]] == [
        "serial_chunk_reuse",
        "group_prefill_math",
        "group_cuda_baseline",
    ]
    assert "serial_chunk_reuse" not in written
    assert "group_prefill_math" not in written
    assert "group_cuda_baseline" not in written
    assert written["group_vs_serial_gain_pct"] == payload["group_vs_serial_gain_pct"]
    assert written["cuda_vs_serial_gain_pct"] == payload["cuda_vs_serial_gain_pct"]


def test_is_probable_oom_error_distinguishes_oom_and_other_failures() -> None:
    module = _load_resume_metrics_module()

    oom_error = subprocess.CalledProcessError(
        returncode=1,
        cmd=["bin"],
        output="",
        stderr="cudaErrorMemoryAllocation: out of memory",
    )
    other_error = subprocess.CalledProcessError(
        returncode=2,
        cmd=["bin"],
        output="",
        stderr="fatal: invalid argument",
    )

    assert module._is_probable_oom_error(oom_error) is True
    assert module._is_probable_oom_error(other_error) is False


def test_run_single_engine_benchmark_reraises_unexpected_subprocess_failures(
    monkeypatch,
) -> None:
    module = _load_resume_metrics_module()

    def fake_materialize_request_tokens(**kwargs):
        return kwargs["requests_json"]

    def fake_run(*args, **kwargs):
        raise subprocess.CalledProcessError(
            returncode=2,
            cmd=["bin"],
            output="",
            stderr="unexpected failure",
        )

    monkeypatch.setattr(module, "materialize_request_tokens", fake_materialize_request_tokens)
    monkeypatch.setattr(module.subprocess, "run", fake_run)

    with pytest.raises(subprocess.CalledProcessError):
        module.run_single_engine_benchmark(
            model_dir="model",
            qwen_infer_bin="bin",
            requests_payload=module.build_sweep_payload(concurrency=2),
            kv_cache_backend="paged",
            concurrency=2,
        )


def test_run_single_engine_benchmark_collects_peak_memory_from_sampler(
    monkeypatch,
) -> None:
    module = _load_resume_metrics_module()

    class FakeSampler:
        def __init__(self, *, interval_ms: int, nvidia_smi_bin: str = "nvidia-smi") -> None:
            self.interval_ms = interval_ms
            self.nvidia_smi_bin = nvidia_smi_bin

        def start(self) -> None:
            return None

        def stop(self) -> list[dict[str, object]]:
            return [
                {"memory_used_mb": 2048},
                {"memory_used_mb": 6144},
                {"memory_used_mb": 4096},
            ]

    def fake_materialize_request_tokens(**kwargs):
        return kwargs["requests_json"]

    def fake_run(command, check, capture_output, text):
        output_json = Path(command[command.index("--dump-steps-json") + 1])
        output_json.write_text(
            json.dumps(
                {
                    "requests": [
                        {
                            "request_id": "resume-00",
                            "generated_token_ids": [1, 2],
                            "validation": {
                                "ttft_us": 100_000,
                                "tpot_us": 40_000,
                                "generated_token_count": 2,
                            },
                        }
                    ],
                    "iterations": [],
                    "validation_summary": {
                        "batch_duration_us": 200_000,
                        "runtime_block_allocation_count": 1,
                        "peak_active_physical_block_count": 2,
                        "peak_live_token_count": 16,
                        "peak_slack_token_count": 4,
                        "peak_active_block_capacity_tokens": 32,
                    },
                }
            ),
            encoding="utf-8",
        )

    monkeypatch.setattr(module, "materialize_request_tokens", fake_materialize_request_tokens)
    monkeypatch.setattr(module, "MemorySampler", FakeSampler)
    monkeypatch.setattr(module.subprocess, "run", fake_run)

    result = module.run_single_engine_benchmark(
        model_dir="model",
        qwen_infer_bin="bin",
        requests_payload=module.build_sweep_payload(concurrency=1),
        kv_cache_backend="paged",
        concurrency=1,
    )

    assert result["peak_memory_mb"] == 6144


def test_run_nsys_profiles_degrades_cleanly_when_nsys_missing(
    tmp_path: Path,
    monkeypatch,
) -> None:
    module = _load_resume_metrics_module()
    monkeypatch.setattr(module, "resolve_nsys_executable", lambda explicit_bin=None: None)

    payload = module.run_nsys_profiles(
        output_dir=tmp_path,
        qwen_infer_bin="bin",
        model_dir="model",
        requests_json=Path("mytrue_vllm/tests/fixtures/requests/mixed_short_long.json"),
    )

    assert payload["status"] == "partial_verification"
    assert payload["profiles"] == []


def test_run_nsys_profiles_executes_profile_and_stats_when_nsys_is_available(
    tmp_path: Path,
    monkeypatch,
) -> None:
    module = _load_resume_metrics_module()

    normalized_requests_json = tmp_path / "normalized_requests.json"
    normalized_requests_json.write_text(
        json.dumps(
            {
                "requests": [
                    {
                        "request_id": "single-decode",
                        "token_ids": [1, 2, 3, 4],
                        "max_new_tokens": 24,
                    }
                ]
            }
        ),
        encoding="utf-8",
    )

    def fake_materialize_request_tokens(**kwargs):
        return normalized_requests_json

    def fake_subprocess_run(command, check, capture_output=None, text=None):
        assert check is True
        if command[1] == "profile":
            assert "--capture-range=cudaProfilerApi" in command
            assert "--capture-range-end=stop" in command
            assert "--cuda-profiler-range" in command
            assert "generation" in command
            output_stem = Path(command[command.index("-o") + 1])
            output_stem.parent.mkdir(parents=True, exist_ok=True)
            output_stem.with_suffix(".nsys-rep").write_text("", encoding="utf-8")
            dump_steps_json = Path(command[command.index("--dump-steps-json") + 1])
            dump_steps_json.write_text("{}", encoding="utf-8")
            return None

        assert command[1] == "stats"
        output_stem = Path(command[command.index("--output") + 1])
        output_stem.parent.mkdir(parents=True, exist_ok=True)
        output_stem.with_name(f"{output_stem.name}_cuda_api_sum.json").write_text(
            json.dumps(
                [
                    {"Name": "cudaMemcpyAsync", "Time (%)": 84.7, "Num Calls": 1024},
                    {"Name": "cudaLaunchKernel", "Time (%)": 3.5, "Num Calls": 4096},
                ]
            ),
            encoding="utf-8",
        )
        output_stem.with_name(f"{output_stem.name}_osrt_sum.json").write_text(
            "[]",
            encoding="utf-8",
        )
        output_stem.with_name(
            f"{output_stem.name}_cuda_gpu_mem_time_sum.json"
        ).write_text(
            json.dumps(
                [
                    {"Operation": "[CUDA memcpy Host-to-Device]", "Time (%)": 97.2},
                ]
            ),
            encoding="utf-8",
        )
        output_stem.with_name(f"{output_stem.name}_cuda_gpu_kern_sum.json").write_text(
            json.dumps(
                [
                    {"Name": "tiny_kernel", "Time (%)": 41.0, "Instances": 2048},
                ]
            ),
            encoding="utf-8",
        )
        output_stem.with_name(f"{output_stem.name}_cuda_kern_exec_sum.json").write_text(
            json.dumps(
                [
                    {
                        "Kernel Name": "tiny_kernel",
                        "API Name": "cudaLaunchKernel",
                        "Count": 2048,
                        "AAvg (ns)": 18000.0,
                        "QAvg (ns)": 52000.0,
                        "KAvg (ns)": 3000.0,
                    }
                ]
            ),
            encoding="utf-8",
        )
        return None

    monkeypatch.setattr(module, "materialize_request_tokens", fake_materialize_request_tokens)
    monkeypatch.setattr(module.subprocess, "run", fake_subprocess_run)
    monkeypatch.setattr(module, "resolve_nsys_executable", lambda explicit_bin=None: Path("C:/tools/nsys.exe"))

    payload = module.run_nsys_profiles(
        output_dir=tmp_path,
        qwen_infer_bin="bin",
        model_dir="model",
        requests_json=Path("mytrue_vllm/tests/fixtures/requests/mixed_short_long.json"),
    )

    assert payload["status"] == "collected"
    assert payload["profiles"]
    assert payload["profiles"][0]["analysis"]["cuda_api"]["cudaMemcpyAsync"]["time_pct"] == 84.7
    assert payload["profiles"][0]["analysis"]["kernel_exec"]["launch_bound_examples"][0]["kernel_name"] == "tiny_kernel"
