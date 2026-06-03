from __future__ import annotations

import importlib.util
import json
from pathlib import Path


def _load_sample_gpu_memory_module():
    module_path = Path("mytrue_vllm/scripts/sample_gpu_memory.py").resolve()
    spec = importlib.util.spec_from_file_location(
        "sample_gpu_memory_test_module",
        module_path,
    )
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _load_runtime_validation_common_module():
    module_path = Path("mytrue_vllm/scripts/runtime_validation_common.py").resolve()
    spec = importlib.util.spec_from_file_location(
        "runtime_validation_common_test_module",
        module_path,
    )
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_parse_nvidia_smi_csv_row_extracts_expected_fields() -> None:
    sample_gpu_memory = _load_sample_gpu_memory_module()

    row = "NVIDIA GeForce RTX 3080 Ti, 4096 MiB, 73 %, 66"

    parsed = sample_gpu_memory.parse_nvidia_smi_csv_row(row)

    assert parsed == {
        "gpu_name": "NVIDIA GeForce RTX 3080 Ti",
        "memory_used_mb": 4096,
        "gpu_util_percent": 73,
        "temperature_c": 66,
    }


def test_summarize_samples_returns_baseline_peak_and_final_memory() -> None:
    sample_gpu_memory = _load_sample_gpu_memory_module()

    samples = [
        {"memory_used_mb": 2048},
        {"memory_used_mb": 6144},
        {"memory_used_mb": 3072},
    ]

    summary = sample_gpu_memory.summarize_samples(samples)

    assert summary == {
        "baseline_memory_mb": 2048,
        "peak_memory_mb": 6144,
        "final_memory_mb": 3072,
    }


def test_materialize_request_tokens_normalizes_embedded_token_ids(
    tmp_path: Path,
) -> None:
    validation_common = _load_runtime_validation_common_module()

    requests_json = tmp_path / "requests.json"
    requests_json.write_text(
        json.dumps(
            {
                "requests": [
                    {
                        "request_id": "req-0",
                        "token_ids": ["1", 2, 3],
                        "max_new_tokens": "4",
                        "arrival_iteration": "5",
                    }
                ]
            }
        ),
        encoding="utf-8",
    )

    output_path = validation_common.materialize_request_tokens(
        model_dir="unused-model-dir",
        requests_json=requests_json,
        tokenize_script=tmp_path / "tokenize.py",
    )

    payload = json.loads(output_path.read_text(encoding="utf-8"))
    assert payload == {
        "requests": [
            {
                "request_id": "req-0",
                "token_ids": [1, 2, 3],
                "max_new_tokens": 4,
                "arrival_iteration": 5,
            }
        ]
    }


def test_materialize_request_tokens_requires_requests_list(tmp_path: Path) -> None:
    validation_common = _load_runtime_validation_common_module()

    requests_json = tmp_path / "requests.json"
    requests_json.write_text(json.dumps({"items": []}), encoding="utf-8")

    try:
        validation_common.materialize_request_tokens(
            model_dir="unused-model-dir",
            requests_json=requests_json,
            tokenize_script=tmp_path / "tokenize.py",
        )
    except ValueError as exc:
        assert "requests" in str(exc)
    else:
        raise AssertionError("Expected ValueError when requests list is missing")


def test_materialize_request_tokens_uses_prompt_file_and_cleans_temp_json(
    tmp_path: Path,
    monkeypatch,
) -> None:
    validation_common = _load_runtime_validation_common_module()
    observed_temp_outputs: list[Path] = []

    requests_json = tmp_path / "requests.json"
    prompt_file = tmp_path / "prompt.txt"
    prompt_file.write_text("hello", encoding="utf-8")
    requests_json.write_text(
        json.dumps(
            {
                "requests": [
                    {
                        "request_id": "req-prompt",
                        "prompt_file": str(prompt_file),
                        "max_new_tokens": 2,
                    }
                ]
            }
        ),
        encoding="utf-8",
    )

    def fake_run_checked(command: list[str]) -> None:
        output_json = Path(command[command.index("--output-json") + 1])
        observed_temp_outputs.append(output_json)
        output_json.write_text(
            json.dumps({"token_ids": [11, 12, 13]}),
            encoding="utf-8",
        )

    monkeypatch.setattr(validation_common, "run_checked", fake_run_checked)

    output_path = validation_common.materialize_request_tokens(
        model_dir="unused-model-dir",
        requests_json=requests_json,
        tokenize_script=tmp_path / "tokenize.py",
    )

    assert json.loads(output_path.read_text(encoding="utf-8")) == {
        "requests": [
            {
                "request_id": "req-prompt",
                "token_ids": [11, 12, 13],
                "max_new_tokens": 2,
            }
        ]
    }
    assert len(observed_temp_outputs) == 1
    assert not observed_temp_outputs[0].exists()


def test_memory_sampler_stop_reraises_background_failure(
    monkeypatch,
) -> None:
    sample_gpu_memory = _load_sample_gpu_memory_module()

    def fail_query_once(nvidia_smi_bin: str = "nvidia-smi") -> dict[str, object]:
        raise RuntimeError(f"boom from {nvidia_smi_bin}")

    monkeypatch.setattr(sample_gpu_memory, "query_once", fail_query_once)

    sampler = sample_gpu_memory.MemorySampler(interval_ms=1, nvidia_smi_bin="fake-smi")
    sampler.start()
    sampler._thread.join(timeout=1.0)

    try:
        sampler.stop()
    except RuntimeError as exc:
        assert "fake-smi" in str(exc)
    else:
        raise AssertionError("Expected stop() to re-raise background sampling failure")


def test_memory_sampler_reuses_instance_without_leaking_old_samples(
    monkeypatch,
) -> None:
    sample_gpu_memory = _load_sample_gpu_memory_module()
    samples_by_run = [
        {"gpu_name": "GPU", "memory_used_mb": 100, "gpu_util_percent": 1, "temperature_c": 30},
        {"gpu_name": "GPU", "memory_used_mb": 200, "gpu_util_percent": 2, "temperature_c": 31},
    ]
    call_count = {"value": 0}

    def fake_query_once(nvidia_smi_bin: str = "nvidia-smi") -> dict[str, object]:
        index = min(call_count["value"], len(samples_by_run) - 1)
        sample = dict(samples_by_run[index])
        call_count["value"] += 1
        return sample

    monkeypatch.setattr(sample_gpu_memory, "query_once", fake_query_once)

    sampler = sample_gpu_memory.MemorySampler(interval_ms=10)
    sampler.start()
    first_run_samples = sampler.stop()
    sampler.start()
    second_run_samples = sampler.stop()

    assert first_run_samples == [samples_by_run[0]]
    assert second_run_samples == [samples_by_run[1]]
