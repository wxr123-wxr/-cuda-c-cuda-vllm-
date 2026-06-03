from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path


def _load_local_validation_suite_module():
    module_path = Path("mytrue_vllm/scripts/verify_local_runtime.py").resolve()
    spec = importlib.util.spec_from_file_location(
        "verify_local_runtime_test_module",
        module_path,
    )
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_main_writes_expected_workloads_and_runs_each_spec(
    tmp_path: Path,
    monkeypatch,
) -> None:
    suite = _load_local_validation_suite_module()
    calls: list[dict[str, object]] = []
    normalized_paths_by_source: list[tuple[Path, Path]] = []

    def fake_command_exists(name: str) -> bool:
        return name != "nsys"

    def fake_materialize_request_tokens(
        *,
        model_dir: str,
        requests_json: Path,
        tokenize_script: Path,
    ) -> Path:
        normalized_path = tmp_path / (
            f"{requests_json.stem}_{len(normalized_paths_by_source)}_normalized.json"
        )
        normalized_path.write_text(
            json.dumps(
                {
                    "requests": [
                        {
                            "request_id": requests_json.stem,
                            "token_ids": [1, 2, 3],
                            "max_new_tokens": 4,
                        }
                    ]
                }
            ),
            encoding="utf-8",
        )
        normalized_paths_by_source.append((requests_json.resolve(), normalized_path))
        assert model_dir == "mytrue_vllm/tests/fixtures/toy_qwen"
        assert tokenize_script == Path(
            "mytrue_vllm/scripts/tokenize_qwen.py"
        ).resolve()
        return normalized_path

    def fake_run_workload(
        *,
        name: str,
        command: list[str],
        output_json: Path,
    ) -> dict[str, object]:
        calls.append(
            {
                "name": name,
                "command": command,
                "output_json": output_json,
            }
        )
        output_json.write_text(
            json.dumps(
                {
                    "requests": [
                        {
                            "request_id": "fake-request",
                            "generated_token_ids": [11, 12],
                            "validation": {
                                "ttft_us": 1000,
                                "tpot_us": 250,
                                "generated_token_count": 2,
                            },
                        }
                    ],
                    "iterations": [
                        {
                            "decode_cuda_graph_used": False,
                            "prefill_cuda_graph_used": False,
                            "packed_prefill_cuda_graph_used": False,
                            "packed_prefill_execution_backend": "eager",
                        }
                    ],
                    "validation_summary": {
                        "batch_duration_us": 8000,
                        "peak_live_token_count": 16,
                        "peak_active_physical_block_count": 4,
                    },
                }
            ),
            encoding="utf-8",
        )
        return {
            "name": name,
            "output_json": str(output_json),
            "generated_token_count": 2,
            "tokens_per_s": 250.0,
            "ttft_ms": 1.0,
            "tpot_ms": 0.25,
            "decode_cuda_graph_used": False,
            "prefill_cuda_graph_used": False,
            "packed_prefill_cuda_graph_used": False,
            "packed_prefill_execution_backend": "eager",
        }

    def fake_sample_memory_summary(**_: object) -> dict[str, object]:
        return {"peak_memory_mb": 4096}

    def fake_write_summary_artifacts(**_: object) -> None:
        return None

    monkeypatch.setattr(suite, "command_exists", fake_command_exists)
    monkeypatch.setattr(
        suite,
        "materialize_request_tokens",
        fake_materialize_request_tokens,
    )
    monkeypatch.setattr(suite, "run_workload", fake_run_workload)
    monkeypatch.setattr(suite, "sample_memory_summary", fake_sample_memory_summary)
    monkeypatch.setattr(suite, "write_summary_artifacts", fake_write_summary_artifacts)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "verify_local_runtime.py",
            "--model-dir",
            "mytrue_vllm/tests/fixtures/toy_qwen",
            "--qwen-infer-bin",
            "mytrue_vllm/build/Release/qwen_infer.exe",
            "--output-dir",
            str(tmp_path),
            "--skip-nsys",
        ],
    )

    suite.main()

    workloads_json = tmp_path / "workloads.json"
    assert workloads_json.exists()
    payload = json.loads(workloads_json.read_text(encoding="utf-8"))
    assert {item["name"] for item in payload["workloads"]} == {
        "single_request_decode",
        "single_request_prefill",
        "mixed_short_long_batch",
        "packed_prefill_ablation",
        "graph_off_vs_auto",
        "paged_eager_reference",
    }
    assert len(payload["workloads"]) == 6
    assert calls
    assert len(normalized_paths_by_source) == 6

    expected_source_manifest_by_workload = {
        "single_request_decode": Path(
            "mytrue_vllm/tests/fixtures/validation/medium_single_decode.json"
        ).resolve(),
        "single_request_prefill": Path(
            "mytrue_vllm/tests/fixtures/validation/medium_single_prefill.json"
        ).resolve(),
        "mixed_short_long_batch": Path(
            "mytrue_vllm/tests/fixtures/requests/mixed_short_long.json"
        ).resolve(),
        "packed_prefill_ablation": Path(
            "mytrue_vllm/tests/fixtures/requests/mixed_short_long.json"
        ).resolve(),
        "graph_off_vs_auto": Path(
            "mytrue_vllm/tests/fixtures/validation/medium_single_prefill.json"
        ).resolve(),
        "paged_eager_reference": Path(
            "mytrue_vllm/tests/fixtures/validation/medium_single_decode.json"
        ).resolve(),
    }
    normalized_paths_grouped_by_source: dict[Path, list[Path]] = {}
    for normalized_source, normalized_path in normalized_paths_by_source:
        normalized_paths_grouped_by_source.setdefault(normalized_source, []).append(
            normalized_path
        )

    for call in calls:
        command = call["command"]
        assert isinstance(command, list)
        workload_name = call["name"]
        assert isinstance(workload_name, str)
        requests_json = Path(command[command.index("--requests-json") + 1])
        expected_source_manifest = expected_source_manifest_by_workload[workload_name]
        assert (
            requests_json
            in normalized_paths_grouped_by_source[expected_source_manifest]
        )
