from __future__ import annotations

import importlib.util
from pathlib import Path


def _load_resume_metrics_module():
    module_path = Path("mytrue_vllm/scripts/benchmark_resume_metrics.py").resolve()
    spec = importlib.util.spec_from_file_location(
        "benchmark_resume_metrics_test_module",
        module_path,
    )
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_build_sweep_payload_rotates_prompts_and_arrival_iterations() -> None:
    resume_metrics = _load_resume_metrics_module()

    payload = resume_metrics.build_sweep_payload(concurrency=4)

    requests = payload["requests"]
    assert len(requests) == 4
    assert [request["arrival_iteration"] for request in requests] == [0, 0, 1, 1]
    assert [
        Path(request["prompt_file"]).name for request in requests
    ] == [
        "edge.txt",
        "block_boundary.txt",
        "hello_cuda.txt",
        "edge.txt",
    ]
    assert all(request["max_new_tokens"] >= 2 for request in requests)


def test_compute_percent_gain_handles_zero_baseline_and_regular_gain() -> None:
    resume_metrics = _load_resume_metrics_module()

    assert resume_metrics.compute_percent_gain(0.0, 12.3) == 0.0
    assert round(resume_metrics.compute_percent_gain(10.0, 12.5), 2) == 25.0


def test_choose_best_stable_sweep_result_prefers_highest_passed_concurrency() -> None:
    resume_metrics = _load_resume_metrics_module()

    results = [
        {"status": "failed", "concurrency": 64},
        {"status": "passed", "concurrency": 8},
        {"status": "passed", "concurrency": 32},
        {"status": "passed", "concurrency": "16"},
    ]

    best = resume_metrics.choose_best_stable_sweep_result(results)

    assert best == {"status": "passed", "concurrency": 32}


def test_split_requests_by_arrival_iteration_groups_and_sorts() -> None:
    resume_metrics = _load_resume_metrics_module()

    payload = {
        "requests": [
            {"request_id": "later-b", "arrival_iteration": 2},
            {"request_id": "default-a"},
            {"request_id": "earlier", "arrival_iteration": 0},
            {"request_id": "later-a", "arrival_iteration": 2},
            {"request_id": "middle", "arrival_iteration": 1},
            {"request_id": "default-b", "arrival_iteration": 0},
        ]
    }

    grouped = resume_metrics.split_requests_by_arrival_iteration(payload)

    assert [group["arrival_iteration"] for group in grouped] == [0, 1, 2]
    assert [request["request_id"] for request in grouped[0]["requests"]] == [
        "default-a",
        "earlier",
        "default-b",
    ]
    assert [request["request_id"] for request in grouped[2]["requests"]] == [
        "later-b",
        "later-a",
    ]


def test_emulate_static_replay_summary_accumulates_wait_across_groups() -> None:
    module = _load_resume_metrics_module()

    summary = module.emulate_static_replay_summary(
        [
            {
                "elapsed_ms": 100.0,
                "requests": [
                    {
                        "validation": {
                            "generated_token_count": 1,
                            "ttft_us": 10_000,
                            "tpot_us": 20_000,
                        }
                    },
                ],
            },
            {
                "elapsed_ms": 150.0,
                "requests": [
                    {
                        "validation": {
                            "generated_token_count": 1,
                            "ttft_us": 15_000,
                            "tpot_us": 25_000,
                        }
                    },
                ],
            },
        ]
    )

    assert round(summary["total_elapsed_ms"], 2) == 250.0
    assert round(summary["tokens_per_s"], 2) == 8.0
    assert round(summary["avg_ttft_ms"], 2) == 62.5
    assert round(summary["avg_tpot_ms"], 2) == 22.5
