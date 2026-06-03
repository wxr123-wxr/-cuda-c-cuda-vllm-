from __future__ import annotations

import importlib.util
import json
from pathlib import Path


def _load_nsys_utils_module():
    module_path = Path("mytrue_vllm/scripts/nsys_profile_utils.py").resolve()
    spec = importlib.util.spec_from_file_location(
        "nsys_profile_utils_test_module",
        module_path,
    )
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_resolve_nsys_executable_uses_known_windows_candidates_when_path_lookup_is_missing(
    tmp_path: Path,
    monkeypatch,
) -> None:
    module = _load_nsys_utils_module()
    fake_nsys = tmp_path / "Nsight Systems 2024.4.2" / "target-windows-x64" / "nsys.exe"
    fake_nsys.parent.mkdir(parents=True, exist_ok=True)
    fake_nsys.write_text("", encoding="utf-8")

    monkeypatch.setattr(module.shutil, "which", lambda name: None)
    monkeypatch.setattr(module, "WINDOWS_NSYS_CANDIDATES", [fake_nsys])

    resolved = module.resolve_nsys_executable()

    assert resolved == fake_nsys


def test_extract_profile_metrics_reads_json_reports_and_marks_empty_osrt_as_unavailable(
    tmp_path: Path,
) -> None:
    module = _load_nsys_utils_module()
    stem = "decode_probe"

    (tmp_path / f"{stem}_cuda_api_sum.json").write_text(
        json.dumps(
            [
                {"Name": "cudaMemcpyAsync", "Time (%)": 84.7, "Num Calls": 1024},
                {"Name": "cudaLaunchKernel", "Time (%)": 3.5, "Num Calls": 4096},
            ]
        ),
        encoding="utf-8",
    )
    (tmp_path / f"{stem}_osrt_sum.json").write_text("", encoding="utf-8")
    (tmp_path / f"{stem}_cuda_gpu_mem_time_sum.json").write_text(
        json.dumps(
            [
                {"Operation": "[CUDA memcpy Host-to-Device]", "Time (%)": 97.2},
                {"Operation": "[CUDA memcpy Device-to-Host]", "Time (%)": 2.8},
            ]
        ),
        encoding="utf-8",
    )
    (tmp_path / f"{stem}_cuda_gpu_kern_sum.json").write_text(
        json.dumps(
            [
                {"Name": "tiny_kernel", "Time (%)": 41.0, "Instances": 2048},
            ]
        ),
        encoding="utf-8",
    )
    (tmp_path / f"{stem}_cuda_kern_exec_sum.json").write_text(
        json.dumps(
            [
                {
                    "Kernel Name": "tiny_kernel",
                    "API Name": "cudaLaunchKernel",
                    "Count": 2048,
                    "AAvg (ns)": 18000.0,
                    "QAvg (ns)": 52000.0,
                    "KAvg (ns)": 3000.0,
                },
                {
                    "Kernel Name": "normal_kernel",
                    "API Name": "cudaLaunchKernel",
                    "Count": 128,
                    "AAvg (ns)": 9000.0,
                    "QAvg (ns)": 4000.0,
                    "KAvg (ns)": 18000.0,
                },
            ]
        ),
        encoding="utf-8",
    )

    payload = module.extract_profile_metrics(stats_dir=tmp_path, profile_stem=stem)

    assert payload["cuda_api"]["cudaMemcpyAsync"]["time_pct"] == 84.7
    assert payload["cuda_mem_time"]["host_to_device_pct"] == 97.2
    assert payload["kernel_exec"]["launch_bound_examples"][0]["kernel_name"] == "tiny_kernel"
    assert payload["kernel_exec"]["launch_bound_examples"][0]["api_to_kernel_ratio"] == 6.0
    assert payload["osrt"]["available"] is False
