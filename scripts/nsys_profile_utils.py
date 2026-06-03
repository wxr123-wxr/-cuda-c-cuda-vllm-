from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path
from typing import Any


WINDOWS_NSYS_CANDIDATES = [
    Path(
        r"C:\Program Files\NVIDIA Corporation\Nsight Systems 2024.4.2\target-windows-x64\nsys.exe"
    ),
    Path(
        r"C:\Program Files\NVIDIA Corporation\Nsight Systems 2023.1.2\target-windows-x64\nsys.exe"
    ),
    Path(
        r"C:\Program Files\NVIDIA Corporation\Nsight Compute 2024.3.0\host\target-windows-x64\nsys.exe"
    ),
]

DEFAULT_STATS_REPORTS = (
    "cuda_api_sum",
    "osrt_sum",
    "cuda_gpu_kern_sum",
    "cuda_gpu_mem_time_sum",
    "cuda_kern_exec_sum",
)


def resolve_nsys_executable(explicit_bin: str | Path | None = None) -> Path | None:
    candidates: list[Path] = []
    if explicit_bin:
        candidates.append(Path(explicit_bin))

    which_result = shutil.which("nsys")
    if which_result:
        candidates.append(Path(which_result))

    if os.name == "nt":
        candidates.extend(WINDOWS_NSYS_CANDIDATES)

    for candidate in candidates:
        if candidate.exists():
            return candidate.resolve()
    return None


def _read_report_rows(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []

    raw_text = path.read_text(encoding="utf-8").strip()
    if not raw_text:
        return []

    payload = json.loads(raw_text)
    if not isinstance(payload, list):
        return []
    return [row for row in payload if isinstance(row, dict)]


def _safe_float(value: Any) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def _safe_int(value: Any) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return 0


def _find_named_row(
    rows: list[dict[str, Any]],
    *,
    key: str,
    target: str,
) -> dict[str, Any] | None:
    for row in rows:
        if str(row.get(key, "")).strip() == target:
            return row
    return None


def _summarize_api_row(row: dict[str, Any] | None) -> dict[str, Any]:
    if row is None:
        return {}
    return {
        "name": str(row.get("Name", "")),
        "time_pct": _safe_float(row.get("Time (%)")),
        "total_time_ns": _safe_float(row.get("Total Time (ns)")),
        "num_calls": _safe_int(row.get("Num Calls")),
    }


def _summarize_operation_row(row: dict[str, Any] | None) -> dict[str, Any]:
    if row is None:
        return {}
    return {
        "operation": str(row.get("Operation", "")),
        "time_pct": _safe_float(row.get("Time (%)")),
        "total_time_ns": _safe_float(row.get("Total Time (ns)")),
        "count": _safe_int(row.get("Count")),
    }


def _build_launch_bound_examples(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    examples: list[dict[str, Any]] = []
    for row in rows:
        kernel_avg_ns = _safe_float(row.get("KAvg (ns)"))
        api_avg_ns = _safe_float(row.get("AAvg (ns)"))
        queue_avg_ns = _safe_float(row.get("QAvg (ns)"))
        count = _safe_int(row.get("Count"))
        if kernel_avg_ns <= 0.0 or count < 32 or api_avg_ns <= kernel_avg_ns:
            continue

        examples.append(
            {
                "kernel_name": str(row.get("Kernel Name", "")),
                "api_name": str(row.get("API Name", "")),
                "count": count,
                "api_avg_ns": api_avg_ns,
                "queue_avg_ns": queue_avg_ns,
                "kernel_avg_ns": kernel_avg_ns,
                "api_to_kernel_ratio": round(api_avg_ns / kernel_avg_ns, 4),
                "queue_to_kernel_ratio": round(queue_avg_ns / kernel_avg_ns, 4),
            }
        )

    examples.sort(
        key=lambda item: (
            float(item["api_to_kernel_ratio"]),
            float(item["queue_to_kernel_ratio"]),
            int(item["count"]),
        ),
        reverse=True,
    )
    return examples[:3]


def extract_profile_metrics(*, stats_dir: Path, profile_stem: str) -> dict[str, Any]:
    cuda_api_rows = _read_report_rows(stats_dir / f"{profile_stem}_cuda_api_sum.json")
    osrt_rows = _read_report_rows(stats_dir / f"{profile_stem}_osrt_sum.json")
    cuda_gpu_kern_rows = _read_report_rows(
        stats_dir / f"{profile_stem}_cuda_gpu_kern_sum.json"
    )
    cuda_gpu_mem_time_rows = _read_report_rows(
        stats_dir / f"{profile_stem}_cuda_gpu_mem_time_sum.json"
    )
    cuda_kern_exec_rows = _read_report_rows(
        stats_dir / f"{profile_stem}_cuda_kern_exec_sum.json"
    )

    top_kernel = cuda_gpu_kern_rows[0] if cuda_gpu_kern_rows else None
    top_api = cuda_api_rows[0] if cuda_api_rows else None
    top_mem = cuda_gpu_mem_time_rows[0] if cuda_gpu_mem_time_rows else None
    top_osrt = osrt_rows[0] if osrt_rows else None

    host_to_device_row = _find_named_row(
        cuda_gpu_mem_time_rows,
        key="Operation",
        target="[CUDA memcpy Host-to-Device]",
    )
    device_to_host_row = _find_named_row(
        cuda_gpu_mem_time_rows,
        key="Operation",
        target="[CUDA memcpy Device-to-Host]",
    )

    return {
        "cuda_api": {
            "top_entry": _summarize_api_row(top_api),
            "cudaMemcpyAsync": _summarize_api_row(
                _find_named_row(cuda_api_rows, key="Name", target="cudaMemcpyAsync")
            ),
            "cudaMemcpy": _summarize_api_row(
                _find_named_row(cuda_api_rows, key="Name", target="cudaMemcpy")
            ),
            "cudaLaunchKernel": _summarize_api_row(
                _find_named_row(cuda_api_rows, key="Name", target="cudaLaunchKernel")
            ),
        },
        "cuda_mem_time": {
            "top_entry": _summarize_operation_row(top_mem),
            "host_to_device_pct": _safe_float(host_to_device_row.get("Time (%)"))
            if host_to_device_row
            else 0.0,
            "device_to_host_pct": _safe_float(device_to_host_row.get("Time (%)"))
            if device_to_host_row
            else 0.0,
        },
        "gpu_kernel": {
            "top_entry": {
                "name": str(top_kernel.get("Name", "")) if top_kernel else "",
                "time_pct": _safe_float(top_kernel.get("Time (%)")) if top_kernel else 0.0,
                "instances": _safe_int(top_kernel.get("Instances")) if top_kernel else 0,
            }
        },
        "kernel_exec": {
            "launch_bound_examples": _build_launch_bound_examples(cuda_kern_exec_rows),
        },
        "osrt": {
            "available": bool(osrt_rows),
            "top_entry": _summarize_api_row(top_osrt),
            "reason": "" if osrt_rows else "empty_or_not_traced",
        },
    }


def run_nsys_profile_capture(
    *,
    nsys_bin: str | Path,
    output_dir: Path,
    profile_name: str,
    application_command: list[str],
    stats_reports: tuple[str, ...] = DEFAULT_STATS_REPORTS,
) -> dict[str, Any]:
    profiles_dir = output_dir / "profiles"
    profiles_dir.mkdir(parents=True, exist_ok=True)
    stats_dir = profiles_dir / "stats"
    stats_dir.mkdir(parents=True, exist_ok=True)

    profile_stem = profiles_dir / profile_name
    profile_command = [
        str(Path(nsys_bin)),
        "profile",
        "--force-overwrite=true",
        "--capture-range=cudaProfilerApi",
        "--capture-range-end=stop",
        "--trace=cuda,nvtx",
        "--sample=none",
        "--cpuctxsw=none",
        "-o",
        str(profile_stem),
        *application_command,
    ]
    subprocess.run(profile_command, check=True, capture_output=True, text=True)

    rep_path = profile_stem.with_suffix(".nsys-rep")
    stats_output_stem = stats_dir / profile_name
    stats_command = [
        str(Path(nsys_bin)),
        "stats",
        "--force-export=true",
        "--force-overwrite=true",
        *[item for report in stats_reports for item in ("--report", report)],
        "--format",
        "json",
        "--output",
        str(stats_output_stem),
        str(rep_path),
    ]
    subprocess.run(stats_command, check=True, capture_output=True, text=True)

    return {
        "name": profile_name,
        "rep_path": str(rep_path),
        "sqlite_path": str(profile_stem.with_suffix(".sqlite")),
        "profile_command": profile_command,
        "stats_command": stats_command,
        "stats_reports": list(stats_reports),
        "analysis": extract_profile_metrics(
            stats_dir=stats_dir,
            profile_stem=profile_name,
        ),
    }
