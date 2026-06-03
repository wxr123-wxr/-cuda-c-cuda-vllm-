from __future__ import annotations

import argparse
import json
import subprocess
import threading
import time
from pathlib import Path
from typing import Any


def parse_nvidia_smi_csv_row(row: str) -> dict[str, Any]:
    parts = [part.strip() for part in row.split(",")]
    if len(parts) != 4:
        raise ValueError(f"Expected 4 CSV fields, got {len(parts)}: {row}")
    return {
        "gpu_name": parts[0],
        "memory_used_mb": int(parts[1].replace("MiB", "").strip()),
        "gpu_util_percent": int(parts[2].replace("%", "").strip()),
        "temperature_c": int(parts[3].replace("C", "").strip()),
    }


def query_once(nvidia_smi_bin: str = "nvidia-smi") -> dict[str, Any]:
    result = subprocess.run(
        [
            nvidia_smi_bin,
            "--query-gpu=name,memory.used,utilization.gpu,temperature.gpu",
            "--format=csv,noheader",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    first_row = result.stdout.strip().splitlines()[0]
    sample = parse_nvidia_smi_csv_row(first_row)
    sample["timestamp_s"] = time.time()
    return sample


def summarize_samples(samples: list[dict[str, Any]]) -> dict[str, int]:
    if not samples:
        return {
            "baseline_memory_mb": 0,
            "peak_memory_mb": 0,
            "final_memory_mb": 0,
        }
    memory_values = [int(sample["memory_used_mb"]) for sample in samples]
    return {
        "baseline_memory_mb": memory_values[0],
        "peak_memory_mb": max(memory_values),
        "final_memory_mb": memory_values[-1],
    }


class MemorySampler:
    def __init__(self, *, interval_ms: int, nvidia_smi_bin: str = "nvidia-smi") -> None:
        self.interval_ms = interval_ms
        self.nvidia_smi_bin = nvidia_smi_bin
        self.samples: list[dict[str, Any]] = []
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._error: BaseException | None = None

    def _run(self) -> None:
        try:
            while not self._stop_event.is_set():
                self.samples.append(query_once(self.nvidia_smi_bin))
                self._stop_event.wait(self.interval_ms / 1000.0)
        except BaseException as exc:
            self._error = exc
            self._stop_event.set()

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self.samples = []
        self._error = None
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self) -> list[dict[str, Any]]:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join()
        if self._error is not None:
            error = self._error
            self._error = None
            raise error
        return list(self.samples)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-json", required=True)
    parser.add_argument("--duration-seconds", type=float, required=True)
    parser.add_argument("--interval-ms", type=int, default=200)
    parser.add_argument("--nvidia-smi-bin", default="nvidia-smi")
    args = parser.parse_args()

    sampler = MemorySampler(
        interval_ms=args.interval_ms,
        nvidia_smi_bin=args.nvidia_smi_bin,
    )
    sampler.start()
    time.sleep(max(args.duration_seconds, 0.0))
    samples = sampler.stop()
    payload = {
        "samples": samples,
        "summary": summarize_samples(samples),
    }
    output_path = Path(args.output_json)
    output_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
