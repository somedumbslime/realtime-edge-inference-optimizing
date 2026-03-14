from __future__ import annotations

from statistics import mean
from typing import Any

import numpy as np


def summarize_latency(latencies_ms: list[float]) -> dict[str, float]:
    if not latencies_ms:
        return {
            "avg_latency_ms": 0.0,
            "p50_latency_ms": 0.0,
            "p95_latency_ms": 0.0,
            "p99_latency_ms": 0.0,
            "avg_fps": 0.0,
        }

    arr = np.array(latencies_ms, dtype=np.float64)
    avg_latency = float(np.mean(arr))
    return {
        "avg_latency_ms": avg_latency,
        "p50_latency_ms": float(np.percentile(arr, 50)),
        "p95_latency_ms": float(np.percentile(arr, 95)),
        "p99_latency_ms": float(np.percentile(arr, 99)),
        "avg_fps": float(1000.0 / avg_latency) if avg_latency > 0 else 0.0,
    }


def summarize_benchmark(
    latencies_ms: list[float],
    total_frames: int,
    total_detections: int,
    metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    summary = summarize_latency(latencies_ms)
    summary.update(
        {
            "total_frames": int(total_frames),
            "total_detections": int(total_detections),
            "avg_detections_per_frame": float(total_detections / total_frames) if total_frames else 0.0,
            "min_latency_ms": float(min(latencies_ms)) if latencies_ms else 0.0,
            "max_latency_ms": float(max(latencies_ms)) if latencies_ms else 0.0,
            "std_latency_ms": float(np.std(latencies_ms)) if latencies_ms else 0.0,
            "mean_latency_ms_alt": float(mean(latencies_ms)) if latencies_ms else 0.0,
        }
    )
    if metadata:
        summary.update(metadata)
    return summary

