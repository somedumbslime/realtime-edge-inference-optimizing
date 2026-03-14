from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

from src.utils.benchmark import save_json, save_table_csv
from src.utils.config import load_config


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run experiment sweep for quality/speed tradeoff.")
    parser.add_argument("--output", default=None, help="Output summary CSV path override.")
    return parser.parse_args()


def _run(cmd: list[str]) -> None:
    subprocess.run(cmd, check=True)


def _load_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def main() -> None:
    args = parse_args()
    cfg = load_config("configs/default.yaml")
    out_dir = Path(cfg["paths"]["output_benchmarks"])
    out_dir.mkdir(parents=True, exist_ok=True)

    experiments = [
        {"name": "pytorch_640", "config": "configs/pytorch.yaml", "imgsz": 640, "track": False},
        {"name": "onnx_640", "config": "configs/onnx.yaml", "imgsz": 640, "track": False},
        {"name": "trt_fp16_640", "config": "configs/tensorrt_fp16.yaml", "imgsz": 640, "track": False},
        {"name": "trt_int8_640", "config": "configs/tensorrt_int8.yaml", "imgsz": 640, "track": False},
        {"name": "trt_fp16_512", "config": "configs/tensorrt_fp16.yaml", "imgsz": 512, "track": False},
        {"name": "trt_int8_512", "config": "configs/tensorrt_int8.yaml", "imgsz": 512, "track": False},
        {"name": "trt_fp16_640_track", "config": "configs/tensorrt_fp16.yaml", "imgsz": 640, "track": True},
        {"name": "trt_int8_640_track", "config": "configs/tensorrt_int8.yaml", "imgsz": 640, "track": True},
    ]

    rows: list[dict] = []
    for exp in experiments:
        name = exp["name"]
        config = exp["config"]
        imgsz = exp["imgsz"]
        row: dict = {"experiment": name, "config": config, "imgsz": imgsz}

        try:
            if exp["track"]:
                track_json = out_dir / f"{name}_tracking.json"
                _run(
                    [
                        sys.executable,
                        "-m",
                        "src.track_video",
                        "--config",
                        config,
                        "--imgsz",
                        str(imgsz),
                        "--output-json",
                        str(track_json),
                    ]
                )
                track_data = _load_json(track_json)
                row.update(track_data)
                row["status"] = "ok"
            else:
                bench_json = out_dir / f"{name}_benchmark.json"
                acc_json = out_dir / f"{name}_accuracy.json"

                _run(
                    [
                        sys.executable,
                        "-m",
                        "src.benchmark_video",
                        "--config",
                        config,
                        "--imgsz",
                        str(imgsz),
                        "--output-json",
                        str(bench_json),
                    ]
                )
                _run(
                    [
                        sys.executable,
                        "-m",
                        "src.evaluate_accuracy",
                        "--config",
                        config,
                        "--imgsz",
                        str(imgsz),
                        "--output-json",
                        str(acc_json),
                    ]
                )
                bench_data = _load_json(bench_json)
                acc_data = _load_json(acc_json)
                row.update(bench_data)
                row.update(acc_data)
                row["status"] = "ok"

        except Exception as exc:
            row["status"] = "failed"
            row["error"] = str(exc)

        rows.append(row)

    summary_csv = Path(args.output).resolve() if args.output else out_dir / "experiment_summary.csv"
    summary_json = out_dir / "experiment_summary.json"
    save_table_csv(rows, summary_csv)
    save_json({"experiments": rows}, summary_json)

    print(f"Experiment summary saved: {summary_csv}")
    print(f"Experiment summary JSON saved: {summary_json}")


if __name__ == "__main__":
    main()

