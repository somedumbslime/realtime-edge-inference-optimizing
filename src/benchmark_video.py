from __future__ import annotations

import argparse
import time
from pathlib import Path

import cv2

from src.detectors.onnx_detector import ONNXDetector
from src.detectors.pytorch_detector import PyTorchDetector
from src.detectors.tensorrt_detector import TensorRTDetector
from src.utils.benchmark import save_json, save_row_csv
from src.utils.config import apply_runtime_overrides, load_config
from src.utils.metrics import summarize_benchmark
from src.utils.visualization import draw_detections


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark video inference.")
    parser.add_argument("--config", default="configs/pytorch.yaml", help="Path to config file.")
    parser.add_argument("--video", default=None, help="Optional video override path.")
    parser.add_argument("--imgsz", type=int, default=None, help="Optional image size override.")
    parser.add_argument("--max-frames", type=int, default=None, help="Optional max frames override.")
    parser.add_argument("--save-video", action="store_true", help="Save annotated output video.")
    parser.add_argument("--output-json", default=None, help="Output JSON path override.")
    return parser.parse_args()


def _choose_video(cfg: dict, video_override: str | None) -> Path:
    if video_override:
        p = Path(video_override).resolve()
        if not p.exists():
            raise FileNotFoundError(f"Video not found: {p}")
        return p

    benchmark_video = Path(cfg["paths"]["benchmark_video"])
    if benchmark_video.exists():
        return benchmark_video

    videos_dir = Path(cfg["paths"]["videos_dir"])
    candidates = []
    for ext in ("*.mp4", "*.avi", "*.mov", "*.mkv"):
        candidates.extend(sorted(videos_dir.glob(ext)))
    if not candidates:
        raise FileNotFoundError(
            f"No videos found in {videos_dir}. "
            "Put a video there or provide --video path."
        )
    return candidates[0]


def _build_detector(cfg: dict):
    inference = cfg["inference"]
    backend = inference["backend"]
    if backend == "pytorch":
        return PyTorchDetector(
            model_path=cfg["paths"]["model_pt"],
            device=inference["device"],
            imgsz=inference["imgsz"],
            conf=inference["conf"],
            iou=inference["iou"],
            max_det=inference["max_det"],
        )
    if backend == "onnx":
        return ONNXDetector(
            onnx_path=cfg["paths"]["model_onnx"],
            imgsz=inference["imgsz"],
            conf=inference["conf"],
            iou=inference["iou"],
        )
    if backend == "tensorrt":
        engine_path = (
            cfg["paths"]["engine_fp16"] if inference["precision"] == "fp16" else cfg["paths"]["engine_int8"]
        )
        return TensorRTDetector(
            engine_path=engine_path,
            device=inference["device"],
            imgsz=inference["imgsz"],
            conf=inference["conf"],
            iou=inference["iou"],
            max_det=inference["max_det"],
        )
    raise ValueError(f"Unsupported backend: {backend}")


def main() -> None:
    args = parse_args()
    cfg = apply_runtime_overrides(load_config(args.config), imgsz=args.imgsz)
    video_path = _choose_video(cfg, args.video)
    detector = _build_detector(cfg)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {video_path}")

    fps_in = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    writer = None
    if args.save_video:
        output_video_dir = Path(cfg["paths"]["output_videos"])
        output_video_dir.mkdir(parents=True, exist_ok=True)
        out_path = output_video_dir / f"benchmark_{cfg['inference']['backend']}_{cfg['inference']['precision']}.mp4"
        writer = cv2.VideoWriter(
            str(out_path),
            cv2.VideoWriter_fourcc(*"mp4v"),
            fps_in if fps_in > 0 else 25,
            (width, height),
        )

    warmup_frames = int(cfg["benchmark"].get("warmup_frames", 10))
    max_frames = args.max_frames if args.max_frames is not None else int(cfg["benchmark"].get("max_frames", 0))

    latencies_ms: list[float] = []
    total_frames = 0
    total_detections_eval = 0

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if max_frames > 0 and total_frames >= max_frames:
            break

        t0 = time.perf_counter()
        detections = detector.predict(frame)
        dt_ms = (time.perf_counter() - t0) * 1000.0

        if total_frames >= warmup_frames:
            latencies_ms.append(dt_ms)
            total_detections_eval += len(detections)
        total_frames += 1

        if writer is not None:
            fps = (1000.0 / dt_ms) if dt_ms > 0 else 0.0
            vis = draw_detections(frame, detections, fps=fps)
            writer.write(vis)

    cap.release()
    if writer is not None:
        writer.release()

    summary = summarize_benchmark(
        latencies_ms=latencies_ms,
        total_frames=max(total_frames - warmup_frames, 0),
        total_detections=total_detections_eval,
        metadata={
            "video_path": str(video_path),
            "backend": cfg["inference"]["backend"],
            "precision": cfg["inference"]["precision"],
            "imgsz": cfg["inference"]["imgsz"],
            "warmup_frames": warmup_frames,
        },
    )

    out_dir = Path(cfg["paths"]["output_benchmarks"])
    out_dir.mkdir(parents=True, exist_ok=True)
    default_json = out_dir / (
        f"benchmark_{cfg['inference']['backend']}_{cfg['inference']['precision']}_{cfg['inference']['imgsz']}.json"
    )
    output_json = Path(args.output_json).resolve() if args.output_json else default_json
    save_json(summary, output_json)
    save_row_csv(summary, out_dir / "benchmark_results.csv")

    print(f"Benchmark saved: {output_json}")
    print(summary)


if __name__ == "__main__":
    main()
