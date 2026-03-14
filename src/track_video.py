from __future__ import annotations

import argparse
import time
from pathlib import Path

import cv2

from src.detectors.onnx_detector import ONNXDetector
from src.detectors.pytorch_detector import PyTorchDetector
from src.detectors.tensorrt_detector import TensorRTDetector
from src.trackers.bytetrack_tracker import ByteTrackTracker
from src.utils.benchmark import save_json, save_row_csv
from src.utils.config import apply_runtime_overrides, load_config
from src.utils.metrics import summarize_latency
from src.utils.visualization import draw_tracks


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run detection + ByteTrack and measure tracking overhead.")
    parser.add_argument("--config", default="configs/tensorrt_int8.yaml", help="Path to config file.")
    parser.add_argument("--video", default=None, help="Optional video override path.")
    parser.add_argument("--imgsz", type=int, default=None, help="Optional image size override.")
    parser.add_argument("--max-frames", type=int, default=None, help="Optional max frames override.")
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
    inf = cfg["inference"]
    backend = inf["backend"]
    if backend == "pytorch":
        return PyTorchDetector(
            model_path=cfg["paths"]["model_pt"],
            device=inf["device"],
            imgsz=inf["imgsz"],
            conf=inf["conf"],
            iou=inf["iou"],
            max_det=inf["max_det"],
        )
    if backend == "onnx":
        return ONNXDetector(
            onnx_path=cfg["paths"]["model_onnx"],
            imgsz=inf["imgsz"],
            conf=inf["conf"],
            iou=inf["iou"],
        )
    if backend == "tensorrt":
        engine_path = cfg["paths"]["engine_fp16"] if inf["precision"] == "fp16" else cfg["paths"]["engine_int8"]
        return TensorRTDetector(
            engine_path=engine_path,
            device=inf["device"],
            imgsz=inf["imgsz"],
            conf=inf["conf"],
            iou=inf["iou"],
            max_det=inf["max_det"],
        )
    raise ValueError(f"Unsupported backend: {backend}")


def main() -> None:
    args = parse_args()
    cfg = apply_runtime_overrides(load_config(args.config), imgsz=args.imgsz)
    video_path = _choose_video(cfg, args.video)

    detector = _build_detector(cfg)
    tracker = ByteTrackTracker(
        frame_rate=int(cfg["tracking"]["frame_rate"]),
        track_thresh=float(cfg["tracking"]["track_thresh"]),
        match_thresh=float(cfg["tracking"]["match_thresh"]),
        track_buffer=int(cfg["tracking"]["track_buffer"]),
        min_box_area=float(cfg["tracking"]["min_box_area"]),
        iou_fallback_thresh=float(cfg["tracking"]["iou_fallback_thresh"]),
    )

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {video_path}")

    fps_in = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    output_video_dir = Path(cfg["paths"]["output_videos"])
    output_video_dir.mkdir(parents=True, exist_ok=True)
    output_video = output_video_dir / (
        f"tracked_{cfg['inference']['backend']}_{cfg['inference']['precision']}_{cfg['inference']['imgsz']}.mp4"
    )
    writer = cv2.VideoWriter(
        str(output_video),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps_in if fps_in > 0 else 25,
        (width, height),
    )

    max_frames = args.max_frames if args.max_frames is not None else int(cfg["benchmark"].get("max_frames", 0))
    det_latencies_ms: list[float] = []
    det_track_latencies_ms: list[float] = []
    total_frames = 0
    total_tracks = 0

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if max_frames > 0 and total_frames >= max_frames:
            break

        t0 = time.perf_counter()
        detections = detector.predict(frame)
        det_ms = (time.perf_counter() - t0) * 1000.0

        t1 = time.perf_counter()
        tracks = tracker.update(detections, frame.shape)
        tracker_ms = (time.perf_counter() - t1) * 1000.0

        det_latencies_ms.append(det_ms)
        det_track_latencies_ms.append(det_ms + tracker_ms)
        total_tracks += len(tracks)
        total_frames += 1

        fps_with_tracker = (1000.0 / (det_ms + tracker_ms)) if (det_ms + tracker_ms) > 0 else 0.0
        vis = draw_tracks(frame, tracks, fps=fps_with_tracker)
        writer.write(vis)

    cap.release()
    writer.release()

    det_summary = summarize_latency(det_latencies_ms)
    det_track_summary = summarize_latency(det_track_latencies_ms)
    fps_wo = float(det_summary["avg_fps"])
    fps_w = float(det_track_summary["avg_fps"])
    overhead = ((fps_wo - fps_w) / fps_wo * 100.0) if fps_wo > 0 else 0.0

    result = {
        "backend": cfg["inference"]["backend"],
        "precision": cfg["inference"]["precision"],
        "imgsz": int(cfg["inference"]["imgsz"]),
        "video_path": str(video_path),
        "tracker_mode": tracker.mode,
        "total_frames": total_frames,
        "total_tracks": total_tracks,
        "fps_without_tracker": fps_wo,
        "fps_with_tracker": fps_w,
        "avg_latency_without_tracker_ms": float(det_summary["avg_latency_ms"]),
        "avg_latency_with_tracker_ms": float(det_track_summary["avg_latency_ms"]),
        "p95_latency_with_tracker_ms": float(det_track_summary["p95_latency_ms"]),
        "tracker_overhead_percent": overhead,
        "output_video": str(output_video),
    }

    out_dir = Path(cfg["paths"]["output_benchmarks"])
    out_dir.mkdir(parents=True, exist_ok=True)
    default_json = out_dir / (
        f"tracking_{cfg['inference']['backend']}_{cfg['inference']['precision']}_{cfg['inference']['imgsz']}.json"
    )
    output_json = Path(args.output_json).resolve() if args.output_json else default_json
    save_json(result, output_json)
    save_row_csv(result, out_dir / "tracking_results.csv")

    print(f"Tracking report saved: {output_json}")
    print(result)


if __name__ == "__main__":
    main()

