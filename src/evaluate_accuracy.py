from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np

from src.detectors.onnx_detector import ONNXDetector
from src.detectors.pytorch_detector import PyTorchDetector
from src.detectors.tensorrt_detector import TensorRTDetector
from src.utils.benchmark import save_json, save_row_csv
from src.utils.config import apply_runtime_overrides, load_config


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate detection accuracy.")
    parser.add_argument("--config", default="configs/pytorch.yaml", help="Path to config file.")
    parser.add_argument("--imgsz", type=int, default=None, help="Optional image size override.")
    parser.add_argument("--output-json", default=None, help="Output JSON path override.")
    parser.add_argument("--consistency-samples", type=int, default=100, help="Fallback consistency sample count.")
    return parser.parse_args()


def _pick_model_path(cfg: dict) -> Path:
    backend = cfg["inference"]["backend"]
    precision = cfg["inference"]["precision"]
    if backend == "pytorch":
        return Path(cfg["paths"]["model_pt"])
    if backend == "onnx":
        return Path(cfg["paths"]["model_onnx"])
    if backend == "tensorrt":
        return Path(cfg["paths"]["engine_fp16"] if precision == "fp16" else cfg["paths"]["engine_int8"])
    raise ValueError(f"Unsupported backend: {backend}")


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


def _evaluate_with_ultralytics(cfg: dict, model_path: Path) -> dict:
    try:
        from ultralytics import YOLO
    except Exception as e:
        raise ImportError("ultralytics is required for accuracy evaluation.") from e

    data_yaml = Path(cfg["paths"]["test_data_yaml"])
    if not data_yaml.exists():
        raise FileNotFoundError(
            f"Test dataset yaml not found: {data_yaml}. "
            "Place dataset yaml there or edit configs/default.yaml paths.test_data_yaml."
        )
    if not model_path.exists():
        raise FileNotFoundError(f"Model for evaluation not found: {model_path}")

    model = YOLO(str(model_path))
    metrics = model.val(
        data=str(data_yaml),
        imgsz=int(cfg["inference"]["imgsz"]),
        conf=float(cfg["inference"]["conf"]),
        iou=float(cfg["inference"]["iou"]),
        device=cfg["inference"]["device"],
        split="test",
        verbose=False,
    )

    return {
        "precision": float(metrics.box.mp),
        "recall": float(metrics.box.mr),
        "mAP50": float(metrics.box.map50),
        "mAP50_95": float(metrics.box.map),
    }


def _iou(a: list[float], b: list[float]) -> float:
    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])
    iw = max(0.0, x2 - x1)
    ih = max(0.0, y2 - y1)
    inter = iw * ih
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - inter + 1e-9
    return inter / union


def _find_test_images(test_root: Path) -> list[Path]:
    exts = ("*.jpg", "*.jpeg", "*.png", "*.bmp")
    images = []
    for ext in exts:
        images.extend(test_root.rglob(ext))
    return sorted(images)


def _consistency_fallback(cfg: dict, samples: int = 100) -> dict:
    test_root = Path(cfg["paths"]["test_data_yaml"]).parent
    image_candidates = _find_test_images(test_root)
    if not image_candidates:
        return {
            "consistency_samples": 0,
            "consistency_iou_mean": 0.0,
            "consistency_conf_delta_mean": 0.0,
        }

    baseline_cfg = dict(cfg)
    baseline_cfg["inference"] = dict(cfg["inference"])
    baseline_cfg["inference"]["backend"] = "pytorch"
    baseline_cfg["inference"]["precision"] = "fp32"

    baseline = _build_detector(baseline_cfg)
    target = _build_detector(cfg)

    ious: list[float] = []
    conf_deltas: list[float] = []
    used = 0
    for img_path in image_candidates[:samples]:
        image = cv2.imread(str(img_path))
        if image is None:
            continue
        base_det = baseline.predict(image)
        tgt_det = target.predict(image)
        if not base_det or not tgt_det:
            continue
        base_best = max(base_det, key=lambda x: x["confidence"])
        tgt_best = max(tgt_det, key=lambda x: x["confidence"])
        ious.append(_iou(base_best["bbox"], tgt_best["bbox"]))
        conf_deltas.append(abs(base_best["confidence"] - tgt_best["confidence"]))
        used += 1

    return {
        "consistency_samples": used,
        "consistency_iou_mean": float(np.mean(ious)) if ious else 0.0,
        "consistency_conf_delta_mean": float(np.mean(conf_deltas)) if conf_deltas else 0.0,
    }


def main() -> None:
    args = parse_args()
    cfg = apply_runtime_overrides(load_config(args.config), imgsz=args.imgsz)
    model_path = _pick_model_path(cfg)

    try:
        metrics = _evaluate_with_ultralytics(cfg, model_path)
        metrics["evaluation_mode"] = "ultralytics_val"
    except Exception as exc:
        if cfg["inference"]["backend"] == "pytorch":
            raise
        metrics = _consistency_fallback(cfg, samples=args.consistency_samples)
        metrics["evaluation_mode"] = "consistency_fallback"
        metrics["note"] = f"Backend validation failed, fallback used: {exc}"

    result = {
        "backend": cfg["inference"]["backend"],
        "precision": cfg["inference"]["precision"],
        "imgsz": int(cfg["inference"]["imgsz"]),
        **metrics,
    }

    out_dir = Path(cfg["paths"]["output_benchmarks"])
    out_dir.mkdir(parents=True, exist_ok=True)
    default_json = out_dir / (
        f"accuracy_{cfg['inference']['backend']}_{cfg['inference']['precision']}_{cfg['inference']['imgsz']}.json"
    )
    output_json = Path(args.output_json).resolve() if args.output_json else default_json
    save_json(result, output_json)
    save_row_csv(result, out_dir / "accuracy_results.csv")

    print(f"Accuracy saved: {output_json}")
    print(result)


if __name__ == "__main__":
    main()

