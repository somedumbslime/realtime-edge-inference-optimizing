from __future__ import annotations

import argparse
import shutil
from pathlib import Path

from src.utils.config import load_config


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export YOLOv8 PyTorch model to ONNX.")
    parser.add_argument("--config", default="configs/onnx.yaml", help="Path to config file.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)

    try:
        from ultralytics import YOLO
    except Exception as e:
        raise ImportError("ultralytics is required for ONNX export.") from e

    pt_path = Path(cfg["paths"]["model_pt"])
    onnx_path = Path(cfg["paths"]["model_onnx"])
    imgsz = int(cfg["inference"]["imgsz"])
    opset = int(cfg["export"].get("onnx_opset", 12))
    simplify = bool(cfg["export"].get("simplify", True))
    dynamic = bool(cfg["export"].get("dynamic", False))

    if not pt_path.exists():
        raise FileNotFoundError(f"PyTorch model not found: {pt_path}")

    model = YOLO(str(pt_path))
    exported = model.export(
        format="onnx",
        imgsz=imgsz,
        opset=opset,
        simplify=simplify,
        dynamic=dynamic,
    )
    exported_path = Path(str(exported)).resolve()

    onnx_path.parent.mkdir(parents=True, exist_ok=True)
    if exported_path != onnx_path.resolve():
        shutil.copy2(exported_path, onnx_path)

    print(f"ONNX exported: {onnx_path}")


if __name__ == "__main__":
    main()

