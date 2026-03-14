from __future__ import annotations

import argparse
import shutil
import subprocess
from pathlib import Path

from src.utils.config import load_config


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build TensorRT engine from ONNX or PyTorch model.")
    parser.add_argument("--config", default="configs/tensorrt_fp16.yaml", help="Path to config file.")
    parser.add_argument("--precision", choices=["fp16", "int8"], default=None, help="Override precision mode.")
    return parser.parse_args()


def _run_trtexec(
    trtexec_path: str,
    onnx_path: Path,
    engine_path: Path,
    precision: str,
    workspace_gb: int,
) -> None:
    cmd = [
        trtexec_path,
        f"--onnx={onnx_path}",
        f"--saveEngine={engine_path}",
        f"--workspace={int(workspace_gb * 1024)}",
    ]
    if precision == "fp16":
        cmd.append("--fp16")
    elif precision == "int8":
        cmd.append("--int8")

    subprocess.run(cmd, check=True)


def _build_with_ultralytics(
    pt_path: Path,
    engine_path: Path,
    precision: str,
    imgsz: int,
    device: int | str,
    test_data_yaml: str,
) -> None:
    try:
        from ultralytics import YOLO
    except Exception as e:
        raise ImportError("ultralytics is required for TensorRT export fallback.") from e

    model = YOLO(str(pt_path))
    kwargs = {
        "format": "engine",
        "imgsz": imgsz,
        "device": device,
        "half": precision == "fp16",
        "int8": precision == "int8",
    }
    if precision == "int8":
        kwargs["data"] = test_data_yaml

    exported = model.export(**kwargs)
    exported_path = Path(str(exported)).resolve()
    engine_path.parent.mkdir(parents=True, exist_ok=True)
    if exported_path != engine_path.resolve():
        shutil.copy2(exported_path, engine_path)


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)

    precision = args.precision or cfg["inference"]["precision"]
    if precision not in {"fp16", "int8"}:
        raise ValueError(f"Unsupported precision: {precision}")

    paths = cfg["paths"]
    pt_path = Path(paths["model_pt"])
    onnx_path = Path(paths["model_onnx"])
    engine_path = Path(paths["engine_fp16"] if precision == "fp16" else paths["engine_int8"])
    workspace_gb = int(cfg.get("tensorrt", {}).get("workspace_gb", 4))

    if not pt_path.exists():
        raise FileNotFoundError(f"PyTorch model not found: {pt_path}")

    trtexec = shutil.which("trtexec")
    if trtexec and onnx_path.exists():
        _run_trtexec(trtexec, onnx_path, engine_path, precision, workspace_gb)
    else:
        _build_with_ultralytics(
            pt_path=pt_path,
            engine_path=engine_path,
            precision=precision,
            imgsz=int(cfg["inference"]["imgsz"]),
            device=cfg["inference"].get("device", 0),
            test_data_yaml=paths["test_data_yaml"],
        )

    print(f"TensorRT engine built: {engine_path}")


if __name__ == "__main__":
    main()
