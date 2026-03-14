from __future__ import annotations

from typing import Any


class TensorRTDetector:
    def __init__(
        self,
        engine_path: str,
        device: int | str = 0,
        imgsz: int = 640,
        conf: float = 0.25,
        iou: float = 0.45,
        max_det: int = 300,
    ) -> None:
        try:
            from ultralytics import YOLO
        except Exception as e:
            raise ImportError("ultralytics is required for TensorRT inference.") from e

        self.model = YOLO(engine_path)
        self.device = device
        self.imgsz = imgsz
        self.conf = conf
        self.iou = iou
        self.max_det = max_det

    def predict(self, frame) -> list[dict[str, Any]]:
        result = self.model.predict(
            source=frame,
            imgsz=self.imgsz,
            conf=self.conf,
            iou=self.iou,
            max_det=self.max_det,
            device=self.device,
            verbose=False,
        )[0]

        boxes = result.boxes
        if boxes is None or boxes.xyxy is None:
            return []

        xyxy = boxes.xyxy.cpu().numpy()
        confs = boxes.conf.cpu().numpy() if boxes.conf is not None else []
        clss = boxes.cls.cpu().numpy() if boxes.cls is not None else []

        detections = []
        for i, box in enumerate(xyxy):
            detections.append(
                {
                    "bbox": [float(box[0]), float(box[1]), float(box[2]), float(box[3])],
                    "confidence": float(confs[i]) if len(confs) > i else 0.0,
                    "class_id": int(clss[i]) if len(clss) > i else 0,
                }
            )
        return detections

