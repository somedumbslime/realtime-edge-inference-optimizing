from __future__ import annotations

from typing import Any

import cv2
import numpy as np


def _xywh_to_xyxy(xywh: np.ndarray) -> np.ndarray:
    out = np.empty_like(xywh)
    out[:, 0] = xywh[:, 0] - xywh[:, 2] / 2.0
    out[:, 1] = xywh[:, 1] - xywh[:, 3] / 2.0
    out[:, 2] = xywh[:, 0] + xywh[:, 2] / 2.0
    out[:, 3] = xywh[:, 1] + xywh[:, 3] / 2.0
    return out


def _compute_iou(box: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    x1 = np.maximum(box[0], boxes[:, 0])
    y1 = np.maximum(box[1], boxes[:, 1])
    x2 = np.minimum(box[2], boxes[:, 2])
    y2 = np.minimum(box[3], boxes[:, 3])
    inter = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    area1 = max(0.0, (box[2] - box[0])) * max(0.0, (box[3] - box[1]))
    area2 = np.maximum(0.0, boxes[:, 2] - boxes[:, 0]) * np.maximum(0.0, boxes[:, 3] - boxes[:, 1])
    union = area1 + area2 - inter + 1e-9
    return inter / union


def _nms(boxes: np.ndarray, scores: np.ndarray, iou_thresh: float) -> list[int]:
    if len(boxes) == 0:
        return []
    order = scores.argsort()[::-1]
    keep: list[int] = []
    while len(order) > 0:
        i = int(order[0])
        keep.append(i)
        if len(order) == 1:
            break
        ious = _compute_iou(boxes[i], boxes[order[1:]])
        remain = np.where(ious <= iou_thresh)[0]
        order = order[remain + 1]
    return keep


class ONNXDetector:
    def __init__(
        self,
        onnx_path: str,
        imgsz: int = 640,
        conf: float = 0.25,
        iou: float = 0.45,
        providers: list[str] | None = None,
    ) -> None:
        try:
            import onnxruntime as ort
        except Exception as e:
            raise ImportError("onnxruntime is required for ONNX inference.") from e

        if providers is None:
            providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]

        self.session = ort.InferenceSession(onnx_path, providers=providers)
        self.input_name = self.session.get_inputs()[0].name
        self.imgsz = int(imgsz)
        self.conf = float(conf)
        self.iou = float(iou)

    def _preprocess(self, frame: np.ndarray) -> tuple[np.ndarray, tuple[int, int]]:
        h, w = frame.shape[:2]
        image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image = cv2.resize(image, (self.imgsz, self.imgsz), interpolation=cv2.INTER_LINEAR)
        image = image.astype(np.float32) / 255.0
        image = np.transpose(image, (2, 0, 1))[None, ...]
        return image, (h, w)

    def _decode(self, output: np.ndarray, original_size: tuple[int, int]) -> list[dict[str, Any]]:
        if output.ndim == 3:
            output = output[0]
        if output.shape[0] < output.shape[1]:
            output = output.T

        if output.shape[1] < 5:
            return []

        raw_boxes = output[:, :4]
        tail = output[:, 4:]

        if tail.shape[1] == 1:
            cls_ids = np.zeros((tail.shape[0],), dtype=np.int32)
            scores = tail[:, 0]
        elif tail.shape[1] == 2:
            obj = tail[:, 0]
            cls_prob = tail[:, 1]
            cls_ids = np.zeros((tail.shape[0],), dtype=np.int32)
            scores = obj * cls_prob
        else:
            cls_ids = np.argmax(tail, axis=1).astype(np.int32)
            scores = np.max(tail, axis=1)

        mask = scores >= self.conf
        if not np.any(mask):
            return []

        boxes = raw_boxes[mask]
        scores = scores[mask]
        cls_ids = cls_ids[mask]
        boxes = _xywh_to_xyxy(boxes)

        scale_x = original_size[1] / float(self.imgsz)
        scale_y = original_size[0] / float(self.imgsz)
        boxes[:, [0, 2]] *= scale_x
        boxes[:, [1, 3]] *= scale_y

        keep = _nms(boxes, scores, self.iou)
        detections = []
        for idx in keep:
            x1, y1, x2, y2 = boxes[idx]
            detections.append(
                {
                    "bbox": [float(x1), float(y1), float(x2), float(y2)],
                    "confidence": float(scores[idx]),
                    "class_id": int(cls_ids[idx]),
                }
            )
        return detections

    def predict(self, frame) -> list[dict[str, Any]]:
        tensor, original_size = self._preprocess(frame)
        outputs = self.session.run(None, {self.input_name: tensor})
        return self._decode(outputs[0], original_size)

