from __future__ import annotations

from typing import Iterable

import cv2


def draw_detections(frame, detections: Iterable[dict], fps: float | None = None):
    out = frame.copy()
    for det in detections:
        x1, y1, x2, y2 = [int(v) for v in det["bbox"]]
        conf = det.get("confidence", 0.0)
        cls_id = det.get("class_id", 0)
        label = f"id:{cls_id} conf:{conf:.2f}"
        cv2.rectangle(out, (x1, y1), (x2, y2), (0, 200, 0), 2)
        cv2.putText(out, label, (x1, max(16, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 200, 0), 1)
    if fps is not None:
        cv2.putText(out, f"FPS: {fps:.2f}", (15, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (20, 220, 220), 2)
    return out


def draw_tracks(frame, tracks: Iterable[dict], fps: float | None = None):
    out = frame.copy()
    for trk in tracks:
        x1, y1, x2, y2 = [int(v) for v in trk["bbox"]]
        track_id = trk.get("track_id", -1)
        conf = trk.get("confidence", 0.0)
        label = f"track:{track_id} conf:{conf:.2f}"
        cv2.rectangle(out, (x1, y1), (x2, y2), (220, 120, 20), 2)
        cv2.putText(out, label, (x1, max(16, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (220, 120, 20), 1)
    if fps is not None:
        cv2.putText(out, f"FPS: {fps:.2f}", (15, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (20, 220, 220), 2)
    return out

