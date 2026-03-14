from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any

import numpy as np


@dataclass
class _FallbackTrack:
    track_id: int
    bbox: list[float]
    confidence: float
    class_id: int
    missed: int = 0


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


class ByteTrackTracker:
    def __init__(
        self,
        frame_rate: int = 30,
        track_thresh: float = 0.5,
        match_thresh: float = 0.8,
        track_buffer: int = 30,
        min_box_area: float = 10.0,
        iou_fallback_thresh: float = 0.3,
    ) -> None:
        self.min_box_area = min_box_area
        self.iou_fallback_thresh = iou_fallback_thresh
        self._mode = "fallback"
        self._fallback_tracks: list[_FallbackTrack] = []
        self._next_id = 1

        try:
            from ultralytics.trackers.byte_tracker import BYTETracker

            args = SimpleNamespace(
                track_thresh=track_thresh,
                match_thresh=match_thresh,
                track_buffer=track_buffer,
                mot20=False,
            )
            self._tracker = BYTETracker(args=args, frame_rate=frame_rate)
            self._mode = "ultralytics_bytetrack"
        except Exception:
            self._tracker = None

    @property
    def mode(self) -> str:
        return self._mode

    def _update_fallback(self, detections: list[dict[str, Any]]) -> list[dict[str, Any]]:
        updated_ids: set[int] = set()

        for det in detections:
            bbox = det["bbox"]
            best_track = None
            best_iou = 0.0
            for trk in self._fallback_tracks:
                score = _iou(bbox, trk.bbox)
                if score > best_iou:
                    best_iou = score
                    best_track = trk

            if best_track is not None and best_iou >= self.iou_fallback_thresh:
                best_track.bbox = list(bbox)
                best_track.confidence = float(det.get("confidence", 0.0))
                best_track.class_id = int(det.get("class_id", 0))
                best_track.missed = 0
                updated_ids.add(best_track.track_id)
            else:
                new_track = _FallbackTrack(
                    track_id=self._next_id,
                    bbox=list(bbox),
                    confidence=float(det.get("confidence", 0.0)),
                    class_id=int(det.get("class_id", 0)),
                    missed=0,
                )
                self._next_id += 1
                self._fallback_tracks.append(new_track)
                updated_ids.add(new_track.track_id)

        for trk in self._fallback_tracks:
            if trk.track_id not in updated_ids:
                trk.missed += 1

        self._fallback_tracks = [t for t in self._fallback_tracks if t.missed <= 30]

        out = []
        for trk in self._fallback_tracks:
            x1, y1, x2, y2 = trk.bbox
            if (x2 - x1) * (y2 - y1) < self.min_box_area:
                continue
            out.append(
                {
                    "track_id": trk.track_id,
                    "bbox": trk.bbox,
                    "confidence": trk.confidence,
                    "class_id": trk.class_id,
                }
            )
        return out

    def _update_ultralytics(
        self, detections: list[dict[str, Any]], frame_shape: tuple[int, int, int]
    ) -> list[dict[str, Any]]:
        if self._tracker is None:
            return []
        if not detections:
            output_results = np.empty((0, 6), dtype=np.float32)
        else:
            output_results = np.array(
                [
                    [
                        det["bbox"][0],
                        det["bbox"][1],
                        det["bbox"][2],
                        det["bbox"][3],
                        det.get("confidence", 0.0),
                        det.get("class_id", 0),
                    ]
                    for det in detections
                ],
                dtype=np.float32,
            )

        h, w = frame_shape[:2]
        online_targets = self._tracker.update(output_results, (h, w), (h, w))

        tracks = []
        for t in online_targets:
            tlwh = t.tlwh
            x1, y1, tw, th = float(tlwh[0]), float(tlwh[1]), float(tlwh[2]), float(tlwh[3])
            x2, y2 = x1 + tw, y1 + th
            if tw * th < self.min_box_area:
                continue
            tracks.append(
                {
                    "track_id": int(t.track_id),
                    "bbox": [x1, y1, x2, y2],
                    "confidence": float(getattr(t, "score", 0.0)),
                    "class_id": 0,
                }
            )
        return tracks

    def update(self, detections: list[dict[str, Any]], frame_shape: tuple[int, int, int]) -> list[dict[str, Any]]:
        if self._mode == "ultralytics_bytetrack":
            try:
                return self._update_ultralytics(detections, frame_shape)
            except Exception:
                self._mode = "fallback"
        return self._update_fallback(detections)

