from __future__ import annotations

import logging
import sys
from typing import List, Optional, Tuple

import numpy as np

# ── Type aliases ─────────────────────────────────────────────────────────────
YoloDetection  = List[float]            # [x1, y1, x2, y2, confidence]
YoloDetections = List[YoloDetection]
Track          = Tuple[int,int,int,int,int]  # (track_id, x1, y1, x2, y2)
Tracks         = List[Track]
_DsrDetection  = Tuple[List[float], float, str]  # ([l,t,w,h], conf, class)

# ── Constants ────────────────────────────────────────────────────────────────
_PERSON_LABEL: str = "person"
_MIN_BOX_AREA: int = 100

# ── Logger ───────────────────────────────────────────────────────────────────
def _configure_logging() -> logging.Logger:
    """Configure and return a module-level logger."""
    _logger = logging.getLogger(__name__)
    if not _logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(
            logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s")
        )
        _logger.addHandler(handler)
    _logger.setLevel(logging.INFO)
    return _logger


logger = _configure_logging()


class DeepSortTracker:

    def __init__(self, max_age: int = 30, min_hits: int = 3,
                 iou_threshold: float = 0.3, max_cosine_dist: float = 0.4,
                 embedder: str = "mobilenet", half: bool = False) -> None:
        self._max_age        = max_age
        self._min_hits       = min_hits
        self._iou_threshold  = iou_threshold
        self._max_cosine_dist = max_cosine_dist
        self._embedder       = embedder
        self._half           = half
        self._active_tracks: Tracks = []
        self.initialize_tracker()

    def initialize_tracker(self) -> None:
        from deep_sort_realtime.deepsort_tracker import DeepSort
        self._tracker = DeepSort(
            max_age=self._max_age,
            n_init=self._min_hits,
            max_cosine_distance=self._max_cosine_dist,
            nn_budget=100,
            embedder=self._embedder,
            half=self._half,
            bgr=True,       # native OpenCV BGR frames
        )

    def update_tracks(self, detections: YoloDetections,
                      frame: np.ndarray) -> Tracks:
        dsr_dets = self._to_dsr_format(detections)     # xyxy → ltwh
        raw      = self._tracker.update_tracks(dsr_dets, frame=frame)
        self._active_tracks = self._parse_tracks(raw)  # filter + validate
        return self._active_tracks

    def get_active_tracks(self) -> Tracks:
        return list(self._active_tracks)

    def reset(self) -> None:
        self.initialize_tracker()

    # ── Private ──────────────────────────────────────────────────────────────

    def _to_dsr_format(self, detections) -> List[_DsrDetection]:
        # [x1,y1,x2,y2,conf]  →  ([left,top,w,h], conf, "person")
        result = []
        for x1, y1, x2, y2, conf in detections:
            w, h = x2 - x1, y2 - y1
            if w > 0 and h > 0:
                result.append(([x1, y1, w, h], conf, _PERSON_LABEL))
        return result

    def _parse_tracks(self, raw_tracks) -> Tracks:
        tracks = []
        for track in raw_tracks:
            if not track.is_confirmed():          # skip tentative
                continue
            x1,y1,x2,y2 = track.to_ltrb()        # Kalman-smoothed ltrb
            if not np.isfinite([x1,y1,x2,y2]).all():
                continue                           # skip NaN/Inf
            if (x2-x1)*(y2-y1) < _MIN_BOX_AREA:
                continue                           # skip tiny boxes
            tracks.append((int(track.track_id),int(x1),int(y1),int(x2),int(y2)))
        return tracks

