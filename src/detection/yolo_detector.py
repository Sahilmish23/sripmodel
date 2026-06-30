"""
yolo_detector.py
----------------
Production-grade surveillance person detector using Ultralytics YOLOv8.

Architecture
~~~~~~~~~~~~
* PersonDetector   – encapsulates the YOLOv8 model and all inference logic.
* VideoProcessor   – owns the OpenCV I/O loop, annotation, CSV export, and FPS
                     tracking; consumes a PersonDetector instance.
* parse_args / main – thin CLI entry-point; no business logic here.

Detection format (DeepSORT-compatible)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Every detection is returned as a plain Python list:
    [x1, y1, x2, y2, confidence]

This matches the expected input signature of DeepSORT / StrongSORT / ByteTrack:
feed detections[:, :4] as bboxes and detections[:, 4] as scores.

Supported models
~~~~~~~~~~~~~~~~~
yolov8n.pt | yolov8s.pt | yolov8m.pt (and any other COCO-trained
YOLOv8 checkpoint). Ultralytics auto-downloads weights on first run.

Usage
~~~~~
    python yolo_detector.py \
        --input  /path/to/video.mp4 \
        --output /path/to/output.mp4 \
        --csv    /path/to/detections.csv \
        --model  yolov8n.pt \
        --conf   0.40 \
        --display

Dependencies
~~~~~~~~~~~~
    pip install ultralytics opencv-python

PEP 8 compliance verified with pycodestyle / ruff.
"""

from __future__ import annotations

import argparse
import csv
import logging
import sys
import time
from collections import deque
from pathlib import Path
from typing import Iterator, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from ultralytics import YOLO

# ---------------------------------------------------------------------------
# Type aliases
# ---------------------------------------------------------------------------

Detection = List[float]       # [x1, y1, x2, y2, confidence]
Detections = List[Detection]  # batch of detections for one frame
Frame = np.ndarray            # raw BGR frame from OpenCV

# ---------------------------------------------------------------------------
# Module-level constants
# ---------------------------------------------------------------------------

PERSON_CLASS_ID: int = 0
DEFAULT_MODEL: str = "yolov8n.pt"
DEFAULT_CONF: float = 0.40
DEFAULT_CSV: str = "detections.csv"

_BOX_COLOR: Tuple[int, int, int]     = (0, 220, 0)    # vivid green
_LABEL_COLOR: Tuple[int, int, int]   = (0, 220, 0)
_OVERLAY_COLOR: Tuple[int, int, int] = (255, 255, 255)
_FPS_COLOR: Tuple[int, int, int]     = (0, 200, 255)   # amber
_FONT = cv2.FONT_HERSHEY_SIMPLEX
_FPS_WINDOW: int = 30

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

def _configure_logging(level: int = logging.INFO) -> logging.Logger:
    _logger = logging.getLogger("yolo_detector")
    if _logger.handlers:
        return _logger
    _logger.setLevel(level)
    handler = logging.StreamHandler(sys.stdout)
    handler.setLevel(level)
    formatter = logging.Formatter(
        fmt="[%(asctime)s] [%(levelname)-5s] %(name)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    handler.setFormatter(formatter)
    _logger.addHandler(handler)
    return _logger

logger: logging.Logger = _configure_logging()

# ---------------------------------------------------------------------------
# PersonDetector
# ---------------------------------------------------------------------------

class PersonDetector:
    def __init__(self, model_path: str = DEFAULT_MODEL,
                 conf_threshold: float = DEFAULT_CONF) -> None:
        self._model_path = model_path
        self._conf_threshold = conf_threshold
        self._model: YOLO = self._load_model()

    def _load_model(self) -> YOLO:
        logger.info("Loading YOLOv8 model: %s", self._model_path)
        try:
            model = YOLO(self._model_path)
        except Exception as exc:
            raise RuntimeError(f"Failed to load model '{self._model_path}': {exc}") from exc
        logger.info("Model loaded  task=%s  device=%s", model.task, model.device)
        return model

    def detect(self, frame: Frame) -> Detections:
        try:
            results = self._model.predict(
                source=frame, conf=self._conf_threshold,
                classes=[PERSON_CLASS_ID], verbose=False,
            )
        except Exception as exc:
            raise RuntimeError(f"Inference error: {exc}") from exc
        detections: Detections = []
        for result in results:
            for box in result.boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                conf = float(box.conf[0])
                detections.append([x1, y1, x2, y2, conf])
        return detections

    @property
    def model_path(self) -> str:
        return self._model_path

    @property
    def conf_threshold(self) -> float:
        return self._conf_threshold

    @conf_threshold.setter
    def conf_threshold(self, value: float) -> None:
        if not 0.0 <= value <= 1.0:
            raise ValueError(f"conf_threshold must be in [0, 1]; got {value!r}")
        self._conf_threshold = value

# ---------------------------------------------------------------------------
# VideoProcessor
# ---------------------------------------------------------------------------

class VideoProcessor:
    _WINDOW_NAME = "YOLOv8 Surveillance  -  press Q to quit"

    def __init__(self, detector: PersonDetector, input_path: str,
                 output_path: Optional[str] = None,
                 csv_path: Optional[str] = DEFAULT_CSV,
                 display: bool = False) -> None:
        self._detector = detector
        self._input_path = Path(input_path)
        self._output_path = self._resolve_output(output_path)
        self._csv_path = Path(csv_path) if csv_path else None
        self._display = display
        self._frame_times: deque = deque(maxlen=_FPS_WINDOW)
        self._validate_input()

    def _validate_input(self) -> None:
        if not self._input_path.exists():
            raise FileNotFoundError(f"Input video not found: {self._input_path}")

    def _resolve_output(self, output_path: Optional[str]) -> Path:
        if output_path:
            return Path(output_path)
        p = self._input_path
        return p.parent / f"{p.stem}_annotated{p.suffix}"

    def _open_capture(self) -> cv2.VideoCapture:
        cap = cv2.VideoCapture(str(self._input_path))
        if not cap.isOpened():
            raise IOError(f"OpenCV could not open video: {self._input_path}")
        return cap

    def _create_writer(self, cap: cv2.VideoCapture) -> cv2.VideoWriter:
        width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps    = cap.get(cv2.CAP_PROP_FPS) or 25.0
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(self._output_path), fourcc, fps, (width, height))
        logger.info("Output video -> %s  (%dx%d @ %.1f fps)",
                    self._output_path, width, height, fps)
        return writer

    def _open_csv_writer(self):
        if self._csv_path is None:
            return None, None
        self._csv_path.parent.mkdir(parents=True, exist_ok=True)
        fh = open(self._csv_path, "w", newline="", encoding="utf-8")
        writer = csv.DictWriter(fh, fieldnames=["frame_id","confidence","x1","y1","x2","y2"])
        writer.writeheader()
        logger.info("CSV log -> %s", self._csv_path)
        return fh, writer

    def _write_csv_rows(self, csv_writer, frame_id: int, detections: Detections) -> None:
        if csv_writer is None:
            return
        for det in detections:
            x1, y1, x2, y2, conf = det
            csv_writer.writerow({"frame_id": frame_id, "confidence": f"{conf:.4f}",
                                 "x1": int(x1), "y1": int(y1), "x2": int(x2), "y2": int(y2)})

    def _compute_fps(self, elapsed: float) -> float:
        self._frame_times.append(elapsed)
        avg = sum(self._frame_times) / len(self._frame_times)
        return 1.0 / avg if avg > 0 else 0.0

    def _annotate(self, frame: Frame, detections: Detections,
                  frame_id: int, fps: float) -> Frame:
        for det in detections:
            x1, y1, x2, y2, conf = det
            x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
            cv2.rectangle(frame, (x1, y1), (x2, y2), _BOX_COLOR, 2)
            cv2.putText(frame, f"Person {conf:.2f}", (x1, max(y1-8, 15)),
                        _FONT, 0.55, _LABEL_COLOR, 1, cv2.LINE_AA)
        cv2.putText(frame, f"Frame {frame_id:05d}  |  Persons: {len(detections)}",
                    (10, 28), _FONT, 0.75, _OVERLAY_COLOR, 2, cv2.LINE_AA)
        cv2.putText(frame, f"FPS: {fps:5.1f}",
                    (10, 58), _FONT, 0.75, _FPS_COLOR, 2, cv2.LINE_AA)
        return frame

    def _frame_iterator(self, cap: cv2.VideoCapture) -> Iterator[Tuple[int, Frame]]:
        frame_id = 0
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            frame_id += 1
            yield frame_id, frame

    def run(self) -> None:
        logger.info("=" * 60)
        logger.info("YOLOv8 Surveillance Person Detector")
        logger.info("Input  : %s", self._input_path)
        logger.info("Output : %s", self._output_path)
        logger.info("Model  : %s", self._detector.model_path)
        logger.info("Conf   : %.2f", self._detector.conf_threshold)
        logger.info("=" * 60)

        cap = self._open_capture()
        writer = self._create_writer(cap)
        csv_fh, csv_writer = self._open_csv_writer()
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        logger.info("Total frames: %d", total_frames)

        frame_id: int = 0
        fps: float = 0.0

        try:
            for frame_id, frame in self._frame_iterator(cap):
                t0 = time.perf_counter()
                detections = self._detector.detect(frame)
                logger.debug("Frame %05d/%d  -  %d person(s)", frame_id, total_frames, len(detections))
                self._write_csv_rows(csv_writer, frame_id, detections)
                fps = self._compute_fps(time.perf_counter() - t0)
                annotated = self._annotate(frame, detections, frame_id, fps)
                writer.write(annotated)
                if self._display:
                    cv2.imshow(self._WINDOW_NAME, annotated)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        logger.info("User pressed Q - stopping early.")
                        break
        except KeyboardInterrupt:
            logger.warning("KeyboardInterrupt - stopping gracefully.")
        finally:
            cap.release()
            writer.release()
            if csv_fh is not None:
                csv_fh.close()
            if self._display:
                cv2.destroyAllWindows()

        logger.info("Done. Processed %d frames  avg %.1f FPS.", frame_id, fps)
        logger.info("Annotated video -> %s", self._output_path)
        if self._csv_path:
            logger.info("Detection CSV   -> %s", self._csv_path)

# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="yolo_detector",
        description="YOLOv8 surveillance-grade person detector.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--input",   "-i", required=True, metavar="VIDEO")
    parser.add_argument("--output",  "-o", default=None,  metavar="VIDEO")
    parser.add_argument("--csv",           default=DEFAULT_CSV, metavar="FILE")
    parser.add_argument("--model",   "-m", default=DEFAULT_MODEL, metavar="WEIGHTS")
    parser.add_argument("--conf",    "-c", type=float, default=DEFAULT_CONF)
    parser.add_argument("--display", "-d", action="store_true")
    parser.add_argument("--debug",         action="store_true")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    if args.debug:
        logger.setLevel(logging.DEBUG)
        for h in logger.handlers:
            h.setLevel(logging.DEBUG)
    if not 0.0 <= args.conf <= 1.0:
        logger.error("--conf must be in [0.0, 1.0]"); sys.exit(1)

    csv_path: Optional[str] = args.csv if args.csv else None
    try:
        detector  = PersonDetector(model_path=args.model, conf_threshold=args.conf)
        processor = VideoProcessor(detector=detector, input_path=args.input,
                                   output_path=args.output, csv_path=csv_path,
                                   display=args.display)
        processor.run()
    except FileNotFoundError as exc:
        logger.error("File not found: %s", exc); sys.exit(1)
    except RuntimeError as exc:
        logger.error("Runtime error: %s", exc); sys.exit(2)
    except Exception as exc:
        logger.exception("Unexpected error: %s", exc); sys.exit(3)


if __name__ == "__main__":
    main()