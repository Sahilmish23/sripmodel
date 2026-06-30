"""
gait_dataset_generator.py
-------------------------
Machine-learning dataset generator for the
Gait-Aware Threat Assessment Framework.

Pipeline Position
~~~~~~~~~~~~~~~~~
    Video
    → YOLOv8 Person Detection
    → DeepSORT Multi-Object Tracking
    → MoveNet Pose Estimation
    → GaitAnalyzer Feature Extraction
    → **GaitDatasetGenerator** (this module)
    → ML-ready CSVs / statistics / checkpoint files

Responsibilities
~~~~~~~~~~~~~~~~
• Drive the full YOLO → DeepSORT → MoveNet → GaitAnalyzer pipeline over
  an entire dataset directory tree (UCF-Crime layout or compatible).
• Apply a sliding-window strategy to produce one feature sample per window.
• Export train_features.csv and test_features.csv with 67 expanded columns.
• Compute and persist feature_statistics.json for downstream normalization.
• Checkpoint processed videos (processed_videos.json) for ``--resume`` runs.
• Emit a rich progress display (tqdm) and a detailed processing_log.txt.
• Support optional multiprocessing via ``--workers N``.

This module is ONLY responsible for dataset generation.
Model training lives elsewhere.

Dataset Layout (UCF-Crime style)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
    archive/
        Train/
            Abuse/
                Abuse001.mp4
                ...
            Robbery/
                ...
        Test/
            Abuse/
                ...

Every folder name under Train/ or Test/ is the activity label.
Labels are inferred automatically — no manual annotation required.

Sliding Window
~~~~~~~~~~~~~~
    Window size  W  (default 30 frames)
    Stride       S  (default  1 frame)

    Frames 1…W   → Sample 0
    Frames 2…W+1 → Sample 1
    ...
    Frames k…k+W−1 → Sample k

    One GaitFeatures object is extracted per window per track.
    The feature_vector (67 float32 values) is expanded into
    individual columns (feature_1 … feature_67).

CSV Output Columns
~~~~~~~~~~~~~~~~~~
    video_name, split, activity_label, track_id, frame_index, timestamp,
    walking_speed, hip_velocity, hip_acceleration, stride_length,
    step_frequency, cadence, arm_swing_left, arm_swing_right,
    arm_swing_symmetry, hip_sway, torso_angle, body_orientation,
    walking_direction, motion_stability, quality_score, confidence_score,
    feature_1, feature_2, …, feature_67

Error Handling
~~~~~~~~~~~~~~
    Unreadable videos, corrupted frames, no detections, no pose,
    tracking failure → logged + skipped gracefully.  Never crashes.

Google Colab Support
~~~~~~~~~~~~~~~~~~~~
    All paths are constructed via pathlib.Path so they work on
    both Linux (local) and Google Drive mounts
    (/content/drive/MyDrive/UCF-Crime/).

CLI
~~~
    python src/gait/gait_dataset_generator.py \\
        --dataset-root /home/user/archive \\
        --output-dir   datasets/features \\
        --split        Train \\
        --window-size  30 \\
        --window-stride 1 \\
        --workers      1 \\
        --resume \\
        --verbose

Dependencies
~~~~~~~~~~~~
    pip install ultralytics opencv-python deep-sort-realtime
    pip install tensorflow-cpu tensorflow-hub scipy tqdm

PEP 8 compliant.  Typed with mypy (--strict).
"""

from __future__ import annotations

# ---------------------------------------------------------------------------
# Standard library
# ---------------------------------------------------------------------------
import argparse
import csv
import json
import logging
import multiprocessing
import os
import sys
import time
import traceback
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple

# ---------------------------------------------------------------------------
# Third-party
# ---------------------------------------------------------------------------
import cv2
import numpy as np

try:
    from tqdm import tqdm  # type: ignore[import-untyped]
    _TQDM_AVAILABLE = True
except ImportError:
    _TQDM_AVAILABLE = False

# ---------------------------------------------------------------------------
# Project modules  (load path so both script and import modes work)
# ---------------------------------------------------------------------------
_SRC = Path(__file__).resolve().parent.parent   # src/
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from detection.yolo_detector import PersonDetector          # noqa: E402
from tracking.deepsort_tracker import DeepSortTracker       # noqa: E402
from pose.movenet_estimator import MoveNetEstimator         # noqa: E402
from gait.gait_analyzer import (                            # noqa: E402
    GaitAnalyzer,
    GaitFeatures,
    FEATURE_VECTOR_LENGTH,
)

# ---------------------------------------------------------------------------
# Module constants
# ---------------------------------------------------------------------------

FEATURE_VECTOR_LENGTH: int = FEATURE_VECTOR_LENGTH  # re-export for clarity

_SUPPORTED_EXTENSIONS: Tuple[str, ...] = (
    ".mp4", ".avi", ".mov", ".mkv", ".wmv", ".flv", ".m4v", ".webm",
)

_VALID_SPLITS: Tuple[str, ...] = ("Train", "Test", "Both")

# CSV column names (metadata + scalar features + expanded vector)
_META_COLUMNS: List[str] = [
    "video_name", "split", "activity_label", "track_id",
    "frame_index", "timestamp",
]
_SCALAR_COLUMNS: List[str] = [
    "walking_speed", "hip_velocity", "hip_acceleration",
    "stride_length", "step_frequency", "cadence",
    "arm_swing_left", "arm_swing_right", "arm_swing_symmetry",
    "hip_sway", "torso_angle", "body_orientation",
    "walking_direction", "motion_stability",
    "quality_score", "confidence_score",
]
_VECTOR_COLUMNS: List[str] = [f"feature_{i + 1}" for i in range(FEATURE_VECTOR_LENGTH)]
_ALL_COLUMNS: List[str] = _META_COLUMNS + _SCALAR_COLUMNS + _VECTOR_COLUMNS

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------


def _build_logger(name: str, log_file: Optional[Path] = None,
                  verbose: bool = False) -> logging.Logger:
    """Return a named logger with console + optional file handler."""
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger

    level = logging.DEBUG if verbose else logging.INFO
    logger.setLevel(level)

    fmt = logging.Formatter(
        "[%(asctime)s] [%(levelname)-5s] %(name)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    # Console handler
    ch = logging.StreamHandler(sys.stdout)
    ch.setLevel(level)
    ch.setFormatter(fmt)
    logger.addHandler(ch)

    # File handler (processing_log.txt)
    if log_file is not None:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        fh = logging.FileHandler(str(log_file), mode="a", encoding="utf-8")
        fh.setLevel(logging.DEBUG)
        fh.setFormatter(fmt)
        logger.addHandler(fh)

    return logger


# Module-level logger (handlers added in __init__)
_logger: logging.Logger = logging.getLogger("gait.dataset_generator")

# ---------------------------------------------------------------------------
# Helper dataclasses
# ---------------------------------------------------------------------------


@dataclass
class VideoResult:
    """Outcome of processing a single video file."""
    video_path: str
    split: str
    activity_label: str
    frames_processed: int = 0
    tracks_processed: int = 0
    samples_generated: int = 0
    success: bool = True
    error_message: str = ""
    processing_time_s: float = 0.0


@dataclass
class DatasetStats:
    """Aggregate statistics accumulated over the entire dataset run."""
    videos_processed: int = 0
    videos_failed: int = 0
    videos_skipped: int = 0
    frames_processed: int = 0
    tracks_processed: int = 0
    feature_vectors_generated: int = 0
    processing_time_s: float = 0.0

    # Per-split / per-activity breakdown
    samples_per_split: Dict[str, int] = field(default_factory=lambda: defaultdict(int))
    samples_per_activity: Dict[str, int] = field(default_factory=lambda: defaultdict(int))

    # Feature-level statistics (computed after all rows are collected)
    feature_stats: Dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Utility helpers
# ---------------------------------------------------------------------------


def _is_video_file(path: Path) -> bool:
    """Return True if *path* has a recognized video extension."""
    return path.suffix.lower() in _SUPPORTED_EXTENSIONS


def _infer_split_and_label(video_path: Path, dataset_root: Path) -> Tuple[str, str]:
    """
    Extract (split, activity_label) from a video path relative to *dataset_root*.

    Expected structure:
        dataset_root / <split> / <activity_label> / video.mp4

    Returns ("unknown", "unknown") when the structure does not match.
    """
    try:
        relative = video_path.relative_to(dataset_root)
        parts = relative.parts
        # parts[0] = split (Train/Test), parts[1] = label, parts[2] = video
        if len(parts) >= 3:
            return parts[0], parts[1]
        elif len(parts) == 2:
            # Flat layout: root/label/video.mp4  (no explicit split dir)
            return "unknown", parts[0]
    except ValueError:
        pass
    return "unknown", "unknown"


def _features_to_row(
    features: GaitFeatures,
    video_name: str,
    split: str,
    activity_label: str,
) -> Dict[str, Any]:
    """
    Convert a GaitFeatures object to a flat dictionary matching _ALL_COLUMNS.

    The 67-element feature_vector is expanded into feature_1 … feature_67.
    """
    arm_l, arm_r, arm_sym = features.arm_swing

    row: Dict[str, Any] = {
        # ── Metadata ──────────────────────────────────────────────────────
        "video_name":       video_name,
        "split":            split,
        "activity_label":   activity_label,
        "track_id":         features.track_id,
        "frame_index":      features.frame_index,
        "timestamp":        round(features.timestamp, 6),

        # ── Scalar gait features ──────────────────────────────────────────
        "walking_speed":        round(features.walking_speed, 6),
        "hip_velocity":         round(features.hip_velocity, 6),
        "hip_acceleration":     round(features.hip_acceleration, 6),
        "stride_length":        round(features.stride_length, 6),
        "step_frequency":       round(features.step_frequency, 6),
        "cadence":              round(features.cadence, 6),
        "arm_swing_left":       round(arm_l, 6),
        "arm_swing_right":      round(arm_r, 6),
        "arm_swing_symmetry":   round(arm_sym, 6),
        "hip_sway":             round(features.hip_sway, 6),
        "torso_angle":          round(features.torso_angle, 6),
        "body_orientation":     round(features.body_orientation, 6),
        "walking_direction":    round(features.walking_direction, 6),
        "motion_stability":     round(features.motion_stability, 6),
        "quality_score":        round(features.quality_score, 6),
        "confidence_score":     round(features.confidence_score, 6),
    }

    # ── Expanded feature vector ───────────────────────────────────────────
    vec = features.feature_vector
    if vec is None or len(vec) != FEATURE_VECTOR_LENGTH:
        vec = np.zeros(FEATURE_VECTOR_LENGTH, dtype=np.float32)
    for i, val in enumerate(vec):
        row[f"feature_{i + 1}"] = round(float(val), 8)

    return row


# ---------------------------------------------------------------------------
# Simple tqdm-less progress bar fallback
# ---------------------------------------------------------------------------


class _SimplePbar:
    """Minimal progress bar used when tqdm is not installed."""

    def __init__(self, total: int = 0, desc: str = "", **_kwargs: Any) -> None:
        self._total = total
        self._n = 0
        self._desc = desc
        self._t0 = time.time()

    def update(self, n: int = 1) -> None:
        self._n += n
        elapsed = time.time() - self._t0
        pct = (self._n / self._total * 100) if self._total else 0.0
        print(
            f"\r[{self._desc}] {self._n}/{self._total} ({pct:.1f}%)  "
            f"elapsed={elapsed:.0f}s",
            end="",
            flush=True,
        )

    def set_postfix_str(self, s: str) -> None:
        pass  # no-op for the simple bar

    def close(self) -> None:
        print()  # newline

    def __enter__(self) -> "_SimplePbar":
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()


def _make_pbar(total: int, desc: str, **kwargs: Any):  # type: ignore[return]
    """Return a tqdm progress bar or a minimal fallback."""
    if _TQDM_AVAILABLE:
        return tqdm(total=total, desc=desc, **kwargs)
    return _SimplePbar(total=total, desc=desc)


# ---------------------------------------------------------------------------
# Worker function for multiprocessing
# ---------------------------------------------------------------------------


def _worker_process_video(args_dict: Dict[str, Any]) -> VideoResult:
    """
    Top-level function executed in worker processes.

    Each worker builds its *own* pipeline instances (models cannot be
    shared across processes safely).  This avoids pickling model weights.

    Parameters
    ----------
    args_dict:
        Serialisable dict produced by GaitDatasetGenerator._build_worker_args().

    Returns
    -------
    VideoResult
        Outcome for the single video processed by this worker.
    """
    video_path   = Path(args_dict["video_path"])
    split        = args_dict["split"]
    label        = args_dict["activity_label"]
    window_size  = args_dict["window_size"]
    window_stride = args_dict["window_stride"]
    yolo_model   = args_dict["yolo_model"]
    yolo_conf    = args_dict["yolo_conf"]
    output_rows: List[Dict[str, Any]] = []

    t0 = time.time()
    try:
        detector = PersonDetector(model_path=yolo_model, conf_threshold=yolo_conf)
        tracker  = DeepSortTracker()
        estimator = MoveNetEstimator()
        estimator.load_model()
        analyzer  = GaitAnalyzer()
        analyzer.load()

        # Reuse the single-process logic
        rows, result = _process_video_inner(
            video_path=video_path,
            split=split,
            activity_label=label,
            window_size=window_size,
            window_stride=window_stride,
            detector=detector,
            tracker=tracker,
            estimator=estimator,
            analyzer=analyzer,
        )
        output_rows.extend(rows)
    except Exception as exc:
        result = VideoResult(
            video_path=str(video_path),
            split=split,
            activity_label=label,
            success=False,
            error_message=str(exc),
            processing_time_s=time.time() - t0,
        )

    result.processing_time_s = time.time() - t0

    # Return rows via a shared attribute added dynamically
    result.__dict__["_rows"] = output_rows  # type: ignore[assignment]
    return result


def _process_video_inner(
    video_path: Path,
    split: str,
    activity_label: str,
    window_size: int,
    window_stride: int,
    detector: PersonDetector,
    tracker: DeepSortTracker,
    estimator: MoveNetEstimator,
    analyzer: GaitAnalyzer,
) -> Tuple[List[Dict[str, Any]], VideoResult]:
    """
    Core video-processing logic shared by single-process and worker modes.

    Opens the video, runs the full YOLO → DeepSORT → MoveNet → GaitAnalyzer
    pipeline frame-by-frame, accumulates per-track FrameSnapshots, then
    applies sliding-window feature extraction over every confirmed track.

    Returns
    -------
    rows :
        List of flat CSV-ready row dicts.
    result :
        VideoResult summary for this video.
    """
    result = VideoResult(
        video_path=str(video_path),
        split=split,
        activity_label=activity_label,
    )

    rows: List[Dict[str, Any]] = []
    video_name = video_path.name

    # ── 1. Open video ────────────────────────────────────────────────────
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        result.success = False
        result.error_message = f"OpenCV could not open: {video_path}"
        return rows, result

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    # Re-init analyzer with correct FPS for this video
    video_analyzer = GaitAnalyzer(fps=fps)
    video_analyzer.load()

    # Reset tracker for a clean state per video
    tracker.reset()

    # Per-track frame history for sliding-window logic
    # track_id → list of (frame_index, GaitFeatures)
    track_frame_buffer: Dict[int, List[Tuple[int, GaitFeatures]]] = defaultdict(list)
    seen_tracks: set = set()

    frame_index = 0
    frames_read = 0

    # ── 2. Frame loop ────────────────────────────────────────────────────
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame_index += 1
            frames_read += 1

            # Guard: skip corrupt/blank frames
            if frame is None or frame.size == 0:
                _logger.debug(
                    "[%s] Frame %d is blank – skipping.", video_name, frame_index
                )
                continue

            # ── 2a. YOLOv8 detection ─────────────────────────────────────
            try:
                detections = detector.detect(frame)
            except Exception as exc:
                _logger.debug(
                    "[%s] Frame %d – YOLO error: %s", video_name, frame_index, exc
                )
                continue

            if not detections:
                continue

            # ── 2b. DeepSORT tracking ────────────────────────────────────
            try:
                tracks = tracker.update_tracks(detections, frame)
            except Exception as exc:
                _logger.debug(
                    "[%s] Frame %d – tracker error: %s",
                    video_name, frame_index, exc,
                )
                continue

            if not tracks:
                continue

            # ── 2c. MoveNet + GaitAnalyzer per track ─────────────────────
            for track in tracks:
                track_id, x1, y1, x2, y2 = track
                bbox = (x1, y1, x2, y2)

                # MoveNet pose estimation
                try:
                    pose_result = estimator.process_track(
                        frame, track_id, bbox, activity_label=activity_label
                    )
                except Exception as exc:
                    _logger.debug(
                        "[%s] Frame %d Track %d – MoveNet error: %s",
                        video_name, frame_index, track_id, exc,
                    )
                    continue

                if pose_result is None:
                    continue

                # GaitAnalyzer update (accumulates per-track history)
                try:
                    video_analyzer.update(
                        track_id=track_id,
                        pose_result=pose_result,
                        frame_index=frame_index,
                        timestamp=float(frame_index) / fps,
                    )
                except Exception as exc:
                    _logger.debug(
                        "[%s] Frame %d Track %d – analyzer.update error: %s",
                        video_name, frame_index, track_id, exc,
                    )
                    continue

                # Extract features for the current window
                try:
                    features = video_analyzer.extract_features(track_id)
                except Exception as exc:
                    _logger.debug(
                        "[%s] Frame %d Track %d – extract_features error: %s",
                        video_name, frame_index, track_id, exc,
                    )
                    continue

                if features is None:
                    continue

                seen_tracks.add(track_id)
                track_frame_buffer[track_id].append((frame_index, features))

            # Periodically cleanup stale tracks to keep memory bounded
            if frame_index % 100 == 0:
                video_analyzer.cleanup_expired_tracks(current_frame=frame_index)

    except Exception as exc:
        result.success = False
        result.error_message = (
            f"Unexpected error at frame {frame_index}: {exc}\n"
            f"{traceback.format_exc()}"
        )
        _logger.error(
            "[%s] Fatal error: %s", video_name, result.error_message
        )
    finally:
        cap.release()

    result.frames_processed = frames_read

    # ── 3. Sliding-window feature extraction ─────────────────────────────
    for track_id, frame_feat_list in track_frame_buffer.items():
        # Sort by frame_index (should already be ordered)
        frame_feat_list.sort(key=lambda x: x[0])
        n = len(frame_feat_list)

        if n < window_size:
            # Not enough frames: emit whatever we have as a single sample
            # to avoid silently dropping short tracks
            if n > 0:
                _, last_feat = frame_feat_list[-1]
                row = _features_to_row(last_feat, video_name, split, activity_label)
                rows.append(row)
            continue

        # Stride over the buffer
        window_starts = range(0, n - window_size + 1, window_stride)
        for start in window_starts:
            window = frame_feat_list[start: start + window_size]
            # Use the features at the last frame of the window
            _, last_feat = window[-1]
            row = _features_to_row(last_feat, video_name, split, activity_label)
            rows.append(row)

    result.tracks_processed = len(seen_tracks)
    result.samples_generated = len(rows)
    return rows, result


# ---------------------------------------------------------------------------
# GaitDatasetGenerator
# ---------------------------------------------------------------------------


class GaitDatasetGenerator:
    """
    Production-quality ML dataset generator for the Gait-Aware Threat
    Assessment Framework.

    Drives the complete YOLO → DeepSORT → MoveNet → GaitAnalyzer pipeline
    over an entire UCF-Crime-compatible dataset directory and exports
    ML-ready CSV datasets with per-video checkpointing.

    Parameters
    ----------
    dataset_root :
        Root of the dataset archive (contains Train/ and/or Test/ splits).
    output_dir :
        Directory where all output artefacts are written.
    splits :
        Which splits to process: ``"Train"``, ``"Test"``, or ``"Both"``.
    window_size :
        Sliding-window size in frames (default 30).
    window_stride :
        Stride between consecutive windows (default 1).
    yolo_model :
        Path/name of the YOLOv8 weights file (default ``"yolov8n.pt"``).
    yolo_conf :
        YOLO detection confidence threshold (default 0.40).
    num_workers :
        Number of parallel worker processes (default 1 = single-process).
    resume :
        If True, skip videos already recorded in processed_videos.json.
    verbose :
        Enable DEBUG-level logging.

    Example
    -------
    >>> gen = GaitDatasetGenerator(
    ...     dataset_root=Path("/content/drive/MyDrive/UCF-Crime"),
    ...     output_dir=Path("datasets/features"),
    ...     splits="Both",
    ...     window_size=30,
    ...     window_stride=1,
    ... )
    >>> gen.process_dataset()
    >>> gen.export_csv()
    >>> gen.generate_statistics()
    >>> gen.cleanup()
    """

    def __init__(
        self,
        dataset_root: Path,
        output_dir: Path = Path("datasets/features"),
        splits: str = "Both",
        window_size: int = 30,
        window_stride: int = 1,
        yolo_model: str = "yolov8n.pt",
        yolo_conf: float = 0.40,
        num_workers: int = 1,
        resume: bool = False,
        verbose: bool = False,
    ) -> None:
        # ── Validate parameters ───────────────────────────────────────────
        if not dataset_root.exists():
            raise FileNotFoundError(
                f"dataset_root does not exist: {dataset_root}"
            )
        if splits not in _VALID_SPLITS:
            raise ValueError(
                f"splits must be one of {_VALID_SPLITS!r}; got {splits!r}"
            )
        if window_size < 2:
            raise ValueError("window_size must be >= 2.")
        if window_stride < 1:
            raise ValueError("window_stride must be >= 1.")
        if num_workers < 1:
            raise ValueError("num_workers must be >= 1.")

        self._dataset_root  = dataset_root.resolve()
        self._output_dir    = output_dir.resolve()
        self._splits        = splits
        self._window_size   = window_size
        self._window_stride = window_stride
        self._yolo_model    = yolo_model
        self._yolo_conf     = yolo_conf
        self._num_workers   = num_workers
        self._resume        = resume
        self._verbose       = verbose

        # ── Output paths ──────────────────────────────────────────────────
        self._output_dir.mkdir(parents=True, exist_ok=True)
        self._train_csv_path  = self._output_dir / "train_features.csv"
        self._test_csv_path   = self._output_dir / "test_features.csv"
        self._stats_json_path = self._output_dir / "feature_statistics.json"
        self._log_path        = self._output_dir / "processing_log.txt"
        self._checkpoint_path = self._output_dir / "processed_videos.json"

        # ── Logger ────────────────────────────────────────────────────────
        global _logger
        _logger = _build_logger(
            "gait.dataset_generator",
            log_file=self._log_path,
            verbose=verbose,
        )

        # ── Pipeline components (loaded once, reused for all videos) ──────
        # Only instantiated in single-process mode; workers build their own.
        self._detector:  Optional[PersonDetector]   = None
        self._tracker:   Optional[DeepSortTracker]  = None
        self._estimator: Optional[MoveNetEstimator] = None
        self._analyzer:  Optional[GaitAnalyzer]     = None

        # ── In-memory row accumulator ─────────────────────────────────────
        self._train_rows: List[Dict[str, Any]] = []
        self._test_rows:  List[Dict[str, Any]] = []

        # ── Aggregate stats ───────────────────────────────────────────────
        self._stats = DatasetStats()

        # ── Checkpoint: set of video paths already processed ─────────────
        self._processed_set: set = set()

        _logger.info("=" * 70)
        _logger.info("GaitDatasetGenerator initializing …")
        _logger.info("  dataset_root  : %s", self._dataset_root)
        _logger.info("  output_dir    : %s", self._output_dir)
        _logger.info("  splits        : %s", self._splits)
        _logger.info("  window_size   : %d frames", self._window_size)
        _logger.info("  window_stride : %d frames", self._window_stride)
        _logger.info("  yolo_model    : %s", self._yolo_model)
        _logger.info("  yolo_conf     : %.2f", self._yolo_conf)
        _logger.info("  num_workers   : %d", self._num_workers)
        _logger.info("  resume        : %s", self._resume)
        _logger.info("=" * 70)

    # -----------------------------------------------------------------------
    # Public API – Lifecycle
    # -----------------------------------------------------------------------

    def _load_pipeline(self) -> None:
        """
        Load all pipeline components exactly once.

        Only called in single-process mode.  Worker processes instantiate
        their own pipeline instances to avoid cross-process model sharing.
        """
        if self._detector is not None:
            return  # already loaded

        _logger.info("Loading pipeline components (single-process mode) …")

        self._detector  = PersonDetector(
            model_path=self._yolo_model,
            conf_threshold=self._yolo_conf,
        )
        self._tracker   = DeepSortTracker()
        self._estimator = MoveNetEstimator()
        self._estimator.load_model()
        self._analyzer  = GaitAnalyzer()
        self._analyzer.load()

        _logger.info("Pipeline ready.")

    # -----------------------------------------------------------------------
    # Public API – Checkpointing
    # -----------------------------------------------------------------------

    def resume_processing(self) -> None:
        """
        Load the checkpoint file and populate the set of already-processed
        video paths so they are skipped on the next run.

        Safe to call even if no checkpoint file exists.
        """
        if not self._checkpoint_path.exists():
            _logger.info(
                "No checkpoint file found at %s – starting fresh.",
                self._checkpoint_path,
            )
            return

        try:
            data = json.loads(self._checkpoint_path.read_text(encoding="utf-8"))
            self._processed_set = set(data.get("processed", []))
            _logger.info(
                "Checkpoint loaded: %d video(s) already processed.",
                len(self._processed_set),
            )
        except Exception as exc:
            _logger.warning(
                "Could not parse checkpoint file: %s – ignoring.", exc
            )

    def _save_checkpoint(self) -> None:
        """Persist the set of processed videos to processed_videos.json."""
        try:
            payload = {"processed": sorted(self._processed_set)}
            self._checkpoint_path.write_text(
                json.dumps(payload, indent=2), encoding="utf-8"
            )
        except Exception as exc:
            _logger.warning("Could not save checkpoint: %s", exc)

    # -----------------------------------------------------------------------
    # Public API – Video-level processing
    # -----------------------------------------------------------------------

    def process_video(
        self,
        video_path: Path,
        label: str,
        split: str = "unknown",
    ) -> VideoResult:
        """
        Process a single video file through the full pipeline.

        Parameters
        ----------
        video_path :
            Absolute path to the video file.
        label :
            Activity label string (e.g. ``"Robbery"``).
        split :
            Dataset split (``"Train"`` or ``"Test"``).

        Returns
        -------
        VideoResult
            Processing outcome including sample counts and any error messages.
        """
        str_path = str(video_path)

        # ── Skip if already checkpointed ─────────────────────────────────
        if self._resume and str_path in self._processed_set:
            self._stats.videos_skipped += 1
            _logger.info("SKIP (checkpoint): %s", video_path.name)
            return VideoResult(
                video_path=str_path,
                split=split,
                activity_label=label,
                success=True,
                error_message="skipped (checkpoint)",
            )

        _logger.info(
            "Processing  %-12s  %-16s  %s",
            split, label, video_path.name,
        )

        # ── Ensure pipeline is loaded (single-process path) ───────────────
        if self._num_workers == 1:
            self._load_pipeline()
            assert self._detector  is not None
            assert self._tracker   is not None
            assert self._estimator is not None
            assert self._analyzer  is not None

            rows, result = _process_video_inner(
                video_path=video_path,
                split=split,
                activity_label=label,
                window_size=self._window_size,
                window_stride=self._window_stride,
                detector=self._detector,
                tracker=self._tracker,
                estimator=self._estimator,
                analyzer=self._analyzer,
            )
        else:
            # Multiprocessing: let the worker build its own pipeline
            worker_args = self._build_worker_args(video_path, label, split)
            result = _worker_process_video(worker_args)
            rows = result.__dict__.pop("_rows", [])

        # ── Route rows to the correct split accumulator ───────────────────
        if split.lower() == "train":
            self._train_rows.extend(rows)
        elif split.lower() == "test":
            self._test_rows.extend(rows)
        else:
            # Unknown split: go to train by default
            self._train_rows.extend(rows)

        # ── Update aggregate stats ────────────────────────────────────────
        if result.success:
            self._stats.videos_processed     += 1
            self._stats.frames_processed     += result.frames_processed
            self._stats.tracks_processed     += result.tracks_processed
            self._stats.feature_vectors_generated += result.samples_generated
            self._stats.samples_per_split[split] += result.samples_generated
            self._stats.samples_per_activity[label] += result.samples_generated
            # Mark as checkpointed
            self._processed_set.add(str_path)
            self._save_checkpoint()
        else:
            self._stats.videos_failed += 1
            _logger.error(
                "FAILED  %s  [%s]", video_path.name, result.error_message
            )

        return result

    def _build_worker_args(
        self,
        video_path: Path,
        label: str,
        split: str,
    ) -> Dict[str, Any]:
        """Build a serialisable argument dict for the worker process."""
        return {
            "video_path":       str(video_path),
            "split":            split,
            "activity_label":   label,
            "window_size":      self._window_size,
            "window_stride":    self._window_stride,
            "yolo_model":       self._yolo_model,
            "yolo_conf":        self._yolo_conf,
        }

    # -----------------------------------------------------------------------
    # Public API – Directory / dataset-level processing
    # -----------------------------------------------------------------------

    def process_directory(self, directory: Path) -> List[VideoResult]:
        """
        Process all video files found (non-recursively) in *directory*.

        The directory name is used as the activity label.
        The parent directory name is used as the split.

        Parameters
        ----------
        directory :
            Path to a single activity sub-directory (e.g. Train/Robbery/).

        Returns
        -------
        List[VideoResult]
        """
        split, label = _infer_split_and_label(directory, self._dataset_root)

        video_files = sorted(
            p for p in directory.iterdir()
            if p.is_file() and _is_video_file(p)
        )

        if not video_files:
            _logger.info(
                "No video files found in %s – skipping directory.", directory
            )
            return []

        results: List[VideoResult] = []
        with _make_pbar(
            total=len(video_files),
            desc=f"{split}/{label}",
            unit="video",
            leave=False,
        ) as pbar:
            for vp in video_files:
                result = self.process_video(vp, label=label, split=split)
                results.append(result)
                pbar.update(1)
                pbar.set_postfix_str(
                    f"samples={self._stats.feature_vectors_generated}"
                )

        return results

    def process_dataset(self, root_dataset: Optional[Path] = None) -> DatasetStats:
        """
        Iterate the entire dataset directory tree and process every video.

        Automatically discovers all activity sub-directories under each
        requested split and calls :meth:`process_directory` for each one.

        Parameters
        ----------
        root_dataset :
            Override the dataset root set at construction time.  Useful
            when calling programmatically with a different root.

        Returns
        -------
        DatasetStats
            Aggregate processing statistics.
        """
        root = (root_dataset or self._dataset_root).resolve()
        t_start = time.time()

        if self._resume:
            self.resume_processing()

        # Determine which splits to process
        if self._splits == "Both":
            target_splits = ["Train", "Test"]
        else:
            target_splits = [self._splits]

        # Collect all (split, label, directory) tuples
        tasks: List[Tuple[str, str, Path]] = []
        for split_name in target_splits:
            split_dir = root / split_name
            if not split_dir.exists():
                _logger.warning(
                    "Split directory not found: %s – skipping.", split_dir
                )
                continue
            for activity_dir in sorted(split_dir.iterdir()):
                if activity_dir.is_dir():
                    tasks.append((split_name, activity_dir.name, activity_dir))

        if not tasks:
            _logger.error(
                "No activity directories found under %s – nothing to process.",
                root,
            )
            return self._stats

        total_videos = sum(
            len([f for f in d.iterdir() if f.is_file() and _is_video_file(f)])
            for _, _, d in tasks
        )
        _logger.info(
            "Found %d activity director(ies), ~%d total videos.",
            len(tasks), total_videos,
        )

        # ── Single-process mode ───────────────────────────────────────────
        if self._num_workers == 1:
            with _make_pbar(
                total=total_videos,
                desc="Dataset",
                unit="video",
            ) as outer_pbar:
                for split_name, label, activity_dir in tasks:
                    _logger.info(
                        "── %s / %s ──────────────────────────", split_name, label
                    )
                    video_files = sorted(
                        p for p in activity_dir.iterdir()
                        if p.is_file() and _is_video_file(p)
                    )
                    for vp in video_files:
                        result = self.process_video(vp, label=label, split=split_name)
                        outer_pbar.update(1)
                        outer_pbar.set_postfix_str(
                            f"samples={self._stats.feature_vectors_generated}  "
                            f"failed={self._stats.videos_failed}"
                        )

        # ── Multiprocessing mode ──────────────────────────────────────────
        else:
            all_video_tasks: List[Dict[str, Any]] = []
            for split_name, label, activity_dir in tasks:
                for vp in sorted(
                    p for p in activity_dir.iterdir()
                    if p.is_file() and _is_video_file(p)
                ):
                    str_path = str(vp)
                    if self._resume and str_path in self._processed_set:
                        self._stats.videos_skipped += 1
                        continue
                    all_video_tasks.append(
                        self._build_worker_args(vp, label, split_name)
                    )

            _logger.info(
                "Launching %d worker(s) for %d video(s) …",
                self._num_workers, len(all_video_tasks),
            )

            with multiprocessing.Pool(processes=self._num_workers) as pool:
                with _make_pbar(
                    total=len(all_video_tasks),
                    desc="Dataset (MP)",
                    unit="video",
                ) as pbar:
                    for result in pool.imap_unordered(
                        _worker_process_video, all_video_tasks
                    ):
                        rows = result.__dict__.pop("_rows", [])
                        split_name = result.split
                        if split_name.lower() == "train":
                            self._train_rows.extend(rows)
                        else:
                            self._test_rows.extend(rows)

                        if result.success:
                            self._stats.videos_processed     += 1
                            self._stats.frames_processed     += result.frames_processed
                            self._stats.tracks_processed     += result.tracks_processed
                            self._stats.feature_vectors_generated += result.samples_generated
                            self._stats.samples_per_split[split_name] += result.samples_generated
                            self._stats.samples_per_activity[result.activity_label] += result.samples_generated
                            self._processed_set.add(result.video_path)
                            self._save_checkpoint()
                        else:
                            self._stats.videos_failed += 1
                            _logger.error(
                                "FAILED  %s  [%s]",
                                Path(result.video_path).name,
                                result.error_message,
                            )
                        pbar.update(1)
                        pbar.set_postfix_str(
                            f"samples={self._stats.feature_vectors_generated}"
                        )

        self._stats.processing_time_s = time.time() - t_start
        return self._stats

    # -----------------------------------------------------------------------
    # Public API – Output export
    # -----------------------------------------------------------------------

    def save_feature_vector(self) -> None:
        """
        Convenience alias: write all accumulated rows to disk.

        Calls :meth:`export_csv` and :meth:`generate_statistics`.
        """
        self.export_csv()
        self.generate_statistics()

    def export_csv(self) -> Tuple[Optional[Path], Optional[Path]]:
        """
        Write the accumulated feature rows to train_features.csv and
        test_features.csv.

        The feature_vector (67 floats) is expanded into individual columns
        feature_1 … feature_67.

        Returns
        -------
        train_path, test_path :
            Paths to the written CSV files.  A value of None means no rows
            were available for that split.
        """
        train_path: Optional[Path] = None
        test_path:  Optional[Path] = None

        def _write(rows: List[Dict[str, Any]], csv_path: Path) -> Optional[Path]:
            if not rows:
                _logger.warning(
                    "No rows to write for %s – skipping.", csv_path.name
                )
                return None
            csv_path.parent.mkdir(parents=True, exist_ok=True)
            with open(csv_path, "w", newline="", encoding="utf-8") as fh:
                writer = csv.DictWriter(fh, fieldnames=_ALL_COLUMNS, extrasaction="ignore")
                writer.writeheader()
                writer.writerows(rows)
            _logger.info(
                "Exported %d rows → %s", len(rows), csv_path
            )
            return csv_path

        train_path = _write(self._train_rows, self._train_csv_path)
        test_path  = _write(self._test_rows,  self._test_csv_path)
        return train_path, test_path

    def create_train_validation_test_split(
        self,
        val_ratio: float = 0.15,
        random_seed: int = 42,
    ) -> Tuple[Optional[Path], Optional[Path], Optional[Path]]:
        """
        Split the training rows into train / validation / test subsets and
        write them to separate CSV files.

        Parameters
        ----------
        val_ratio :
            Fraction of training rows to reserve for validation (default 0.15).
        random_seed :
            Random seed for reproducible shuffling.

        Returns
        -------
        (train_path, val_path, test_path)
            Paths to the written CSV files.
        """
        import random
        rng = random.Random(random_seed)

        rows = list(self._train_rows)
        rng.shuffle(rows)

        n_val = int(len(rows) * val_ratio)
        val_rows   = rows[:n_val]
        train_rows = rows[n_val:]

        val_csv_path = self._output_dir / "val_features.csv"

        def _write(r: List[Dict[str, Any]], p: Path) -> Optional[Path]:
            if not r:
                return None
            p.parent.mkdir(parents=True, exist_ok=True)
            with open(p, "w", newline="", encoding="utf-8") as fh:
                writer = csv.DictWriter(fh, fieldnames=_ALL_COLUMNS, extrasaction="ignore")
                writer.writeheader()
                writer.writerows(r)
            _logger.info("Split export %d rows → %s", len(r), p)
            return p

        tp = _write(train_rows, self._train_csv_path)
        vp = _write(val_rows,   val_csv_path)
        ep = _write(self._test_rows, self._test_csv_path)
        return tp, vp, ep

    def generate_statistics(self) -> Path:
        """
        Compute per-feature statistics (mean, std, min, max, percentiles)
        over all accumulated rows and write feature_statistics.json.

        The statistics are also stored in ``self._stats.feature_stats``
        for programmatic access.

        Returns
        -------
        Path
            Path to the written JSON file.
        """
        all_rows = self._train_rows + self._test_rows

        if not all_rows:
            _logger.warning("No rows available – statistics not generated.")
            return self._stats_json_path

        # Collect numeric arrays per feature column
        feature_arrays: Dict[str, List[float]] = defaultdict(list)
        for row in all_rows:
            for col in _SCALAR_COLUMNS + _VECTOR_COLUMNS:
                v = row.get(col)
                if v is not None and isinstance(v, (int, float)):
                    feature_arrays[col].append(float(v))

        stats: Dict[str, Any] = {
            "dataset_root":   str(self._dataset_root),
            "total_samples":  len(all_rows),
            "train_samples":  len(self._train_rows),
            "test_samples":   len(self._test_rows),
            "window_size":    self._window_size,
            "window_stride":  self._window_stride,
            "feature_vector_length": FEATURE_VECTOR_LENGTH,
            "samples_per_activity": dict(self._stats.samples_per_activity),
            "samples_per_split":    dict(self._stats.samples_per_split),
            "features": {},
        }

        for col, values in feature_arrays.items():
            arr = np.array(values, dtype=np.float64)
            stats["features"][col] = {
                "mean":   float(np.mean(arr)),
                "std":    float(np.std(arr)),
                "min":    float(np.min(arr)),
                "max":    float(np.max(arr)),
                "p25":    float(np.percentile(arr, 25)),
                "p50":    float(np.percentile(arr, 50)),
                "p75":    float(np.percentile(arr, 75)),
                "n":      int(arr.size),
            }

        self._stats.feature_stats = stats

        self._stats_json_path.parent.mkdir(parents=True, exist_ok=True)
        self._stats_json_path.write_text(
            json.dumps(stats, indent=2), encoding="utf-8"
        )
        _logger.info("Statistics → %s", self._stats_json_path)
        return self._stats_json_path

    # -----------------------------------------------------------------------
    # Public API – Summary and cleanup
    # -----------------------------------------------------------------------

    def print_summary(self) -> None:
        """Print a formatted final summary to stdout and the log."""
        s = self._stats
        sep = "=" * 70

        lines = [
            sep,
            "  GAIT DATASET GENERATOR — FINAL SUMMARY",
            sep,
            f"  Videos processed   : {s.videos_processed:>8,d}",
            f"  Videos failed      : {s.videos_failed:>8,d}",
            f"  Videos skipped     : {s.videos_skipped:>8,d}",
            f"  Frames processed   : {s.frames_processed:>8,d}",
            f"  Tracks processed   : {s.tracks_processed:>8,d}",
            f"  Feature vectors    : {s.feature_vectors_generated:>8,d}",
            f"  Processing time    : {s.processing_time_s:>8.1f}s "
            f"({s.processing_time_s / 60:.1f} min)",
            sep,
            "  Samples per split:",
        ]
        for k, v in sorted(s.samples_per_split.items()):
            lines.append(f"    {k:<20} {v:>8,d}")
        lines.append("  Samples per activity:")
        for k, v in sorted(s.samples_per_activity.items()):
            lines.append(f"    {k:<20} {v:>8,d}")
        lines.append(sep)
        lines.append(f"  Train CSV : {self._train_csv_path}")
        lines.append(f"  Test CSV  : {self._test_csv_path}")
        lines.append(f"  Stats     : {self._stats_json_path}")
        lines.append(f"  Log       : {self._log_path}")
        lines.append(sep)

        summary_text = "\n".join(lines)
        print(summary_text)
        _logger.info(summary_text)

    def cleanup(self) -> None:
        """
        Release pipeline resources and flush any remaining log handlers.

        Safe to call multiple times.
        """
        # Nothing explicit to release in single-process mode since
        # PersonDetector/DeepSortTracker/MoveNetEstimator have no explicit
        # close() methods; GC handles them.  We only flush log handlers.
        for handler in _logger.handlers:
            try:
                handler.flush()
            except Exception:
                pass
        _logger.info("GaitDatasetGenerator cleanup complete.")

# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="gait_dataset_generator",
        description=(
            "Generate ML-ready gait feature datasets from a UCF-Crime-style "
            "video archive using the YOLO→DeepSORT→MoveNet→GaitAnalyzer pipeline."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    parser.add_argument(
        "--dataset-root", "-d",
        required=True,
        metavar="DIR",
        help="Root directory of the video dataset (contains Train/ and/or Test/).",
    )
    parser.add_argument(
        "--output-dir", "-o",
        default="datasets/features",
        metavar="DIR",
        help="Directory where CSV files, statistics, and logs are written.",
    )
    parser.add_argument(
        "--split", "-s",
        choices=list(_VALID_SPLITS),
        default="Both",
        help="Which dataset split(s) to process.",
    )
    parser.add_argument(
        "--window-size", "-w",
        type=int,
        default=30,
        metavar="N",
        help="Sliding-window size in frames.",
    )
    parser.add_argument(
        "--window-stride",
        type=int,
        default=1,
        metavar="N",
        help="Stride between consecutive sliding windows (frames).",
    )
    parser.add_argument(
        "--model", "-m",
        default="yolov8n.pt",
        metavar="WEIGHTS",
        help="YOLOv8 model weights path or name.",
    )
    parser.add_argument(
        "--conf", "-c",
        type=float,
        default=0.40,
        metavar="FLOAT",
        help="YOLO detection confidence threshold [0, 1].",
    )
    parser.add_argument(
        "--resume", "-r",
        action="store_true",
        help="Resume from checkpoint; skip already-processed videos.",
    )
    parser.add_argument(
        "--workers", "-n",
        type=int,
        default=1,
        metavar="N",
        help="Number of parallel worker processes (1 = single-process).",
    )
    parser.add_argument(
        "--val-ratio",
        type=float,
        default=0.15,
        metavar="FLOAT",
        help="Fraction of training data to use as validation split.",
    )
    parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="Enable DEBUG-level logging.",
    )

    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Entry point for the CLI."""
    args = _parse_args(argv)

    dataset_root = Path(args.dataset_root)
    output_dir   = Path(args.output_dir)

    if not dataset_root.exists():
        print(f"[ERROR] dataset_root does not exist: {dataset_root}", file=sys.stderr)
        return 1
    if not 0.0 <= args.conf <= 1.0:
        print("[ERROR] --conf must be in [0.0, 1.0]", file=sys.stderr)
        return 1
    if not 0.0 < args.val_ratio < 1.0:
        print("[ERROR] --val-ratio must be in (0, 1)", file=sys.stderr)
        return 1

    try:
        gen = GaitDatasetGenerator(
            dataset_root=dataset_root,
            output_dir=output_dir,
            splits=args.split,
            window_size=args.window_size,
            window_stride=args.window_stride,
            yolo_model=args.model,
            yolo_conf=args.conf,
            num_workers=args.workers,
            resume=args.resume,
            verbose=args.verbose,
        )

        # Process the full dataset
        gen.process_dataset()

        # Export CSVs and compute statistics
        gen.save_feature_vector()

        # Optional train/val split
        if args.val_ratio > 0.0:
            gen.create_train_validation_test_split(val_ratio=args.val_ratio)

        # Print final summary
        gen.print_summary()

        gen.cleanup()
        return 0

    except KeyboardInterrupt:
        print("\n[INFO] Interrupted by user — saving checkpoint.", file=sys.stderr)
        return 130
    except Exception as exc:
        print(f"[FATAL] Unexpected error: {exc}", file=sys.stderr)
        traceback.print_exc()
        return 2


if __name__ == "__main__":
    sys.exit(main())
