"""
main_pipeline.py
----------------
Integration pipeline:
    YOLOv8 Person Detection
    → DeepSORT Multi-Object Tracking
    → MoveNet Pose Estimation
    → Gait Feature Extraction
    → Annotated Output Video

Architecture
~~~~~~~~~~~~
┌─────────────────────────────────────────────────────────────────────────────┐
│  Video File                                                                  │
│      │                                                                       │
│      ▼                                                                       │
│  OpenCV VideoCapture  ──► frame (BGR np.ndarray)                            │
│      │                                                                       │
│      ▼                                                                       │
│  PersonDetector.detect(frame)                                                │
│      │  returns: [[x1, y1, x2, y2, confidence], ...]                        │
│      │                                                                       │
│      ▼                                                                       │
│  DeepSortTracker.update_tracks(detections, frame)                            │
│      │  returns: [(track_id, x1, y1, x2, y2), ...]                          │
│      │                                                                       │
│      ▼                                                                       │
│  MoveNetEstimator.process_track(frame, track_id, bbox)                       │
│      │  returns: PoseResult | None                                           │
│      │                                                                       │
│      ▼   [NEW]                                                               │
│  GaitAnalyzer.update(track_id, pose_result)                                  │
│      │  maintains per-track keypoint history (60-frame buffer)              │
│      ▼   [NEW]                                                               │
│  GaitAnalyzer.extract_features(track_id)                                     │
│      │  returns: GaitFeatures | None                                        │
│      │  (67 float32 features for Activity Recognition / Threat Scoring)     │
│      │                                                                       │
│      ▼                                                                       │
│  MoveNetEstimator.annotate_track(frame, pose_result)                         │
│      │  draws: bbox, skeleton, keypoints, 5-line gait HUD                  │
│      │                                                                       │
│      ▼                                                                       │
│  OpenCV VideoWriter  ──► output .mp4                                        │
└─────────────────────────────────────────────────────────────────────────────┘

Per-person HUD overlay
~~~~~~~~~~~~~~~~~~~~~~
    ┌──────────────────┐
    │ ID: 1            │
    │ Pose: Active     │
    │ Speed: 1.25 bl/s │
    │ Cadence: 102 spm │
    │ Threat: Pending  │
    └──────────────────┘

Usage
~~~~~
    python src/main_pipeline.py \\
        --input  datasets/videos/test.mp4 \\
        --output outputs/tracked_video.mp4 \\
        --model  yolov8n.pt \\
        --conf   0.40

    # Disable MoveNet (fall back to bounding-box-only mode):
    python src/main_pipeline.py --input ... --no-pose

    # Disable gait analysis (keeps MoveNet, skips feature extraction):
    python src/main_pipeline.py --input ... --no-gait

Dependencies
~~~~~~~~~~~~
    pip install ultralytics opencv-python deep-sort-realtime
    pip install tensorflow-cpu tensorflow-hub   # for MoveNet
    pip install scipy                           # for step symmetry (Hilbert)

PEP 8 compliant.  Type-checked with mypy (--strict).
"""

from __future__ import annotations

# ---------------------------------------------------------------------------
# Standard library
# ---------------------------------------------------------------------------
import argparse
import logging
import sys
import time
from collections import deque
from pathlib import Path
from typing import Deque, Iterator, List, Optional, Sequence, Tuple

# ---------------------------------------------------------------------------
# Third-party
# ---------------------------------------------------------------------------
import cv2
import numpy as np

# ---------------------------------------------------------------------------
# Project modules  (existing APIs – do NOT modify their signatures)
# ---------------------------------------------------------------------------
_SRC = Path(__file__).resolve().parent
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from detection.yolo_detector import PersonDetector          # noqa: E402
from tracking.deepsort_tracker import DeepSortTracker       # noqa: E402

# [NEW] MoveNet pose estimation – imported here so the rest of the file can
# use PoseResult as a type annotation without a forward reference.
from pose.movenet_estimator import (                        # noqa: E402
    MoveNetEstimator,
    PoseResult,
)

# [NEW] Gait feature extraction module
from gait.gait_analyzer import (                            # noqa: E402
    GaitAnalyzer,
    GaitFeatures,
)

# ---------------------------------------------------------------------------
# Type aliases (mirrors the aliases in the imported modules)
# ---------------------------------------------------------------------------

Frame      = np.ndarray                        # raw BGR frame from OpenCV
Detection  = List[float]                       # [x1, y1, x2, y2, confidence]
Detections = List[Detection]                   # all detections for one frame
Track      = Tuple[int, int, int, int, int]    # (track_id, x1, y1, x2, y2)
Tracks     = List[Track]

# ---------------------------------------------------------------------------
# Module-level constants
# ---------------------------------------------------------------------------

DEFAULT_MODEL: str   = "yolov8n.pt"
DEFAULT_CONF: float  = 0.40
_FPS_WINDOW: int     = 30       # rolling-average window for FPS display

# ── Visual style (bounding-box-only fallback mode) ────────────────────────
_FONT            = cv2.FONT_HERSHEY_SIMPLEX
_BOX_COLOR       = (0, 200, 255)     # amber – bounding boxes
_ID_BG_COLOR     = (0, 200, 255)     # filled pill behind the ID label
_ID_TEXT_COLOR   = (0, 0, 0)         # black text over the coloured pill
_HUD_COLOR       = (255, 255, 255)   # white – overlay text (count, FPS)
_FPS_COLOR       = (100, 255, 100)   # soft green – FPS counter
_BOX_THICKNESS   = 2
_FONT_SCALE_ID   = 0.60
_FONT_SCALE_HUD  = 0.75
_TEXT_THICKNESS  = 2

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------


def _configure_logging(level: int = logging.INFO) -> logging.Logger:
    """Set up a named logger with a consistent format.

    Returns a module-level logger named ``main_pipeline``.  Calling this
    function multiple times is safe – duplicate handlers are avoided.
    """
    _logger = logging.getLogger("main_pipeline")
    if _logger.handlers:
        return _logger                          # already configured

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
# MainPipeline
# ---------------------------------------------------------------------------


class MainPipeline:
    """
    End-to-end pipeline: video → YOLO detection → DeepSORT tracking
    → MoveNet pose estimation → annotated output video.

    Typical usage
    ~~~~~~~~~~~~~
    >>> pipeline = MainPipeline(
    ...     input_path="datasets/videos/test.mp4",
    ...     output_path="outputs/tracked_video.mp4",
    ... )
    >>> pipeline.initialize()
    >>> pipeline.process_video()

    Parameters
    ----------
    input_path:
        Absolute or relative path to the source video file.
    output_path:
        Where the annotated video will be saved.  If ``None`` the pipeline
        writes ``<input_stem>_tracked.<input_suffix>`` next to the input.
    model_path:
        YOLOv8 weights file (e.g. ``yolov8n.pt``).  Ultralytics will
        download the file automatically if it is not present locally.
    conf_threshold:
        Detection confidence threshold forwarded to ``PersonDetector``.
    max_age:
        Maximum number of frames a lost track is kept alive in DeepSORT.
    min_hits:
        Minimum consecutive detections before a track is confirmed.
    iou_threshold:
        IoU threshold used by DeepSORT for association.
    enable_pose:
        If ``True`` (default), run MoveNet pose estimation on every track.
        Set to ``False`` for bounding-box-only mode (faster, no TF dep).
    enable_gait:
        If ``True`` (default), run GaitAnalyzer on every track that has a
        valid PoseResult.  Set to ``False`` to skip gait feature extraction.
    gait_history_length:
        Number of past frames retained per track in GaitAnalyzer.
        Default: 60 (≈ 2 seconds at 30 fps – covers 2 full gait cycles).
    movenet_model_path:
        Optional path to a local MoveNet SavedModel directory.  When None,
        the model is downloaded from TensorFlow Hub on first run.
    kp_threshold:
        Per-keypoint confidence threshold forwarded to MoveNetEstimator.
    display:
        If ``True``, open a live preview window (press **Q** to quit early).
    """

    # Window title for the optional live preview
    _WINDOW_NAME = "Gait-Aware Tracker  -  press Q to quit"

    def __init__(
        self,
        input_path: str,
        output_path: Optional[str] = None,
        model_path: str = DEFAULT_MODEL,
        conf_threshold: float = DEFAULT_CONF,
        max_age: int = 30,
        min_hits: int = 3,
        iou_threshold: float = 0.3,
        # MoveNet parameters
        enable_pose: bool = True,
        movenet_model_path: Optional[str] = None,
        kp_threshold: float = 0.25,
        # [NEW] Gait analysis parameters
        enable_gait: bool = True,
        gait_history_length: int = 60,
        display: bool = False,
    ) -> None:
        # ── Paths ──────────────────────────────────────────────────────────
        self._input_path: Path  = Path(input_path)
        self._output_path: Path = self._resolve_output(output_path)

        # ── Detection & tracking hyper-params ──────────────────────────────
        self._model_path: str        = model_path
        self._conf_threshold: float  = conf_threshold
        self._max_age: int           = max_age
        self._min_hits: int          = min_hits
        self._iou_threshold: float   = iou_threshold
        self._display: bool          = display

        # ── Pose estimation parameters ────────────────────────────────────
        self._enable_pose: bool               = enable_pose
        self._movenet_model_path: Optional[str] = movenet_model_path
        self._kp_threshold: float             = kp_threshold

        # [NEW] ── Gait analysis parameters ───────────────────────────────
        self._enable_gait: bool         = enable_gait and enable_pose
        self._gait_history_length: int  = gait_history_length

        # ── Sub-components (populated by initialize()) ─────────────────────
        self._detector:       Optional[PersonDetector]      = None
        self._tracker:        Optional[DeepSortTracker]     = None
        self._pose_estimator: Optional[MoveNetEstimator]    = None
        self._gait_analyzer:  Optional[GaitAnalyzer]        = None  # [NEW]

        # ── Runtime state ──────────────────────────────────────────────────
        self._frame_times: Deque[float] = deque(maxlen=_FPS_WINDOW)

    # -----------------------------------------------------------------------
    # Public API
    # -----------------------------------------------------------------------

    def initialize(self) -> None:
        """
        Validate inputs and instantiate the detector, tracker, and pose
        estimator.

        Must be called once before :meth:`process_video` or
        :meth:`process_frame`.

        Raises
        ------
        FileNotFoundError
            If the input video file does not exist.
        RuntimeError
            If any model loading fails.
        """
        logger.info("=" * 60)
        logger.info("Main Pipeline - initialising")
        logger.info("  Input         : %s", self._input_path)
        logger.info("  Output        : %s", self._output_path)
        logger.info("  Model         : %s", self._model_path)
        logger.info("  Conf          : %.2f", self._conf_threshold)
        logger.info("  MaxAge        : %d   MinHits: %d", self._max_age, self._min_hits)
        logger.info("  Pose (MoveNet): %s", "ENABLED" if self._enable_pose else "DISABLED")
        logger.info("  Gait Analyzer : %s  (history=%d frames)",
                    "ENABLED" if self._enable_gait else "DISABLED",
                    self._gait_history_length)
        logger.info("=" * 60)

        # Validate source video before spending time loading models
        if not self._input_path.exists():
            raise FileNotFoundError(
                f"Input video not found: {self._input_path}"
            )

        # Ensure the output directory exists
        self._output_path.parent.mkdir(parents=True, exist_ok=True)

        # ── 1. Person detector (YOLOv8) ────────────────────────────────────
        logger.info("Loading PersonDetector …")
        self._detector = PersonDetector(
            model_path=self._model_path,
            conf_threshold=self._conf_threshold,
        )
        logger.info("PersonDetector ready.")

        # ── 2. DeepSORT tracker ────────────────────────────────────────────
        logger.info("Loading DeepSortTracker …")
        self._tracker = DeepSortTracker(
            max_age=self._max_age,
            min_hits=self._min_hits,
            iou_threshold=self._iou_threshold,
        )
        logger.info("DeepSortTracker ready.")

        # ── 3. MoveNet pose estimator ─────────────────────────────────────
        if self._enable_pose:
            logger.info("Loading MoveNetEstimator …")
            self._pose_estimator = MoveNetEstimator(
                model_path=self._movenet_model_path,
                kp_threshold=self._kp_threshold,
            )
            try:
                self._pose_estimator.load_model()
                logger.info("MoveNetEstimator ready.")
            except RuntimeError as exc:
                # Graceful degradation: warn and disable pose rather than crash
                logger.warning(
                    "MoveNet failed to load (%s).  "
                    "Running in bounding-box-only mode.", exc
                )
                self._pose_estimator = None
                self._enable_pose    = False
                self._enable_gait    = False

        # [NEW] ── 4. Gait analyzer ────────────────────────────────────────
        if self._enable_gait:
            logger.info("Initializing GaitAnalyzer …")
            self._gait_analyzer = GaitAnalyzer(
                history_length=self._gait_history_length,
                conf_threshold=self._kp_threshold,
                fps=30.0,          # updated after video is opened in process_video
                stale_frames=90,
                ema_alpha=0.2,
            )
            self._gait_analyzer.load()
            logger.info("GaitAnalyzer ready.")

    def process_frame(
        self,
        frame: Frame,
        frame_id: int = 0,
    ) -> Tuple[Tracks, List[Optional[PoseResult]], List[Optional[GaitFeatures]], float]:
        """
        Run detection + tracking + pose estimation + gait extraction on one frame.

        Parameters
        ----------
        frame:
            A single BGR image as a ``numpy.ndarray``.
        frame_id:
            1-based frame counter from the video reader (used by GaitAnalyzer
            for stale-track detection and temporal feature alignment).

        Returns
        -------
        tracks:
            Confirmed track list: ``[(track_id, x1, y1, x2, y2), ...]``.
        pose_results:
            Per-track PoseResult (or None if pose is disabled / failed).
            Parallel list: ``pose_results[i]`` corresponds to ``tracks[i]``.
        gait_features:
            Per-track GaitFeatures (or None if gait is disabled / insufficient
            history).  Parallel list aligned with *tracks* and *pose_results*.
        elapsed:
            Wall-clock seconds taken for this frame.

        Raises
        ------
        RuntimeError
            If :meth:`initialize` has not been called yet.
        """
        if self._detector is None or self._tracker is None:
            raise RuntimeError(
                "Pipeline not initialised.  Call initialize() first."
            )

        t0: float = time.perf_counter()

        # ── Step 1: YOLO person detection ──────────────────────────────────
        detections: Detections = self._detector.detect(frame)

        # ── Step 2: DeepSORT tracking ──────────────────────────────────────
        tracks: Tracks = self._tracker.update_tracks(detections, frame)

        # ── Step 3: MoveNet pose estimation per track ──────────────────────
        # Run only on *confirmed* tracks to avoid wasting CPU on tentative
        # / noisy detections.
        pose_results: List[Optional[PoseResult]] = []

        if self._enable_pose and self._pose_estimator is not None:
            for track_id, x1, y1, x2, y2 in tracks:
                result = self._pose_estimator.process_track(
                    frame=frame,
                    track_id=track_id,
                    bbox=(x1, y1, x2, y2),
                    activity_label="Active",   # placeholder for activity module
                )
                pose_results.append(result)
        else:
            # Pose disabled: fill with None so annotate_tracks can still draw boxes
            pose_results = [None] * len(tracks)

        # [NEW] ── Step 4: Gait feature extraction ─────────────────────────
        gait_features: List[Optional[GaitFeatures]] = []

        if self._enable_gait and self._gait_analyzer is not None:
            for i, (track_id, *_) in enumerate(tracks):
                pose_result = pose_results[i] if i < len(pose_results) else None
                if pose_result is not None:
                    # Ingest the new observation into the history buffer
                    self._gait_analyzer.update(
                        track_id=track_id,
                        pose_result=pose_result,
                        frame_index=frame_id,
                    )
                # Extract features (returns None if < 2 frames in buffer)
                gait_feat = self._gait_analyzer.extract_features(track_id)
                gait_features.append(gait_feat)

            # Remove stale tracks (persons who left the scene)
            self._gait_analyzer.cleanup_expired_tracks(current_frame=frame_id)
        else:
            gait_features = [None] * len(tracks)

        elapsed: float = time.perf_counter() - t0
        return tracks, pose_results, gait_features, elapsed

    def process_video(self) -> None:
        """
        Process the full input video end-to-end.

        Reads every frame, runs :meth:`process_frame`, annotates the frame
        via :meth:`annotate_tracks`, writes it to the output video, and
        optionally displays a live preview.

        Raises
        ------
        RuntimeError
            If :meth:`initialize` has not been called yet.
        IOError
            If OpenCV cannot open the input video.
        """
        if self._detector is None or self._tracker is None:
            raise RuntimeError(
                "Pipeline not initialised.  Call initialize() first."
            )

        # ── Open source video ──────────────────────────────────────────────
        cap: cv2.VideoCapture = self._open_capture()
        total_frames: int = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        source_fps: float = cap.get(cv2.CAP_PROP_FPS) or 30.0
        logger.info("Source video: %d frames @ %.1f fps", total_frames, source_fps)

        # [NEW] Update GaitAnalyzer with the actual source FPS so that all
        # velocity / frequency calculations use the correct time base.
        if self._gait_analyzer is not None:
            self._gait_analyzer._fps = source_fps

        # ── Create output writer ───────────────────────────────────────────
        writer: cv2.VideoWriter = self._create_writer(cap)

        frame_id: int      = 0
        current_fps: float = 0.0

        try:
            for frame_id, frame in self._frame_iterator(cap):
                # ── Detection + tracking + pose + gait ────────────────────
                tracks, pose_results, gait_features, elapsed = self.process_frame(
                    frame, frame_id=frame_id
                )

                # ── Rolling FPS computation ────────────────────────────────
                current_fps = self._compute_fps(elapsed)

                # ── Logging (debug-level to keep production output clean) ──
                gait_count = sum(1 for g in gait_features if g is not None)
                logger.debug(
                    "Frame %05d/%d  tracks=%d  pose=%d  gait=%d  fps=%.1f",
                    frame_id, total_frames, len(tracks),
                    sum(1 for p in pose_results if p is not None),
                    gait_count,
                    current_fps,
                )

                # ── Annotation ─────────────────────────────────────────────
                annotated: Frame = self.annotate_tracks(
                    frame, tracks, pose_results, gait_features, current_fps, frame_id
                )

                # ── Write to output ────────────────────────────────────────
                writer.write(annotated)

                # ── Optional live preview ──────────────────────────────────
                if self._display:
                    cv2.imshow(self._WINDOW_NAME, annotated)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        logger.info(
                            "User pressed Q – stopping early at frame %d.",
                            frame_id,
                        )
                        break

        except KeyboardInterrupt:
            logger.warning("KeyboardInterrupt received – stopping gracefully.")

        finally:
            cap.release()
            writer.release()
            if self._display:
                cv2.destroyAllWindows()

        logger.info(
            "Done.  Processed %d frame(s)  |  avg %.1f FPS  |  output → %s",
            frame_id, current_fps, self._output_path,
        )

    def annotate_tracks(
        self,
        frame: Frame,
        tracks: Tracks,
        pose_results: List[Optional[PoseResult]],
        gait_features: List[Optional[GaitFeatures]],
        fps: float,
        frame_id: int = 0,
    ) -> Frame:
        """
        Draw all annotations onto *frame* (in-place) and return it.

        Annotation layers (back-to-front)
        ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
        For each confirmed track:
          1. Bounding box (amber rectangle) drawn by MoveNetEstimator or
             the fallback _draw_bbox_fallback().
          2. Skeleton limb lines (colour-coded per limb group).
          3. Keypoint circles (bright yellow, white border ring).
          4. 5-line gait HUD pill (ID, Pose, Speed, Cadence, Threat).

        HUD overlays (always drawn):
          - Person count (top-left).
          - FPS counter (below person count).
          - Pose / Gait mode indicators.
          - Frame index (bottom-left).

        Parameters
        ----------
        frame:
            BGR image to annotate.  Modified in-place; same object returned.
        tracks:
            Confirmed tracks as ``[(track_id, x1, y1, x2, y2), ...]``.
        pose_results:
            Parallel list of PoseResult / None (one entry per track).
        gait_features:
            Parallel list of GaitFeatures / None (one entry per track).
        fps:
            Current rolling-average frames-per-second to display.
        frame_id:
            1-based frame index (displayed bottom-left for debugging).

        Returns
        -------
        Frame
            The annotated BGR frame (same array as *frame*).
        """
        # ── Per-track annotations ──────────────────────────────────────────
        for i, (track_id, x1, y1, x2, y2) in enumerate(tracks):
            pose_result: Optional[PoseResult] = (
                pose_results[i] if i < len(pose_results) else None
            )
            gait_feat: Optional[GaitFeatures] = (
                gait_features[i] if i < len(gait_features) else None
            )

            if pose_result is not None and self._pose_estimator is not None:
                # Full pose annotation: bbox + skeleton + keypoints
                # Note: we skip draw_pose_label here because we render
                # our own richer 5-line gait HUD below.
                self._pose_estimator.annotate_track(
                    frame, pose_result, draw_bbox=True
                )
            else:
                # Fallback: bounding-box-only (used when MoveNet is disabled
                # or inference returned None for this track)
                self._draw_bbox_fallback(frame, track_id, x1, y1, x2, y2)

            # [NEW] ── 5-line gait HUD per person ─────────────────────────
            self._draw_gait_hud(
                frame=frame,
                track_id=track_id,
                bbox=(x1, y1, x2, y2),
                pose_result=pose_result,
                gait_feat=gait_feat,
            )

        # ── HUD – active person count ──────────────────────────────────────
        person_count: int = len(tracks)
        cv2.putText(
            frame,
            f"Persons: {person_count:>3d}",
            (12, 32),
            _FONT, _FONT_SCALE_HUD,
            _HUD_COLOR, _TEXT_THICKNESS, cv2.LINE_AA,
        )

        # ── HUD – rolling-average FPS counter ─────────────────────────────
        cv2.putText(
            frame,
            f"FPS:     {fps:>5.1f}",
            (12, 64),
            _FONT, _FONT_SCALE_HUD,
            _FPS_COLOR, _TEXT_THICKNESS, cv2.LINE_AA,
        )

        # ── HUD – pose mode indicator ──────────────────────────────────────
        pose_label_text  = "Pose: ON"  if self._enable_pose else "Pose: OFF"
        pose_label_color = (80, 220, 80) if self._enable_pose else (100, 100, 100)
        cv2.putText(
            frame, pose_label_text, (12, 96),
            _FONT, 0.55, pose_label_color, 1, cv2.LINE_AA,
        )

        # [NEW] ── HUD – gait mode indicator ───────────────────────────────
        gait_label_text  = "Gait: ON"  if self._enable_gait else "Gait: OFF"
        gait_label_color = (255, 180, 50) if self._enable_gait else (100, 100, 100)
        cv2.putText(
            frame, gait_label_text, (12, 118),
            _FONT, 0.55, gait_label_color, 1, cv2.LINE_AA,
        )

        # ── HUD – frame index (small, bottom-left) ─────────────────────────
        frame_height: int = frame.shape[0]
        cv2.putText(
            frame,
            f"Frame {frame_id:05d}",
            (12, frame_height - 12),
            _FONT, 0.45,
            _HUD_COLOR, 1, cv2.LINE_AA,
        )

        return frame

    # -----------------------------------------------------------------------
    # Private helpers
    # -----------------------------------------------------------------------

    def _draw_gait_hud(
        self,
        frame: Frame,
        track_id: int,
        bbox: Tuple[int, int, int, int],
        pose_result: Optional[PoseResult],
        gait_feat: Optional[GaitFeatures],
    ) -> None:
        """
        Render the 5-line per-person gait information pill.

        Layout::

            ┌──────────────────────┐
            │ ID: 1                │  ← amber
            │ Pose: Active         │  ← soft green
            │ Speed: 1.25 bl/s     │  ← cyan
            │ Cadence: 102 spm     │  ← orange
            │ Threat: Pending      │  ← grey
            └──────────────────────┘

        The pill is rendered as a semi-transparent dark rectangle above the
        bounding box.  Speed is in body-lengths per second; once a physical
        scale (pixels_per_meter) is calibrated it can be shown in m/s.

        Parameters
        ----------
        frame:
            BGR image to annotate (modified in-place).
        track_id:
            DeepSORT track identifier.
        bbox:
            (x1, y1, x2, y2) bounding box.
        pose_result:
            PoseResult from MoveNet (may be None).
        gait_feat:
            GaitFeatures from GaitAnalyzer (may be None).
        """
        x1, y1, x2, y2 = bbox
        font       = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.50
        thickness  = 1
        line_pad   = 3

        # ── Build the 5 text lines ─────────────────────────────────────────
        activity_label = (
            pose_result.activity_label if pose_result is not None else "N/A"
        )

        if gait_feat is not None and gait_feat.quality_score > 0.05:
            speed_str   = f"Speed: {gait_feat.walking_speed:.2f} bl/s"
            cadence_str = f"Cadence: {gait_feat.cadence:.0f} spm"
        else:
            speed_str   = "Speed: --"
            cadence_str = "Cadence: --"

        lines = [
            (f"ID: {track_id}",      (0,   200, 255)),   # amber
            (f"Pose: {activity_label}", (80, 220,  80)),  # soft green
            (speed_str,               (255, 200,  50)),   # cyan/gold
            (cadence_str,             (50,  180, 255)),   # orange
            ("Threat: Pending",       (160, 160, 160)),   # grey
        ]

        # ── Measure pill dimensions ────────────────────────────────────────
        max_w = 0
        total_h = 0
        text_sizes: List[Tuple[int, int]] = []
        for text, _ in lines:
            (tw, th), baseline = cv2.getTextSize(text, font, font_scale, thickness)
            text_sizes.append((tw, th + baseline))
            max_w  = max(max_w,  tw)
            total_h += th + baseline + line_pad

        pill_w = max_w + 12
        pill_h = total_h + 8
        pill_x1 = x1
        pill_y2 = max(y1 - 4, pill_h + 4)
        pill_y1 = pill_y2 - pill_h

        # Clamp to frame boundaries
        fh, fw = frame.shape[:2]
        pill_x1 = max(0, min(pill_x1, fw - pill_w))
        pill_y1 = max(0, pill_y1)
        pill_y2 = min(fh, pill_y2)

        # ── Semi-transparent dark background ──────────────────────────────
        overlay: Frame = frame.copy()
        cv2.rectangle(
            overlay,
            (pill_x1, pill_y1),
            (pill_x1 + pill_w, pill_y2),
            (15, 15, 15),
            cv2.FILLED,
        )
        cv2.addWeighted(overlay, 0.72, frame, 0.28, 0, frame)

        # ── Render text lines top-to-bottom ───────────────────────────────
        cursor_y = pill_y1 + 6
        for idx, (text, color) in enumerate(lines):
            _, th = text_sizes[idx]
            cursor_y += th
            cv2.putText(
                frame, text,
                (pill_x1 + 6, cursor_y),
                font, font_scale, color, thickness, cv2.LINE_AA,
            )
            cursor_y += line_pad

    def _draw_bbox_fallback(
        self,
        frame: Frame,
        track_id: int,
        x1: int, y1: int, x2: int, y2: int,
    ) -> None:
        """
        Draw a plain bounding box + ID pill when MoveNet is unavailable.

        This is a drop-in replacement for annotate_track() from the pose
        estimator, preserving the original tracking-only visual style.
        Used when:
          - --no-pose flag is passed.
          - MoveNet failed to load.
          - process_track() returned None for this specific track.
        """
        # Draw the bounding box around the detected person
        cv2.rectangle(
            frame,
            (x1, y1), (x2, y2),
            _BOX_COLOR, _BOX_THICKNESS,
        )

        # ── ID label pill ──────────────────────────────────────────────────
        id_label: str = f"ID {track_id}"

        (label_w, label_h), baseline = cv2.getTextSize(
            id_label, _FONT, _FONT_SCALE_ID, _TEXT_THICKNESS
        )

        pill_y_top: int = max(y1 - label_h - baseline - 6, 0)
        pill_y_bot: int = y1
        pill_x_left: int  = x1
        pill_x_right: int = x1 + label_w + 6

        cv2.rectangle(
            frame,
            (pill_x_left, pill_y_top),
            (pill_x_right, pill_y_bot),
            _ID_BG_COLOR,
            thickness=cv2.FILLED,
        )

        text_x: int = pill_x_left + 3
        text_y: int = max(pill_y_bot - baseline - 2, label_h + 2)
        cv2.putText(
            frame,
            id_label,
            (text_x, text_y),
            _FONT, _FONT_SCALE_ID,
            _ID_TEXT_COLOR,
            _TEXT_THICKNESS,
            cv2.LINE_AA,
        )

    def _resolve_output(self, output_path: Optional[str]) -> Path:
        """Return the resolved output Path, generating a default if not given."""
        if output_path:
            return Path(output_path)
        p = self._input_path
        return p.parent / f"{p.stem}_tracked{p.suffix}"

    def _open_capture(self) -> cv2.VideoCapture:
        """Open the input video with OpenCV and return the VideoCapture handle."""
        cap = cv2.VideoCapture(str(self._input_path))
        if not cap.isOpened():
            raise IOError(f"OpenCV cannot open video: {self._input_path}")
        return cap

    def _create_writer(self, cap: cv2.VideoCapture) -> cv2.VideoWriter:
        """Create a VideoWriter that matches the source video's properties."""
        width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps    = cap.get(cv2.CAP_PROP_FPS) or 25.0
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(
            str(self._output_path), fourcc, fps, (width, height)
        )
        logger.info(
            "Output writer → %s  (%dx%d @ %.1f fps)",
            self._output_path, width, height, fps,
        )
        return writer

    def _frame_iterator(
        self, cap: cv2.VideoCapture
    ) -> Iterator[Tuple[int, Frame]]:
        """Yield (frame_id, frame) pairs until the video is exhausted."""
        frame_id: int = 0
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            frame_id += 1
            yield frame_id, frame

    def _compute_fps(self, elapsed: float) -> float:
        """
        Add elapsed seconds to the rolling window and return smoothed FPS.

        Uses a deque of fixed length _FPS_WINDOW so the displayed FPS is a
        rolling average rather than a noisy instantaneous value.
        """
        self._frame_times.append(elapsed)
        avg: float = sum(self._frame_times) / len(self._frame_times)
        return 1.0 / avg if avg > 0.0 else 0.0


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    """Parse command-line arguments and return the Namespace."""
    parser = argparse.ArgumentParser(
        prog="main_pipeline",
        description=(
            "YOLOv8 + DeepSORT + MoveNet surveillance pipeline.\n"
            "Reads a video, detects persons (YOLOv8), tracks them (DeepSORT),\n"
            "estimates pose (MoveNet Lightning), and writes an annotated output."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # ── I/O ────────────────────────────────────────────────────────────────
    parser.add_argument(
        "--input", "-i",
        required=True, metavar="VIDEO",
        help="Path to the source video file.",
    )
    parser.add_argument(
        "--output", "-o",
        default=None, metavar="VIDEO",
        help=(
            "Path for the annotated output video.  "
            "Defaults to <input_stem>_tracked<ext> next to the input file."
        ),
    )

    # ── Detection ──────────────────────────────────────────────────────────
    parser.add_argument(
        "--model", "-m",
        default=DEFAULT_MODEL, metavar="WEIGHTS",
        help="YOLOv8 weights file (e.g. yolov8n.pt, yolov8s.pt).",
    )
    parser.add_argument(
        "--conf", "-c",
        type=float, default=DEFAULT_CONF, metavar="FLOAT",
        help="Detection confidence threshold in [0.0, 1.0].",
    )

    # ── Tracking ───────────────────────────────────────────────────────────
    parser.add_argument(
        "--max-age",
        type=int, default=30, metavar="INT",
        help="Max frames a lost track is kept alive in DeepSORT.",
    )
    parser.add_argument(
        "--min-hits",
        type=int, default=3, metavar="INT",
        help="Min consecutive detections before a track is confirmed.",
    )
    parser.add_argument(
        "--iou-threshold",
        type=float, default=0.3, metavar="FLOAT",
        help="IoU threshold for DeepSORT association.",
    )

    # ── Pose estimation ────────────────────────────────────────────────────
    parser.add_argument(
        "--no-pose",
        action="store_true",
        help=(
            "Disable MoveNet pose estimation.  Falls back to bounding-box-only "
            "mode (faster; useful on very low-end hardware)."
        ),
    )
    parser.add_argument(
        "--movenet-model",
        default=None, metavar="DIR",
        help=(
            "Path to a local MoveNet Lightning SavedModel directory.  "
            "If not given, the model is downloaded from TF Hub automatically."
        ),
    )
    parser.add_argument(
        "--kp-threshold",
        type=float, default=0.25, metavar="FLOAT",
        help="Per-keypoint confidence threshold for MoveNet [0.0, 1.0].",
    )

    # [NEW] ── Gait analysis ───────────────────────────────────────────────
    parser.add_argument(
        "--no-gait",
        action="store_true",
        help=(
            "Disable gait feature extraction (GaitAnalyzer).  MoveNet pose "
            "estimation still runs; only temporal gait analysis is skipped."
        ),
    )
    parser.add_argument(
        "--gait-history",
        type=int, default=60, metavar="INT",
        help=(
            "Number of past frames retained per track in GaitAnalyzer.  "
            "Larger values give smoother features but use more memory.  "
            "Default: 60 (≈ 2 s at 30 fps)."
        ),
    )

    # ── Misc ───────────────────────────────────────────────────────────────
    parser.add_argument(
        "--display", "-d",
        action="store_true",
        help="Show a live preview window while processing.",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Enable DEBUG-level logging (very verbose).",
    )

    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    """
    Entry-point for the CLI.

    Parses arguments, builds a MainPipeline, calls initialize(), then
    process_video().  All exceptions are caught, logged, and translated
    into non-zero exit codes for shell-pipeline / CI integration.

    Exit codes
    ----------
    0   Success.
    1   File-not-found error (bad input path or missing model).
    2   Runtime / IO error (model load failure, codec error, etc.).
    3   Unexpected / unhandled error.
    """
    args = _parse_args(argv)

    # Adjust log verbosity before doing anything else
    if args.debug:
        logger.setLevel(logging.DEBUG)
        for handler in logger.handlers:
            handler.setLevel(logging.DEBUG)

    # Validate confidence threshold early so the error message is clear
    if not 0.0 <= args.conf <= 1.0:
        logger.error("--conf must be in [0.0, 1.0]; got %.4f", args.conf)
        sys.exit(1)

    if not 0.0 <= args.kp_threshold <= 1.0:
        logger.error("--kp-threshold must be in [0.0, 1.0]; got %.4f", args.kp_threshold)
        sys.exit(1)

    try:
        # ── Build pipeline ─────────────────────────────────────────────────
        pipeline = MainPipeline(
            input_path=args.input,
            output_path=args.output,
            model_path=args.model,
            conf_threshold=args.conf,
            max_age=args.max_age,
            min_hits=args.min_hits,
            iou_threshold=args.iou_threshold,
            # Pose estimation
            enable_pose=not args.no_pose,
            movenet_model_path=args.movenet_model,
            kp_threshold=args.kp_threshold,
            # [NEW] Gait analysis
            enable_gait=not args.no_gait,
            gait_history_length=args.gait_history,
            display=args.display,
        )

        # ── Initialise (loads models, validates paths, creates output dir) ─
        pipeline.initialize()

        # ── Run the full pipeline ──────────────────────────────────────────
        pipeline.process_video()

    except FileNotFoundError as exc:
        logger.error("File not found: %s", exc)
        sys.exit(1)

    except (IOError, RuntimeError) as exc:
        logger.error("Runtime error: %s", exc)
        sys.exit(2)

    except Exception as exc:  # noqa: BLE001 – intentional catch-all for CLI
        logger.exception("Unexpected error: %s", exc)
        sys.exit(3)


# ---------------------------------------------------------------------------
# Entry-point guard
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    main()
