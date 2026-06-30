"""
movenet_estimator.py
--------------------
Production-ready MoveNet Lightning pose estimator for the
Gait-Aware Threat Assessment Framework.

Pipeline position
~~~~~~~~~~~~~~~~~
    YOLOv8  →  DeepSORT  →  **MoveNetEstimator**  →  Gait Feature Extraction

Architecture
~~~~~~~~~~~~
┌──────────────────────────────────────────────────────────────────────────┐
│  MoveNetEstimator                                                         │
│                                                                           │
│  load_model()  ──►  TF SavedModel / TFLite loaded ONCE at startup        │
│                                                                           │
│  For every tracked person (track_id, x1, y1, x2, y2):                   │
│      crop_person_roi(frame, bbox)                                         │
│          │  Validates bbox, clips to frame, returns uint8 RGB crop        │
│          ▼                                                                │
│      estimate_pose(person_crop)                                           │
│          │  Resizes to 192×192, runs MoveNet, returns raw keypoints       │
│          ▼                                                                │
│      _to_frame_coords(keypoints, bbox, frame_shape)                       │
│          │  Converts normalised [0,1] → absolute pixel coords             │
│          ▼                                                                │
│      PoseResult(track_id, keypoints_px, confidence_scores)               │
│                                                                           │
│  draw_keypoints(frame, pose_result)  ──► coloured circles on joints      │
│  draw_skeleton(frame, pose_result)   ──► coloured limb lines             │
└──────────────────────────────────────────────────────────────────────────┘

MoveNet output format
~~~~~~~~~~~~~~~~~~~~~
MoveNet returns a tensor of shape (1, 1, 17, 3) where the last axis is:
    [y_norm, x_norm, confidence]

All coordinates are NORMALISED to [0, 1] relative to the INPUT CROP
(not the full frame). Converting back to full-frame pixel coordinates
requires:

    pixel_x = x_norm * crop_width  + crop_x1
    pixel_y = y_norm * crop_height + crop_y1

Keypoint index map (MoveNet / COCO ordering)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
    0  nose
    1  left_eye
    2  right_eye
    3  left_ear
    4  right_ear
    5  left_shoulder
    6  right_shoulder
    7  left_elbow
    8  right_elbow
    9  left_wrist
   10  right_wrist
   11  left_hip
   12  right_hip
   13  left_knee
   14  right_knee
   15  left_ankle
   16  right_ankle

Dependencies
~~~~~~~~~~~~
    pip install tensorflow          # CPU build; no GPU required
    - OR -
    pip install tensorflow-cpu      # lighter CPU-only variant
    pip install tensorflow-hub
    pip install opencv-python numpy

MoveNet model download
~~~~~~~~~~~~~~~~~~~~~~
The model is downloaded automatically from TensorFlow Hub on first run.
To pre-download for air-gapped environments set model_path pointing to a
local SavedModel directory.

Usage
~~~~~
    estimator = MoveNetEstimator()
    estimator.load_model()

    for track_id, x1, y1, x2, y2 in tracks:
        result = estimator.process_track(frame, track_id, (x1, y1, x2, y2))
        if result is not None:
            estimator.draw_skeleton(frame, result)
            estimator.draw_keypoints(frame, result)

PEP 8 compliant. Typed with mypy (--strict).
"""

from __future__ import annotations

# ---------------------------------------------------------------------------
# Standard library
# ---------------------------------------------------------------------------
import logging
import sys
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

# ---------------------------------------------------------------------------
# Third-party
# ---------------------------------------------------------------------------
import cv2
import numpy as np

# ---------------------------------------------------------------------------
# Module-level logger
# ---------------------------------------------------------------------------


def _configure_logging() -> logging.Logger:
    """Return a named logger, safe to call multiple times."""
    _log = logging.getLogger("pose.movenet")
    if not _log.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(
            logging.Formatter(
                "[%(asctime)s] [%(levelname)-5s] %(name)s - %(message)s",
                datefmt="%Y-%m-%d %H:%M:%S",
            )
        )
        _log.addHandler(handler)
    _log.setLevel(logging.INFO)
    return _log


logger: logging.Logger = _configure_logging()

# ---------------------------------------------------------------------------
# MoveNet model constants
# ---------------------------------------------------------------------------

# TensorFlow Hub URL for MoveNet Lightning (v4 – CPU-optimised)
# Lightning vs Thunder trade-off on 8 GB RAM / CPU-only laptop:
#   Lightning: 192×192 input  ~30 ms/frame  lower accuracy  <-- CHOSEN
#   Thunder:   256×256 input  ~80 ms/frame  higher accuracy
_MOVENET_HUB_URL: str = (
    "https://www.kaggle.com/models/google/movenet/TensorFlow2"
    "/singlepose-lightning/4"
)

# Input spatial resolution expected by MoveNet Lightning
_INPUT_SIZE: int = 192

# MoveNet outputs 17 COCO-style keypoints
_NUM_KEYPOINTS: int = 17

# Keypoints with confidence below this are treated as invalid
_DEFAULT_KP_THRESHOLD: float = 0.25

# Crops smaller than this area (in px^2) are skipped – inference is
# unreliable on tiny crops and wastes CPU cycles.
_MIN_CROP_AREA: int = 32 * 32   # 1024 px²

# ---------------------------------------------------------------------------
# Public API: keypoint names and skeleton edges
# ---------------------------------------------------------------------------

# Ordered list: integer index → body-part name (COCO / MoveNet convention)
KEYPOINT_NAMES: List[str] = [
    "nose",           # 0
    "left_eye",       # 1
    "right_eye",      # 2
    "left_ear",       # 3
    "right_ear",      # 4
    "left_shoulder",  # 5
    "right_shoulder", # 6
    "left_elbow",     # 7
    "right_elbow",    # 8
    "left_wrist",     # 9
    "right_wrist",    # 10
    "left_hip",       # 11
    "right_hip",      # 12
    "left_knee",      # 13
    "right_knee",     # 14
    "left_ankle",     # 15
    "right_ankle",    # 16
]

# Skeleton edges as (source_index, destination_index) pairs.
# Grouped logically for gait-feature extraction clarity.
SKELETON_EDGES: List[Tuple[int, int]] = [
    # ── Face ──────────────────────────────
    (0, 1),    # nose        → left_eye
    (0, 2),    # nose        → right_eye
    (1, 3),    # left_eye    → left_ear
    (2, 4),    # right_eye   → right_ear
    # ── Left arm ──────────────────────────
    (5, 7),    # left_shoulder  → left_elbow
    (7, 9),    # left_elbow     → left_wrist
    # ── Right arm ─────────────────────────
    (6, 8),    # right_shoulder → right_elbow
    (8, 10),   # right_elbow    → right_wrist
    # ── Torso ─────────────────────────────
    (5, 6),    # left_shoulder  → right_shoulder
    (5, 11),   # left_shoulder  → left_hip
    (6, 12),   # right_shoulder → right_hip
    (11, 12),  # left_hip       → right_hip
    # ── Left leg ──────────────────────────
    (11, 13),  # left_hip    → left_knee
    (13, 15),  # left_knee   → left_ankle
    # ── Right leg ─────────────────────────
    (12, 14),  # right_hip   → right_knee
    (14, 16),  # right_knee  → right_ankle
]

# ---------------------------------------------------------------------------
# Colour palette (BGR) for skeleton drawing
# ---------------------------------------------------------------------------

# Per-limb colours (source_idx, dst_idx) → BGR tuple
_LIMB_COLORS: Dict[Tuple[int, int], Tuple[int, int, int]] = {
    # Face: sky blue
    (0, 1): (255, 190, 100),
    (0, 2): (255, 190, 100),
    (1, 3): (255, 190, 100),
    (2, 4): (255, 190, 100),
    # Left arm: bright green
    (5, 7):  (50, 220, 50),
    (7, 9):  (50, 220, 50),
    # Right arm: cyan
    (6, 8):  (50, 200, 220),
    (8, 10): (50, 200, 220),
    # Torso: white
    (5, 6):   (230, 230, 230),
    (5, 11):  (230, 230, 230),
    (6, 12):  (230, 230, 230),
    (11, 12): (230, 230, 230),
    # Left leg: orange
    (11, 13): (50, 130, 255),
    (13, 15): (50, 130, 255),
    # Right leg: purple
    (12, 14): (200, 80, 200),
    (14, 16): (200, 80, 200),
}

_DEFAULT_LIMB_COLOR: Tuple[int, int, int] = (200, 200, 200)  # fallback: grey
_KP_COLOR:           Tuple[int, int, int] = (0, 255, 255)    # yellow keypoints
_KP_RADIUS:    int = 4
_KP_THICKNESS: int = -1   # -1 = filled circle
_LIMB_THICKNESS: int = 2

# ---------------------------------------------------------------------------
# PoseResult dataclass
# ---------------------------------------------------------------------------


@dataclass
class PoseResult:
    """
    Container for the pose estimation result of a single tracked person.

    Attributes
    ----------
    track_id:
        Unique DeepSORT track identifier for the person.
    keypoints_px:
        (17, 2) array of absolute pixel coordinates [x, y] in the
        *full frame*.  Low-confidence keypoints are set to (-1, -1).
    confidence_scores:
        (17,) array of per-keypoint confidence scores in [0, 1].
    bbox:
        Original bounding box (x1, y1, x2, y2) from DeepSORT.
    frame_shape:
        (height, width) of the source frame.
    activity_label:
        Placeholder label filled by the Activity Recognition module.

    Usage
    -----
        x, y = result.get_keypoint("left_knee")
        if result.is_visible("right_wrist"):
            ...
        visible = result.visible_keypoints(threshold=0.3)
    """

    track_id:          int
    keypoints_px:      np.ndarray            # shape (17, 2) – int32 [x, y]
    confidence_scores: np.ndarray            # shape (17,)   – float32
    bbox:              Tuple[int, int, int, int]   # (x1, y1, x2, y2)
    frame_shape:       Tuple[int, int]             # (height, width)
    activity_label:    str = "Active"

    # Internal reverse-lookup built in __post_init__
    _name_to_idx: Dict[str, int] = field(default_factory=dict, repr=False)

    def __post_init__(self) -> None:
        self._name_to_idx = {name: idx for idx, name in enumerate(KEYPOINT_NAMES)}

    # ------------------------------------------------------------------
    # Convenience API consumed by gait / activity / threat modules
    # ------------------------------------------------------------------

    def get_keypoint(self, name: str) -> Tuple[int, int]:
        """Return pixel coordinates (x, y) of *name*, or (-1, -1) if unknown."""
        idx = self._name_to_idx.get(name, -1)
        if idx == -1:
            return (-1, -1)
        kp = self.keypoints_px[idx]
        return (int(kp[0]), int(kp[1]))

    def is_visible(
        self, name: str, threshold: float = _DEFAULT_KP_THRESHOLD
    ) -> bool:
        """Return True if keypoint *name* confidence >= *threshold*."""
        idx = self._name_to_idx.get(name, -1)
        if idx == -1:
            return False
        return float(self.confidence_scores[idx]) >= threshold

    def visible_keypoints(
        self, threshold: float = _DEFAULT_KP_THRESHOLD
    ) -> Dict[str, Tuple[int, int]]:
        """
        Return {name: (x, y)} for all keypoints above *threshold*.

        Used by gait feature extraction::

            visible = result.visible_keypoints()
            if "left_knee" in visible and "right_knee" in visible:
                compute_stride_width(...)
        """
        return {
            KEYPOINT_NAMES[i]: (
                int(self.keypoints_px[i, 0]),
                int(self.keypoints_px[i, 1]),
            )
            for i in range(_NUM_KEYPOINTS)
            if self.confidence_scores[i] >= threshold
        }

    @property
    def num_visible(self) -> int:
        """Number of keypoints above the default confidence threshold."""
        return int(np.sum(self.confidence_scores >= _DEFAULT_KP_THRESHOLD))

    @property
    def mean_confidence(self) -> float:
        """Mean confidence across all 17 keypoints."""
        return float(np.mean(self.confidence_scores))


# ---------------------------------------------------------------------------
# MoveNetEstimator
# ---------------------------------------------------------------------------


class MoveNetEstimator:
    """
    Singleton-friendly MoveNet Lightning pose estimator.

    Load once at startup via :meth:`load_model`, then call
    :meth:`process_track` for every confirmed DeepSORT track each frame.

    Parameters
    ----------
    model_path:
        Optional path to a local MoveNet SavedModel directory.
        If None, the model is downloaded automatically from TF Hub.
    kp_threshold:
        Per-keypoint confidence threshold.  Keypoints below this are
        masked to (-1, -1) in the returned PoseResult.

    Thread safety
    ~~~~~~~~~~~~~
    TensorFlow is not thread-safe by default.  Call from the main video
    loop or guard concurrent access with threading.Lock.
    """

    def __init__(
        self,
        model_path: Optional[str] = None,
        kp_threshold: float = _DEFAULT_KP_THRESHOLD,
    ) -> None:
        self._model_path:  Optional[str] = model_path
        self._kp_threshold: float        = kp_threshold
        self._movenet      = None        # TF signature callable
        self._tf_module    = None        # raw hub module (kept alive)
        self._loaded:      bool          = False

    # -----------------------------------------------------------------------
    # Public API
    # -----------------------------------------------------------------------

    def load_model(self) -> None:
        """
        Load MoveNet Lightning from TF Hub or a local SavedModel path.

        Must be called exactly once before inference.  Subsequent calls are
        no-ops if the model is already loaded.

        Raises
        ------
        RuntimeError
            If TensorFlow / tensorflow-hub is not installed, or the model
            cannot be fetched / loaded.
        FileNotFoundError
            If model_path is given but the directory does not exist.
        """
        if self._loaded:
            logger.info("MoveNet already loaded – skipping reload.")
            return

        logger.info("Loading MoveNet Lightning …")

        # Deferred import: avoids forcing TF to load at module parse time.
        try:
            import tensorflow as tf
        except ImportError as exc:
            raise RuntimeError(
                "TensorFlow is not installed.\n"
                "Install with:  pip install tensorflow-cpu\n"
                "(CPU-only, no GPU required for this project)"
            ) from exc

        # Suppress excessive TF console noise during model loading
        tf.get_logger().setLevel("ERROR")
        warnings.filterwarnings("ignore", category=UserWarning, module="tensorflow")

        if self._model_path:
            # ── Local SavedModel ──────────────────────────────────────────
            model_dir = Path(self._model_path)
            if not model_dir.exists():
                raise FileNotFoundError(
                    f"Local MoveNet model not found: {model_dir}"
                )
            logger.info("Loading from local path: %s", model_dir)
            try:
                module = tf.saved_model.load(str(model_dir))
            except Exception as exc:
                raise RuntimeError(
                    f"Failed to load local MoveNet SavedModel: {exc}"
                ) from exc
        else:
            # ── Download from TF Hub ──────────────────────────────────────
            try:
                import tensorflow_hub as hub  # type: ignore[import-untyped]
            except ImportError as exc:
                raise RuntimeError(
                    "tensorflow-hub is not installed.\n"
                    "Install with:  pip install tensorflow-hub"
                ) from exc

            logger.info("Downloading MoveNet Lightning from TF Hub …")
            logger.info("URL: %s", _MOVENET_HUB_URL)
            try:
                module = hub.load(_MOVENET_HUB_URL)
            except Exception as exc:
                raise RuntimeError(
                    f"Failed to download MoveNet from TF Hub: {exc}\n"
                    "Tip: pre-download the model and pass model_path= "
                    "to MoveNetEstimator() to avoid network dependency."
                ) from exc

        # Store the 'serving_default' signature callable for fast inference
        self._tf_module = module
        self._movenet   = module.signatures["serving_default"]
        self._loaded    = True

        logger.info("MoveNet Lightning loaded successfully.")
        logger.info(
            "  Input : %d×%d  |  keypoints: %d  |  threshold: %.2f",
            _INPUT_SIZE, _INPUT_SIZE, _NUM_KEYPOINTS, self._kp_threshold,
        )

    # ------------------------------------------------------------------

    def estimate_pose(
        self, person_crop: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Run MoveNet inference on a single BGR person crop.

        Parameters
        ----------
        person_crop:
            BGR uint8 image of the person region (any size >= 8×8).
            Resizing to 192×192 is handled internally.

        Returns
        -------
        keypoints_norm : np.ndarray, shape (17, 2), dtype float32
            Normalised [x_norm, y_norm] coordinates in [0, 1] relative to
            the *crop* (NOT the full frame).
        confidence_scores : np.ndarray, shape (17,), dtype float32
            Per-keypoint confidence values in [0, 1].

        MoveNet raw output anatomy
        --------------------------
        The model returns a dict with key 'output_0', shape (1, 1, 17, 3):

            axis 0: batch size (always 1 for singlepose)
            axis 1: person index (always 1 for singlepose)
            axis 2: keypoint index (0..16, see KEYPOINT_NAMES)
            axis 3: [y_norm, x_norm, confidence]

        Note: MoveNet uses (y, x) order, not (x, y).  This method swaps
        them to the conventional (x, y) used throughout this codebase.

        Raises
        ------
        RuntimeError
            If load_model() has not been called.
        ValueError
            If person_crop is invalid (see _validate_crop).
        """
        self._assert_loaded()
        self._validate_crop(person_crop)

        import tensorflow as tf

        # 1. BGR → RGB  (MoveNet was trained on RGB)
        rgb_crop: np.ndarray = cv2.cvtColor(person_crop, cv2.COLOR_BGR2RGB)

        # 2. Resize to fixed 192×192 input.
        #    INTER_LINEAR is fast and accurate enough at this resolution.
        resized: np.ndarray = cv2.resize(
            rgb_crop, (_INPUT_SIZE, _INPUT_SIZE), interpolation=cv2.INTER_LINEAR
        )

        # 3. Add batch dimension: (H, W, 3) → (1, H, W, 3)
        #    MoveNet expects tf.int32 (not float32).
        input_tensor = tf.expand_dims(
            tf.cast(resized, dtype=tf.int32), axis=0
        )

        # 4. Forward pass through the serving_default signature
        outputs   = self._movenet(input=input_tensor)
        raw: np.ndarray = outputs["output_0"].numpy()   # (1, 1, 17, 3)

        # 5. Parse the output tensor
        #    kp_raw shape: (17, 3)  each row: [y_norm, x_norm, confidence]
        kp_raw: np.ndarray = raw[0, 0, :, :]

        # Swap MoveNet's native (y, x) order to the conventional (x, y).
        #   keypoints_norm[:, 0] = x_norm  (horizontal, left=0 right=1)
        #   keypoints_norm[:, 1] = y_norm  (vertical,   top=0  bottom=1)
        keypoints_norm: np.ndarray = np.stack(
            [kp_raw[:, 1], kp_raw[:, 0]], axis=1
        ).astype(np.float32)                           # (17, 2)

        confidence_scores: np.ndarray = kp_raw[:, 2].astype(np.float32)  # (17,)

        return keypoints_norm, confidence_scores

    # ------------------------------------------------------------------

    def crop_person_roi(
        self,
        frame: np.ndarray,
        bbox: Tuple[int, int, int, int],
        padding: float = 0.10,
    ) -> Optional[np.ndarray]:
        """
        Extract the person ROI from the full frame with optional padding.

        Parameters
        ----------
        frame:
            Full BGR video frame from OpenCV.
        bbox:
            (x1, y1, x2, y2) DeepSORT bounding box (pixel coordinates).
        padding:
            Fractional padding added to each side (0.10 = 10%).  Helps
            MoveNet detect shoulder / hip joints near the box boundary.

        Returns
        -------
        np.ndarray or None
            Cropped BGR uint8 image, or None if the bbox is invalid or
            the resulting crop is smaller than _MIN_CROP_AREA.
        """
        fh, fw = frame.shape[:2]
        x1, y1, x2, y2 = bbox
        bw = x2 - x1
        bh = y2 - y1

        if bw <= 0 or bh <= 0:
            logger.debug("Skipping invalid (zero-area) bbox: %s", bbox)
            return None

        # Expand bbox by fractional padding, clamped to frame boundaries
        pad_x = int(bw * padding)
        pad_y = int(bh * padding)
        cx1 = max(0, x1 - pad_x)
        cy1 = max(0, y1 - pad_y)
        cx2 = min(fw, x2 + pad_x)
        cy2 = min(fh, y2 + pad_y)

        crop: np.ndarray = frame[cy1:cy2, cx1:cx2]

        if crop.size == 0 or (crop.shape[0] * crop.shape[1]) < _MIN_CROP_AREA:
            logger.debug(
                "Crop too small (%dx%d) for bbox %s – skipping.",
                crop.shape[1] if crop.ndim >= 2 else 0,
                crop.shape[0] if crop.ndim >= 2 else 0,
                bbox,
            )
            return None

        return crop

    # ------------------------------------------------------------------

    def process_track(
        self,
        frame: np.ndarray,
        track_id: int,
        bbox: Tuple[int, int, int, int],
        activity_label: str = "Active",
    ) -> Optional[PoseResult]:
        """
        Full pipeline for one DeepSORT track: crop → infer → convert.

        Parameters
        ----------
        frame:
            Full BGR video frame.
        track_id:
            Unique DeepSORT track identifier (used in the PoseResult).
        bbox:
            (x1, y1, x2, y2) bounding box from DeepSORT.
        activity_label:
            Placeholder label (set by Activity Recognition module).

        Returns
        -------
        PoseResult or None
            None if the crop is invalid or inference raises an exception.
        """
        # Step 1 – extract the person ROI
        crop = self.crop_person_roi(frame, bbox)
        if crop is None:
            return None

        # Step 2 – run MoveNet inference
        try:
            keypoints_norm, confidence_scores = self.estimate_pose(crop)
        except Exception as exc:
            logger.warning(
                "MoveNet inference failed for track %d (bbox=%s): %s",
                track_id, bbox, exc,
            )
            return None

        # Step 3 – convert normalised crop coords → full-frame pixel coords.
        #
        # We must reconstruct the exact padded crop origin to match what
        # crop_person_roi() produced (using the same padding=0.10 constant).
        fh, fw = frame.shape[:2]
        x1, y1, x2, y2 = bbox
        bw = x2 - x1
        bh = y2 - y1
        pad_x = int(bw * 0.10)
        pad_y = int(bh * 0.10)
        cx1 = max(0, x1 - pad_x)
        cy1 = max(0, y1 - pad_y)
        cx2 = min(fw, x2 + pad_x)
        cy2 = min(fh, y2 + pad_y)
        crop_w = cx2 - cx1
        crop_h = cy2 - cy1

        keypoints_px = self._to_frame_coords(
            keypoints_norm,
            crop_origin=(cx1, cy1),
            crop_size=(crop_w, crop_h),
        )

        # Step 4 – mask low-confidence keypoints to (-1, -1).
        #
        # This lets downstream modules skip bad keypoints cheaply:
        #   if kp[0] < 0:  continue   # instead of checking confidence
        low_conf_mask: np.ndarray = confidence_scores < self._kp_threshold
        keypoints_px[low_conf_mask] = -1

        return PoseResult(
            track_id=track_id,
            keypoints_px=keypoints_px,
            confidence_scores=confidence_scores,
            bbox=(x1, y1, x2, y2),
            frame_shape=(fh, fw),
            activity_label=activity_label,
        )

    # ------------------------------------------------------------------

    def draw_keypoints(
        self,
        frame: np.ndarray,
        pose_result: PoseResult,
        radius: int = _KP_RADIUS,
        color: Tuple[int, int, int] = _KP_COLOR,
    ) -> np.ndarray:
        """
        Draw filled circles at each valid keypoint on *frame* in-place.

        Only keypoints above the instance's kp_threshold are drawn.
        A thin white border ring is added for visual depth.

        Parameters
        ----------
        frame:
            BGR image to annotate (modified in-place).
        pose_result:
            PoseResult from process_track().
        radius:
            Circle radius in pixels (default 4).
        color:
            BGR colour for filled keypoint circles (default: yellow).

        Returns
        -------
        np.ndarray
            The annotated frame (same object as *frame*).
        """
        for idx in range(_NUM_KEYPOINTS):
            if pose_result.confidence_scores[idx] < self._kp_threshold:
                continue

            x, y = pose_result.keypoints_px[idx]
            if x < 0 or y < 0:
                continue

            # Filled circle (the joint dot)
            cv2.circle(frame, (int(x), int(y)), radius, color, _KP_THICKNESS, cv2.LINE_AA)
            # White border ring for visual depth / contrast
            cv2.circle(frame, (int(x), int(y)), radius + 1, (255, 255, 255), 1, cv2.LINE_AA)

        return frame

    # ------------------------------------------------------------------

    def draw_skeleton(
        self,
        frame: np.ndarray,
        pose_result: PoseResult,
        thickness: int = _LIMB_THICKNESS,
    ) -> np.ndarray:
        """
        Draw limb lines connecting valid keypoints on *frame* in-place.

        Skeleton drawing logic
        ~~~~~~~~~~~~~~~~~~~~~~
        For each (src_idx, dst_idx) in SKELETON_EDGES:
          1. Check confidence >= kp_threshold for BOTH endpoints.
          2. Check neither point is masked to (-1, -1).
          3. Look up the limb-specific BGR colour from _LIMB_COLORS.
          4. Draw an anti-aliased line between the two pixel coordinates.

        Colour groups
        ~~~~~~~~~~~~~
        - Face links:  sky blue
        - Left arm:    bright green
        - Right arm:   cyan
        - Torso:       white
        - Left leg:    orange
        - Right leg:   purple

        Parameters
        ----------
        frame:
            BGR image to annotate (modified in-place).
        pose_result:
            PoseResult from process_track().
        thickness:
            Line thickness in pixels (default 2).

        Returns
        -------
        np.ndarray
            The annotated frame (same object as *frame*).
        """
        kps  = pose_result.keypoints_px      # (17, 2) int32
        conf = pose_result.confidence_scores  # (17,) float32

        for src_idx, dst_idx in SKELETON_EDGES:
            # Both joints must exceed the confidence threshold
            if conf[src_idx] < self._kp_threshold or conf[dst_idx] < self._kp_threshold:
                continue

            px_src = kps[src_idx]
            px_dst = kps[dst_idx]

            # Skip masked keypoints (coordinates set to -1)
            if px_src[0] < 0 or px_src[1] < 0 or px_dst[0] < 0 or px_dst[1] < 0:
                continue

            # Retrieve per-limb colour; fall back to grey if edge not in map
            limb_color: Tuple[int, int, int] = _LIMB_COLORS.get(
                (src_idx, dst_idx),
                _LIMB_COLORS.get((dst_idx, src_idx), _DEFAULT_LIMB_COLOR),
            )

            cv2.line(
                frame,
                (int(px_src[0]), int(px_src[1])),
                (int(px_dst[0]), int(px_dst[1])),
                limb_color,
                thickness,
                cv2.LINE_AA,
            )

        return frame

    # ------------------------------------------------------------------

    def draw_pose_label(
        self,
        frame: np.ndarray,
        pose_result: PoseResult,
    ) -> np.ndarray:
        """
        Render the ID pill and pose label above the bounding box.

        Renders a semi-transparent filled pill containing::

            ID: 1
            Pose: Active

        Parameters
        ----------
        frame:
            BGR image to annotate (modified in-place).
        pose_result:
            PoseResult containing track_id, bbox, and activity_label.

        Returns
        -------
        np.ndarray
            The annotated frame (same object as *frame*).
        """
        x1, y1, x2, y2 = pose_result.bbox
        track_id = pose_result.track_id
        label    = pose_result.activity_label

        line1 = f"ID: {track_id}"
        line2 = f"Pose: {label}"

        font       = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.55
        thickness  = 1

        (w1, h1), base1 = cv2.getTextSize(line1, font, font_scale, thickness)
        (w2, h2), base2 = cv2.getTextSize(line2, font, font_scale, thickness)

        pill_w  = max(w1, w2) + 10
        line_gap = 4
        pill_h  = h1 + h2 + line_gap + base1 + base2 + 10

        pill_x1 = x1
        pill_y2 = max(y1 - 2, pill_h)
        pill_y1 = pill_y2 - pill_h

        # Semi-transparent background via blending
        overlay: np.ndarray = frame.copy()
        cv2.rectangle(
            overlay,
            (pill_x1, pill_y1),
            (pill_x1 + pill_w, pill_y2),
            (20, 20, 20),
            cv2.FILLED,
        )
        cv2.addWeighted(overlay, 0.75, frame, 0.25, 0, frame)

        text_x = pill_x1 + 5
        # Line 1: ID (amber)
        cv2.putText(
            frame, line1,
            (text_x, pill_y1 + h1 + 4),
            font, font_scale, (0, 200, 255), thickness, cv2.LINE_AA,
        )
        # Line 2: Pose / activity (soft green)
        cv2.putText(
            frame, line2,
            (text_x, pill_y1 + h1 + line_gap + h2 + base1 + 4),
            font, font_scale, (80, 220, 80), thickness, cv2.LINE_AA,
        )

        return frame

    # ------------------------------------------------------------------

    def annotate_track(
        self,
        frame: np.ndarray,
        pose_result: PoseResult,
        draw_bbox: bool = True,
    ) -> np.ndarray:
        """
        Convenience wrapper: draw bbox + skeleton + keypoints + label.

        Draw order (layered, back-to-front):
          1. Bounding box (amber rectangle)
          2. Skeleton limb lines
          3. Keypoint circles (on top of limb lines)
          4. ID / pose label pill

        Parameters
        ----------
        frame:
            BGR image to annotate (modified in-place).
        pose_result:
            PoseResult from process_track().
        draw_bbox:
            If True, also draw the DeepSORT bounding box.

        Returns
        -------
        np.ndarray
            The annotated frame (same object as *frame*).
        """
        if draw_bbox:
            x1, y1, x2, y2 = pose_result.bbox
            cv2.rectangle(
                frame, (x1, y1), (x2, y2), (0, 200, 255), 2, cv2.LINE_AA
            )

        self.draw_skeleton(frame, pose_result)    # skeleton lines first
        self.draw_keypoints(frame, pose_result)   # circles on top
        self.draw_pose_label(frame, pose_result)  # label pill on top

        return frame

    # -----------------------------------------------------------------------
    # Properties
    # -----------------------------------------------------------------------

    @property
    def is_loaded(self) -> bool:
        """True after load_model() succeeds."""
        return self._loaded

    @property
    def kp_threshold(self) -> float:
        """Per-keypoint confidence threshold."""
        return self._kp_threshold

    @kp_threshold.setter
    def kp_threshold(self, value: float) -> None:
        if not 0.0 <= value <= 1.0:
            raise ValueError(
                f"kp_threshold must be in [0.0, 1.0]; got {value!r}"
            )
        self._kp_threshold = value
        logger.info("Keypoint threshold updated to %.3f", value)

    # -----------------------------------------------------------------------
    # Private helpers
    # -----------------------------------------------------------------------

    def _assert_loaded(self) -> None:
        """Raise RuntimeError if load_model() has not been called."""
        if not self._loaded or self._movenet is None:
            raise RuntimeError(
                "MoveNet model not loaded.  Call load_model() first."
            )

    @staticmethod
    def _validate_crop(crop: np.ndarray) -> None:
        """
        Raise ValueError for invalid crop arrays.

        Checks: non-empty, 3-D, 3-channel, ≥ 8×8, dtype uint8.
        """
        if crop is None or crop.size == 0:
            raise ValueError("Person crop is empty / None.")
        if crop.ndim != 3:
            raise ValueError(
                f"Expected 3-D crop (H, W, C); got ndim={crop.ndim}."
            )
        if crop.shape[2] != 3:
            raise ValueError(
                f"Expected 3-channel BGR crop; got {crop.shape[2]} channels."
            )
        if crop.shape[0] < 8 or crop.shape[1] < 8:
            raise ValueError(
                f"Crop too small: {crop.shape[1]}×{crop.shape[0]} "
                f"(minimum 8×8)."
            )
        if crop.dtype != np.uint8:
            raise ValueError(
                f"Expected uint8 crop; got dtype={crop.dtype}."
            )

    @staticmethod
    def _to_frame_coords(
        keypoints_norm: np.ndarray,
        crop_origin:    Tuple[int, int],
        crop_size:      Tuple[int, int],
    ) -> np.ndarray:
        """
        Convert normalised keypoint coordinates → full-frame pixel coords.

        Coordinate conversion formula
        ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
        MoveNet outputs keypoints normalised to the *crop* (values in [0,1]):

            x_norm=0  →  left  edge of crop
            x_norm=1  →  right edge of crop
            y_norm=0  →  top   edge of crop
            y_norm=1  →  bottom edge of crop

        To convert to full-frame pixel coordinates::

            pixel_x = x_norm * crop_width  + crop_x1  (crop_origin[0])
            pixel_y = y_norm * crop_height + crop_y1  (crop_origin[1])

        Parameters
        ----------
        keypoints_norm:
            (17, 2) float32 array of [x_norm, y_norm] per keypoint.
        crop_origin:
            (cx1, cy1) pixel coordinates of the crop's top-left corner
            in the full frame.
        crop_size:
            (crop_width, crop_height) in pixels.

        Returns
        -------
        np.ndarray
            (17, 2) int32 array of [x_px, y_px] in the full frame.
        """
        cx1, cy1 = crop_origin
        cw,  ch  = crop_size

        px = np.zeros_like(keypoints_norm, dtype=np.float32)
        px[:, 0] = keypoints_norm[:, 0] * cw + cx1   # x
        px[:, 1] = keypoints_norm[:, 1] * ch + cy1   # y

        return px.astype(np.int32)


# ---------------------------------------------------------------------------
# Module self-test (run directly for a quick smoke test)
# ---------------------------------------------------------------------------

def _self_test() -> None:
    """
    Smoke test: load model + infer on a synthetic blank frame.

    Run with::

        python src/pose/movenet_estimator.py
    """
    print("=" * 60)
    print("MoveNetEstimator – self-test")
    print("=" * 60)

    estimator = MoveNetEstimator()
    estimator.load_model()

    dummy_frame = np.zeros((480, 640, 3), dtype=np.uint8)
    test_bbox   = (120, 40, 400, 440)
    track_id    = 1

    result = estimator.process_track(dummy_frame, track_id, test_bbox)

    if result is None:
        print("ERROR: process_track returned None on dummy frame.")
        return

    print(f"  track_id        : {result.track_id}")
    print(f"  mean_confidence : {result.mean_confidence:.4f}")
    print(f"  num_visible kps : {result.num_visible}")
    print(f"  keypoints_px[0] : {result.keypoints_px[0]}")

    estimator.annotate_track(dummy_frame, result)
    print("  Annotation drawn: OK")
    print("Self-test passed ✓")


if __name__ == "__main__":
    _self_test()
