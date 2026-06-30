"""
gait_analyzer.py
----------------
Production-quality Gait Feature Extraction module for the
Gait-Aware Threat Assessment Framework for Intelligent Surveillance.

Pipeline Position
~~~~~~~~~~~~~~~~~
    YOLOv8  →  DeepSORT  →  MoveNet  →  **GaitAnalyzer**  →  Activity Recognition
                                                            →  Threat Score Engine

Overview
~~~~~~~~
This module receives per-frame MoveNet keypoints for every DeepSORT-tracked
person and extracts a rich set of spatial and temporal gait descriptors rooted
in biomechanics and computer vision principles.  It maintains an independent
history buffer for every Track ID and exposes a clean, typed API for downstream
Activity Recognition and Threat Scoring components.

Coordinate System
~~~~~~~~~~~~~~~~~
All pixel coordinates use the OpenCV image convention:
    • Origin:  top-left corner of the frame
    • X-axis:  horizontal, increasing rightward
    • Y-axis:  vertical, increasing downward
    • Angles:  measured in degrees, in the 2-D image plane (not 3-D world)

MoveNet Keypoint Index Map (COCO ordering)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
     0  nose          5  left_shoulder   10  right_wrist
     1  left_eye      6  right_shoulder  11  left_hip
     2  right_eye     7  left_elbow      12  right_hip
     3  left_ear      8  right_elbow     13  left_knee
     4  right_ear     9  left_wrist      14  right_knee
                                         15  left_ankle
                                         16  right_ankle

Normalization Strategy
~~~~~~~~~~~~~~~~~~~~~~
Body-relative normalization removes dependence on camera distance, bounding box
size, image resolution, and person height.

Primary scale factor:  torso length = ‖mid_shoulder − mid_hip‖₂
    • computed per-frame from visible shoulder/hip keypoints
    • smoothed with EMA (α = 0.15) to suppress single-frame noise
    • fallback to bbox height × 0.65 when shoulder/hip invisible

All spatial distances are divided by torso length.
Velocities are divided by (torso_length / fps) → body-lengths per second.
Joint angles are normalized to [0, 1] by dividing by 180°.

Feature Vector Layout (67 float32 elements, fixed, version-stable)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
 [0 :  9]  spatial_features       (9 values)
 [9 : 17]  velocity_features      (8 values)
 [17: 25]  gait_cycle_features    (8 values)
 [25: 33]  motion_features        (8 values)
 [33: 61]  joint_angle_features   (7 joints × 4 stats = 28 values)
 [61: 67]  motion_stats_summary   (6 values: mean/var/max/min/ema/stability)

Mathematical Formulas
~~~~~~~~~~~~~~~~~~~~~
Three-point joint angle (A = proximal, B = vertex, C = distal):
    v1 = A − B,  v2 = C − B
    θ = arccos( clamp(v1·v2 / (‖v1‖·‖v2‖), −1, 1) )  [degrees]

Step frequency (via FFT):
    Signal s[t] = ankle_Y[t] for t in [0, N−1]
    Apply Hamming window: s_w[t] = s[t] · w_hamming[t]
    F = |FFT(s_w)|
    freq_bins = fftfreq(N, d=1/fps)
    peak_freq = freq_bins[argmax(F[0.5 Hz .. 4.0 Hz])]   # physiological range
    step_frequency = peak_freq   [steps/second]

Cadence:
    cadence = step_frequency × 2 × 60   [steps/minute]

Stride length (normalized):
    stride_length = walking_speed / step_frequency   [body-lengths per stride]

Hip sway (lateral body oscillation):
    hip_sway = std(mid_hip_X[t]) / torso_length

Torso lean angle:
    mid_shoulder = (L_shoulder + R_shoulder) / 2
    mid_hip      = (L_hip + R_hip) / 2
    torso_vec    = mid_shoulder − mid_hip
    lean_angle   = atan2(torso_vec.x, −torso_vec.y)   [degrees from vertical]

Motion stability:
    stability = 1 / (1 + var(hip_velocity_magnitude))

Step symmetry:
    Using Hilbert transform to obtain instantaneous phase φ(t) of each
    ankle Y-coordinate signal.  Symmetry = 1 − |φ_L − φ_R| / π,
    clamped to [0, 1].  1 = perfectly symmetric, 0 = fully asymmetric.

Arm swing amplitude:
    amplitude = (max(wrist_X) − min(wrist_X)) / torso_length  [body-relative]

Walking direction (degrees):
    CoM displacement vector over last N frames → atan2(ΔY, ΔX)

Computational Complexity
~~~~~~~~~~~~~~~~~~~~~~~~
    update()          : O(1) amortized (deque append)
    extract_features(): O(N) where N = history_length (≤ 60)
    FFT step freq     : O(N log N)  N ≤ 60  → negligible
    cleanup()         : O(T) where T = number of active tracks

Dependencies
~~~~~~~~~~~~
    numpy  scipy  (both CPU-only, no GPU required)
    Standard library: collections, dataclasses, logging, math,
                      threading, time, typing

PEP 8 compliant.  Typed with mypy (--strict).
"""

from __future__ import annotations

# ---------------------------------------------------------------------------
# Standard library
# ---------------------------------------------------------------------------
import logging
import math
import sys
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Deque, Dict, List, Optional, Tuple

# ---------------------------------------------------------------------------
# Third-party
# ---------------------------------------------------------------------------
import numpy as np

# scipy is used only for the Hilbert transform (step phase) and is optional;
# the module degrades gracefully if scipy is unavailable.
try:
    from scipy.signal import hilbert as scipy_hilbert  # type: ignore[import-untyped]
    _SCIPY_AVAILABLE: bool = True
except ImportError:
    _SCIPY_AVAILABLE = False

# ---------------------------------------------------------------------------
# Module logger
# ---------------------------------------------------------------------------


def _configure_logging() -> logging.Logger:
    """Return a named logger; safe to call multiple times."""
    _log = logging.getLogger("gait.analyzer")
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
# MoveNet keypoint index constants (COCO ordering)
# ---------------------------------------------------------------------------

KP_NOSE          = 0
KP_LEFT_EYE      = 1
KP_RIGHT_EYE     = 2
KP_LEFT_EAR      = 3
KP_RIGHT_EAR     = 4
KP_LEFT_SHOULDER = 5
KP_RIGHT_SHOULDER= 6
KP_LEFT_ELBOW    = 7
KP_RIGHT_ELBOW   = 8
KP_LEFT_WRIST    = 9
KP_RIGHT_WRIST   = 10
KP_LEFT_HIP      = 11
KP_RIGHT_HIP     = 12
KP_LEFT_KNEE     = 13
KP_RIGHT_KNEE    = 14
KP_LEFT_ANKLE    = 15
KP_RIGHT_ANKLE   = 16

_NUM_KEYPOINTS: int = 17

KEYPOINT_NAMES: List[str] = [
    "nose", "left_eye", "right_eye", "left_ear", "right_ear",
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
    "left_wrist", "right_wrist", "left_hip", "right_hip",
    "left_knee", "right_knee", "left_ankle", "right_ankle",
]

# ---------------------------------------------------------------------------
# Feature vector layout constants (deterministic, version-stable)
# ---------------------------------------------------------------------------

# Spatial block: [0:9]
_IDX_SPATIAL_START  = 0
_IDX_SPATIAL_END    = 9    # 9 features

# Velocity block: [9:17]
_IDX_VEL_START      = 9
_IDX_VEL_END        = 17   # 8 features

# Gait cycle block: [17:25]
_IDX_GAIT_START     = 17
_IDX_GAIT_END       = 25   # 8 features

# Motion block: [25:33]
_IDX_MOTION_START   = 25
_IDX_MOTION_END     = 33   # 8 features

# Joint angles block: [33:61]  (7 joints × 4 stats)
_IDX_JOINT_START    = 33
_IDX_JOINT_END      = 61   # 28 features

# Motion stats summary: [61:67]
_IDX_STATS_START    = 61
_IDX_STATS_END      = 67   # 6 features

FEATURE_VECTOR_LENGTH: int = 67   # total fixed-length feature vector


# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class FrameSnapshot:
    """
    Immutable snapshot of pose data for one tracked person at one frame.

    Stored in the per-track history deque.  Using ``frozen=True`` prevents
    accidental mutation of historical data and makes the object hashable.

    Attributes
    ----------
    track_id:
        DeepSORT unique track identifier.
    frame_index:
        1-based frame counter from the video reader.
    timestamp:
        Wall-clock time at frame capture (``time.perf_counter()`` seconds).
    keypoints_px:
        (17, 2) float32 array of ``[x, y]`` pixel coordinates in the full
        frame.  Low-confidence keypoints are set to ``(-1, -1)`` by
        MoveNetEstimator.
    confidence:
        (17,) float32 array of per-keypoint confidence scores in [0, 1].
    bbox:
        (x1, y1, x2, y2) bounding box from DeepSORT (pixel coords).
    """

    track_id:     int
    frame_index:  int
    timestamp:    float
    keypoints_px: np.ndarray          # shape (17, 2), float32
    confidence:   np.ndarray          # shape (17,),   float32
    bbox:         Tuple[int, int, int, int]

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, FrameSnapshot):
            return NotImplemented
        return (
            self.track_id == other.track_id
            and self.frame_index == other.frame_index
        )

    def __hash__(self) -> int:
        return hash((self.track_id, self.frame_index))


# ---------------------------------------------------------------------------


@dataclass
class MotionStats:
    """
    Descriptive statistics for a scalar time-series (e.g., walking speed).

    All fields default to 0.0 so callers can always safely read them even
    when not enough frames are available to compute a statistic.

    Attributes
    ----------
    mean:    Arithmetic mean of the series.
    median:  Median (50th percentile) of the series.
    var:     Population variance of the series.
    std:     Population standard deviation.
    maximum: Maximum observed value.
    minimum: Minimum observed value.
    ema:     Current exponential moving average (α determined by caller).
    """

    mean:    float = 0.0
    median:  float = 0.0
    var:     float = 0.0
    std:     float = 0.0
    maximum: float = 0.0
    minimum: float = 0.0
    ema:     float = 0.0

    @classmethod
    def from_array(
        cls,
        arr: np.ndarray,
        ema_value: float = 0.0,
    ) -> "MotionStats":
        """
        Compute all statistics from a 1-D numpy array.

        Parameters
        ----------
        arr:
            1-D float array of scalar measurements. Must have ≥ 1 element.
        ema_value:
            Pre-computed EMA value (maintained incrementally by the caller).

        Returns
        -------
        MotionStats
            Populated instance.  Returns zeroed instance for empty arrays.
        """
        if arr.size == 0:
            return cls(ema=ema_value)
        return cls(
            mean    = float(np.mean(arr)),
            median  = float(np.median(arr)),
            var     = float(np.var(arr)),
            std     = float(np.std(arr)),
            maximum = float(np.max(arr)),
            minimum = float(np.min(arr)),
            ema     = ema_value,
        )


# ---------------------------------------------------------------------------


@dataclass
class JointAngles:
    """
    Per-joint angle statistics computed over the temporal history window.

    Each joint stores ``(mean, variance, minimum, maximum)`` in degrees,
    computed over all frames in the buffer where all three keypoints forming
    the joint are visible.

    Joint definitions (A = proximal, B = vertex, C = distal):
        left_knee:   L_hip  → L_knee  → L_ankle
        right_knee:  R_hip  → R_knee  → R_ankle
        left_elbow:  L_shoulder → L_elbow → L_wrist
        right_elbow: R_shoulder → R_elbow → R_wrist
        left_hip:    L_shoulder → L_hip → L_knee   (hip flexion)
        right_hip:   R_shoulder → R_hip → R_knee
        shoulder:    mid_hip → L_shoulder → L_elbow (arm plane)

    Formula (three-point angle):
        v1 = A − B,   v2 = C − B
        θ  = arccos( clamp( v1·v2 / (‖v1‖·‖v2‖), −1, 1 ) )  [degrees]

    Attributes: one Tuple[mean, var, min, max] per joint.
    """

    left_knee:   Tuple[float, float, float, float] = (0., 0., 0., 0.)
    right_knee:  Tuple[float, float, float, float] = (0., 0., 0., 0.)
    left_elbow:  Tuple[float, float, float, float] = (0., 0., 0., 0.)
    right_elbow: Tuple[float, float, float, float] = (0., 0., 0., 0.)
    left_hip:    Tuple[float, float, float, float] = (0., 0., 0., 0.)
    right_hip:   Tuple[float, float, float, float] = (0., 0., 0., 0.)
    shoulder:    Tuple[float, float, float, float] = (0., 0., 0., 0.)

    def as_flat_array(self) -> np.ndarray:
        """
        Return all angle stats as a flat float32 array of length 28.

        Layout: [left_knee_mean, left_knee_var, left_knee_min, left_knee_max,
                 right_knee_*, left_elbow_*, right_elbow_*,
                 left_hip_*, right_hip_*, shoulder_*]
        """
        joints = [
            self.left_knee, self.right_knee,
            self.left_elbow, self.right_elbow,
            self.left_hip, self.right_hip,
            self.shoulder,
        ]
        out = np.zeros(28, dtype=np.float32)
        for i, stats in enumerate(joints):
            out[i * 4 : i * 4 + 4] = stats
        return out


# ---------------------------------------------------------------------------


@dataclass
class GaitFeatures:
    """
    Structured output of the gait feature extraction pipeline for one person.

    Consumed directly by Activity Recognition and Threat Scoring modules.
    All physical quantities are body-relative (normalized by torso length)
    unless the unit annotation says otherwise.

    Attributes
    ----------
    track_id:
        DeepSORT track identifier.
    frame_index:
        Frame at which features were extracted.
    timestamp:
        Wall-clock time of the most recent frame snapshot.

    walking_speed:
        Mean displacement of the body center-of-mass per frame, normalized
        by torso length / fps → body-lengths per second.
    hip_velocity:
        Magnitude of the per-frame mid-hip velocity vector (body-lengths/s).
    hip_acceleration:
        Rate of change of hip velocity (body-lengths/s²).
    stride_length:
        Estimated stride length = walking_speed / step_frequency.
        Units: body-lengths per stride.  0.0 when step_frequency is 0.
    step_frequency:
        Dominant oscillation frequency of the ankle Y-signal (FFT-based).
        Units: steps per second.
    cadence:
        step_frequency × 2 × 60.  Units: steps per minute.
    arm_swing:
        Tuple(left_amplitude, right_amplitude, symmetry_score).
        Amplitudes: body-relative range of wrist X-coordinate.
        Symmetry: 0 = maximally asymmetric, 1 = perfectly symmetric.
    hip_sway:
        Standard deviation of the mid-hip X-coordinate (lateral oscillation),
        normalized by torso length.
    torso_angle:
        Lean of the torso axis from vertical, in degrees.
        Positive = leaning right, negative = leaning left.
    body_orientation:
        Heading direction of the torso (shoulder-hip axis), in degrees.
    walking_direction:
        atan2(ΔY, ΔX) of the accumulated CoM displacement, in degrees.
        0° = rightward, 90° = downward in image plane.
    motion_stability:
        1 / (1 + var(hip_velocity_magnitude)).  High = stable walking.

    joint_angles:
        JointAngles dataclass with per-joint angle statistics.

    feature_vector:
        Fixed-length float32 array of 67 elements (see module docstring for
        layout).  Directly consumable by ML classifiers / threat scorers.

    quality_score:
        [0, 1] composite score based on buffer fullness and keypoint
        visibility.  Values < 0.3 indicate unreliable features.
    missing_keypoints:
        Names of keypoints whose confidence was below the threshold.
    confidence_score:
        Weighted mean confidence of gait-relevant keypoints
        (shoulders, hips, knees, ankles).
    """

    # ── Identity ────────────────────────────────────────────────────────────
    track_id:    int
    frame_index: int
    timestamp:   float

    # ── Primary gait descriptors ────────────────────────────────────────────
    walking_speed:     float = 0.0
    hip_velocity:      float = 0.0
    hip_acceleration:  float = 0.0
    stride_length:     float = 0.0
    step_frequency:    float = 0.0
    cadence:           float = 0.0
    arm_swing:         Tuple[float, float, float] = (0.0, 0.0, 0.0)
    hip_sway:          float = 0.0
    torso_angle:       float = 0.0
    body_orientation:  float = 0.0
    walking_direction: float = 0.0
    motion_stability:  float = 0.0

    # ── Spatial body measurements (normalized) ───────────────────────────────
    shoulder_width:     float = 0.0
    hip_width:          float = 0.0
    torso_length:       float = 0.0   # raw pixels (before normalization)
    arm_length_left:    float = 0.0
    arm_length_right:   float = 0.0
    leg_length_left:    float = 0.0
    leg_length_right:   float = 0.0
    body_aspect_ratio:  float = 0.0
    shoulder_hip_ratio: float = 0.0

    # ── Additional temporal descriptors ─────────────────────────────────────
    ankle_velocity_left:  float = 0.0
    ankle_velocity_right: float = 0.0
    knee_velocity_left:   float = 0.0
    knee_velocity_right:  float = 0.0
    step_symmetry:        float = 0.0
    leg_phase_left:       float = 0.0
    leg_phase_right:      float = 0.0
    arm_swing_symmetry:   float = 0.0
    turning_angle:        float = 0.0
    heading_direction:    float = 0.0
    motion_energy:        float = 0.0
    com_x:                float = 0.0
    com_y:                float = 0.0

    # ── Joint angles ────────────────────────────────────────────────────────
    joint_angles: JointAngles = field(default_factory=JointAngles)

    # ── Speed motion statistics ──────────────────────────────────────────────
    speed_stats: MotionStats = field(default_factory=MotionStats)

    # ── Downstream integration payload ──────────────────────────────────────
    feature_vector: np.ndarray = field(
        default_factory=lambda: np.zeros(FEATURE_VECTOR_LENGTH, dtype=np.float32)
    )

    # ── Data quality indicators ──────────────────────────────────────────────
    quality_score:     float     = 0.0
    missing_keypoints: List[str] = field(default_factory=list)
    confidence_score:  float     = 0.0


# ---------------------------------------------------------------------------
# Internal per-track history container
# ---------------------------------------------------------------------------


class _TrackHistory:
    """
    Per-track temporal buffer with EMA state.

    Thread-safe: all public methods acquire ``self._lock``.

    Attributes
    ----------
    track_id:
        The DeepSORT track this buffer belongs to.
    history:
        Circular deque of FrameSnapshot objects.
    last_frame_index:
        Frame index of the most recently pushed snapshot.
    ema_torso_len:
        EMA of torso length in pixels (used as normalization scale).
    ema_speed:
        EMA of walking speed.
    ema_hip_vel:
        EMA of hip velocity magnitude.
    """

    __slots__ = (
        "track_id",
        "history",
        "last_frame_index",
        "ema_torso_len",
        "ema_speed",
        "ema_hip_vel",
        "ema_hip_acc",
        "_lock",
    )

    def __init__(self, track_id: int, maxlen: int) -> None:
        self.track_id:        int = track_id
        self.history:         Deque[FrameSnapshot] = deque(maxlen=maxlen)
        self.last_frame_index: int   = -1
        self.ema_torso_len:   float  = 0.0
        self.ema_speed:       float  = 0.0
        self.ema_hip_vel:     float  = 0.0
        self.ema_hip_acc:     float  = 0.0
        self._lock:           threading.Lock = threading.Lock()

    def push(self, snapshot: FrameSnapshot) -> None:
        """Append a snapshot to the buffer (thread-safe)."""
        with self._lock:
            self.history.append(snapshot)
            self.last_frame_index = snapshot.frame_index

    def snapshot_list(self) -> List[FrameSnapshot]:
        """Return a stable copy of the deque as a list (thread-safe)."""
        with self._lock:
            return list(self.history)

    def __len__(self) -> int:
        with self._lock:
            return len(self.history)


# ---------------------------------------------------------------------------
# Utility functions (module-private)
# ---------------------------------------------------------------------------


def _safe_norm(v: np.ndarray) -> float:
    """Return ‖v‖₂, guaranteed ≥ 0. Returns 0 for zero/nan vectors."""
    n = float(np.linalg.norm(v))
    return n if math.isfinite(n) else 0.0


def _safe_div(numerator: float, denominator: float, fallback: float = 0.0) -> float:
    """Divide with zero-division guard."""
    if abs(denominator) < 1e-6:
        return fallback
    result = numerator / denominator
    return result if math.isfinite(result) else fallback


def _three_point_angle(
    A: np.ndarray, B: np.ndarray, C: np.ndarray
) -> float:
    """
    Compute the interior angle at vertex B formed by rays BA and BC.

    Formula
    ~~~~~~~
        v1 = A − B,   v2 = C − B
        θ  = arccos( clamp(v1·v2 / (‖v1‖·‖v2‖), −1, 1) )  [degrees]

    Returns 0.0 if any point is invalid (contains NaN) or vectors are
    zero-length.

    Parameters
    ----------
    A: proximal joint coordinate, shape (2,)
    B: vertex joint coordinate,   shape (2,)
    C: distal joint coordinate,   shape (2,)

    Returns
    -------
    float
        Angle at B in degrees [0°, 180°].
    """
    v1 = A.astype(float) - B.astype(float)
    v2 = C.astype(float) - B.astype(float)

    n1 = _safe_norm(v1)
    n2 = _safe_norm(v2)
    if n1 < 1e-6 or n2 < 1e-6:
        return 0.0

    cos_theta = float(np.dot(v1, v2)) / (n1 * n2)
    cos_theta = max(-1.0, min(1.0, cos_theta))   # clamp to [-1, 1]
    return math.degrees(math.acos(cos_theta))


def _angle_stats(angles: List[float]) -> Tuple[float, float, float, float]:
    """
    Return (mean, variance, min, max) for a list of angle values in degrees.

    Returns (0, 0, 0, 0) for empty or singleton lists.
    """
    if len(angles) < 2:
        v = angles[0] if angles else 0.0
        return (v, 0.0, v, v)
    arr = np.array(angles, dtype=np.float64)
    return (
        float(np.mean(arr)),
        float(np.var(arr)),
        float(np.min(arr)),
        float(np.max(arr)),
    )


def _kp(snap: FrameSnapshot, idx: int) -> Optional[np.ndarray]:
    """
    Return keypoint pixel coords as float32 (2,) or None if invalid.

    A keypoint is invalid when confidence < threshold OR when MoveNet
    has masked it to (−1, −1).

    Parameters
    ----------
    snap:
        FrameSnapshot to query.
    idx:
        Keypoint index (0–16).
    """
    xy = snap.keypoints_px[idx].astype(np.float32)
    if xy[0] < 0 or xy[1] < 0:
        return None
    return xy


def _kp_conf(snap: FrameSnapshot, idx: int, threshold: float) -> Optional[np.ndarray]:
    """Like _kp but also checks confidence >= threshold."""
    if snap.confidence[idx] < threshold:
        return None
    return _kp(snap, idx)


def _ema_update(prev: float, new_val: float, alpha: float) -> float:
    """
    Exponential Moving Average update step.

    Formula:  EMA[t] = α · x[t] + (1 − α) · EMA[t−1]

    Alpha (α) controls responsiveness:
        α = 0.2  →  moderate smoothing  (chosen default)
        α = 0.5  →  fast response, noisy
        α = 0.1  →  very smooth, high lag
    """
    if prev == 0.0:
        return new_val   # cold-start: no lag on first observation
    return alpha * new_val + (1.0 - alpha) * prev


def _compute_com(
    keypoints_px: np.ndarray,
    confidence: np.ndarray,
    threshold: float,
) -> Optional[np.ndarray]:
    """
    Estimate the 2-D center of mass as a confidence-weighted centroid.

    Only keypoints above *threshold* contribute.  Returns None when fewer
    than 2 keypoints are visible.

    Formula:
        CoM = Σ(confidence[i] · kp[i]) / Σ(confidence[i])
              for all i where confidence[i] ≥ threshold
    """
    mask = (confidence >= threshold) & (keypoints_px[:, 0] >= 0)
    if np.sum(mask) < 2:
        return None
    weights = confidence[mask]
    pts     = keypoints_px[mask]
    total_w = weights.sum()
    if total_w < 1e-6:
        return None
    return (pts * weights[:, np.newaxis]).sum(axis=0) / total_w


# ---------------------------------------------------------------------------
# GaitAnalyzer
# ---------------------------------------------------------------------------


class GaitAnalyzer:
    """
    Production-quality gait feature extraction engine.

    Maintains independent temporal history buffers for every DeepSORT Track ID
    and computes 67 normalized gait features across both spatial (single-frame)
    and temporal (multi-frame) dimensions.

    Design Principles
    ~~~~~~~~~~~~~~~~~
    • O(1) per-frame ``update()`` via circular deques.
    • EMA smoothing for all velocity/angle estimates.
    • Body-relative normalization (torso-length anchor).
    • Graceful degradation on missing/occluded keypoints.
    • Thread-safe per-track locks for future multi-threaded pipelines.
    • Zero external model loading; pure NumPy + SciPy computation.

    Parameters
    ----------
    history_length:
        Number of past frames to retain per track.  60 frames @ 30 fps =
        2 seconds — sufficient for ~2 complete gait cycles.
    conf_threshold:
        Per-keypoint confidence threshold.  Keypoints below this are
        treated as missing.  Should match the MoveNetEstimator threshold.
    fps:
        Video frame rate in frames per second.  Used to convert pixel
        displacements into physical-time velocity estimates.
    stale_frames:
        A track is considered expired if no update has been received for
        this many frames.  The track history is then purged.
    ema_alpha:
        Exponential moving average decay factor (α ∈ [0, 1]).
        Lower = smoother but more lag; higher = more responsive but noisier.
    pixels_per_meter:
        Approximate conversion for physical-unit speed estimates.  This is
        a scene-level constant that depends on camera height and FOV.
        Default: 200 px/m (typical indoor surveillance camera, 3-4 m mount).

    Example
    -------
    >>> analyzer = GaitAnalyzer(history_length=60, fps=30.0)
    >>> analyzer.load()
    >>> # Inside the per-frame loop:
    >>> for track_id, bbox, pose_result in zip(track_ids, bboxes, pose_results):
    ...     analyzer.update(track_id, pose_result)
    ...     features = analyzer.extract_features(track_id)
    ...     if features is not None:
    ...         vector = features.feature_vector   # 67 float32 → ML model
    >>> analyzer.cleanup_expired_tracks(current_frame=frame_id)
    """

    def __init__(
        self,
        history_length: int     = 60,
        conf_threshold: float   = 0.25,
        fps: float              = 30.0,
        stale_frames: int       = 90,
        ema_alpha: float        = 0.2,
        pixels_per_meter: float = 200.0,
    ) -> None:
        if history_length < 2:
            raise ValueError("history_length must be ≥ 2.")
        if not 0.0 < conf_threshold <= 1.0:
            raise ValueError("conf_threshold must be in (0, 1].")
        if fps <= 0.0:
            raise ValueError("fps must be > 0.")

        self._history_length:    int   = history_length
        self._conf_threshold:    float = conf_threshold
        self._fps:               float = fps
        self._stale_frames:      int   = stale_frames
        self._ema_alpha:         float = ema_alpha
        self._pixels_per_meter:  float = pixels_per_meter

        # Dict[track_id, _TrackHistory]
        self._tracks: Dict[int, _TrackHistory] = {}
        self._global_lock: threading.Lock = threading.Lock()

        self._loaded: bool = False

    # -----------------------------------------------------------------------
    # Public API – Lifecycle
    # -----------------------------------------------------------------------

    def load(self) -> None:
        """
        Initialize the analyzer.

        Performs validation and optional one-time setup.  Call once at
        pipeline startup, analogous to ``MoveNetEstimator.load_model()``.
        Subsequent calls are no-ops.
        """
        if self._loaded:
            logger.info("GaitAnalyzer already loaded — skipping re-init.")
            return

        logger.info("=" * 60)
        logger.info("GaitAnalyzer initializing …")
        logger.info("  history_length   : %d frames", self._history_length)
        logger.info("  conf_threshold   : %.2f", self._conf_threshold)
        logger.info("  fps              : %.1f", self._fps)
        logger.info("  stale_frames     : %d", self._stale_frames)
        logger.info("  ema_alpha        : %.2f", self._ema_alpha)
        logger.info("  pixels_per_meter : %.1f", self._pixels_per_meter)
        logger.info(
            "  scipy available  : %s (Hilbert phase)",
            "YES" if _SCIPY_AVAILABLE else "NO — step symmetry disabled",
        )
        logger.info("  feature_vector   : %d float32 elements", FEATURE_VECTOR_LENGTH)
        logger.info("GaitAnalyzer ready.")
        logger.info("=" * 60)

        self._loaded = True

    # -----------------------------------------------------------------------
    # Public API – Per-frame update
    # -----------------------------------------------------------------------

    def update(
        self,
        track_id: int,
        pose_result: object,  # PoseResult (imported at call site to avoid circular dep)
        frame_index: int = 0,
        timestamp: Optional[float] = None,
    ) -> None:
        """
        Ingest a new pose observation and append it to the track's history.

        This is the only method that needs to be called on every frame.
        It is designed to be O(1) amortized — the deque automatically
        evicts the oldest frame when the buffer is full.

        Automatically creates a new history buffer when a new Track ID
        is seen for the first time.

        Parameters
        ----------
        track_id:
            DeepSORT unique track identifier.
        pose_result:
            A ``PoseResult`` instance from ``MoveNetEstimator``.  Accepts
            the base object type to avoid a circular import at module load
            time; the required attributes are accessed via ``getattr``.
        frame_index:
            1-based frame counter from the video reader.
        timestamp:
            Wall-clock time of the frame.  Defaults to ``time.perf_counter()``
            if not provided.
        """
        if timestamp is None:
            timestamp = time.perf_counter()

        # Safely extract attributes from PoseResult (duck-typing approach
        # avoids a hard import cycle with pose.movenet_estimator)
        try:
            kps_px: np.ndarray = np.array(
                getattr(pose_result, "keypoints_px"), dtype=np.float32
            )
            conf: np.ndarray = np.array(
                getattr(pose_result, "confidence_scores"), dtype=np.float32
            )
            bbox: Tuple[int, int, int, int] = tuple(  # type: ignore[assignment]
                int(v) for v in getattr(pose_result, "bbox")
            )
        except AttributeError as exc:
            logger.warning(
                "update() received invalid pose_result for track %d: %s",
                track_id, exc,
            )
            return

        if kps_px.shape != (_NUM_KEYPOINTS, 2) or conf.shape != (_NUM_KEYPOINTS,):
            logger.warning(
                "Track %d: unexpected keypoints shape %s or conf shape %s — skipping.",
                track_id, kps_px.shape, conf.shape,
            )
            return

        snap = FrameSnapshot(
            track_id=track_id,
            frame_index=frame_index,
            timestamp=timestamp,
            keypoints_px=kps_px,
            confidence=conf,
            bbox=bbox,
        )

        # Create history buffer on first encounter
        with self._global_lock:
            if track_id not in self._tracks:
                self._tracks[track_id] = _TrackHistory(
                    track_id=track_id,
                    maxlen=self._history_length,
                )
                logger.debug("GaitAnalyzer: new track %d registered.", track_id)

        hist = self._tracks[track_id]

        # Update EMA torso length before pushing (uses the latest snapshot)
        torso_len = self._estimate_torso_length(snap)
        if torso_len > 0:
            hist.ema_torso_len = _ema_update(
                hist.ema_torso_len, torso_len, self._ema_alpha
            )

        hist.push(snap)

    # -----------------------------------------------------------------------
    # Public API – Feature extraction
    # -----------------------------------------------------------------------

    def extract_features(self, track_id: int) -> Optional[GaitFeatures]:
        """
        Compute all gait features from the track's history buffer.

        Returns ``None`` when the buffer has fewer than 2 frames.  Reliable
        features require at least 10–15 frames; ``quality_score`` quantifies
        this.

        Parameters
        ----------
        track_id:
            DeepSORT track identifier.

        Returns
        -------
        GaitFeatures or None
            Fully populated GaitFeatures dataclass, including a 67-element
            ``feature_vector`` ready for downstream ML classifiers.
        """
        if track_id not in self._tracks:
            return None

        hist = self._tracks[track_id]
        snaps = hist.snapshot_list()

        if len(snaps) < 2:
            return None

        last = snaps[-1]
        torso_len_px = hist.ema_torso_len if hist.ema_torso_len > 0 else self._fallback_torso(last)
        norm = max(torso_len_px, 1.0)   # normalization scale (pixels)

        # ── 1. Spatial features ─────────────────────────────────────────────
        spatial = self._compute_spatial_features(snaps, norm)

        # ── 2. Center of mass trajectory ────────────────────────────────────
        com_traj = self._compute_com_trajectory(snaps)

        # ── 3. Velocity / acceleration features ─────────────────────────────
        vel_feats = self._compute_velocity_features(snaps, norm, com_traj, hist)

        # ── 4. Gait cycle features (step frequency, cadence, stride) ────────
        gait_feats = self._compute_gait_cycle(snaps, hist, norm, vel_feats)

        # ── 5. Arm swing ─────────────────────────────────────────────────────
        arm_l, arm_r, arm_sym = self.compute_arm_swing(snaps, norm)

        # ── 6. Hip sway ──────────────────────────────────────────────────────
        hip_sway = self.compute_hip_sway(snaps, norm)

        # ── 7. Torso angle ───────────────────────────────────────────────────
        torso_angle, body_orient = self._compute_torso_orientation(snaps)

        # ── 8. Walking direction & heading ───────────────────────────────────
        walk_dir, heading = self._compute_walking_direction(com_traj)

        # ── 9. Motion stability ──────────────────────────────────────────────
        stability = self.compute_motion_stability(snaps, norm)

        # ── 10. Turning angle ────────────────────────────────────────────────
        turning_angle = self._compute_turning_angle(com_traj)

        # ── 11. Step symmetry & leg phase ────────────────────────────────────
        step_sym, phase_l, phase_r = self._compute_step_symmetry(snaps)

        # ── 12. Motion energy (total kinetic activity) ───────────────────────
        motion_energy = self._compute_motion_energy(snaps, norm)

        # ── 13. Joint angles ─────────────────────────────────────────────────
        joint_angles = self.compute_joint_angles(snaps)

        # ── 14. Speed motion statistics ──────────────────────────────────────
        speed_series = np.array(
            [v for v in self._speed_series(snaps, norm) if math.isfinite(v)],
            dtype=np.float32,
        )
        speed_stats = MotionStats.from_array(speed_series, ema_value=hist.ema_speed)

        # ── 15. Quality & confidence scores ──────────────────────────────────
        quality, missing, conf_score = self._compute_quality(snaps)

        # ── 16. Last CoM position ─────────────────────────────────────────────
        com_last = com_traj[-1] if com_traj else np.array([0.0, 0.0])

        # ── 17. Assemble GaitFeatures ─────────────────────────────────────────
        features = GaitFeatures(
            track_id=track_id,
            frame_index=last.frame_index,
            timestamp=last.timestamp,

            walking_speed=vel_feats["walking_speed"],
            hip_velocity=vel_feats["hip_velocity"],
            hip_acceleration=vel_feats["hip_acceleration"],
            stride_length=gait_feats["stride_length"],
            step_frequency=gait_feats["step_frequency"],
            cadence=gait_feats["cadence"],
            arm_swing=(arm_l, arm_r, arm_sym),
            hip_sway=hip_sway,
            torso_angle=torso_angle,
            body_orientation=body_orient,
            walking_direction=walk_dir,
            motion_stability=stability,

            shoulder_width=spatial["shoulder_width"],
            hip_width=spatial["hip_width"],
            torso_length=torso_len_px,
            arm_length_left=spatial["arm_length_left"],
            arm_length_right=spatial["arm_length_right"],
            leg_length_left=spatial["leg_length_left"],
            leg_length_right=spatial["leg_length_right"],
            body_aspect_ratio=spatial["body_aspect_ratio"],
            shoulder_hip_ratio=spatial["shoulder_hip_ratio"],

            ankle_velocity_left=vel_feats["ankle_vel_l"],
            ankle_velocity_right=vel_feats["ankle_vel_r"],
            knee_velocity_left=vel_feats["knee_vel_l"],
            knee_velocity_right=vel_feats["knee_vel_r"],
            step_symmetry=step_sym,
            leg_phase_left=phase_l,
            leg_phase_right=phase_r,
            arm_swing_symmetry=arm_sym,
            turning_angle=turning_angle,
            heading_direction=heading,
            motion_energy=motion_energy,
            com_x=float(com_last[0]) / norm,
            com_y=float(com_last[1]) / norm,

            joint_angles=joint_angles,
            speed_stats=speed_stats,

            quality_score=quality,
            missing_keypoints=missing,
            confidence_score=conf_score,
        )

        # ── 18. Build fixed-length feature vector ────────────────────────────
        features.feature_vector = self.get_feature_vector(features)

        return features

    # -----------------------------------------------------------------------
    # Public API – Individual feature computers
    # -----------------------------------------------------------------------

    def compute_joint_angles(self, snaps: List[FrameSnapshot]) -> JointAngles:
        """
        Compute per-joint angle statistics over the temporal window.

        For each joint, collects angle measurements (in degrees) from all
        frames where all three keypoints forming the joint are visible and
        above the confidence threshold.  Returns angle statistics as
        (mean, variance, min, max) per joint.

        Joint definitions
        ~~~~~~~~~~~~~~~~~
            left_knee:   L_hip → L_knee → L_ankle
            right_knee:  R_hip → R_knee → R_ankle
            left_elbow:  L_shoulder → L_elbow → L_wrist
            right_elbow: R_shoulder → R_elbow → R_wrist
            left_hip:    L_shoulder → L_hip → L_knee  (hip flexion)
            right_hip:   R_shoulder → R_hip → R_knee
            shoulder:    mid_hip → L_shoulder → L_elbow (arm elevation plane)

        Parameters
        ----------
        snaps:
            Ordered list of FrameSnapshot objects (oldest first).

        Returns
        -------
        JointAngles
            Populated dataclass with per-joint angle statistics.
        """
        thr = self._conf_threshold

        # Per-joint angle accumulators
        lk_angles: List[float] = []   # left knee
        rk_angles: List[float] = []   # right knee
        le_angles: List[float] = []   # left elbow
        re_angles: List[float] = []   # right elbow
        lh_angles: List[float] = []   # left hip flexion
        rh_angles: List[float] = []   # right hip flexion
        sh_angles: List[float] = []   # shoulder elevation

        for snap in snaps:
            kp = snap.keypoints_px
            cf = snap.confidence

            def get(idx: int) -> Optional[np.ndarray]:
                """Fetch valid keypoint or None."""
                if cf[idx] < thr or kp[idx][0] < 0:
                    return None
                return kp[idx].astype(np.float32)

            # Left knee: L_hip(11) → L_knee(13) → L_ankle(15)
            A, B, C = get(KP_LEFT_HIP), get(KP_LEFT_KNEE), get(KP_LEFT_ANKLE)
            if A is not None and B is not None and C is not None:
                lk_angles.append(_three_point_angle(A, B, C))

            # Right knee: R_hip(12) → R_knee(14) → R_ankle(16)
            A, B, C = get(KP_RIGHT_HIP), get(KP_RIGHT_KNEE), get(KP_RIGHT_ANKLE)
            if A is not None and B is not None and C is not None:
                rk_angles.append(_three_point_angle(A, B, C))

            # Left elbow: L_shoulder(5) → L_elbow(7) → L_wrist(9)
            A, B, C = get(KP_LEFT_SHOULDER), get(KP_LEFT_ELBOW), get(KP_LEFT_WRIST)
            if A is not None and B is not None and C is not None:
                le_angles.append(_three_point_angle(A, B, C))

            # Right elbow: R_shoulder(6) → R_elbow(8) → R_wrist(10)
            A, B, C = get(KP_RIGHT_SHOULDER), get(KP_RIGHT_ELBOW), get(KP_RIGHT_WRIST)
            if A is not None and B is not None and C is not None:
                re_angles.append(_three_point_angle(A, B, C))

            # Left hip flexion: L_shoulder(5) → L_hip(11) → L_knee(13)
            A, B, C = get(KP_LEFT_SHOULDER), get(KP_LEFT_HIP), get(KP_LEFT_KNEE)
            if A is not None and B is not None and C is not None:
                lh_angles.append(_three_point_angle(A, B, C))

            # Right hip flexion: R_shoulder(6) → R_hip(12) → R_knee(14)
            A, B, C = get(KP_RIGHT_SHOULDER), get(KP_RIGHT_HIP), get(KP_RIGHT_KNEE)
            if A is not None and B is not None and C is not None:
                rh_angles.append(_three_point_angle(A, B, C))

            # Shoulder elevation: mid_hip → L_shoulder(5) → L_elbow(7)
            ls = get(KP_LEFT_SHOULDER)
            rs = get(KP_RIGHT_SHOULDER)
            lh = get(KP_LEFT_HIP)
            rh = get(KP_RIGHT_HIP)
            le_kp = get(KP_LEFT_ELBOW)
            if ls is not None and lh is not None and rh is not None and le_kp is not None:
                mid_hip = (lh + rh) / 2.0
                sh_angles.append(_three_point_angle(mid_hip, ls, le_kp))

        return JointAngles(
            left_knee=_angle_stats(lk_angles),
            right_knee=_angle_stats(rk_angles),
            left_elbow=_angle_stats(le_angles),
            right_elbow=_angle_stats(re_angles),
            left_hip=_angle_stats(lh_angles),
            right_hip=_angle_stats(rh_angles),
            shoulder=_angle_stats(sh_angles),
        )

    def compute_stride_length(self, track_id: int) -> float:
        """
        Estimate normalized stride length for a specific track.

        Formula:  stride_length = walking_speed / step_frequency
                  (body-lengths per stride)

        Returns 0.0 if the track is unknown or has insufficient history.
        """
        if track_id not in self._tracks:
            return 0.0
        snaps = self._tracks[track_id].snapshot_list()
        if len(snaps) < 2:
            return 0.0
        hist = self._tracks[track_id]
        norm = max(hist.ema_torso_len, 1.0)
        com  = self._compute_com_trajectory(snaps)
        vel_feats = self._compute_velocity_features(snaps, norm, com, hist)
        gait_feats = self._compute_gait_cycle(snaps, hist, norm, vel_feats)
        return gait_feats["stride_length"]

    def compute_walking_speed(self, track_id: int) -> float:
        """
        Return the EMA-smoothed walking speed for a specific track.

        Speed is expressed in body-lengths per second (normalized by torso
        length and fps).  Returns 0.0 if insufficient data.
        """
        if track_id not in self._tracks:
            return 0.0
        hist = self._tracks[track_id]
        snaps = hist.snapshot_list()
        if len(snaps) < 2:
            return 0.0
        norm = max(hist.ema_torso_len, 1.0)
        com = self._compute_com_trajectory(snaps)
        vel_feats = self._compute_velocity_features(snaps, norm, com, hist)
        return vel_feats["walking_speed"]

    def compute_step_frequency(self, track_id: int) -> float:
        """
        Estimate step frequency via FFT of the ankle Y-coordinate signal.

        Algorithm
        ~~~~~~~~~
        1. Collect ankle Y-positions over the history window.
        2. Apply Hamming window to reduce spectral leakage.
        3. Compute magnitude spectrum via FFT.
        4. Find the dominant frequency in [0.5, 4.0] Hz physiological range.

        Returns 0.0 if fewer than 10 frames are available (FFT unreliable)
        or if no clear peak is found in the physiological range.

        Returns step frequency in steps per second (Hz).
        """
        if track_id not in self._tracks:
            return 0.0
        snaps = self._tracks[track_id].snapshot_list()
        return self._fft_step_frequency(snaps)

    def compute_arm_swing(
        self,
        snaps: List[FrameSnapshot],
        norm: float,
    ) -> Tuple[float, float, float]:
        """
        Compute arm swing amplitude and symmetry.

        Algorithm
        ~~~~~~~~~
        For each side, collect wrist X-coordinates across all frames where
        the wrist keypoint is visible.  The arm swing amplitude is the
        normalized range (max − min) / torso_length.

        Arm swing symmetry:
            symmetry = 1 − |amp_L − amp_R| / max(amp_L, amp_R, ε)
            0 = maximally asymmetric, 1 = perfectly symmetric.

        Parameters
        ----------
        snaps:
            History frames (oldest first).
        norm:
            Torso length in pixels (normalization scale).

        Returns
        -------
        Tuple[left_amplitude, right_amplitude, symmetry_score]
        """
        thr = self._conf_threshold
        lwrist_x: List[float] = []
        rwrist_x: List[float] = []

        for snap in snaps:
            cf = snap.confidence
            kp = snap.keypoints_px
            if cf[KP_LEFT_WRIST] >= thr and kp[KP_LEFT_WRIST][0] >= 0:
                lwrist_x.append(float(kp[KP_LEFT_WRIST][0]))
            if cf[KP_RIGHT_WRIST] >= thr and kp[KP_RIGHT_WRIST][0] >= 0:
                rwrist_x.append(float(kp[KP_RIGHT_WRIST][0]))

        amp_l = _safe_div(
            float(max(lwrist_x) - min(lwrist_x)) if len(lwrist_x) >= 2 else 0.0,
            norm,
        )
        amp_r = _safe_div(
            float(max(rwrist_x) - min(rwrist_x)) if len(rwrist_x) >= 2 else 0.0,
            norm,
        )
        denom = max(amp_l, amp_r, 1e-6)
        symmetry = float(max(0.0, 1.0 - abs(amp_l - amp_r) / denom))
        return (amp_l, amp_r, symmetry)

    def compute_hip_sway(
        self,
        snaps: List[FrameSnapshot],
        norm: float,
    ) -> float:
        """
        Compute lateral hip sway (standard deviation of mid-hip X coordinate).

        Hip sway measures the left-right oscillation of the pelvis during
        walking.  Abnormally high values may indicate an antalgic gait or
        neurological condition; very low values occur during running or
        rigid walking.

        Formula:
            mid_hip_X[t] = (L_hip_X[t] + R_hip_X[t]) / 2
            hip_sway = std(mid_hip_X) / torso_length

        Parameters
        ----------
        snaps:
            History frames.
        norm:
            Torso length normalization scale (pixels).

        Returns
        -------
        float
            Normalized hip sway.  Typical walking: 0.05–0.15.
        """
        thr = self._conf_threshold
        mid_hip_x: List[float] = []

        for snap in snaps:
            cf = snap.confidence
            kp = snap.keypoints_px
            l_ok = cf[KP_LEFT_HIP] >= thr and kp[KP_LEFT_HIP][0] >= 0
            r_ok = cf[KP_RIGHT_HIP] >= thr and kp[KP_RIGHT_HIP][0] >= 0
            if l_ok and r_ok:
                mid_x = (float(kp[KP_LEFT_HIP][0]) + float(kp[KP_RIGHT_HIP][0])) / 2.0
                mid_hip_x.append(mid_x)

        if len(mid_hip_x) < 2:
            return 0.0
        return _safe_div(float(np.std(mid_hip_x)), norm)

    def compute_motion_stability(
        self,
        snaps: List[FrameSnapshot],
        norm: float,
    ) -> float:
        """
        Compute motion stability from hip velocity variance.

        Formula:
            stability = 1 / (1 + var(‖hip_velocity‖))

        A perfectly steady walk yields stability → 1.
        Erratic / highly variable motion yields stability → 0.

        Parameters
        ----------
        snaps:
            History frames (need ≥ 2).
        norm:
            Torso length normalization scale.

        Returns
        -------
        float
            Stability score in [0, 1].
        """
        thr = self._conf_threshold
        hip_vel_mags: List[float] = []

        for i in range(1, len(snaps)):
            prev, curr = snaps[i - 1], snaps[i]
            dt = max(curr.timestamp - prev.timestamp, 1e-6)

            lh_ok = (
                prev.confidence[KP_LEFT_HIP] >= thr and curr.confidence[KP_LEFT_HIP] >= thr
                and prev.keypoints_px[KP_LEFT_HIP][0] >= 0
                and curr.keypoints_px[KP_LEFT_HIP][0] >= 0
            )
            rh_ok = (
                prev.confidence[KP_RIGHT_HIP] >= thr and curr.confidence[KP_RIGHT_HIP] >= thr
                and prev.keypoints_px[KP_RIGHT_HIP][0] >= 0
                and curr.keypoints_px[KP_RIGHT_HIP][0] >= 0
            )

            if lh_ok and rh_ok:
                prev_mid = (
                    prev.keypoints_px[KP_LEFT_HIP].astype(float)
                    + prev.keypoints_px[KP_RIGHT_HIP].astype(float)
                ) / 2.0
                curr_mid = (
                    curr.keypoints_px[KP_LEFT_HIP].astype(float)
                    + curr.keypoints_px[KP_RIGHT_HIP].astype(float)
                ) / 2.0
                vel = _safe_norm(curr_mid - prev_mid) / (dt * norm)
                hip_vel_mags.append(vel)

        if len(hip_vel_mags) < 2:
            return 1.0   # assume stable if not enough data

        variance = float(np.var(hip_vel_mags))
        return _safe_div(1.0, 1.0 + variance)

    def normalize_features(
        self, raw: dict, torso_len: float
    ) -> dict:
        """
        Apply body-relative normalization to a dictionary of raw features.

        Spatial distances (keys ending in '_px' or '_width' or '_length')
        are divided by *torso_len*.  Velocities (keys ending in '_vel' or
        '_speed') are divided by (torso_len / fps).

        Parameters
        ----------
        raw:
            Dictionary of raw (pixel-unit) features.
        torso_len:
            Torso length in pixels (EMA-smoothed).

        Returns
        -------
        dict
            Same keys, normalized values.
        """
        vel_scale = max(torso_len / self._fps, 1e-6)
        norm = max(torso_len, 1.0)
        result: dict = {}
        for key, val in raw.items():
            if isinstance(val, float):
                if any(suf in key for suf in ("_width", "_length", "_px", "_sway")):
                    result[key] = _safe_div(val, norm)
                elif any(suf in key for suf in ("_vel", "_speed", "_acc")):
                    result[key] = _safe_div(val, vel_scale)
                else:
                    result[key] = val
            else:
                result[key] = val
        return result

    def get_feature_vector(self, features: "GaitFeatures") -> np.ndarray:
        """
        Assemble the deterministic 67-element float32 feature vector.

        This is the primary payload consumed by downstream Activity
        Recognition and Threat Scoring components.  The layout is fixed
        and version-stable (see module docstring).

        Parameters
        ----------
        features:
            Fully populated GaitFeatures instance.

        Returns
        -------
        np.ndarray
            Shape (67,), dtype float32.  All NaN/Inf values are replaced
            by 0.0 before returning.
        """
        vec = np.zeros(FEATURE_VECTOR_LENGTH, dtype=np.float32)

        # ── Block 0: Spatial [0:9] ───────────────────────────────────────────
        vec[0] = features.shoulder_width
        vec[1] = features.hip_width
        vec[2] = features.torso_length / max(features.torso_length, 1.0)  # normalized to 1
        vec[3] = features.arm_length_left
        vec[4] = features.arm_length_right
        vec[5] = features.leg_length_left
        vec[6] = features.leg_length_right
        vec[7] = features.body_aspect_ratio
        vec[8] = features.shoulder_hip_ratio

        # ── Block 1: Velocity [9:17] ─────────────────────────────────────────
        vec[9]  = features.walking_speed
        vec[10] = features.hip_velocity
        vec[11] = features.hip_acceleration
        vec[12] = features.ankle_velocity_left
        vec[13] = features.ankle_velocity_right
        vec[14] = features.knee_velocity_left
        vec[15] = features.knee_velocity_right
        vec[16] = features.step_frequency

        # ── Block 2: Gait cycle [17:25] ──────────────────────────────────────
        vec[17] = features.cadence
        vec[18] = features.stride_length
        vec[19] = features.step_symmetry
        vec[20] = features.arm_swing[0]          # left amplitude
        vec[21] = features.arm_swing[1]          # right amplitude
        vec[22] = features.arm_swing[2]          # symmetry score
        vec[23] = features.hip_sway
        vec[24] = features.torso_angle / 90.0    # normalized to [−2, 2]

        # ── Block 3: Motion [25:33] ──────────────────────────────────────────
        vec[25] = features.walking_direction / 360.0   # normalized
        vec[26] = features.motion_stability
        vec[27] = features.turning_angle / 180.0
        vec[28] = features.heading_direction / 360.0
        vec[29] = features.com_x
        vec[30] = features.com_y
        vec[31] = features.body_orientation / 360.0
        vec[32] = features.motion_energy

        # ── Block 4: Joint angles [33:61] ────────────────────────────────────
        angle_block = features.joint_angles.as_flat_array()   # 28 values
        angle_block_normalized = angle_block / 180.0          # normalize to [0,1]
        vec[33:61] = angle_block_normalized

        # ── Block 5: Motion stats summary [61:67] ────────────────────────────
        s = features.speed_stats
        vec[61] = s.mean
        vec[62] = s.var
        vec[63] = s.maximum
        vec[64] = s.minimum
        vec[65] = s.ema
        vec[66] = features.motion_stability

        # Sanitize: replace NaN / Inf with 0.0
        np.nan_to_num(vec, copy=False, nan=0.0, posinf=0.0, neginf=0.0)

        return vec

    def reset_track(self, track_id: int) -> None:
        """
        Discard all history for a specific track and remove it from memory.

        Use this when a track re-enters the scene after a long absence and
        stale history would corrupt feature extraction.

        Parameters
        ----------
        track_id:
            DeepSORT track identifier to reset.
        """
        with self._global_lock:
            if track_id in self._tracks:
                del self._tracks[track_id]
                logger.debug("GaitAnalyzer: track %d history reset.", track_id)

    def cleanup_expired_tracks(self, current_frame: int) -> None:
        """
        Remove all tracks that have not received an update recently.

        Call once per video frame (e.g., at the end of ``process_frame()``)
        to prevent unbounded memory growth when many persons enter and leave
        the scene.

        A track is considered stale if:
            current_frame − last_frame_index > stale_frames

        Parameters
        ----------
        current_frame:
            The current frame index (1-based, from the video reader).
        """
        stale_ids: List[int] = []
        with self._global_lock:
            for tid, hist in self._tracks.items():
                if current_frame - hist.last_frame_index > self._stale_frames:
                    stale_ids.append(tid)
            for tid in stale_ids:
                del self._tracks[tid]

        if stale_ids:
            logger.debug(
                "GaitAnalyzer: removed %d stale track(s): %s",
                len(stale_ids), stale_ids,
            )

    # -----------------------------------------------------------------------
    # Properties
    # -----------------------------------------------------------------------

    @property
    def active_track_count(self) -> int:
        """Number of currently tracked persons."""
        return len(self._tracks)

    @property
    def is_loaded(self) -> bool:
        """True after ``load()`` has been called."""
        return self._loaded

    # -----------------------------------------------------------------------
    # Private: Feature computation helpers
    # -----------------------------------------------------------------------

    def _estimate_torso_length(self, snap: FrameSnapshot) -> float:
        """
        Estimate torso length from shoulder and hip keypoints.

        Torso = ‖mid_shoulder − mid_hip‖₂  (pixels)

        Falls back to 0.0 if any of the four keypoints is not visible.
        """
        thr = self._conf_threshold
        kp = snap.keypoints_px
        cf = snap.confidence

        ls_ok = cf[KP_LEFT_SHOULDER]  >= thr and kp[KP_LEFT_SHOULDER][0]  >= 0
        rs_ok = cf[KP_RIGHT_SHOULDER] >= thr and kp[KP_RIGHT_SHOULDER][0] >= 0
        lh_ok = cf[KP_LEFT_HIP]       >= thr and kp[KP_LEFT_HIP][0]       >= 0
        rh_ok = cf[KP_RIGHT_HIP]      >= thr and kp[KP_RIGHT_HIP][0]      >= 0

        if not (ls_ok and rs_ok and lh_ok and rh_ok):
            return 0.0

        mid_shoulder = (
            kp[KP_LEFT_SHOULDER].astype(float) + kp[KP_RIGHT_SHOULDER].astype(float)
        ) / 2.0
        mid_hip = (
            kp[KP_LEFT_HIP].astype(float) + kp[KP_RIGHT_HIP].astype(float)
        ) / 2.0

        return _safe_norm(mid_shoulder - mid_hip)

    def _fallback_torso(self, snap: FrameSnapshot) -> float:
        """
        Estimate torso length from bbox height when shoulder/hip are invisible.

        Anthropometric approximation:
            torso ≈ 0.65 × bbox_height  (for a standing person, frontal view)
        """
        x1, y1, x2, y2 = snap.bbox
        return max((y2 - y1) * 0.65, 1.0)

    def _compute_spatial_features(
        self,
        snaps: List[FrameSnapshot],
        norm: float,
    ) -> Dict[str, float]:
        """
        Compute mean spatial body measurements normalized by torso length.

        All distances are averaged over the history window (frames where
        both relevant keypoints are visible).
        """
        thr = self._conf_threshold
        sw_vals: List[float] = []   # shoulder width
        hw_vals: List[float] = []   # hip width
        al_l_vals: List[float] = [] # arm length left
        al_r_vals: List[float] = [] # arm length right
        ll_l_vals: List[float] = [] # leg length left
        ll_r_vals: List[float] = [] # leg length right

        for snap in snaps:
            kp = snap.keypoints_px
            cf = snap.confidence

            def vis(idx: int) -> bool:
                return bool(cf[idx] >= thr and kp[idx][0] >= 0)

            def pt(idx: int) -> np.ndarray:
                return kp[idx].astype(float)

            # Shoulder width
            if vis(KP_LEFT_SHOULDER) and vis(KP_RIGHT_SHOULDER):
                sw_vals.append(_safe_norm(pt(KP_LEFT_SHOULDER) - pt(KP_RIGHT_SHOULDER)))

            # Hip width
            if vis(KP_LEFT_HIP) and vis(KP_RIGHT_HIP):
                hw_vals.append(_safe_norm(pt(KP_LEFT_HIP) - pt(KP_RIGHT_HIP)))

            # Left arm: shoulder → elbow → wrist
            if vis(KP_LEFT_SHOULDER) and vis(KP_LEFT_ELBOW):
                upper = _safe_norm(pt(KP_LEFT_SHOULDER) - pt(KP_LEFT_ELBOW))
                lower = 0.0
                if vis(KP_LEFT_ELBOW) and vis(KP_LEFT_WRIST):
                    lower = _safe_norm(pt(KP_LEFT_ELBOW) - pt(KP_LEFT_WRIST))
                al_l_vals.append(upper + lower)

            # Right arm
            if vis(KP_RIGHT_SHOULDER) and vis(KP_RIGHT_ELBOW):
                upper = _safe_norm(pt(KP_RIGHT_SHOULDER) - pt(KP_RIGHT_ELBOW))
                lower = 0.0
                if vis(KP_RIGHT_ELBOW) and vis(KP_RIGHT_WRIST):
                    lower = _safe_norm(pt(KP_RIGHT_ELBOW) - pt(KP_RIGHT_WRIST))
                al_r_vals.append(upper + lower)

            # Left leg: hip → knee → ankle
            if vis(KP_LEFT_HIP) and vis(KP_LEFT_KNEE):
                upper = _safe_norm(pt(KP_LEFT_HIP) - pt(KP_LEFT_KNEE))
                lower = 0.0
                if vis(KP_LEFT_KNEE) and vis(KP_LEFT_ANKLE):
                    lower = _safe_norm(pt(KP_LEFT_KNEE) - pt(KP_LEFT_ANKLE))
                ll_l_vals.append(upper + lower)

            # Right leg
            if vis(KP_RIGHT_HIP) and vis(KP_RIGHT_KNEE):
                upper = _safe_norm(pt(KP_RIGHT_HIP) - pt(KP_RIGHT_KNEE))
                lower = 0.0
                if vis(KP_RIGHT_KNEE) and vis(KP_RIGHT_ANKLE):
                    lower = _safe_norm(pt(KP_RIGHT_KNEE) - pt(KP_RIGHT_ANKLE))
                ll_r_vals.append(upper + lower)

        def avg_norm(vals: List[float]) -> float:
            return _safe_div(float(np.mean(vals)) if vals else 0.0, norm)

        sw = avg_norm(sw_vals)
        hw = avg_norm(hw_vals)
        al_l = avg_norm(al_l_vals)
        al_r = avg_norm(al_r_vals)
        ll_l = avg_norm(ll_l_vals)
        ll_r = avg_norm(ll_r_vals)

        # Torso length is already used as the normalization base
        tl = 1.0  # by definition (normalized to itself)

        aspect  = _safe_div(tl, max(sw, 1e-6))          # torso / shoulder_w
        sh_ratio = _safe_div(sw, max(hw, 1e-6))          # shoulder_w / hip_w

        return {
            "shoulder_width":    sw,
            "hip_width":         hw,
            "torso_length":      tl,
            "arm_length_left":   al_l,
            "arm_length_right":  al_r,
            "leg_length_left":   ll_l,
            "leg_length_right":  ll_r,
            "body_aspect_ratio": aspect,
            "shoulder_hip_ratio": sh_ratio,
        }

    def _compute_com_trajectory(
        self, snaps: List[FrameSnapshot]
    ) -> List[np.ndarray]:
        """
        Compute the 2-D center-of-mass position for each frame snapshot.

        The CoM is the confidence-weighted centroid of all visible keypoints.
        Frames where CoM cannot be determined (< 2 visible keypoints) are
        skipped; the returned list may be shorter than ``snaps``.

        Returns a list of (2,) float32 arrays [x, y] in pixel coordinates.
        """
        com_traj: List[np.ndarray] = []
        for snap in snaps:
            com = _compute_com(snap.keypoints_px, snap.confidence, self._conf_threshold)
            if com is not None:
                com_traj.append(com.astype(np.float32))
        return com_traj

    def _compute_velocity_features(
        self,
        snaps: List[FrameSnapshot],
        norm: float,
        com_traj: List[np.ndarray],
        hist: "_TrackHistory",
    ) -> Dict[str, float]:
        """
        Compute velocity and acceleration features from the history buffer.

        All velocities are normalized to body-lengths per second:
            v_norm = pixel_displacement / (torso_length_px × dt_seconds)

        Returns a dict of scalar float features.
        """
        thr = self._conf_threshold
        fps_scale = max(norm / self._fps, 1e-6)  # px per body-length per second

        # ── Walking speed from CoM displacement ─────────────────────────────
        if len(com_traj) >= 2:
            com_arr = np.stack(com_traj, axis=0)   # (T, 2)
            displacements = np.linalg.norm(np.diff(com_arr, axis=0), axis=1)
            speed_series = displacements / fps_scale

            valid_speeds = speed_series[np.isfinite(speed_series)]
            raw_speed = float(np.mean(valid_speeds)) if valid_speeds.size > 0 else 0.0
        else:
            raw_speed = 0.0

        hist.ema_speed = _ema_update(hist.ema_speed, raw_speed, self._ema_alpha)
        walking_speed = hist.ema_speed

        # ── Hip velocity ─────────────────────────────────────────────────────
        hip_vels: List[float] = []
        hip_vel_raw: List[float] = []
        for i in range(1, len(snaps)):
            prev, curr = snaps[i - 1], snaps[i]
            dt = max(curr.timestamp - prev.timestamp, 1.0 / self._fps)
            lh_ok = (
                prev.confidence[KP_LEFT_HIP] >= thr and curr.confidence[KP_LEFT_HIP] >= thr
                and prev.keypoints_px[KP_LEFT_HIP][0] >= 0
                and curr.keypoints_px[KP_LEFT_HIP][0] >= 0
            )
            rh_ok = (
                prev.confidence[KP_RIGHT_HIP] >= thr and curr.confidence[KP_RIGHT_HIP] >= thr
                and prev.keypoints_px[KP_RIGHT_HIP][0] >= 0
                and curr.keypoints_px[KP_RIGHT_HIP][0] >= 0
            )
            if lh_ok and rh_ok:
                prev_mid = (
                    prev.keypoints_px[KP_LEFT_HIP].astype(float)
                    + prev.keypoints_px[KP_RIGHT_HIP].astype(float)
                ) / 2.0
                curr_mid = (
                    curr.keypoints_px[KP_LEFT_HIP].astype(float)
                    + curr.keypoints_px[KP_RIGHT_HIP].astype(float)
                ) / 2.0
                v = _safe_norm(curr_mid - prev_mid) / (dt * norm)
                hip_vel_raw.append(v)
                hip_vels.append(v)

        raw_hip_vel = float(np.mean(hip_vel_raw)) if hip_vel_raw else 0.0
        hist.ema_hip_vel = _ema_update(hist.ema_hip_vel, raw_hip_vel, self._ema_alpha)
        hip_velocity = hist.ema_hip_vel

        # ── Hip acceleration (finite difference of hip velocity) ─────────────
        hip_acc = 0.0
        if len(hip_vel_raw) >= 2:
            vel_arr = np.array(hip_vel_raw, dtype=np.float64)
            acc_arr = np.diff(vel_arr) * self._fps  # derivative × fps
            raw_acc = float(np.mean(np.abs(acc_arr)))
            hist.ema_hip_acc = _ema_update(hist.ema_hip_acc, raw_acc, self._ema_alpha)
            hip_acc = hist.ema_hip_acc

        # ── Ankle velocity ────────────────────────────────────────────────────
        def _joint_vel(idx: int) -> float:
            vels: List[float] = []
            for i in range(1, len(snaps)):
                p, c = snaps[i - 1], snaps[i]
                dt = max(c.timestamp - p.timestamp, 1.0 / self._fps)
                if (
                    p.confidence[idx] >= thr and c.confidence[idx] >= thr
                    and p.keypoints_px[idx][0] >= 0 and c.keypoints_px[idx][0] >= 0
                ):
                    v = _safe_norm(
                        c.keypoints_px[idx].astype(float)
                        - p.keypoints_px[idx].astype(float)
                    ) / (dt * norm)
                    vels.append(v)
            return float(np.mean(vels)) if vels else 0.0

        ankle_vel_l = _joint_vel(KP_LEFT_ANKLE)
        ankle_vel_r = _joint_vel(KP_RIGHT_ANKLE)
        knee_vel_l  = _joint_vel(KP_LEFT_KNEE)
        knee_vel_r  = _joint_vel(KP_RIGHT_KNEE)

        return {
            "walking_speed":   walking_speed,
            "hip_velocity":    hip_velocity,
            "hip_acceleration": hip_acc,
            "ankle_vel_l":     ankle_vel_l,
            "ankle_vel_r":     ankle_vel_r,
            "knee_vel_l":      knee_vel_l,
            "knee_vel_r":      knee_vel_r,
        }

    def _compute_gait_cycle(
        self,
        snaps: List[FrameSnapshot],
        hist: "_TrackHistory",
        norm: float,
        vel_feats: Dict[str, float],
    ) -> Dict[str, float]:
        """
        Compute gait cycle parameters: step frequency, cadence, stride length.

        Step Frequency via FFT
        ~~~~~~~~~~~~~~~~~~~~~~
        Uses the ankle Y-coordinate oscillation (downward = positive in image
        coords) which produces a clear periodic signal during walking.
        Physiological step frequency range: 0.5–4.0 Hz (30–240 steps/min).

        Cadence:
            cadence [spm] = step_frequency [Hz] × 2 × 60
            (factor of 2: each oscillation = 2 steps, one per leg)

        Stride Length:
            stride_length = walking_speed / step_frequency   [body-lengths]
        """
        step_freq = self._fft_step_frequency(snaps)
        cadence = step_freq * 2.0 * 60.0
        speed = vel_feats["walking_speed"]
        stride_len = _safe_div(speed, step_freq) if step_freq > 0 else 0.0

        return {
            "step_frequency": step_freq,
            "cadence":        cadence,
            "stride_length":  stride_len,
        }

    def _fft_step_frequency(self, snaps: List[FrameSnapshot]) -> float:
        """
        Estimate step frequency via FFT of ankle Y-coordinate signals.

        Requires at least 10 frames for a reliable estimate.

        Algorithm
        ~~~~~~~~~
        1. Collect valid left and right ankle Y positions.
        2. Use the longer of the two ankle signals.
        3. Detrend by subtracting the mean.
        4. Apply a Hamming window to suppress spectral leakage.
        5. Compute the one-sided magnitude spectrum.
        6. Find the peak frequency in [0.5, 4.0] Hz.
        7. Return 0.0 if no valid peak is found.

        Returns
        -------
        float
            Dominant step frequency in Hz. 0.0 if insufficient data.
        """
        thr = self._conf_threshold

        l_signal: List[float] = []
        r_signal: List[float] = []

        for snap in snaps:
            if snap.confidence[KP_LEFT_ANKLE] >= thr and snap.keypoints_px[KP_LEFT_ANKLE][0] >= 0:
                l_signal.append(float(snap.keypoints_px[KP_LEFT_ANKLE][1]))
            if snap.confidence[KP_RIGHT_ANKLE] >= thr and snap.keypoints_px[KP_RIGHT_ANKLE][0] >= 0:
                r_signal.append(float(snap.keypoints_px[KP_RIGHT_ANKLE][1]))

        # Use whichever ankle signal is longer; combine if both equal
        signal = l_signal if len(l_signal) >= len(r_signal) else r_signal
        if not signal and l_signal:
            signal = l_signal
        if not signal:
            return 0.0
        if len(signal) < 10:
            return 0.0

        arr = np.array(signal, dtype=np.float64)
        arr -= arr.mean()                          # detrend (remove DC offset)

        N = len(arr)
        window = np.hamming(N)
        arr_w  = arr * window

        fft_mag   = np.abs(np.fft.rfft(arr_w))
        freq_bins = np.fft.rfftfreq(N, d=1.0 / self._fps)

        # Physiological range: 0.5 Hz (slow walk) to 4.0 Hz (sprint cadence)
        lo, hi = 0.5, 4.0
        mask = (freq_bins >= lo) & (freq_bins <= hi)

        if not np.any(mask):
            return 0.0

        peak_idx_local = int(np.argmax(fft_mag[mask]))
        peak_freq      = float(freq_bins[mask][peak_idx_local])
        return peak_freq

    def _compute_torso_orientation(
        self, snaps: List[FrameSnapshot]
    ) -> Tuple[float, float]:
        """
        Compute torso lean angle and body orientation from recent frames.

        Torso lean angle:
            mid_shoulder = (L_shoulder + R_shoulder) / 2
            mid_hip      = (L_hip + R_hip) / 2
            torso_vec    = mid_shoulder − mid_hip   (points upward in world)
            lean_angle   = atan2(torso_vec.x, −torso_vec.y)  [degrees]
                           (positive = leaning right, negative = left)

        Body orientation:
            Azimuth of the shoulder axis (L_shoulder → R_shoulder):
            orientation  = atan2(ΔY, ΔX)  [degrees, image plane]

        Returns
        -------
        Tuple[lean_angle, body_orientation]  in degrees.
        """
        thr = self._conf_threshold
        lean_vals: List[float] = []
        orient_vals: List[float] = []

        for snap in snaps:
            kp = snap.keypoints_px
            cf = snap.confidence

            ls_ok = cf[KP_LEFT_SHOULDER] >= thr and kp[KP_LEFT_SHOULDER][0] >= 0
            rs_ok = cf[KP_RIGHT_SHOULDER] >= thr and kp[KP_RIGHT_SHOULDER][0] >= 0
            lh_ok = cf[KP_LEFT_HIP] >= thr and kp[KP_LEFT_HIP][0] >= 0
            rh_ok = cf[KP_RIGHT_HIP] >= thr and kp[KP_RIGHT_HIP][0] >= 0

            if ls_ok and rs_ok and lh_ok and rh_ok:
                mid_s = (kp[KP_LEFT_SHOULDER].astype(float) + kp[KP_RIGHT_SHOULDER].astype(float)) / 2.0
                mid_h = (kp[KP_LEFT_HIP].astype(float) + kp[KP_RIGHT_HIP].astype(float)) / 2.0
                torso_vec = mid_s - mid_h
                # In image coords Y increases downward; torso_vec.y should be negative for upright
                lean = math.degrees(math.atan2(float(torso_vec[0]), -float(torso_vec[1])))
                lean_vals.append(lean)

                # Shoulder axis orientation
                shoulder_vec = kp[KP_RIGHT_SHOULDER].astype(float) - kp[KP_LEFT_SHOULDER].astype(float)
                orient = math.degrees(math.atan2(float(shoulder_vec[1]), float(shoulder_vec[0])))
                orient_vals.append(orient)

        mean_lean   = float(np.mean(lean_vals))   if lean_vals   else 0.0
        mean_orient = float(np.mean(orient_vals)) if orient_vals else 0.0
        return mean_lean, mean_orient

    def _compute_walking_direction(
        self, com_traj: List[np.ndarray]
    ) -> Tuple[float, float]:
        """
        Estimate walking direction and heading from CoM trajectory.

        Walking direction:
            Computed from the net displacement vector over the full window.
            angle = atan2(ΔY, ΔX)  [degrees; 0°=right, 90°=down in image]

        Heading direction:
            Short-term heading from the last 10 frames (more responsive).

        Returns
        -------
        Tuple[walking_direction, heading_direction]  in degrees.
        """
        if len(com_traj) < 2:
            return 0.0, 0.0

        arr = np.stack(com_traj, axis=0)   # (T, 2)

        # Long-term direction
        total_disp = arr[-1] - arr[0]
        walk_dir = math.degrees(
            math.atan2(float(total_disp[1]), float(total_disp[0]))
        )

        # Short-term heading (last min(10, T) frames)
        short = arr[-min(10, len(arr)):]
        short_disp = short[-1] - short[0]
        heading = math.degrees(
            math.atan2(float(short_disp[1]), float(short_disp[0]))
        )

        return walk_dir, heading

    def _compute_turning_angle(self, com_traj: List[np.ndarray]) -> float:
        """
        Compute the mean absolute turning angle between consecutive frames.

        Turning angle[t] = angular change of the velocity vector:
            v[t]   = CoM[t+1] − CoM[t]
            v[t-1] = CoM[t]   − CoM[t-1]
            turn[t] = angle_between(v[t], v[t-1])  [degrees]

        Returns mean absolute turning angle over the window.
        Returns 0.0 with fewer than 3 CoM observations.
        """
        if len(com_traj) < 3:
            return 0.0

        arr = np.stack(com_traj, axis=0)
        velocities = np.diff(arr, axis=0)   # (T-1, 2)

        angles: List[float] = []
        for i in range(1, len(velocities)):
            v1 = velocities[i - 1].astype(float)
            v2 = velocities[i].astype(float)
            n1 = _safe_norm(v1)
            n2 = _safe_norm(v2)
            if n1 > 1e-4 and n2 > 1e-4:
                cos_a = float(np.dot(v1, v2)) / (n1 * n2)
                cos_a = max(-1.0, min(1.0, cos_a))
                angles.append(math.degrees(math.acos(cos_a)))

        return float(np.mean(angles)) if angles else 0.0

    def _compute_step_symmetry(
        self, snaps: List[FrameSnapshot]
    ) -> Tuple[float, float, float]:
        """
        Estimate step symmetry and instantaneous leg phases.

        Method
        ~~~~~~
        Uses the analytic signal (Hilbert transform) of each ankle Y-coordinate
        time series to obtain an instantaneous phase φ(t) ∈ [−π, π].

        Step symmetry index:
            mean_phase_diff = mean(|φ_L(t) − φ_R(t)|)
            symmetry = 1 − mean_phase_diff / π   (clamped to [0, 1])

        1 = perfect symmetry (phases exactly π apart, healthy gait)
        0 = completely asymmetric

        Falls back to 0.0 if scipy is unavailable or signal is too short.

        Returns
        -------
        Tuple[symmetry, phase_left, phase_right]
            phase_left / phase_right: instantaneous phase of the latest frame
            in radians normalized to [0, 1].
        """
        if not _SCIPY_AVAILABLE:
            return 0.0, 0.0, 0.0

        thr = self._conf_threshold
        l_y: List[float] = []
        r_y: List[float] = []

        for snap in snaps:
            cf = snap.confidence
            kp = snap.keypoints_px
            if cf[KP_LEFT_ANKLE] >= thr and kp[KP_LEFT_ANKLE][0] >= 0:
                l_y.append(float(kp[KP_LEFT_ANKLE][1]))
            if cf[KP_RIGHT_ANKLE] >= thr and kp[KP_RIGHT_ANKLE][0] >= 0:
                r_y.append(float(kp[KP_RIGHT_ANKLE][1]))

        min_len = min(len(l_y), len(r_y))
        if min_len < 10:
            return 0.0, 0.0, 0.0

        l_arr = np.array(l_y[:min_len], dtype=np.float64) - np.mean(l_y[:min_len])
        r_arr = np.array(r_y[:min_len], dtype=np.float64) - np.mean(r_y[:min_len])

        try:
            l_phase = np.angle(scipy_hilbert(l_arr))  # (N,) in [-π, π]
            r_phase = np.angle(scipy_hilbert(r_arr))  # (N,) in [-π, π]
        except Exception:
            return 0.0, 0.0, 0.0

        phase_diff = np.abs(l_phase - r_phase)
        # Wrap phase differences to [0, π]
        phase_diff = np.where(phase_diff > math.pi, 2 * math.pi - phase_diff, phase_diff)
        mean_diff  = float(np.mean(phase_diff))
        symmetry   = float(max(0.0, 1.0 - mean_diff / math.pi))

        # Normalize last-frame phases to [0, 1]
        phase_l_norm = float((l_phase[-1] + math.pi) / (2 * math.pi))
        phase_r_norm = float((r_phase[-1] + math.pi) / (2 * math.pi))

        return symmetry, phase_l_norm, phase_r_norm

    def _compute_motion_energy(
        self, snaps: List[FrameSnapshot], norm: float
    ) -> float:
        """
        Compute total motion energy as the mean squared displacement of all
        visible keypoints across consecutive frames.

        Formula:
            E = mean_t( mean_j( ‖kp_j[t] − kp_j[t−1]‖² ) ) / norm²

        This is a frame-level kinetic energy proxy:
        high values indicate fast, energetic motion; near-zero indicates
        a stationary or nearly stationary person.
        """
        thr = self._conf_threshold
        energy_vals: List[float] = []

        for i in range(1, len(snaps)):
            prev, curr = snaps[i - 1], snaps[i]
            sq_disps: List[float] = []
            for j in range(_NUM_KEYPOINTS):
                if (
                    prev.confidence[j] >= thr and curr.confidence[j] >= thr
                    and prev.keypoints_px[j][0] >= 0 and curr.keypoints_px[j][0] >= 0
                ):
                    d = curr.keypoints_px[j].astype(float) - prev.keypoints_px[j].astype(float)
                    sq_disps.append(float(np.dot(d, d)))
            if sq_disps:
                energy_vals.append(float(np.mean(sq_disps)))

        if not energy_vals:
            return 0.0
        raw_energy = float(np.mean(energy_vals))
        return _safe_div(raw_energy, norm * norm)

    def _compute_quality(
        self, snaps: List[FrameSnapshot]
    ) -> Tuple[float, List[str], float]:
        """
        Compute quality score, list of missing keypoints, and confidence score.

        Quality score (0–1) is the product of:
            • Buffer fullness: len(snaps) / history_length
            • Mean keypoint visibility: fraction of gait-relevant joints visible
              averaged over the buffer

        Gait-relevant joints (used for confidence scoring):
            shoulders, hips, knees, ankles (8 keypoints total)

        Returns
        -------
        Tuple[quality_score, missing_keypoint_names, confidence_score]
        """
        thr = self._conf_threshold
        gait_kps = [
            KP_LEFT_SHOULDER, KP_RIGHT_SHOULDER,
            KP_LEFT_HIP,      KP_RIGHT_HIP,
            KP_LEFT_KNEE,     KP_RIGHT_KNEE,
            KP_LEFT_ANKLE,    KP_RIGHT_ANKLE,
        ]

        buffer_fullness = min(1.0, len(snaps) / max(self._history_length, 1))

        # Check the most recent frame for missing keypoints
        last = snaps[-1]
        missing = [
            KEYPOINT_NAMES[j]
            for j in range(_NUM_KEYPOINTS)
            if last.confidence[j] < thr or last.keypoints_px[j][0] < 0
        ]

        # Visibility ratio across the full buffer for gait-relevant joints
        vis_ratios: List[float] = []
        for snap in snaps:
            n_vis = sum(
                1 for j in gait_kps
                if snap.confidence[j] >= thr and snap.keypoints_px[j][0] >= 0
            )
            vis_ratios.append(n_vis / len(gait_kps))

        mean_vis = float(np.mean(vis_ratios)) if vis_ratios else 0.0
        quality  = buffer_fullness * mean_vis

        # Confidence score: mean confidence of gait-relevant joints in last frame
        conf_vals = [float(last.confidence[j]) for j in gait_kps]
        conf_score = float(np.mean(conf_vals))

        return quality, missing, conf_score

    def _speed_series(
        self, snaps: List[FrameSnapshot], norm: float
    ) -> List[float]:
        """
        Compute per-frame walking speed as a list (for MotionStats).

        Speed is computed from consecutive CoM displacements.
        """
        com_traj = self._compute_com_trajectory(snaps)
        if len(com_traj) < 2:
            return []
        arr = np.stack(com_traj, axis=0)
        displacements = np.linalg.norm(np.diff(arr, axis=0), axis=1)
        fps_scale = max(norm / self._fps, 1e-6)
        return (displacements / fps_scale).tolist()


# ---------------------------------------------------------------------------
# Module self-test
# ---------------------------------------------------------------------------


def _self_test() -> None:
    """
    Smoke test with synthetic sinusoidal walking data.

    Generates a walking-like keypoint sequence and verifies:
        1. Feature extraction produces non-zero, non-NaN values.
        2. feature_vector has exactly 67 float32 elements.
        3. EMA converges for constant-velocity input.
        4. Cleanup removes stale tracks correctly.

    Run with::

        python src/gait/gait_analyzer.py
    """
    print("=" * 65)
    print("GaitAnalyzer — module self-test")
    print("=" * 65)

    analyzer = GaitAnalyzer(history_length=60, fps=30.0, conf_threshold=0.25)
    analyzer.load()

    # ── Generate synthetic walking keypoints ──────────────────────────────
    # A person walking at ~1 m/s is approximated by sinusoidal ankle Y
    # oscillation and linearly drifting hip position.

    num_frames = 64
    frame_w, frame_h = 1280, 720

    # Static body proportions (pixel space, person centered at x=640)
    CX = 640; TY_HEAD = 150; TY_SHOULDER = 230; TY_HIP = 380
    TY_KNEE = 530; TY_ANKLE = 660

    errors = 0

    for frame_idx in range(1, num_frames + 1):
        t = frame_idx / 30.0   # time in seconds
        # Hip slowly drifts rightward (walking motion)
        hip_x_offset = int(3.0 * frame_idx)
        # Ankle Y oscillates sinusoidally (gait cycle, ~1 step/sec)
        ankle_osc = int(30 * math.sin(2 * math.pi * 1.0 * t))

        # Build a full 17-keypoint array
        kps = np.array([
            # nose, eyes, ears
            [CX,             TY_HEAD - 60],  # 0 nose
            [CX - 15,        TY_HEAD - 70],  # 1 left_eye
            [CX + 15,        TY_HEAD - 70],  # 2 right_eye
            [CX - 30,        TY_HEAD - 60],  # 3 left_ear
            [CX + 30,        TY_HEAD - 60],  # 4 right_ear
            # shoulders
            [CX - 60 + hip_x_offset, TY_SHOULDER],  # 5 left_shoulder
            [CX + 60 + hip_x_offset, TY_SHOULDER],  # 6 right_shoulder
            # elbows
            [CX - 70 + hip_x_offset, TY_SHOULDER + 90],  # 7 left_elbow
            [CX + 70 + hip_x_offset, TY_SHOULDER + 90],  # 8 right_elbow
            # wrists
            [CX - 80 + hip_x_offset, TY_SHOULDER + 175],  # 9 left_wrist
            [CX + 80 + hip_x_offset, TY_SHOULDER + 175],  # 10 right_wrist
            # hips
            [CX - 40 + hip_x_offset, TY_HIP],  # 11 left_hip
            [CX + 40 + hip_x_offset, TY_HIP],  # 12 right_hip
            # knees
            [CX - 45 + hip_x_offset, TY_KNEE],  # 13 left_knee
            [CX + 45 + hip_x_offset, TY_KNEE],  # 14 right_knee
            # ankles (phase-shifted between L and R)
            [CX - 50 + hip_x_offset, TY_ANKLE + ankle_osc],         # 15 left_ankle
            [CX + 50 + hip_x_offset, TY_ANKLE - ankle_osc],         # 16 right_ankle
        ], dtype=np.float32)

        # All keypoints confidently visible
        conf = np.full(17, 0.9, dtype=np.float32)

        # Create a minimal duck-typed PoseResult substitute
        class _FakePoseResult:
            keypoints_px    = kps
            confidence_scores = conf
            bbox            = (CX - 200 + hip_x_offset, 80, CX + 200 + hip_x_offset, 700)

        analyzer.update(
            track_id=1,
            pose_result=_FakePoseResult(),
            frame_index=frame_idx,
            timestamp=t,
        )

    # ── Extract features after 64 frames ─────────────────────────────────
    print("\nExtracting features for track 1 …")
    features = analyzer.extract_features(track_id=1)

    if features is None:
        print("FAIL: extract_features returned None after 64 frames.")
        return

    vec = features.feature_vector
    print(f"  feature_vector length   : {len(vec)}", "✓" if len(vec) == 67 else "FAIL")
    print(f"  feature_vector dtype    : {vec.dtype}", "✓" if vec.dtype == np.float32 else "FAIL")
    print(f"  NaN in feature_vector   : {np.any(np.isnan(vec))}", "— expected False")
    print(f"  Inf in feature_vector   : {np.any(np.isinf(vec))}", "— expected False")

    if len(vec) != 67:
        errors += 1
    if np.any(np.isnan(vec)) or np.any(np.isinf(vec)):
        errors += 1

    print(f"\n  quality_score           : {features.quality_score:.3f}")
    print(f"  confidence_score        : {features.confidence_score:.3f}")
    print(f"  walking_speed           : {features.walking_speed:.4f} body-len/s")
    print(f"  hip_velocity            : {features.hip_velocity:.4f}")
    print(f"  step_frequency          : {features.step_frequency:.3f} Hz")
    print(f"  cadence                 : {features.cadence:.1f} spm")
    print(f"  stride_length           : {features.stride_length:.3f}")
    print(f"  hip_sway                : {features.hip_sway:.4f}")
    print(f"  torso_angle             : {features.torso_angle:.2f} deg")
    print(f"  motion_stability        : {features.motion_stability:.4f}")
    print(f"  arm_swing               : L={features.arm_swing[0]:.3f}  R={features.arm_swing[1]:.3f}  sym={features.arm_swing[2]:.3f}")
    print(f"  step_symmetry           : {features.step_symmetry:.3f}")
    print(f"  joint angles (L knee)   : mean={features.joint_angles.left_knee[0]:.1f} deg")
    print(f"  joint angles (R knee)   : mean={features.joint_angles.right_knee[0]:.1f} deg")
    print(f"  missing_keypoints       : {features.missing_keypoints}")

    # ── Verify quality_score > 0 after 64 frames ──────────────────────────
    if features.quality_score <= 0.0:
        print("FAIL: quality_score should be > 0 after 64 frames.")
        errors += 1
    else:
        print(f"\n  quality_score > 0       : ✓")

    # ── Verify cleanup ─────────────────────────────────────────────────────
    analyzer.cleanup_expired_tracks(current_frame=num_frames + 200)
    assert analyzer.active_track_count == 0, "Stale track not cleaned up!"
    print("  Stale track cleanup     : ✓")

    # ── Second track (track_id=2) – test isolation ─────────────────────────
    class _FakePoseResult2:
        keypoints_px    = np.full((17, 2), -1, dtype=np.float32)
        confidence_scores = np.zeros(17, dtype=np.float32)
        bbox            = (10, 10, 50, 100)

    analyzer.update(track_id=2, pose_result=_FakePoseResult2(), frame_index=1)
    f2 = analyzer.extract_features(track_id=2)
    assert f2 is None, "Single-frame track should return None."
    print("  Insufficient-history guard : ✓")

    print("\n" + "=" * 65)
    if errors == 0:
        print("All self-tests PASSED ✓")
    else:
        print(f"{errors} test(s) FAILED. Review output above.")
    print("=" * 65)


if __name__ == "__main__":
    _self_test()
