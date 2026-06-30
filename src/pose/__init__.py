"""
pose/__init__.py
----------------
Pose estimation sub-package for the Gait-Aware Threat Assessment Framework.

Exposes:
    MoveNetEstimator   – singleton-friendly TFLite/TF wrapper for MoveNet Lightning.
    PoseResult         – dataclass carrying keypoints + metadata for one person.
    KEYPOINT_NAMES     – ordered list mapping index → body-part name.
    SKELETON_EDGES     – list of (src_idx, dst_idx) pairs for skeleton drawing.
"""

from .movenet_estimator import (  # noqa: F401
    MoveNetEstimator,
    PoseResult,
    KEYPOINT_NAMES,
    SKELETON_EDGES,
)
