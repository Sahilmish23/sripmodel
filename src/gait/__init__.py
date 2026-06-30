"""
gait/__init__.py
----------------
Public API for the Gait Feature Extraction module.

Exposes:
    GaitAnalyzer  – main analysis engine
    GaitFeatures  – structured output dataclass consumed by downstream modules
    JointAngles   – per-joint angle statistics dataclass
    MotionStats   – scalar time-series statistics dataclass
    FrameSnapshot – immutable per-frame keypoint snapshot
"""

from gait.gait_analyzer import (
    FrameSnapshot,
    GaitAnalyzer,
    GaitFeatures,
    JointAngles,
    MotionStats,
)

__all__ = [
    "GaitAnalyzer",
    "GaitFeatures",
    "JointAngles",
    "MotionStats",
    "FrameSnapshot",
]
