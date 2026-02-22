from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass
class PoseSequence:
    fps: float
    landmarks: np.ndarray  # [T, J, 3]
    visibility: np.ndarray  # [T, J]
    frame_size: tuple[int, int]
    timestamps: np.ndarray  # [T]


@dataclass
class ShotSegment:
    shot_id: int
    start: int
    end: int
    release: int


@dataclass
class PhaseIntervals:
    set_up: tuple[int, int]
    draw: tuple[int, int]
    anchor: tuple[int, int]
    aim_expand: tuple[int, int]
    release: tuple[int, int]
    follow_through: tuple[int, int]


@dataclass
class ShotAnalysis:
    segment: ShotSegment
    phases: PhaseIntervals


@dataclass
class AlignmentResult:
    reference_shot_id: int
    aligned_shots: dict[int, np.ndarray]  # [T_ref, J, 3]
    warp_paths: dict[int, list[tuple[int, int]]] = field(default_factory=dict)


@dataclass
class MetricsResult:
    per_shot_score: dict[int, float]
    per_shot_per_joint: dict[int, list[float]]
    frame_joint_diff: np.ndarray  # [T_ref, J]


JSONDict = dict[str, Any]
