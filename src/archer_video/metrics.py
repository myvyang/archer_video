from __future__ import annotations

import numpy as np

from .types import AlignmentResult, MetricsResult


def compute_alignment_metrics(alignment: AlignmentResult) -> MetricsResult:
    ref_id = alignment.reference_shot_id
    ref = alignment.aligned_shots[ref_id]

    per_shot_score: dict[int, float] = {}
    per_shot_per_joint: dict[int, list[float]] = {}

    diffs: list[np.ndarray] = []

    for sid, arr in alignment.aligned_shots.items():
        diff = np.linalg.norm(arr - ref, axis=2)  # [T, J]
        per_shot_score[sid] = float(np.mean(diff))
        per_shot_per_joint[sid] = np.mean(diff, axis=0).astype(float).tolist()

        if sid != ref_id:
            diffs.append(diff)

    if diffs:
        frame_joint_diff = np.mean(np.stack(diffs, axis=0), axis=0)
    else:
        frame_joint_diff = np.zeros((ref.shape[0], ref.shape[1]), dtype=np.float32)

    return MetricsResult(
        per_shot_score=per_shot_score,
        per_shot_per_joint=per_shot_per_joint,
        frame_joint_diff=frame_joint_diff,
    )
