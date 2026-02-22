from __future__ import annotations

from collections import defaultdict

import numpy as np

from .types import AlignmentResult, ShotSegment


def normalize_landmarks(landmarks: np.ndarray) -> np.ndarray:
    """Root- and scale-normalize landmarks to make shots comparable."""
    # Root at hip-center and scale by shoulder width.
    left_hip, right_hip = 23, 24
    left_shoulder, right_shoulder = 11, 12

    hips = 0.5 * (landmarks[:, left_hip] + landmarks[:, right_hip])
    centered = landmarks - hips[:, None, :]

    shoulder_vec = landmarks[:, left_shoulder, :2] - landmarks[:, right_shoulder, :2]
    shoulder_width = np.linalg.norm(shoulder_vec, axis=1)
    shoulder_width = np.where(shoulder_width < 1e-6, 1.0, shoulder_width)
    scale = shoulder_width[:, None, None]

    return centered / scale


def dtw_path(seq_a: np.ndarray, seq_b: np.ndarray) -> list[tuple[int, int]]:
    """Classic DTW path on flattened frame features."""
    n, m = seq_a.shape[0], seq_b.shape[0]
    if n == 0 or m == 0:
        return []

    cost = np.full((n + 1, m + 1), np.inf, dtype=np.float64)
    cost[0, 0] = 0.0
    back = np.zeros((n + 1, m + 1, 2), dtype=np.int32)

    for i in range(1, n + 1):
        for j in range(1, m + 1):
            d = float(np.linalg.norm(seq_a[i - 1] - seq_b[j - 1]))
            choices = [cost[i - 1, j], cost[i, j - 1], cost[i - 1, j - 1]]
            k = int(np.argmin(choices))
            if k == 0:
                pi, pj = i - 1, j
            elif k == 1:
                pi, pj = i, j - 1
            else:
                pi, pj = i - 1, j - 1
            cost[i, j] = d + choices[k]
            back[i, j] = [pi, pj]

    i, j = n, m
    path: list[tuple[int, int]] = []
    while i > 0 and j > 0:
        path.append((i - 1, j - 1))
        pi, pj = back[i, j]
        i, j = int(pi), int(pj)

    path.reverse()
    return path


def warp_shot_to_reference(
    shot: np.ndarray,
    reference_len: int,
    path: list[tuple[int, int]],
) -> np.ndarray:
    if reference_len <= 0:
        return np.empty((0,) + shot.shape[1:], dtype=np.float32)
    if shot.shape[0] == 0:
        return np.zeros((reference_len,) + shot.shape[1:], dtype=np.float32)

    buckets: dict[int, list[int]] = defaultdict(list)
    for i_ref, j_shot in path:
        buckets[int(i_ref)].append(int(j_shot))

    warped = np.zeros((reference_len,) + shot.shape[1:], dtype=np.float32)
    last = shot[0]

    for i in range(reference_len):
        js = buckets.get(i)
        if js:
            warped[i] = np.mean(shot[js], axis=0)
            last = warped[i]
        else:
            warped[i] = last

    return warped


def _choose_reference_shot(shot_arrays: dict[int, np.ndarray], policy: str) -> int:
    ids = sorted(shot_arrays.keys())
    if not ids:
        return 0
    if policy == "first":
        return ids[0]

    lengths = sorted((arr.shape[0], sid) for sid, arr in shot_arrays.items())
    return lengths[len(lengths) // 2][1]


def align_shots(
    landmarks: np.ndarray,
    shots: list[ShotSegment],
    reference_policy: str = "median",
) -> AlignmentResult:
    shot_arrays: dict[int, np.ndarray] = {}
    for s in shots:
        arr = landmarks[s.start : s.end + 1]
        shot_arrays[s.shot_id] = arr

    reference_id = _choose_reference_shot(shot_arrays, policy=reference_policy)
    reference = shot_arrays[reference_id]
    ref_flat = reference.reshape(reference.shape[0], -1)

    aligned: dict[int, np.ndarray] = {}
    paths: dict[int, list[tuple[int, int]]] = {}

    for sid, arr in shot_arrays.items():
        if sid == reference_id:
            aligned[sid] = arr
            paths[sid] = [(i, i) for i in range(arr.shape[0])]
            continue

        arr_flat = arr.reshape(arr.shape[0], -1)
        path = dtw_path(ref_flat, arr_flat)
        aligned[sid] = warp_shot_to_reference(arr, reference_len=reference.shape[0], path=path)
        paths[sid] = path

    return AlignmentResult(reference_shot_id=reference_id, aligned_shots=aligned, warp_paths=paths)
