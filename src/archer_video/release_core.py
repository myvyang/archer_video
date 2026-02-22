from __future__ import annotations

import numpy as np

from . import landmarks as lmk


def moving_average(x: np.ndarray, window: int) -> np.ndarray:
    if window <= 1:
        return x
    k = np.ones(window, dtype=np.float32) / float(window)
    return np.convolve(x, k, mode="same")


def _wrist_indices(draw_hand: str) -> tuple[int, int]:
    if draw_hand == "left":
        return lmk.LEFT_WRIST, lmk.RIGHT_WRIST
    return lmk.RIGHT_WRIST, lmk.LEFT_WRIST


def _roi_bounds(x: float, y: float, w: int, h: int, r_norm: float) -> tuple[int, int, int, int] | None:
    if not np.isfinite(x) or not np.isfinite(y):
        return None
    if x < 0 or x > 1 or y < 0 or y > 1:
        return None

    cx = int(np.clip(x * w, 0, max(0, w - 1)))
    cy = int(np.clip(y * h, 0, max(0, h - 1)))
    r = max(4, int(r_norm * min(w, h)))
    x0 = max(0, cx - r)
    y0 = max(0, cy - r)
    x1 = min(w - 1, cx + r)
    y1 = min(h - 1, cy + r)
    if x1 <= x0 or y1 <= y0:
        return None
    return x0, y0, x1, y1


def _roi_motion(gray_prev: np.ndarray, gray_cur: np.ndarray, roi: tuple[int, int, int, int] | None) -> float:
    if roi is None:
        return 0.0
    x0, y0, x1, y1 = roi
    prev = gray_prev[y0 : y1 + 1, x0 : x1 + 1]
    cur = gray_cur[y0 : y1 + 1, x0 : x1 + 1]
    if prev.size == 0 or cur.size == 0:
        return 0.0
    diff = np.abs(cur.astype(np.float32) - prev.astype(np.float32))
    return float(np.mean(diff) / 255.0)


def compute_motion_energy(
    video_path: str,
    landmarks: np.ndarray,
    draw_hand: str,
    frame_stride: int,
    max_frames: int | None,
    roi_radius_norm: float = 0.055,
    smooth_window: int = 5,
) -> np.ndarray:
    """Estimate per-frame motion energy around draw/bow wrists from video frames.

    Returns energy array aligned with processed landmark frames [T].
    """
    try:
        import cv2
    except ImportError:
        return np.zeros((landmarks.shape[0],), dtype=np.float32)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return np.zeros((landmarks.shape[0],), dtype=np.float32)

    draw_idx, bow_idx = _wrist_indices(draw_hand)

    t_target = landmarks.shape[0]
    energy = np.zeros((t_target,), dtype=np.float32)

    raw_idx = 0
    t = 0
    gray_prev = None
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        if raw_idx % frame_stride != 0:
            raw_idx += 1
            continue

        if t >= t_target:
            break
        if max_frames is not None and t >= max_frames:
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        if gray_prev is not None:
            dxy = landmarks[t, draw_idx, :2]
            bxy = landmarks[t, bow_idx, :2]
            draw_roi = _roi_bounds(float(dxy[0]), float(dxy[1]), width, height, roi_radius_norm)
            bow_roi = _roi_bounds(float(bxy[0]), float(bxy[1]), width, height, roi_radius_norm)

            draw_e = _roi_motion(gray_prev, gray, draw_roi)
            bow_e = _roi_motion(gray_prev, gray, bow_roi)
            energy[t] = 0.72 * draw_e + 0.28 * bow_e

        gray_prev = gray
        t += 1
        raw_idx += 1

    cap.release()

    if smooth_window > 1:
        energy = moving_average(energy, window=smooth_window)

    return energy


def robust_z(x: np.ndarray) -> np.ndarray:
    med = float(np.nanmedian(x))
    mad = float(np.nanmedian(np.abs(x - med)))
    scale = max(1e-6, 1.4826 * mad)
    return (x - med) / scale
