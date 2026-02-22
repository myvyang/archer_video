from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import landmarks as lmk
from .config import AnalysisConfig
from .release_core import robust_z
from .types import PhaseIntervals, ShotAnalysis, ShotSegment

PHASE_ORDER = ["set_up", "draw", "anchor", "aim_expand", "release", "follow_through"]


@dataclass
class SegmentationSignals:
    draw_hand: str
    wrist_speed: np.ndarray
    wrist_to_face: np.ndarray
    bow_raise_speed: np.ndarray
    motion_energy: np.ndarray | None = None
    release_score: np.ndarray | None = None


def moving_average(x: np.ndarray, window: int) -> np.ndarray:
    if window <= 1:
        return x
    kernel = np.ones(window, dtype=np.float32) / float(window)
    return np.convolve(x, kernel, mode="same")


def choose_draw_hand(landmarks: np.ndarray, preferred: str) -> str:
    if preferred in {"left", "right"}:
        return preferred

    shoulder_mid = 0.5 * (landmarks[:, lmk.LEFT_SHOULDER, :2] + landmarks[:, lmk.RIGHT_SHOULDER, :2])
    left = landmarks[:, lmk.LEFT_WRIST, :2]
    right = landmarks[:, lmk.RIGHT_WRIST, :2]

    # No face recognition: infer draw hand from torso-relative motion pattern.
    left_d = np.nanmedian(np.linalg.norm(left - shoulder_mid, axis=1))
    right_d = np.nanmedian(np.linalg.norm(right - shoulder_mid, axis=1))
    left_speed = np.nanmedian(np.linalg.norm(np.diff(left, axis=0, prepend=left[[0]]), axis=1))
    right_speed = np.nanmedian(np.linalg.norm(np.diff(right, axis=0, prepend=right[[0]]), axis=1))

    left_score = (-left_d) + 0.5 * left_speed
    right_score = (-right_d) + 0.5 * right_speed
    return "left" if left_score >= right_score else "right"


def _wrist_index(draw_hand: str) -> int:
    return lmk.LEFT_WRIST if draw_hand == "left" else lmk.RIGHT_WRIST


def _build_anchor_proxy(landmarks: np.ndarray, draw_hand: str, use_torso_anchor_proxy: bool) -> np.ndarray:
    _ = use_torso_anchor_proxy  # Face landmarks are intentionally not used.
    left_sh = landmarks[:, lmk.LEFT_SHOULDER, :2]
    right_sh = landmarks[:, lmk.RIGHT_SHOULDER, :2]
    left_hip = landmarks[:, lmk.LEFT_HIP, :2]
    right_hip = landmarks[:, lmk.RIGHT_HIP, :2]

    shoulder_mid = 0.5 * (left_sh + right_sh)
    hip_mid = 0.5 * (left_hip + right_hip)
    torso_up = shoulder_mid - hip_mid
    shoulder_axis = right_sh - left_sh

    # Proxy near jaw/anchor region without relying on face-specific detection.
    side_scale = -0.14 if draw_hand == "left" else 0.14
    anchor = shoulder_mid + 0.30 * torso_up + side_scale * shoulder_axis
    return anchor


def compute_signals(
    landmarks: np.ndarray,
    draw_hand: str,
    smooth_window: int = 5,
    use_torso_anchor_proxy: bool = True,
) -> SegmentationSignals:
    wrist_idx = _wrist_index(draw_hand)
    bow_wrist_idx = lmk.RIGHT_WRIST if draw_hand == "left" else lmk.LEFT_WRIST
    wrist = landmarks[:, wrist_idx, :2]
    bow_wrist = landmarks[:, bow_wrist_idx, :2]
    anchor_proxy = _build_anchor_proxy(landmarks, draw_hand=draw_hand, use_torso_anchor_proxy=use_torso_anchor_proxy)

    wrist_to_face = np.linalg.norm(wrist - anchor_proxy, axis=1)
    wrist_to_face = moving_average(wrist_to_face, smooth_window)

    wrist_delta = np.diff(wrist, axis=0, prepend=wrist[[0]])
    wrist_speed = np.linalg.norm(wrist_delta, axis=1)
    wrist_speed = moving_average(wrist_speed, smooth_window)

    bow_y = moving_average(bow_wrist[:, 1], smooth_window)
    # Image Y axis is downward; upward raising => negative delta_y.
    bow_raise_speed = np.clip(-(np.diff(bow_y, prepend=bow_y[0])), 0.0, None)
    bow_raise_speed = moving_average(bow_raise_speed, smooth_window)

    return SegmentationSignals(
        draw_hand=draw_hand,
        wrist_speed=wrist_speed,
        wrist_to_face=wrist_to_face,
        bow_raise_speed=bow_raise_speed,
    )


def detect_release_frames(signals: SegmentationSignals, fps: float, cfg: AnalysisConfig) -> list[int]:
    speed = signals.wrist_speed
    dist = signals.wrist_to_face
    dist_diff = np.diff(dist, prepend=dist[0])

    positive_diff = np.clip(dist_diff, 0.0, None)
    speed_th = float(np.quantile(speed, cfg.release_speed_quantile))
    diff_th = float(np.quantile(positive_diff, 0.7)) if np.any(positive_diff > 0) else 0.0
    near_face_th = float(np.quantile(dist, cfg.anchor_distance_quantile))

    speed_z = robust_z(speed)
    diff_z = robust_z(positive_diff)

    motion = signals.motion_energy if signals.motion_energy is not None else np.zeros_like(speed)
    motion_z = robust_z(motion)
    motion_weight = cfg.release_motion_weight if signals.motion_energy is not None else 0.0

    base = (1.0 - motion_weight) * (0.72 * speed_z + 0.28 * diff_z) + motion_weight * motion_z
    score = np.asarray(base, dtype=np.float32)
    score_th = float(np.quantile(score, cfg.release_score_quantile))

    candidates = np.where((score >= score_th) & (speed >= speed_th) & (positive_diff >= diff_th))[0]
    if candidates.size == 0:
        # fallback to robust high-speed peaks
        candidates = np.where(speed >= speed_th)[0]
    if candidates.size == 0:
        return []

    min_gap = max(1, int(cfg.min_release_gap_sec * fps))
    edge_guard = max(1, int(0.8 * fps))
    pre_win = max(2, int(0.3 * fps))
    post_win = max(2, int(0.2 * fps))
    calm_speed_th = float(np.quantile(speed, 0.7))

    def collect_peaks(strict: bool) -> list[int]:
        peaks: list[int] = []
        for i in candidates:
            if i <= edge_guard or i >= len(speed) - edge_guard:
                continue
            if i <= 0 or i >= len(speed) - 1:
                continue
            if speed[i] < speed[i - 1] or speed[i] < speed[i + 1]:
                continue

            lookback = max(0, i - int(0.4 * fps))
            near_face_ok = np.nanmedian(dist[lookback:i + 1]) <= near_face_th
            if not near_face_ok:
                continue

            if not strict:
                peaks.append(int(i))
                continue

            pre_slice = slice(max(0, i - pre_win), i + 1)
            post_slice = slice(i + 1, min(len(dist), i + 1 + post_win))
            pre_dist = float(np.nanmedian(dist[pre_slice]))
            post_dist = float(np.nanmedian(dist[post_slice])) if post_slice.start < post_slice.stop else pre_dist
            pre_speed = float(np.nanmedian(speed[pre_slice]))

            # Strict mode: calm before release, then distance expands.
            if post_dist > pre_dist and pre_speed <= calm_speed_th:
                peaks.append(int(i))
        return peaks

    def suppress_close_peaks(peaks: list[int]) -> list[int]:
        if not peaks:
            return []
        accepted: list[int] = []
        for idx in peaks:
            if not accepted:
                accepted.append(idx)
                continue
            if idx - accepted[-1] >= min_gap:
                accepted.append(idx)
                continue
            if score[idx] > score[accepted[-1]]:
                accepted[-1] = idx
        return accepted

    strict_hits = suppress_close_peaks(collect_peaks(strict=True))
    if len(strict_hits) >= 2:
        return strict_hits

    relaxed_hits = suppress_close_peaks(collect_peaks(strict=False))
    return relaxed_hits if relaxed_hits else strict_hits


def build_shot_segments(total_frames: int, release_frames: list[int]) -> list[ShotSegment]:
    if total_frames <= 0:
        return []
    if not release_frames:
        # Fallback: treat whole clip as one shot and place pseudo release near the end.
        pseudo_release = max(0, min(total_frames - 1, int(total_frames * 0.7)))
        return [ShotSegment(shot_id=0, start=0, end=total_frames - 1, release=pseudo_release)]

    release_frames = sorted(int(x) for x in release_frames)
    boundaries = [0]
    for i in range(len(release_frames) - 1):
        boundaries.append((release_frames[i] + release_frames[i + 1]) // 2)
    boundaries.append(total_frames - 1)

    shots: list[ShotSegment] = []
    for i, release in enumerate(release_frames):
        start = boundaries[i]
        end = boundaries[i + 1]
        if i > 0:
            start += 1
        shots.append(ShotSegment(shot_id=i, start=max(0, start), end=min(total_frames - 1, end), release=release))

    return shots


def _find_last_contiguous_run(mask: np.ndarray, min_len: int) -> tuple[int, int] | None:
    if mask.size == 0:
        return None

    runs: list[tuple[int, int]] = []
    start = None
    for i, v in enumerate(mask):
        if v and start is None:
            start = i
        if not v and start is not None:
            runs.append((start, i - 1))
            start = None
    if start is not None:
        runs.append((start, len(mask) - 1))

    runs = [r for r in runs if (r[1] - r[0] + 1) >= min_len]
    if not runs:
        return None
    return runs[-1]


def _find_first_contiguous_run(mask: np.ndarray, min_len: int) -> tuple[int, int] | None:
    if mask.size == 0:
        return None
    start = None
    for i, v in enumerate(mask):
        if v and start is None:
            start = i
        if (not v) and start is not None:
            if (i - start) >= min_len:
                return (start, i - 1)
            start = None
    if start is not None and (len(mask) - start) >= min_len:
        return (start, len(mask) - 1)
    return None


def _clip_interval(start: int, end: int, lo: int, hi: int) -> tuple[int, int]:
    s = max(lo, min(start, hi))
    e = max(lo, min(end, hi))
    if e < s:
        e = s
    return (int(s), int(e))


def infer_phases_for_shot(
    shot: ShotSegment,
    signals: SegmentationSignals,
    fps: float,
    cfg: AnalysisConfig,
) -> PhaseIntervals:
    start, end, release = shot.start, shot.end, shot.release
    pre_window = max(1, int(cfg.pre_release_window_sec * fps))
    follow_frames = max(1, int(cfg.follow_through_sec * fps))

    anchor_search_start = max(start, release - pre_window)
    if release <= anchor_search_start:
        anchor_search_start = start

    d = (
        signals.wrist_to_face[anchor_search_start:release]
        if release > anchor_search_start
        else np.array([], dtype=np.float32)
    )
    s = (
        signals.wrist_speed[anchor_search_start:release]
        if release > anchor_search_start
        else np.array([], dtype=np.float32)
    )

    if d.size >= 3:
        d_th = float(np.quantile(d, cfg.anchor_distance_quantile))
        s_th = float(np.quantile(s, cfg.anchor_speed_quantile))
        anchor_mask = (d <= d_th) & (s <= s_th)
        run = _find_last_contiguous_run(anchor_mask, cfg.min_anchor_frames)
        if run is not None:
            anchor_start = anchor_search_start + run[0]
            anchor_end = anchor_search_start + run[1]
        else:
            anchor_start = max(anchor_search_start, release - int(0.35 * fps))
            anchor_end = max(anchor_start, release - 1)
    else:
        anchor_start = max(anchor_search_start, release - int(0.35 * fps))
        anchor_end = max(anchor_start, release - 1)

    draw_start = start
    if anchor_start > start + 2:
        dist_seg = signals.wrist_to_face[start:anchor_start]
        pull_speed = np.clip(dist_seg[:-1] - dist_seg[1:], 0.0, None) if dist_seg.size >= 2 else np.array([], dtype=np.float32)
        raise_seg = signals.bow_raise_speed[start:anchor_start]

        if pull_speed.size > 0 and raise_seg.size > 0:
            pull_th = float(np.quantile(pull_speed, 0.62)) if np.any(pull_speed > 0) else 0.0
            raise_th = float(np.quantile(raise_seg, 0.62)) if np.any(raise_seg > 0) else 0.0

            # Align pull_speed length to segment length.
            pull_aligned = np.pad(pull_speed, (1, 0), mode="constant", constant_values=0.0)
            onset_mask = (raise_seg >= raise_th) | (pull_aligned >= pull_th)
            min_onset_len = max(2, int(0.10 * fps))
            run = _find_first_contiguous_run(onset_mask, min_onset_len)
            if run is not None:
                draw_start = start + run[0]
            else:
                for i in range(start + 1, anchor_start):
                    if signals.wrist_to_face[i] < signals.wrist_to_face[i - 1]:
                        draw_start = i - 1
                        break
        else:
            for i in range(start + 1, anchor_start):
                if signals.wrist_to_face[i] < signals.wrist_to_face[i - 1]:
                    draw_start = i - 1
                    break

    aim_start = anchor_start + max(1, (anchor_end - anchor_start + 1) // 2)
    follow_end = min(end, release + follow_frames)

    set_up = _clip_interval(start, draw_start - 1, start, end)
    draw = _clip_interval(draw_start, anchor_start - 1, start, end)
    anchor = _clip_interval(anchor_start, aim_start - 1, start, end)
    aim_expand = _clip_interval(aim_start, release - 1, start, end)
    release_int = _clip_interval(release, release, start, end)
    follow_through = _clip_interval(release + 1, follow_end, start, end)

    return PhaseIntervals(
        set_up=set_up,
        draw=draw,
        anchor=anchor,
        aim_expand=aim_expand,
        release=release_int,
        follow_through=follow_through,
    )


def analyze_shots(
    landmarks: np.ndarray,
    fps: float,
    cfg: AnalysisConfig,
    motion_energy: np.ndarray | None = None,
) -> tuple[list[ShotAnalysis], SegmentationSignals, list[int]]:
    draw_hand = choose_draw_hand(landmarks, cfg.draw_hand)
    signals = compute_signals(
        landmarks,
        draw_hand=draw_hand,
        smooth_window=cfg.signal_smooth_window,
        use_torso_anchor_proxy=cfg.use_torso_anchor_proxy,
    )
    signals.motion_energy = motion_energy

    # Save score curve for diagnostics.
    dist_diff = np.clip(np.diff(signals.wrist_to_face, prepend=signals.wrist_to_face[0]), 0.0, None)
    speed_z = robust_z(signals.wrist_speed)
    diff_z = robust_z(dist_diff)
    if motion_energy is not None:
        motion_z = robust_z(motion_energy)
        mw = cfg.release_motion_weight
        signals.release_score = ((1.0 - mw) * (0.72 * speed_z + 0.28 * diff_z) + mw * motion_z).astype(np.float32)
    else:
        signals.release_score = (0.72 * speed_z + 0.28 * diff_z).astype(np.float32)

    releases = detect_release_frames(signals, fps=fps, cfg=cfg)

    shots = build_shot_segments(total_frames=landmarks.shape[0], release_frames=releases)
    analyses = [
        ShotAnalysis(segment=s, phases=infer_phases_for_shot(s, signals=signals, fps=fps, cfg=cfg))
        for s in shots
    ]
    return analyses, signals, releases


def build_analyses_from_releases(
    total_frames: int,
    release_frames: list[int],
    signals: SegmentationSignals,
    fps: float,
    cfg: AnalysisConfig,
) -> list[ShotAnalysis]:
    shots = build_shot_segments(total_frames=total_frames, release_frames=release_frames)
    return [ShotAnalysis(segment=s, phases=infer_phases_for_shot(s, signals=signals, fps=fps, cfg=cfg)) for s in shots]


def build_frame_phase_labels(total_frames: int, analyses: list[ShotAnalysis]) -> list[str]:
    labels = ["set_up"] * total_frames

    def paint(interval: tuple[int, int], name: str) -> None:
        a, b = interval
        for i in range(a, b + 1):
            if 0 <= i < total_frames:
                labels[i] = name

    for item in analyses:
        paint(item.phases.set_up, "set_up")
        paint(item.phases.draw, "draw")
        paint(item.phases.anchor, "anchor")
        paint(item.phases.aim_expand, "aim_expand")
        paint(item.phases.release, "release")
        paint(item.phases.follow_through, "follow_through")

    return labels
