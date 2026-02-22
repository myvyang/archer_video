from __future__ import annotations

import os
from pathlib import Path
import shutil
import subprocess
import math

import numpy as np

from . import landmarks as lmk
from .stage_labels import build_stage_labels_cn
from .types import ShotAnalysis


PHASE_BRG = {
    "set_up": (225, 202, 158),
    "draw": (189, 130, 49),
    "anchor": (84, 163, 49),
    "aim_expand": (118, 196, 116),
    "release": (14, 85, 230),
    "follow_through": (177, 107, 117),
}

FONT_CANDIDATES = [
    "/System/Library/Fonts/PingFang.ttc",
    "/System/Library/Fonts/STHeiti Light.ttc",
    "/System/Library/Fonts/Hiragino Sans GB.ttc",
    "/Library/Fonts/Arial Unicode.ttf",
]

_FONT_CACHE: dict[int, object | None] = {}
_STAGE_BADGE_CACHE: dict[tuple[str, int], np.ndarray | None] = {}


def _line_len(p1: tuple[int, int], p2: tuple[int, int]) -> float:
    return float(math.hypot(float(p2[0] - p1[0]), float(p2[1] - p1[1])))


def _line_angle_deg(p1: tuple[int, int], p2: tuple[int, int]) -> float:
    dx = float(p2[0] - p1[0])
    dy = float(p2[1] - p1[1])
    return float(math.degrees(math.atan2(dy, dx)) % 180.0)


def _point_line_distance(p: tuple[int, int], a: tuple[int, int], b: tuple[int, int]) -> float:
    ax, ay = float(a[0]), float(a[1])
    bx, by = float(b[0]), float(b[1])
    px, py = float(p[0]), float(p[1])
    abx = bx - ax
    aby = by - ay
    denom = abx * abx + aby * aby
    if denom <= 1e-8:
        return float(math.hypot(px - ax, py - ay))
    t = ((px - ax) * abx + (py - ay) * aby) / denom
    t = max(0.0, min(1.0, t))
    qx = ax + t * abx
    qy = ay + t * aby
    return float(math.hypot(px - qx, py - qy))


def _angle_delta_deg(a: float, b: float) -> float:
    d = abs(float(a) - float(b)) % 180.0
    return float(min(d, 180.0 - d))


def _bbox_from_points(
    points: list[tuple[int, int]],
    width: int,
    height: int,
    margin_px: int,
) -> tuple[int, int, int, int] | None:
    valid = [(x, y) for x, y in points if 0 <= x < width and 0 <= y < height]
    if not valid:
        return None
    xs = [p[0] for p in valid]
    ys = [p[1] for p in valid]
    x0 = max(0, min(xs) - margin_px)
    y0 = max(0, min(ys) - margin_px)
    x1 = min(width - 1, max(xs) + margin_px)
    y1 = min(height - 1, max(ys) + margin_px)
    if x1 <= x0 or y1 <= y0:
        return None
    return x0, y0, x1, y1


def _hough_lines_in_bbox(
    frame: np.ndarray,
    bbox: tuple[int, int, int, int] | None,
) -> list[tuple[tuple[int, int], tuple[int, int]]]:
    if bbox is None:
        return []
    import cv2

    x0, y0, x1, y1 = bbox
    roi = frame[y0 : y1 + 1, x0 : x1 + 1]
    if roi.size == 0:
        return []
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(gray, 60, 160)
    min_len = max(20, int(0.30 * min(roi.shape[0], roi.shape[1])))
    lines = cv2.HoughLinesP(
        edges,
        rho=1.0,
        theta=np.pi / 180.0,
        threshold=26,
        minLineLength=min_len,
        maxLineGap=18,
    )
    out: list[tuple[tuple[int, int], tuple[int, int]]] = []
    if lines is None:
        return out
    for ln in lines:
        x1r, y1r, x2r, y2r = ln[0]
        p1 = (int(x0 + x1r), int(y0 + y1r))
        p2 = (int(x0 + x2r), int(y0 + y2r))
        out.append((p1, p2))
    return out


def _detect_bow_string_lines(
    frame: np.ndarray,
    landmarks: np.ndarray,
    visibility: np.ndarray,
    draw_hand: str,
) -> tuple[tuple[tuple[int, int], tuple[int, int]] | None, tuple[tuple[int, int], tuple[int, int]] | None, bool, bool]:
    h, w = frame.shape[:2]
    draw_left = str(draw_hand).lower() == "left"
    bow_wrist_idx = lmk.RIGHT_WRIST if draw_left else lmk.LEFT_WRIST
    bow_elbow_idx = lmk.RIGHT_ELBOW if draw_left else lmk.LEFT_ELBOW
    draw_wrist_idx = lmk.LEFT_WRIST if draw_left else lmk.RIGHT_WRIST

    bow_wrist = _pt_from_norm(float(landmarks[bow_wrist_idx, 0]), float(landmarks[bow_wrist_idx, 1]), w, h)
    bow_elbow = _pt_from_norm(float(landmarks[bow_elbow_idx, 0]), float(landmarks[bow_elbow_idx, 1]), w, h)
    draw_wrist = _pt_from_norm(float(landmarks[draw_wrist_idx, 0]), float(landmarks[draw_wrist_idx, 1]), w, h)

    if bow_wrist is None or bow_elbow is None or draw_wrist is None:
        return None, None, False, False
    if visibility[bow_wrist_idx] < 0.08 or visibility[bow_elbow_idx] < 0.08 or visibility[draw_wrist_idx] < 0.08:
        return None, None, False, False

    margin = max(36, int(0.12 * min(w, h)))
    bow_bbox = _bbox_from_points([bow_wrist, bow_elbow], width=w, height=h, margin_px=margin)
    bow_lines = _hough_lines_in_bbox(frame, bow_bbox)
    if not bow_lines:
        return None, None, False, False

    # Prefer long, near-vertical lines close to bow wrist.
    best_bow = None
    best_score = -1e9
    for p1, p2 in bow_lines:
        ll = _line_len(p1, p2)
        if ll < 24:
            continue
        ang = _line_angle_deg(p1, p2)
        vertical_delta = _angle_delta_deg(ang, 90.0)
        dist_w = _point_line_distance(bow_wrist, p1, p2)
        score = 1.8 * ll - 2.8 * vertical_delta - 1.3 * dist_w
        if score > best_score:
            best_score = score
            best_bow = (p1, p2)

    if best_bow is None:
        return None, None, False, False

    bow_detected = True
    bow_angle = _line_angle_deg(best_bow[0], best_bow[1])
    bow_len = max(1.0, _line_len(best_bow[0], best_bow[1]))

    string_bbox = _bbox_from_points(
        [best_bow[0], best_bow[1], draw_wrist],
        width=w,
        height=h,
        margin_px=max(32, int(0.08 * min(w, h))),
    )
    str_lines = _hough_lines_in_bbox(frame, string_bbox)
    best_str = None
    best_str_score = -1e9
    for p1, p2 in str_lines:
        ll = _line_len(p1, p2)
        if ll < 16:
            continue
        ang = _line_angle_deg(p1, p2)
        ang_delta = _angle_delta_deg(ang, bow_angle)
        if ang_delta > 26.0:
            continue
        dist_draw = _point_line_distance(draw_wrist, p1, p2)
        score = 1.5 * ll - 2.0 * ang_delta - 1.8 * dist_draw
        if score > best_str_score:
            best_str_score = score
            best_str = (p1, p2)

    if best_str is not None:
        return best_bow, best_str, bow_detected, True

    # Fallback: estimated string line through draw wrist, parallel to detected bow.
    ux = float(best_bow[1][0] - best_bow[0][0])
    uy = float(best_bow[1][1] - best_bow[0][1])
    norm = float(math.hypot(ux, uy))
    if norm <= 1e-6:
        return best_bow, None, bow_detected, False
    ux, uy = ux / norm, uy / norm
    half = 0.45 * bow_len
    p1 = (
        int(np.clip(draw_wrist[0] - ux * half, 0, w - 1)),
        int(np.clip(draw_wrist[1] - uy * half, 0, h - 1)),
    )
    p2 = (
        int(np.clip(draw_wrist[0] + ux * half, 0, w - 1)),
        int(np.clip(draw_wrist[1] + uy * half, 0, h - 1)),
    )
    return best_bow, (p1, p2), bow_detected, False


def build_frame_shot_ids(total_frames: int, analyses: list[ShotAnalysis]) -> list[int]:
    shot_ids = [-1] * total_frames
    for a in analyses:
        s, e = a.segment.start, a.segment.end
        for i in range(max(0, s), min(total_frames, e + 1)):
            shot_ids[i] = a.segment.shot_id
    return shot_ids


def _pt_from_norm(x: float, y: float, width: int, height: int) -> tuple[int, int] | None:
    if not np.isfinite(x) or not np.isfinite(y):
        return None
    px = int(np.clip(x * width, 0, max(0, width - 1)))
    py = int(np.clip(y * height, 0, max(0, height - 1)))
    return px, py


def _draw_pose(
    frame: np.ndarray,
    landmarks: np.ndarray,
    visibility: np.ndarray,
    color: tuple[int, int, int],
    min_vis: float = 0.0,
) -> None:
    import cv2

    h, w = frame.shape[:2]

    for a, b in lmk.POSE_CONNECTIONS:
        if visibility[a] < min_vis or visibility[b] < min_vis:
            continue
        pa = _pt_from_norm(float(landmarks[a, 0]), float(landmarks[a, 1]), w, h)
        pb = _pt_from_norm(float(landmarks[b, 0]), float(landmarks[b, 1]), w, h)
        if pa is None or pb is None:
            continue
        vis_pair = float(max(0.0, min(1.0, 0.5 * (visibility[a] + visibility[b]))))
        line_color = tuple(int((0.45 + 0.55 * vis_pair) * c) for c in color)
        thickness = 1 if vis_pair < 0.25 else 2
        cv2.line(frame, pa, pb, line_color, thickness, lineType=cv2.LINE_AA)

    for i in range(min(landmarks.shape[0], visibility.shape[0])):
        if visibility[i] < min_vis:
            continue
        p = _pt_from_norm(float(landmarks[i, 0]), float(landmarks[i, 1]), w, h)
        if p is None:
            continue
        v = float(max(0.0, min(1.0, visibility[i])))
        r = 2 if v < 0.25 else 3
        shade = int(140 + 115 * v)
        cv2.circle(frame, p, r, (shade, shade, shade), -1, lineType=cv2.LINE_AA)


def _overlay_rgba(frame: np.ndarray, rgba: np.ndarray, x: int, y: int) -> None:
    h, w = frame.shape[:2]
    bh, bw = rgba.shape[:2]
    if bw <= 0 or bh <= 0:
        return

    x0 = max(0, int(x))
    y0 = max(0, int(y))
    x1 = min(w, x0 + bw)
    y1 = min(h, y0 + bh)
    if x0 >= x1 or y0 >= y1:
        return

    src = rgba[: (y1 - y0), : (x1 - x0)]
    alpha = src[:, :, 3:4].astype(np.float32) / 255.0
    rgb = src[:, :, :3].astype(np.float32)
    bgr = rgb[:, :, ::-1]
    dst = frame[y0:y1, x0:x1].astype(np.float32)
    blended = alpha * bgr + (1.0 - alpha) * dst
    frame[y0:y1, x0:x1] = np.clip(blended, 0.0, 255.0).astype(np.uint8)


def _get_stage_badge(stage_cn: str, size: int = 22) -> np.ndarray | None:
    key = (stage_cn, int(size))
    if key in _STAGE_BADGE_CACHE:
        return _STAGE_BADGE_CACHE[key]

    font = _load_label_font(size=size)
    if font is None:
        _STAGE_BADGE_CACHE[key] = None
        return None
    try:
        from PIL import Image, ImageDraw
    except Exception:
        _STAGE_BADGE_CACHE[key] = None
        return None

    dummy = Image.new("RGBA", (8, 8), (0, 0, 0, 0))
    drawer = ImageDraw.Draw(dummy)
    left, top, right, bottom = drawer.textbbox((0, 0), stage_cn, font=font)
    tw = max(1, int(right - left))
    th = max(1, int(bottom - top))

    pad_x = 12
    pad_y = 6
    badge = Image.new("RGBA", (tw + 2 * pad_x, th + 2 * pad_y), (20, 108, 196, 215))
    draw = ImageDraw.Draw(badge)
    draw.text((pad_x - left, pad_y - top), stage_cn, font=font, fill=(245, 245, 245, 255))
    arr = np.asarray(badge, dtype=np.uint8)
    _STAGE_BADGE_CACHE[key] = arr
    return arr


def _draw_label_block(frame: np.ndarray, lines: list[str], stage_cn: str | None = None) -> None:
    import cv2

    h, w = frame.shape[:2]
    x0, y0 = 20, 20
    line_h = 24
    pad = 10

    box_w = min(w - 2 * x0, 520)
    box_h = pad * 2 + len(lines) * line_h

    overlay = frame.copy()
    cv2.rectangle(overlay, (x0, y0), (x0 + box_w, y0 + box_h), (25, 25, 25), -1)
    cv2.addWeighted(overlay, 0.55, frame, 0.45, 0.0, frame)

    y = y0 + pad + 16
    for line in lines:
        cv2.putText(frame, line, (x0 + pad, y), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (245, 245, 245), 2, cv2.LINE_AA)
        y += line_h

    if stage_cn:
        badge = _get_stage_badge(stage_cn=stage_cn, size=22)
        if badge is not None:
            _overlay_rgba(frame, badge, x=x0 + pad + 82, y=y0 + pad + 2)


def _load_label_font(size: int) -> object | None:
    if size in _FONT_CACHE:
        return _FONT_CACHE[size]
    try:
        from PIL import ImageFont
    except Exception:
        _FONT_CACHE[size] = None
        return None

    for p in FONT_CANDIDATES:
        if not os.path.exists(p):
            continue
        try:
            _FONT_CACHE[size] = ImageFont.truetype(p, size=size)
            return _FONT_CACHE[size]
        except Exception:
            continue
    _FONT_CACHE[size] = None
    return None


def _finalize_web_video(raw_path: Path, out_path: Path) -> None:
    """Convert temporary annotated video into browser-friendly MP4 (H.264)."""
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raw_path.replace(out_path)
        return

    tmp_path = out_path.with_name(f"{out_path.stem}.tmp_web.mp4")
    cmd = [
        ffmpeg,
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(raw_path),
        "-an",
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "20",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(tmp_path),
    ]

    try:
        subprocess.run(cmd, check=True)
        tmp_path.replace(out_path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raw_path.replace(out_path)
        return
    finally:
        if raw_path.exists():
            raw_path.unlink(missing_ok=True)


def render_annotated_video_and_keyframes(
    video_path: str,
    out_video_path: Path,
    release_frames_dir: Path | None,
    write_video: bool,
    frame_stride: int,
    max_frames: int | None,
    fps_out: float,
    pose_landmarks: np.ndarray,
    visibility: np.ndarray,
    phase_labels: list[str],
    shot_ids: list[int],
    release_frames: list[int],
    per_shot_score: dict[int, float],
    reference_shot_id: int,
    draw_hand: str,
    bow_string_detect_fps: float,
    frame_pose_confidence: np.ndarray | None = None,
    freeze_mask: np.ndarray | None = None,
) -> None:
    import cv2

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Unable to open video for annotation: {video_path}")

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)

    out_video_path.parent.mkdir(parents=True, exist_ok=True)
    if release_frames_dir is not None:
        release_frames_dir.mkdir(parents=True, exist_ok=True)

    writer = None
    raw_video_path = out_video_path
    if write_video:
        raw_video_path = out_video_path.with_name(f"{out_video_path.stem}.raw.mp4")
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(raw_video_path), fourcc, float(fps_out), (width, height))
        if not writer.isOpened():
            cap.release()
            raise RuntimeError(f"Unable to open video writer: {raw_video_path}")

    release_set = set(int(x) for x in release_frames)
    stage_labels_cn = build_stage_labels_cn(phase_labels=phase_labels, shot_ids=shot_ids)
    detect_stride = max(1, int(round(float(fps_out) / max(float(bow_string_detect_fps), 1e-6))))
    hold_frames = max(2, int(round(float(fps_out) * 0.20)))
    last_bow_line: tuple[tuple[int, int], tuple[int, int]] | None = None
    last_string_line: tuple[tuple[int, int], tuple[int, int]] | None = None
    bow_hold_left = 0
    string_hold_left = 0

    raw_idx = 0
    proc_idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break

        if raw_idx % frame_stride != 0:
            raw_idx += 1
            continue

        if proc_idx >= len(pose_landmarks):
            break
        if max_frames is not None and proc_idx >= max_frames:
            break

        phase = phase_labels[proc_idx] if proc_idx < len(phase_labels) else "unknown"
        phase_cn = stage_labels_cn[proc_idx] if proc_idx < len(stage_labels_cn) else "未知"
        shot_id = shot_ids[proc_idx] if proc_idx < len(shot_ids) else -1
        score = per_shot_score.get(int(shot_id)) if shot_id >= 0 else None
        color = PHASE_BRG.get(phase, (160, 160, 160))

        _draw_pose(
            frame=frame,
            landmarks=pose_landmarks[proc_idx],
            visibility=visibility[proc_idx],
            color=color,
            min_vis=0.1,
        )

        run_line_detect = (proc_idx % detect_stride) == 0
        if run_line_detect:
            bow_line, string_line, bow_detected, string_detected = _detect_bow_string_lines(
                frame=frame,
                landmarks=pose_landmarks[proc_idx],
                visibility=visibility[proc_idx],
                draw_hand=draw_hand,
            )
        else:
            bow_line, string_line, bow_detected, string_detected = None, None, False, False

        bow_state = "none"
        if bow_line is not None and bow_detected:
            last_bow_line = bow_line
            bow_hold_left = hold_frames
            bow_state = "det"
        elif last_bow_line is not None and bow_hold_left > 0:
            bow_line = last_bow_line
            bow_hold_left -= 1
            bow_state = "hold"

        string_state = "none"
        if string_line is not None and string_detected:
            last_string_line = string_line
            string_hold_left = hold_frames
            string_state = "det"
        elif string_line is not None:
            # Estimated from bow geometry + draw wrist when direct string detection fails.
            last_string_line = string_line
            string_hold_left = hold_frames
            string_state = "est"
        elif last_string_line is not None and string_hold_left > 0:
            string_line = last_string_line
            string_hold_left -= 1
            string_state = "hold"

        if bow_line is not None:
            cv2.line(frame, bow_line[0], bow_line[1], (20, 200, 250), 2, lineType=cv2.LINE_AA)
        if string_line is not None:
            cv2.line(frame, string_line[0], string_line[1], (235, 235, 20), 2, lineType=cv2.LINE_AA)

        is_release = proc_idx in release_set
        frame_conf = (
            float(frame_pose_confidence[proc_idx])
            if frame_pose_confidence is not None and proc_idx < len(frame_pose_confidence)
            else float(np.mean(np.clip(visibility[proc_idx], 0.0, 1.0)))
        )
        frozen = bool(freeze_mask is not None and proc_idx < len(freeze_mask) and float(freeze_mask[proc_idx]) > 0.5)
        lines = [
            f"Frame: {proc_idx}",
            f"Time: {proc_idx / max(fps_out, 1e-6):.2f}s",
            "Stage:",
            f"Shot: {shot_id if shot_id >= 0 else 'N/A'}",
            f"PoseConf: {frame_conf:.3f} | Frozen: {'Y' if frozen else 'N'}",
            f"Bow: {bow_state} | String: {string_state}",
        ]
        if score is not None:
            ref_tag = " (ref)" if shot_id == reference_shot_id else ""
            lines.append(f"Shot diff score: {score:.3f}{ref_tag}")
        if is_release:
            lines.append("Event: RELEASE")

        _draw_label_block(frame, lines, stage_cn=phase_cn)

        if is_release:
            cv2.rectangle(frame, (0, 0), (width - 1, height - 1), (20, 20, 230), 5)
        elif frozen:
            cv2.rectangle(frame, (0, 0), (width - 1, height - 1), (40, 180, 245), 3)

        if writer is not None:
            writer.write(frame)

        if is_release and release_frames_dir is not None:
            out_img = release_frames_dir / f"release_{proc_idx:05d}_shot_{shot_id:02d}.jpg"
            cv2.imwrite(str(out_img), frame)

        proc_idx += 1
        raw_idx += 1

    if writer is not None:
        writer.release()
    cap.release()

    if write_video and raw_video_path.exists():
        _finalize_web_video(raw_path=raw_video_path, out_path=out_video_path)
