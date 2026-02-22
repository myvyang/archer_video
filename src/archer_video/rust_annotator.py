from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import numpy as np


STAGE_ASCII = {
    "set_up": "ready",
    "anchor": "kao_wei",
    "aim_expand": "kao_wei",
    "release": "sa_fang",
    "follow_through": "yu_shi",
}


def _build_stage_labels_ascii(phase_labels: list[str], shot_ids: list[int]) -> list[str]:
    n = len(phase_labels)
    out = ["unknown"] * n

    for i, ph in enumerate(phase_labels):
        out[i] = STAGE_ASCII.get(ph, "unknown")

    draw_by_shot: dict[int, list[int]] = {}
    for i, ph in enumerate(phase_labels):
        if ph != "draw":
            continue
        sid = int(shot_ids[i]) if i < len(shot_ids) else -1
        draw_by_shot.setdefault(sid, []).append(i)

    for _, idxs in draw_by_shot.items():
        if not idxs:
            continue
        split = max(1, len(idxs) // 2)
        for k, frame_idx in enumerate(idxs):
            out[frame_idx] = "qi_gong" if k < split else "la_gong"

    return out


def _finalize_web_video(raw_path: Path, out_path: Path) -> None:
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


def _resolve_rust_bin(config_bin: str | None) -> Path | None:
    if config_bin:
        p = Path(config_bin)
        return p if p.exists() else None

    default = Path("rust/video_annotator_rs/target/release/video_annotator_rs")
    if default.exists():
        return default
    return None


def render_annotated_video_with_rust(
    video_path: str,
    out_video_path: Path,
    run_dir: Path,
    frame_stride: int,
    max_frames: int | None,
    fps_out: float,
    phase_labels: list[str],
    shot_ids: list[int],
    release_frames: list[int],
    per_shot_score: dict[int, float],
    reference_shot_id: int,
    frame_pose_confidence: np.ndarray | None,
    freeze_mask: np.ndarray | None,
    rust_bin: str | None,
    verbose: bool = False,
) -> bool:
    if frame_stride != 1:
        if verbose:
            print("[archer-video] Rust annotator only supports frame_stride=1 currently; fallback to Python.")
        return False
    if max_frames is not None:
        if verbose:
            print("[archer-video] Rust annotator currently expects full-length run; fallback to Python.")
        return False

    bin_path = _resolve_rust_bin(rust_bin)
    if bin_path is None:
        if verbose:
            print("[archer-video] Rust annotator binary not found; fallback to Python.")
        return False

    stage_labels_ascii = _build_stage_labels_ascii(phase_labels=phase_labels, shot_ids=shot_ids)
    meta = {
        "fps_out": float(fps_out),
        "phase_labels": phase_labels,
        "stage_labels_ascii": stage_labels_ascii,
        "shot_ids": shot_ids,
        "release_frames": [int(x) for x in release_frames],
        "frame_pose_confidence": (
            frame_pose_confidence.astype(float).tolist() if frame_pose_confidence is not None else None
        ),
        "freeze_mask": (freeze_mask.astype(float).tolist() if freeze_mask is not None else None),
        "per_shot_score": {str(k): float(v) for k, v in per_shot_score.items()},
        "reference_shot_id": int(reference_shot_id),
    }

    meta_path = run_dir / "rust_annotation_meta.json"
    meta_path.write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")

    out_video_path.parent.mkdir(parents=True, exist_ok=True)
    raw_out = out_video_path.with_name(f"{out_video_path.stem}.rust.raw.mp4")
    cmd = [
        str(bin_path),
        "--input-video",
        str(video_path),
        "--output-video",
        str(raw_out),
        "--metadata-json",
        str(meta_path),
    ]
    try:
        subprocess.run(cmd, check=True)
    except Exception:
        raw_out.unlink(missing_ok=True)
        return False

    if raw_out.exists():
        _finalize_web_video(raw_path=raw_out, out_path=out_video_path)
        return True
    return False

