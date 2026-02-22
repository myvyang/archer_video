from __future__ import annotations

from pathlib import Path

import numpy as np

from . import landmarks as lmk
from .metrics import MetricsResult
from .types import AlignmentResult, ShotAnalysis


def _ensure_matplotlib():
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise RuntimeError("Missing matplotlib. Install with: pip install matplotlib") from exc
    return plt


def _contiguous_runs(labels: list[str]) -> list[tuple[int, int, str]]:
    if not labels:
        return []
    runs = []
    start = 0
    cur = labels[0]
    for i in range(1, len(labels)):
        if labels[i] != cur:
            runs.append((start, i - 1, cur))
            start = i
            cur = labels[i]
    runs.append((start, len(labels) - 1, cur))
    return runs


def save_phase_timeline(
    out_path: Path,
    timestamps: np.ndarray,
    phase_labels: list[str],
    release_frames: list[int],
) -> None:
    plt = _ensure_matplotlib()

    phase_colors = {
        "set_up": "#9ecae1",
        "draw": "#3182bd",
        "anchor": "#31a354",
        "aim_expand": "#74c476",
        "release": "#e6550d",
        "follow_through": "#756bb1",
    }

    fig, ax = plt.subplots(figsize=(12, 2.8))

    runs = _contiguous_runs(phase_labels)
    for s, e, name in runs:
        ax.axvspan(
            timestamps[s],
            timestamps[e],
            color=phase_colors.get(name, "#bdbdbd"),
            alpha=0.85,
            linewidth=0,
        )

    for rf in release_frames:
        if 0 <= rf < len(timestamps):
            ax.axvline(timestamps[rf], color="black", linestyle="--", linewidth=1.0)

    ax.set_title("Phase Timeline")
    ax.set_xlabel("Time (s)")
    ax.set_yticks([])
    ax.set_xlim(float(timestamps[0]), float(timestamps[-1]))

    handles = [
        plt.Line2D([0], [0], color=color, lw=6, label=phase)
        for phase, color in phase_colors.items()
    ]
    ax.legend(handles=handles, loc="upper right", ncol=3, fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def save_shot_overlay(
    out_path: Path,
    alignment: AlignmentResult,
    draw_hand: str,
) -> None:
    plt = _ensure_matplotlib()

    wrist_idx = lmk.LEFT_WRIST if draw_hand == "left" else lmk.RIGHT_WRIST
    ref_id = alignment.reference_shot_id

    fig, ax = plt.subplots(figsize=(6, 6))

    for sid, arr in sorted(alignment.aligned_shots.items()):
        traj = arr[:, wrist_idx, :2]
        label = f"shot_{sid}"
        if sid == ref_id:
            ax.plot(traj[:, 0], -traj[:, 1], linewidth=2.2, label=label + " (ref)")
        else:
            ax.plot(traj[:, 0], -traj[:, 1], linewidth=1.2, alpha=0.85, label=label)

    ax.set_title("Draw Hand Trajectory Overlay")
    ax.set_xlabel("x")
    ax.set_ylabel("-y")
    ax.legend(fontsize=8)
    ax.axis("equal")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def save_joint_diff_heatmap(out_path: Path, metrics: MetricsResult) -> None:
    plt = _ensure_matplotlib()

    fig, ax = plt.subplots(figsize=(10, 4))
    im = ax.imshow(metrics.frame_joint_diff.T, aspect="auto", cmap="magma")
    ax.set_title("Joint Diff Heatmap (Joint x Time)")
    ax.set_xlabel("Normalized Time (Reference Frames)")
    ax.set_ylabel("Joint Index")
    fig.colorbar(im, ax=ax, label="Distance")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def save_shot_score_bar(out_path: Path, metrics: MetricsResult, reference_shot_id: int) -> None:
    plt = _ensure_matplotlib()

    ids = sorted(metrics.per_shot_score.keys())
    vals = [metrics.per_shot_score[i] for i in ids]
    colors = ["#2ca25f" if i == reference_shot_id else "#6baed6" for i in ids]

    fig, ax = plt.subplots(figsize=(8, 3.5))
    ax.bar([str(i) for i in ids], vals, color=colors)
    ax.set_title("Per-shot Skeleton Diff Score")
    ax.set_xlabel("Shot ID")
    ax.set_ylabel("Mean Joint Distance")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def save_release_score_curve(
    out_path: Path,
    timestamps: np.ndarray,
    release_score: np.ndarray,
    release_frames: list[int],
) -> None:
    plt = _ensure_matplotlib()

    fig, ax = plt.subplots(figsize=(12, 3.5))
    ax.plot(timestamps[: len(release_score)], release_score, color="#1f77b4", linewidth=1.4, label="release score")
    for rf in release_frames:
        if 0 <= rf < len(timestamps):
            ax.axvline(float(timestamps[rf]), color="#d95f02", linestyle="--", linewidth=1.0)
    ax.set_title("Release Score Curve")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Score")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def save_pose_stability_curve(
    out_path: Path,
    timestamps: np.ndarray,
    frame_pose_confidence: np.ndarray,
    freeze_mask: np.ndarray,
    freeze_visibility_threshold: float,
) -> None:
    plt = _ensure_matplotlib()

    n = min(len(timestamps), len(frame_pose_confidence), len(freeze_mask))
    if n <= 0:
        return
    ts = timestamps[:n]
    conf = frame_pose_confidence[:n]
    froze = freeze_mask[:n]

    fig, ax = plt.subplots(figsize=(12, 3.6))
    ax.plot(ts, conf, color="#2a6fbb", linewidth=1.2, label="pose confidence")
    ax.axhline(
        float(freeze_visibility_threshold),
        color="#bc3754",
        linestyle="--",
        linewidth=1.0,
        label="freeze visibility th",
    )

    active = froze > 0.5
    if np.any(active):
        ax.fill_between(ts, 0.0, 1.0, where=active, color="#f3b5b5", alpha=0.35, transform=ax.get_xaxis_transform())

    ax.set_title("Pose Confidence + Freeze Timeline")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Confidence")
    ax.set_ylim(0.0, 1.0)
    ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def save_all_plots(
    out_dir: Path,
    timestamps: np.ndarray,
    phase_labels: list[str],
    release_frames: list[int],
    analyses: list[ShotAnalysis],
    alignment: AlignmentResult,
    metrics: MetricsResult,
    draw_hand: str,
    release_score: np.ndarray | None = None,
    frame_pose_confidence: np.ndarray | None = None,
    freeze_mask: np.ndarray | None = None,
    freeze_visibility_threshold: float = 0.12,
) -> None:
    _ = analyses  # reserved for future per-phase visualizations
    out_dir.mkdir(parents=True, exist_ok=True)

    save_phase_timeline(out_dir / "phase_timeline.png", timestamps, phase_labels, release_frames)
    save_shot_overlay(out_dir / "shot_overlay.png", alignment, draw_hand=draw_hand)
    save_joint_diff_heatmap(out_dir / "joint_diff_heatmap.png", metrics)
    save_shot_score_bar(out_dir / "shot_scores.png", metrics, alignment.reference_shot_id)
    if release_score is not None:
        save_release_score_curve(out_dir / "release_score_curve.png", timestamps, release_score, release_frames)
    if frame_pose_confidence is not None and freeze_mask is not None:
        save_pose_stability_curve(
            out_dir / "pose_stability_curve.png",
            timestamps=timestamps,
            frame_pose_confidence=frame_pose_confidence,
            freeze_mask=freeze_mask,
            freeze_visibility_threshold=freeze_visibility_threshold,
        )
