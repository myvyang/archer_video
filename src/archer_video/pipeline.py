from __future__ import annotations

import csv
import json
import shutil
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
import time

import numpy as np

from .annotate import build_frame_shot_ids, render_annotated_video_and_keyframes
from .alignment import align_shots, normalize_landmarks
from .config import AppConfig
from .metrics import compute_alignment_metrics
from .pose import (
    DEFAULT_POSE_MODEL_URL,
    MediaPipePoseExtractor,
    fill_nan_forward,
    interpolate_sparse_pose_sequence,
    stabilize_pose_sequence,
)
from .release_core import compute_motion_energy
from .rust_annotator import render_annotated_video_with_rust
from .segmentation import analyze_shots, build_analyses_from_releases, build_frame_phase_labels
from .stage_eval import evaluate_manual_stage_labels
from .types import JSONDict
from .vlm_sub2api import validate_release_candidates_with_vlm
from .visualize import save_all_plots


def _ts_name(base: str) -> str:
    now = datetime.now().strftime("%Y%m%d_%H%M%S")
    return f"{base}_{now}"


def _to_jsonable(obj):
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, dict):
        return {k: _to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_jsonable(v) for v in obj]
    return obj


def _save_metrics_csv(path: Path, per_shot_per_joint: dict[int, list[float]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        max_j = max((len(v) for v in per_shot_per_joint.values()), default=0)
        writer.writerow(["shot_id"] + [f"joint_{j}" for j in range(max_j)])
        for sid in sorted(per_shot_per_joint.keys()):
            row = [sid] + per_shot_per_joint[sid]
            writer.writerow(row)


def _cleanup_old_runs(output_root: Path, current_run: Path, run_prefix: str) -> None:
    if not output_root.exists():
        return
    for p in output_root.iterdir():
        if not p.is_dir() or p == current_run:
            continue
        if p.name.startswith(f"{run_prefix}_"):
            shutil.rmtree(p, ignore_errors=True)


def _freeze_stats(freeze_mask: np.ndarray) -> dict[str, float | int]:
    m = (freeze_mask > 0.5).astype(np.int32)
    total = int(m.size)
    frozen = int(np.sum(m))
    ratio = float(frozen / total) if total > 0 else 0.0

    longest = 0
    cur = 0
    for v in m:
        if int(v) == 1:
            cur += 1
            if cur > longest:
                longest = cur
        else:
            cur = 0
    return {
        "freeze_frames": frozen,
        "freeze_ratio": ratio,
        "freeze_longest_streak": int(longest),
    }


def run_pipeline(config: AppConfig, dry_run: bool = False, verbose: bool = False) -> JSONDict:
    t_all_start = time.perf_counter()
    timings: dict[str, float] = {}

    output_root = Path(config.output.output_dir)
    run_dir = output_root / _ts_name(config.output.run_name)
    run_dir.mkdir(parents=True, exist_ok=True)

    extractor = MediaPipePoseExtractor(
        min_detection_confidence=config.analysis.min_detection_confidence,
        min_tracking_confidence=config.analysis.min_tracking_confidence,
        pose_model_path=config.analysis.pose_model_path,
        pose_model_url=config.analysis.pose_model_url or DEFAULT_POSE_MODEL_URL,
        enable_roi_refine=config.analysis.high_precision_refine,
        refine_margin=config.analysis.refine_margin,
        refine_visibility_threshold=config.analysis.refine_visibility_threshold,
        refine_scales=tuple(config.analysis.refine_scales or [1.0, 1.25]),
    )

    if dry_run:
        summary = {
            "dry_run": True,
            "input": asdict(config.input),
            "output_dir": str(run_dir),
            "analysis": asdict(config.analysis),
        }
        (run_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        return summary

    if verbose:
        print(f"[archer-video] Extracting pose from: {config.input.video_path}")

    t0 = time.perf_counter()
    pose_seq = extractor.extract(
        video_path=config.input.video_path,
        frame_stride=config.input.frame_stride,
        max_frames=config.input.max_frames,
        inference_fps=config.analysis.pose_inference_fps,
    )
    timings["pose_extract"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    landmarks, visibility_interp = interpolate_sparse_pose_sequence(pose_seq.landmarks, pose_seq.visibility)
    landmarks = fill_nan_forward(landmarks)
    landmarks, visibility_smoothed, frame_pose_conf, freeze_mask = stabilize_pose_sequence(
        landmarks=landmarks,
        visibility=visibility_interp,
        alpha=config.analysis.pose_smoothing_alpha,
        max_jump=config.analysis.pose_smoothing_max_jump,
        freeze_visibility_threshold=config.analysis.pose_freeze_visibility_threshold,
        freeze_min_keypoint_ratio=config.analysis.pose_freeze_min_keypoint_ratio,
        plausibility_jump_factor=config.analysis.pose_plausibility_jump_factor,
    )
    pose_seq.visibility = visibility_smoothed
    normalized = normalize_landmarks(landmarks)
    timings["pose_interpolate_stabilize"] = time.perf_counter() - t0

    # First pass to infer draw hand and baseline signals.
    t0 = time.perf_counter()
    analyses, signals, release_frames = analyze_shots(normalized, fps=pose_seq.fps, cfg=config.analysis)
    timings["segmentation_pass1"] = time.perf_counter() - t0

    motion_energy = None
    if config.analysis.release_motion_energy_enabled:
        t0 = time.perf_counter()
        motion_energy = compute_motion_energy(
            video_path=config.input.video_path,
            landmarks=landmarks,
            draw_hand=signals.draw_hand,
            frame_stride=config.input.frame_stride,
            max_frames=config.input.max_frames,
            roi_radius_norm=config.analysis.motion_roi_radius_norm,
            smooth_window=config.analysis.motion_smooth_window,
        )
        timings["motion_energy"] = time.perf_counter() - t0

        t0 = time.perf_counter()
        analyses, signals, release_frames = analyze_shots(
            normalized,
            fps=pose_seq.fps,
            cfg=config.analysis,
            motion_energy=motion_energy,
        )
        timings["segmentation_pass2"] = time.perf_counter() - t0

    vlm_validation_details: list[dict[str, object]] = []
    if config.analysis.vlm_refine_enabled and release_frames:
        t0 = time.perf_counter()
        try:
            refined_release_frames, vlm_validation_details = validate_release_candidates_with_vlm(
                video_path=config.input.video_path,
                release_frames=release_frames,
                fps=pose_seq.fps,
                min_release_gap_sec=config.analysis.min_release_gap_sec,
                timeout_sec=config.analysis.vlm_timeout_sec,
                confidence_threshold=config.analysis.vlm_confidence_threshold,
                model_override=config.analysis.vlm_model,
                max_candidates=config.analysis.vlm_max_candidates,
            )
            if refined_release_frames:
                release_frames = refined_release_frames
                analyses = build_analyses_from_releases(
                    total_frames=normalized.shape[0],
                    release_frames=release_frames,
                    signals=signals,
                    fps=pose_seq.fps,
                    cfg=config.analysis,
                )
        except Exception as exc:  # noqa: BLE001
            vlm_validation_details.append({"error": repr(exc)})
        timings["vlm_refine"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    phase_labels = build_frame_phase_labels(total_frames=normalized.shape[0], analyses=analyses)

    shots = [a.segment for a in analyses]
    alignment = align_shots(normalized, shots, reference_policy=config.analysis.reference_shot)
    metrics = compute_alignment_metrics(alignment)
    timings["alignment_metrics"] = time.perf_counter() - t0

    # Persist numeric artifacts.
    t0 = time.perf_counter()
    np.save(run_dir / "normalized_landmarks.npy", normalized)
    np.save(run_dir / "frame_joint_diff.npy", metrics.frame_joint_diff)
    np.save(run_dir / "wrist_speed.npy", signals.wrist_speed)
    np.save(run_dir / "wrist_to_face.npy", signals.wrist_to_face)
    np.save(run_dir / "pose_frame_confidence.npy", frame_pose_conf)
    np.save(run_dir / "freeze_mask.npy", freeze_mask)
    if signals.release_score is not None:
        np.save(run_dir / "release_score.npy", signals.release_score)
    if motion_energy is not None:
        np.save(run_dir / "motion_energy.npy", motion_energy)
    if vlm_validation_details:
        (run_dir / "vlm_validation.json").write_text(
            json.dumps(vlm_validation_details, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    timings["save_arrays_json"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    _save_metrics_csv(run_dir / "per_shot_joint_diff.csv", metrics.per_shot_per_joint)
    timings["save_csv"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    save_all_plots(
        out_dir=run_dir,
        timestamps=pose_seq.timestamps,
        phase_labels=phase_labels,
        release_frames=release_frames,
        analyses=analyses,
        alignment=alignment,
        metrics=metrics,
        draw_hand=signals.draw_hand,
        release_score=signals.release_score,
        frame_pose_confidence=frame_pose_conf,
        freeze_mask=freeze_mask,
        freeze_visibility_threshold=config.analysis.pose_freeze_visibility_threshold,
    )
    timings["save_plots"] = time.perf_counter() - t0

    shot_ids = build_frame_shot_ids(total_frames=normalized.shape[0], analyses=analyses)
    stage_regression = None
    if config.analysis.manual_stage_labels_path:
        t0 = time.perf_counter()
        stage_regression = evaluate_manual_stage_labels(
            manual_yaml_path=config.analysis.manual_stage_labels_path,
            phase_labels=phase_labels,
            shot_ids=shot_ids,
            fps=pose_seq.fps,
            total_frames=int(normalized.shape[0]),
            match_ratio_threshold=config.analysis.manual_stage_match_ratio_threshold,
        )
        (run_dir / "stage_regression.json").write_text(
            json.dumps(_to_jsonable(stage_regression), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        timings["manual_stage_regression"] = time.perf_counter() - t0

    annotated_video_path = run_dir / config.output.annotated_video_name
    release_keyframes_dir = run_dir / config.output.release_keyframes_dir

    annotation_backend_used = "none"
    if config.output.write_annotated_video or config.output.write_release_keyframes:
        t0 = time.perf_counter()
        used_rust = False
        if config.output.write_annotated_video and config.output.annotation_backend == "rust":
            used_rust = render_annotated_video_with_rust(
                video_path=config.input.video_path,
                out_video_path=annotated_video_path,
                run_dir=run_dir,
                frame_stride=config.input.frame_stride,
                max_frames=config.input.max_frames,
                fps_out=pose_seq.fps,
                phase_labels=phase_labels,
                shot_ids=shot_ids,
                release_frames=release_frames,
                per_shot_score=metrics.per_shot_score,
                reference_shot_id=alignment.reference_shot_id,
                frame_pose_confidence=frame_pose_conf,
                freeze_mask=freeze_mask,
                rust_bin=config.output.rust_annotator_bin,
                verbose=verbose,
            )
            if verbose and used_rust:
                print("[archer-video] Annotated video rendered by Rust backend.")
        if config.output.write_annotated_video:
            annotation_backend_used = "rust" if used_rust else "python"

        if (not used_rust) or config.output.write_release_keyframes:
            render_annotated_video_and_keyframes(
                video_path=config.input.video_path,
                out_video_path=annotated_video_path,
                release_frames_dir=(release_keyframes_dir if config.output.write_release_keyframes else None),
                write_video=config.output.write_annotated_video,
                frame_stride=config.input.frame_stride,
                max_frames=config.input.max_frames,
                fps_out=pose_seq.fps,
                pose_landmarks=landmarks,
                visibility=pose_seq.visibility,
                phase_labels=phase_labels,
                shot_ids=shot_ids,
                release_frames=release_frames,
                per_shot_score=metrics.per_shot_score,
                reference_shot_id=alignment.reference_shot_id,
                draw_hand=signals.draw_hand,
                bow_string_detect_fps=config.analysis.bow_string_detect_fps,
                frame_pose_confidence=frame_pose_conf,
                freeze_mask=freeze_mask,
            )
        timings["annotate_and_encode_video"] = time.perf_counter() - t0

    freeze_stats = _freeze_stats(freeze_mask)
    timings["total"] = time.perf_counter() - t_all_start
    total_time = max(1e-6, float(timings["total"]))
    sorted_hotspots = sorted(
        ((k, float(v)) for k, v in timings.items() if k != "total"),
        key=lambda kv: kv[1],
        reverse=True,
    )
    performance_hotspots = [
        {"module": k, "seconds": v, "share": (v / total_time)}
        for k, v in sorted_hotspots[:5]
    ]

    summary = {
        "input_video": config.input.video_path,
        "fps": pose_seq.fps,
        "total_frames": int(normalized.shape[0]),
        "draw_hand": signals.draw_hand,
        "release_frames": release_frames,
        "shot_count": len(analyses),
        "reference_shot_id": alignment.reference_shot_id,
        "vlm_refine_enabled": config.analysis.vlm_refine_enabled,
        "pose_confidence_mean": float(np.mean(frame_pose_conf)),
        "pose_inference_fps": float(config.analysis.pose_inference_fps),
        "annotation_backend_used": annotation_backend_used,
        "timings_sec": {k: float(v) for k, v in timings.items()},
        "performance_hotspots": performance_hotspots,
        "pose_freeze_visibility_threshold": float(config.analysis.pose_freeze_visibility_threshold),
        "pose_freeze_min_keypoint_ratio": float(config.analysis.pose_freeze_min_keypoint_ratio),
        **freeze_stats,
        "manual_stage_regression": stage_regression,
        "per_shot_score": metrics.per_shot_score,
        "shots": [
            {
                "segment": asdict(a.segment),
                "phases": asdict(a.phases),
            }
            for a in analyses
        ],
        "artifacts": {
            "phase_timeline": "phase_timeline.png",
            "shot_overlay": "shot_overlay.png",
            "joint_diff_heatmap": "joint_diff_heatmap.png",
            "shot_scores": "shot_scores.png",
            "release_score_curve": ("release_score_curve.png" if signals.release_score is not None else None),
            "per_shot_joint_diff_csv": "per_shot_joint_diff.csv",
            "normalized_landmarks_npy": "normalized_landmarks.npy",
            "frame_joint_diff_npy": "frame_joint_diff.npy",
            "pose_frame_confidence_npy": "pose_frame_confidence.npy",
            "release_score_npy": ("release_score.npy" if signals.release_score is not None else None),
            "motion_energy_npy": ("motion_energy.npy" if motion_energy is not None else None),
            "freeze_mask_npy": "freeze_mask.npy",
            "pose_stability_curve": "pose_stability_curve.png",
            "stage_regression_json": ("stage_regression.json" if stage_regression is not None else None),
            "annotated_video": (config.output.annotated_video_name if config.output.write_annotated_video else None),
            "release_keyframes_dir": (
                config.output.release_keyframes_dir if config.output.write_release_keyframes else None
            ),
            "vlm_validation_json": ("vlm_validation.json" if vlm_validation_details else None),
        },
    }

    (run_dir / "summary.json").write_text(
        json.dumps(_to_jsonable(summary), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (run_dir / "timings.json").write_text(
        json.dumps({k: float(v) for k, v in timings.items()}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    if config.output.keep_latest_only:
        _cleanup_old_runs(output_root=output_root, current_run=run_dir, run_prefix=config.output.run_name)

    if verbose:
        if timings:
            top = sorted(timings.items(), key=lambda kv: kv[1], reverse=True)[:5]
            top_text = ", ".join(f"{k}={v:.2f}s" for k, v in top)
            print(f"[archer-video] Timings top: {top_text}")
        print(f"[archer-video] Done. Outputs: {run_dir}")

    return summary
