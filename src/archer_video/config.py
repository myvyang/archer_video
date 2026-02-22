from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass
class InputConfig:
    video_path: str
    frame_stride: int = 1
    max_frames: int | None = None


@dataclass
class OutputConfig:
    output_dir: str
    run_name: str = "run"
    keep_latest_only: bool = True
    write_annotated_video: bool = True
    write_release_keyframes: bool = True
    annotated_video_name: str = "annotated_video.mp4"
    release_keyframes_dir: str = "release_keyframes"
    annotation_backend: str = "python"  # python/rust
    rust_annotator_bin: str | None = None


@dataclass
class AnalysisConfig:
    draw_hand: str = "right"  # right/left/auto
    min_release_gap_sec: float = 0.8
    pre_release_window_sec: float = 2.0
    follow_through_sec: float = 0.7
    release_speed_quantile: float = 0.9
    anchor_distance_quantile: float = 0.35
    anchor_speed_quantile: float = 0.5
    min_anchor_frames: int = 5
    reference_shot: str = "median"  # first/median
    min_detection_confidence: float = 0.5
    min_tracking_confidence: float = 0.5
    pose_inference_fps: float = 4.0
    pose_smoothing_alpha: float = 0.72
    pose_smoothing_max_jump: float = 0.08
    signal_smooth_window: int = 7
    pose_freeze_visibility_threshold: float = 0.12
    pose_freeze_min_keypoint_ratio: float = 0.35
    pose_plausibility_jump_factor: float = 1.8
    pose_model_path: str | None = None
    pose_model_url: str | None = None
    high_precision_refine: bool = True
    refine_margin: float = 0.35
    refine_visibility_threshold: float = 0.15
    refine_scales: list[float] | None = None
    vlm_refine_enabled: bool = False
    vlm_confidence_threshold: float = 0.6
    vlm_timeout_sec: float = 90.0
    vlm_model: str | None = None
    vlm_max_candidates: int = 30
    use_torso_anchor_proxy: bool = True
    release_motion_energy_enabled: bool = True
    release_motion_weight: float = 0.2
    release_score_quantile: float = 0.9
    motion_roi_radius_norm: float = 0.055
    motion_smooth_window: int = 5
    bow_string_detect_fps: float = 4.0
    manual_stage_labels_path: str | None = None
    manual_stage_match_ratio_threshold: float = 0.5


@dataclass
class AppConfig:
    input: InputConfig
    output: OutputConfig
    analysis: AnalysisConfig


def _require(data: dict[str, Any], key: str, context: str) -> Any:
    if key not in data:
        raise ValueError(f"Missing required field '{context}.{key}' in YAML config")
    return data[key]


def load_config(path: str | Path) -> AppConfig:
    config_path = Path(path)
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with config_path.open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}

    if not isinstance(raw, dict):
        raise ValueError("Config root must be a mapping")

    input_raw = _require(raw, "input", "root")
    output_raw = _require(raw, "output", "root")
    analysis_raw = raw.get("analysis", {})

    if not isinstance(input_raw, dict):
        raise ValueError("Field 'input' must be a mapping")
    if not isinstance(output_raw, dict):
        raise ValueError("Field 'output' must be a mapping")
    if not isinstance(analysis_raw, dict):
        raise ValueError("Field 'analysis' must be a mapping")

    input_cfg = InputConfig(
        video_path=str(_require(input_raw, "video_path", "input")),
        frame_stride=int(input_raw.get("frame_stride", 1)),
        max_frames=(int(input_raw["max_frames"]) if input_raw.get("max_frames") is not None else None),
    )

    output_cfg = OutputConfig(
        output_dir=str(_require(output_raw, "output_dir", "output")),
        run_name=str(output_raw.get("run_name", "run")),
        keep_latest_only=bool(output_raw.get("keep_latest_only", True)),
        write_annotated_video=bool(output_raw.get("write_annotated_video", True)),
        write_release_keyframes=bool(output_raw.get("write_release_keyframes", True)),
        annotated_video_name=str(output_raw.get("annotated_video_name", "annotated_video.mp4")),
        release_keyframes_dir=str(output_raw.get("release_keyframes_dir", "release_keyframes")),
        annotation_backend=str(output_raw.get("annotation_backend", "python")).lower(),
        rust_annotator_bin=(str(output_raw["rust_annotator_bin"]) if output_raw.get("rust_annotator_bin") else None),
    )

    analysis_cfg = AnalysisConfig(
        draw_hand=str(analysis_raw.get("draw_hand", "right")).lower(),
        min_release_gap_sec=float(analysis_raw.get("min_release_gap_sec", 0.8)),
        pre_release_window_sec=float(analysis_raw.get("pre_release_window_sec", 2.0)),
        follow_through_sec=float(analysis_raw.get("follow_through_sec", 0.7)),
        release_speed_quantile=float(analysis_raw.get("release_speed_quantile", 0.9)),
        anchor_distance_quantile=float(analysis_raw.get("anchor_distance_quantile", 0.35)),
        anchor_speed_quantile=float(analysis_raw.get("anchor_speed_quantile", 0.5)),
        min_anchor_frames=int(analysis_raw.get("min_anchor_frames", 5)),
        reference_shot=str(analysis_raw.get("reference_shot", "median")).lower(),
        min_detection_confidence=float(analysis_raw.get("min_detection_confidence", 0.5)),
        min_tracking_confidence=float(analysis_raw.get("min_tracking_confidence", 0.5)),
        pose_inference_fps=float(analysis_raw.get("pose_inference_fps", 4.0)),
        pose_smoothing_alpha=float(analysis_raw.get("pose_smoothing_alpha", 0.72)),
        pose_smoothing_max_jump=float(analysis_raw.get("pose_smoothing_max_jump", 0.08)),
        signal_smooth_window=int(analysis_raw.get("signal_smooth_window", 7)),
        pose_freeze_visibility_threshold=float(analysis_raw.get("pose_freeze_visibility_threshold", 0.12)),
        pose_freeze_min_keypoint_ratio=float(analysis_raw.get("pose_freeze_min_keypoint_ratio", 0.35)),
        pose_plausibility_jump_factor=float(analysis_raw.get("pose_plausibility_jump_factor", 1.8)),
        pose_model_path=(str(analysis_raw["pose_model_path"]) if analysis_raw.get("pose_model_path") else None),
        pose_model_url=(str(analysis_raw["pose_model_url"]) if analysis_raw.get("pose_model_url") else None),
        high_precision_refine=bool(analysis_raw.get("high_precision_refine", True)),
        refine_margin=float(analysis_raw.get("refine_margin", 0.35)),
        refine_visibility_threshold=float(analysis_raw.get("refine_visibility_threshold", 0.15)),
        refine_scales=(
            [float(x) for x in analysis_raw.get("refine_scales", [1.0, 1.25])]
            if analysis_raw.get("refine_scales", [1.0, 1.25]) is not None
            else None
        ),
        vlm_refine_enabled=bool(analysis_raw.get("vlm_refine_enabled", False)),
        vlm_confidence_threshold=float(analysis_raw.get("vlm_confidence_threshold", 0.6)),
        vlm_timeout_sec=float(analysis_raw.get("vlm_timeout_sec", 90.0)),
        vlm_model=(str(analysis_raw["vlm_model"]) if analysis_raw.get("vlm_model") else None),
        vlm_max_candidates=int(analysis_raw.get("vlm_max_candidates", 30)),
        use_torso_anchor_proxy=bool(analysis_raw.get("use_torso_anchor_proxy", True)),
        release_motion_energy_enabled=bool(analysis_raw.get("release_motion_energy_enabled", True)),
        release_motion_weight=float(analysis_raw.get("release_motion_weight", 0.2)),
        release_score_quantile=float(analysis_raw.get("release_score_quantile", 0.9)),
        motion_roi_radius_norm=float(analysis_raw.get("motion_roi_radius_norm", 0.055)),
        motion_smooth_window=int(analysis_raw.get("motion_smooth_window", 5)),
        bow_string_detect_fps=float(analysis_raw.get("bow_string_detect_fps", 4.0)),
        manual_stage_labels_path=(
            str(analysis_raw["manual_stage_labels_path"]) if analysis_raw.get("manual_stage_labels_path") else None
        ),
        manual_stage_match_ratio_threshold=float(analysis_raw.get("manual_stage_match_ratio_threshold", 0.5)),
    )

    if analysis_cfg.draw_hand not in {"right", "left", "auto"}:
        raise ValueError("analysis.draw_hand must be one of: right, left, auto")
    if analysis_cfg.reference_shot not in {"first", "median"}:
        raise ValueError("analysis.reference_shot must be one of: first, median")
    if input_cfg.frame_stride < 1:
        raise ValueError("input.frame_stride must be >= 1")
    if output_cfg.annotation_backend not in {"python", "rust"}:
        raise ValueError("output.annotation_backend must be one of: python, rust")
    if analysis_cfg.pose_smoothing_alpha < 0 or analysis_cfg.pose_smoothing_alpha >= 1:
        raise ValueError("analysis.pose_smoothing_alpha must be in [0, 1)")
    if analysis_cfg.pose_inference_fps <= 0:
        raise ValueError("analysis.pose_inference_fps must be > 0")
    if analysis_cfg.pose_smoothing_max_jump <= 0:
        raise ValueError("analysis.pose_smoothing_max_jump must be > 0")
    if analysis_cfg.signal_smooth_window < 1:
        raise ValueError("analysis.signal_smooth_window must be >= 1")
    if not (0 <= analysis_cfg.pose_freeze_visibility_threshold <= 1):
        raise ValueError("analysis.pose_freeze_visibility_threshold must be in [0, 1]")
    if not (0 <= analysis_cfg.pose_freeze_min_keypoint_ratio <= 1):
        raise ValueError("analysis.pose_freeze_min_keypoint_ratio must be in [0, 1]")
    if analysis_cfg.pose_plausibility_jump_factor <= 1.0:
        raise ValueError("analysis.pose_plausibility_jump_factor must be > 1.0")
    if analysis_cfg.release_motion_weight < 0 or analysis_cfg.release_motion_weight > 0.8:
        raise ValueError("analysis.release_motion_weight must be in [0, 0.8]")
    if analysis_cfg.release_score_quantile <= 0.5 or analysis_cfg.release_score_quantile >= 0.999:
        raise ValueError("analysis.release_score_quantile must be in (0.5, 0.999)")
    if analysis_cfg.motion_roi_radius_norm <= 0 or analysis_cfg.motion_roi_radius_norm > 0.2:
        raise ValueError("analysis.motion_roi_radius_norm must be in (0, 0.2]")
    if analysis_cfg.motion_smooth_window < 1:
        raise ValueError("analysis.motion_smooth_window must be >= 1")
    if analysis_cfg.bow_string_detect_fps <= 0:
        raise ValueError("analysis.bow_string_detect_fps must be > 0")
    if analysis_cfg.manual_stage_match_ratio_threshold < 0 or analysis_cfg.manual_stage_match_ratio_threshold > 1:
        raise ValueError("analysis.manual_stage_match_ratio_threshold must be in [0, 1]")
    if analysis_cfg.refine_margin < 0:
        raise ValueError("analysis.refine_margin must be >= 0")
    if analysis_cfg.refine_visibility_threshold < 0 or analysis_cfg.refine_visibility_threshold > 1:
        raise ValueError("analysis.refine_visibility_threshold must be in [0, 1]")
    if analysis_cfg.refine_scales is None or len(analysis_cfg.refine_scales) == 0:
        analysis_cfg.refine_scales = [1.0, 1.25]
    if any(x <= 0 for x in analysis_cfg.refine_scales):
        raise ValueError("analysis.refine_scales must contain positive numbers")
    if not (0 <= analysis_cfg.vlm_confidence_threshold <= 1):
        raise ValueError("analysis.vlm_confidence_threshold must be in [0, 1]")
    if analysis_cfg.vlm_timeout_sec <= 0:
        raise ValueError("analysis.vlm_timeout_sec must be > 0")
    if analysis_cfg.vlm_max_candidates < 1:
        raise ValueError("analysis.vlm_max_candidates must be >= 1")

    return AppConfig(input=input_cfg, output=output_cfg, analysis=analysis_cfg)
