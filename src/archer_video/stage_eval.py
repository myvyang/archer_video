from __future__ import annotations

from pathlib import Path

import yaml

from .stage_labels import build_stage_labels_cn


def _clamp_frame(v: int, total_frames: int) -> int:
    if total_frames <= 0:
        return 0
    return max(0, min(int(v), total_frames - 1))


def _sec_to_frame(sec: float, fps: float, total_frames: int) -> int:
    return _clamp_frame(int(round(float(sec) * max(float(fps), 1e-6))), total_frames=total_frames)


def evaluate_manual_stage_labels(
    manual_yaml_path: str | Path,
    phase_labels: list[str],
    shot_ids: list[int],
    fps: float,
    total_frames: int,
    match_ratio_threshold: float = 0.5,
) -> dict:
    path = Path(manual_yaml_path)
    result: dict[str, object] = {
        "enabled": False,
        "file": str(path),
        "error": None,
        "labels_total": 0,
        "labels_matched": 0,
        "match_rate": 0.0,
        "match_ratio_threshold": float(match_ratio_threshold),
        "items": [],
    }
    if not path.exists():
        result["error"] = "manual stage label file not found"
        return result

    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(raw, dict):
        result["error"] = "manual stage label yaml root must be mapping"
        return result

    labels = raw.get("labels", [])
    if not isinstance(labels, list):
        result["error"] = "manual stage label yaml field labels must be list"
        return result

    stage_pred = build_stage_labels_cn(phase_labels=phase_labels, shot_ids=shot_ids)
    items: list[dict[str, object]] = []
    matched = 0

    for idx, item in enumerate(labels):
        if not isinstance(item, dict):
            continue
        stage = str(item.get("stage", "")).strip()
        if not stage:
            continue

        if item.get("start_frame") is not None and item.get("end_frame") is not None:
            start_f = _clamp_frame(int(item["start_frame"]), total_frames=total_frames)
            end_f = _clamp_frame(int(item["end_frame"]), total_frames=total_frames)
        elif item.get("start_sec") is not None and item.get("end_sec") is not None:
            start_f = _sec_to_frame(float(item["start_sec"]), fps=fps, total_frames=total_frames)
            end_f = _sec_to_frame(float(item["end_sec"]), fps=fps, total_frames=total_frames)
        else:
            continue

        if end_f < start_f:
            start_f, end_f = end_f, start_f

        if total_frames <= 0:
            win = []
        else:
            win = stage_pred[start_f : end_f + 1]

        count = len(win)
        same = sum(1 for x in win if x == stage)
        ratio = float(same / count) if count > 0 else 0.0

        dominant = "未知"
        if win:
            freq: dict[str, int] = {}
            for x in win:
                freq[x] = freq.get(x, 0) + 1
            dominant = max(freq.items(), key=lambda kv: kv[1])[0]

        ok = ratio >= float(match_ratio_threshold)
        if ok:
            matched += 1

        items.append(
            {
                "id": str(item.get("id", f"label_{idx:03d}")),
                "text": str(item.get("text", "")),
                "stage_target": stage,
                "start_frame": int(start_f),
                "end_frame": int(end_f),
                "window_size": int(count),
                "stage_match_ratio": ratio,
                "stage_dominant": dominant,
                "matched": bool(ok),
            }
        )

    total = len(items)
    result.update(
        {
            "enabled": True,
            "labels_total": int(total),
            "labels_matched": int(matched),
            "match_rate": (float(matched / total) if total > 0 else 0.0),
            "items": items,
        }
    )
    return result
