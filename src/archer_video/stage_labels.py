from __future__ import annotations


PHASE_STAGE_CN = {
    "set_up": "预备",
    "anchor": "靠位",
    "aim_expand": "靠位",
    "release": "撒放",
    "follow_through": "余势",
}


def build_stage_labels_cn(phase_labels: list[str], shot_ids: list[int]) -> list[str]:
    n = len(phase_labels)
    out = ["未知"] * n

    for i, ph in enumerate(phase_labels):
        out[i] = PHASE_STAGE_CN.get(ph, "未知")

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
            out[frame_idx] = "起弓" if k < split else "拉弓"

    return out
