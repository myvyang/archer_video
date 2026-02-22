from __future__ import annotations

from pathlib import Path
from urllib.parse import urlparse
from urllib.request import urlretrieve

import numpy as np

from .types import PoseSequence


DEFAULT_POSE_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "pose_landmarker/pose_landmarker_heavy/float16/latest/pose_landmarker_heavy.task"
)


class MediaPipePoseExtractor:
    def __init__(
        self,
        model_complexity: int = 1,
        min_detection_confidence: float = 0.5,
        min_tracking_confidence: float = 0.5,
        pose_model_path: str | None = None,
        pose_model_url: str = DEFAULT_POSE_MODEL_URL,
        enable_roi_refine: bool = True,
        refine_margin: float = 0.35,
        refine_visibility_threshold: float = 0.15,
        refine_scales: tuple[float, ...] = (1.0, 1.25),
    ) -> None:
        self.model_complexity = model_complexity
        self.min_detection_confidence = min_detection_confidence
        self.min_tracking_confidence = min_tracking_confidence
        self.pose_model_path = pose_model_path
        self.pose_model_url = pose_model_url
        self.enable_roi_refine = enable_roi_refine
        self.refine_margin = refine_margin
        self.refine_visibility_threshold = refine_visibility_threshold
        self.refine_scales = tuple(refine_scales or (1.0, 1.25))

    def extract(
        self,
        video_path: str | Path,
        frame_stride: int = 1,
        max_frames: int | None = None,
        inference_fps: float | None = None,
    ) -> PoseSequence:
        try:
            import cv2
            import mediapipe as mp
        except ImportError as exc:
            raise RuntimeError(
                "Missing dependency for pose extraction. Install with: pip install mediapipe opencv-python"
            ) from exc

        # Old API (mp.solutions.pose) is unavailable in newer versions. Keep both paths.
        if hasattr(mp, "solutions") and hasattr(mp.solutions, "pose"):
            seq = self._extract_with_solutions(
                video_path=video_path,
                frame_stride=frame_stride,
                max_frames=max_frames,
                inference_fps=inference_fps,
            )
            return seq

        seq = self._extract_with_tasks(
            video_path=video_path,
            frame_stride=frame_stride,
            max_frames=max_frames,
            inference_fps=inference_fps,
        )
        if self.enable_roi_refine:
            try:
                seq = self._refine_with_roi_tasks(
                    video_path=video_path,
                    base_seq=seq,
                    frame_stride=frame_stride,
                    max_frames=max_frames,
                    inference_fps=inference_fps,
                )
            except Exception:
                # Keep base result if refinement fails.
                pass
        return seq

    def _extract_with_solutions(
        self,
        video_path: str | Path,
        frame_stride: int,
        max_frames: int | None,
        inference_fps: float | None,
    ) -> PoseSequence:
        import cv2
        import mediapipe as mp

        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise RuntimeError(f"Unable to open video: {video_path}")

        fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)

        infer_stride = _infer_every_n_frames(fps=fps, frame_stride=frame_stride, inference_fps=inference_fps)

        landmarks_list: list[np.ndarray] = []
        visibility_list: list[np.ndarray] = []
        timestamps: list[float] = []

        frame_idx = 0
        kept = 0

        with mp.solutions.pose.Pose(
            static_image_mode=False,
            model_complexity=self.model_complexity,
            min_detection_confidence=self.min_detection_confidence,
            min_tracking_confidence=self.min_tracking_confidence,
        ) as pose:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break

                if frame_idx % frame_stride != 0:
                    frame_idx += 1
                    continue

                if infer_stride > 1 and kept % infer_stride != 0:
                    landmarks_list.append(np.full((33, 3), np.nan, dtype=np.float32))
                    visibility_list.append(np.zeros((33,), dtype=np.float32))
                    timestamps.append(frame_idx / fps)
                    kept += 1
                    frame_idx += 1
                    if max_frames is not None and kept >= max_frames:
                        break
                    continue

                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                result = pose.process(rgb)

                coords = np.full((33, 3), np.nan, dtype=np.float32)
                vis = np.zeros((33,), dtype=np.float32)

                if result.pose_landmarks is not None:
                    for i, lm in enumerate(result.pose_landmarks.landmark):
                        coords[i] = [lm.x, lm.y, lm.z]
                        vis[i] = float(getattr(lm, "visibility", 0.0))

                landmarks_list.append(coords)
                visibility_list.append(vis)
                timestamps.append(frame_idx / fps)

                kept += 1
                frame_idx += 1
                if max_frames is not None and kept >= max_frames:
                    break

        cap.release()
        return _pack_sequence(
            fps=fps / frame_stride,
            frame_size=(width, height),
            landmarks_list=landmarks_list,
            visibility_list=visibility_list,
            timestamps=timestamps,
        )

    def _compute_refine_boxes(self, seq: PoseSequence) -> list[tuple[float, float, float, float]]:
        landmarks = seq.landmarks
        visibility = seq.visibility
        boxes: list[tuple[float, float, float, float]] = []
        prev: tuple[float, float, float, float] | None = None

        alpha = 0.65
        min_size = 0.2
        margin = max(0.0, float(self.refine_margin))

        for i in range(landmarks.shape[0]):
            lm = landmarks[i, :, :2]
            vis = visibility[i]
            valid = (
                np.isfinite(lm[:, 0])
                & np.isfinite(lm[:, 1])
                & (vis >= float(self.refine_visibility_threshold))
                & (lm[:, 0] >= 0.0)
                & (lm[:, 0] <= 1.0)
                & (lm[:, 1] >= 0.0)
                & (lm[:, 1] <= 1.0)
            )

            if np.sum(valid) >= 4:
                xs = lm[valid, 0]
                ys = lm[valid, 1]
                x0, x1 = float(np.min(xs)), float(np.max(xs))
                y0, y1 = float(np.min(ys)), float(np.max(ys))
                cx = 0.5 * (x0 + x1)
                cy = 0.5 * (y0 + y1)
                bw = max(min_size, (x1 - x0) * (1.0 + 2.0 * margin))
                bh = max(min_size, (y1 - y0) * (1.0 + 2.0 * margin))
            elif prev is not None:
                cx, cy, bw, bh = prev
            else:
                cx, cy, bw, bh = 0.5, 0.5, 1.0, 1.0

            if prev is not None:
                pcx, pcy, pbw, pbh = prev
                cx = alpha * pcx + (1.0 - alpha) * cx
                cy = alpha * pcy + (1.0 - alpha) * cy
                bw = alpha * pbw + (1.0 - alpha) * bw
                bh = alpha * pbh + (1.0 - alpha) * bh

            bw = float(np.clip(bw, min_size, 1.0))
            bh = float(np.clip(bh, min_size, 1.0))
            cx = float(np.clip(cx, bw / 2.0, 1.0 - bw / 2.0))
            cy = float(np.clip(cy, bh / 2.0, 1.0 - bh / 2.0))

            prev = (cx, cy, bw, bh)
            boxes.append(prev)
        return boxes

    @staticmethod
    def _box_to_pixels(
        box: tuple[float, float, float, float],
        width: int,
        height: int,
        scale: float,
    ) -> tuple[int, int, int, int]:
        cx, cy, bw, bh = box
        bw = min(1.0, max(0.05, bw * scale))
        bh = min(1.0, max(0.05, bh * scale))
        cx = float(np.clip(cx, bw / 2.0, 1.0 - bw / 2.0))
        cy = float(np.clip(cy, bh / 2.0, 1.0 - bh / 2.0))

        x0 = int(np.clip((cx - bw / 2.0) * width, 0, max(0, width - 2)))
        y0 = int(np.clip((cy - bh / 2.0) * height, 0, max(0, height - 2)))
        x1 = int(np.clip((cx + bw / 2.0) * width, x0 + 1, width - 1))
        y1 = int(np.clip((cy + bh / 2.0) * height, y0 + 1, height - 1))
        return x0, y0, x1, y1

    def _refine_with_roi_tasks(
        self,
        video_path: str | Path,
        base_seq: PoseSequence,
        frame_stride: int,
        max_frames: int | None,
        inference_fps: float | None,
    ) -> PoseSequence:
        import cv2
        import mediapipe as mp

        model_path = self._ensure_pose_model()
        boxes = self._compute_refine_boxes(base_seq)

        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            return base_seq

        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)

        fps_in = float(cap.get(cv2.CAP_PROP_FPS) or max(base_seq.fps, 1.0))
        infer_stride = _infer_every_n_frames(fps=fps_in, frame_stride=frame_stride, inference_fps=inference_fps)

        out_landmarks = base_seq.landmarks.copy()
        out_visibility = base_seq.visibility.copy()

        BaseOptions = mp.tasks.BaseOptions
        vision = mp.tasks.vision
        options = vision.PoseLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(model_path)),
            running_mode=vision.RunningMode.IMAGE,
            num_poses=1,
            min_pose_detection_confidence=self.min_detection_confidence,
            min_pose_presence_confidence=self.min_detection_confidence,
            min_tracking_confidence=self.min_tracking_confidence,
            output_segmentation_masks=False,
        )

        raw_idx = 0
        proc_idx = 0

        with vision.PoseLandmarker.create_from_options(options) as landmarker:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                if raw_idx % frame_stride != 0:
                    raw_idx += 1
                    continue
                if proc_idx >= len(boxes):
                    break
                if max_frames is not None and proc_idx >= max_frames:
                    break

                if infer_stride > 1 and proc_idx % infer_stride != 0:
                    proc_idx += 1
                    raw_idx += 1
                    continue

                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                best_score = -1.0
                best_coords = None
                best_vis = None

                for scale in self.refine_scales:
                    x0, y0, x1, y1 = self._box_to_pixels(boxes[proc_idx], width=width, height=height, scale=scale)
                    crop = rgb[y0 : y1 + 1, x0 : x1 + 1]
                    if crop.size == 0:
                        continue

                    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=crop)
                    result = landmarker.detect(mp_image)
                    if not result.pose_landmarks:
                        continue

                    pose_landmarks = result.pose_landmarks[0]
                    coords = np.full((33, 3), np.nan, dtype=np.float32)
                    vis = np.zeros((33,), dtype=np.float32)
                    cw = max(1, x1 - x0 + 1)
                    ch = max(1, y1 - y0 + 1)
                    scale_norm = max(cw / max(width, 1), ch / max(height, 1))

                    for j, lm in enumerate(pose_landmarks):
                        coords[j, 0] = float(x0) / max(width, 1) + (float(lm.x) * cw / max(width, 1))
                        coords[j, 1] = float(y0) / max(height, 1) + (float(lm.y) * ch / max(height, 1))
                        coords[j, 2] = float(lm.z) * scale_norm
                        vis[j] = float(getattr(lm, "visibility", 0.0))

                    # Prefer detections with stronger upper-body visibility.
                    score_joints = [11, 12, 13, 14, 15, 16, 23, 24]
                    score = float(np.mean(vis[score_joints]))
                    if score > best_score:
                        best_score = score
                        best_coords = coords
                        best_vis = vis

                if best_coords is not None and best_vis is not None:
                    out_landmarks[proc_idx] = best_coords
                    out_visibility[proc_idx] = best_vis

                proc_idx += 1
                raw_idx += 1

        cap.release()
        return PoseSequence(
            fps=base_seq.fps,
            landmarks=out_landmarks,
            visibility=out_visibility,
            frame_size=base_seq.frame_size,
            timestamps=base_seq.timestamps,
        )

    def _extract_with_tasks(
        self,
        video_path: str | Path,
        frame_stride: int,
        max_frames: int | None,
        inference_fps: float | None,
    ) -> PoseSequence:
        import cv2
        import mediapipe as mp

        model_path = self._ensure_pose_model()

        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise RuntimeError(f"Unable to open video: {video_path}")

        fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)

        infer_stride = _infer_every_n_frames(fps=fps, frame_stride=frame_stride, inference_fps=inference_fps)

        landmarks_list: list[np.ndarray] = []
        visibility_list: list[np.ndarray] = []
        timestamps: list[float] = []

        BaseOptions = mp.tasks.BaseOptions
        vision = mp.tasks.vision
        options = vision.PoseLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(model_path)),
            running_mode=vision.RunningMode.VIDEO,
            num_poses=1,
            min_pose_detection_confidence=self.min_detection_confidence,
            min_pose_presence_confidence=self.min_detection_confidence,
            min_tracking_confidence=self.min_tracking_confidence,
            output_segmentation_masks=False,
        )

        frame_idx = 0
        kept = 0

        with vision.PoseLandmarker.create_from_options(options) as landmarker:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break

                if frame_idx % frame_stride != 0:
                    frame_idx += 1
                    continue

                if infer_stride > 1 and kept % infer_stride != 0:
                    landmarks_list.append(np.full((33, 3), np.nan, dtype=np.float32))
                    visibility_list.append(np.zeros((33,), dtype=np.float32))
                    timestamps.append(frame_idx / fps)
                    kept += 1
                    frame_idx += 1
                    if max_frames is not None and kept >= max_frames:
                        break
                    continue

                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                ts_ms = int((frame_idx / fps) * 1000)
                result = landmarker.detect_for_video(mp_image, ts_ms)

                coords = np.full((33, 3), np.nan, dtype=np.float32)
                vis = np.zeros((33,), dtype=np.float32)

                if result.pose_landmarks:
                    pose_landmarks = result.pose_landmarks[0]

                    for i, lm in enumerate(pose_landmarks):
                        # Keep image-normalized coordinates so landmarks can be drawn back on frames.
                        coords[i] = [float(lm.x), float(lm.y), float(lm.z)]
                        vis[i] = float(getattr(lm, "visibility", 0.0))

                landmarks_list.append(coords)
                visibility_list.append(vis)
                timestamps.append(frame_idx / fps)

                kept += 1
                frame_idx += 1
                if max_frames is not None and kept >= max_frames:
                    break

        cap.release()
        return _pack_sequence(
            fps=fps / frame_stride,
            frame_size=(width, height),
            landmarks_list=landmarks_list,
            visibility_list=visibility_list,
            timestamps=timestamps,
        )

    def _ensure_pose_model(self) -> Path:
        if self.pose_model_path:
            model_path = Path(self.pose_model_path)
            if not model_path.exists():
                raise FileNotFoundError(f"Configured pose model does not exist: {model_path}")
            return model_path

        model_dir = Path(".cache") / "mediapipe"
        model_dir.mkdir(parents=True, exist_ok=True)
        url_path = urlparse(self.pose_model_url).path
        default_name = Path(url_path).name if url_path else ""
        if not default_name:
            default_name = "pose_landmarker.task"
        model_path = model_dir / default_name

        if model_path.exists() and model_path.stat().st_size > 0:
            return model_path

        urlretrieve(self.pose_model_url, model_path)
        if not model_path.exists() or model_path.stat().st_size <= 0:
            raise RuntimeError("Failed to download pose model")

        return model_path


def _pack_sequence(
    fps: float,
    frame_size: tuple[int, int],
    landmarks_list: list[np.ndarray],
    visibility_list: list[np.ndarray],
    timestamps: list[float],
) -> PoseSequence:
    if not landmarks_list:
        raise RuntimeError("No frames were decoded from video")

    landmarks = np.stack(landmarks_list, axis=0)
    visibility = np.stack(visibility_list, axis=0)
    ts = np.array(timestamps, dtype=np.float32)

    return PoseSequence(
        fps=fps,
        landmarks=landmarks,
        visibility=visibility,
        frame_size=frame_size,
        timestamps=ts,
    )


def _infer_every_n_frames(fps: float, frame_stride: int, inference_fps: float | None) -> int:
    if inference_fps is None:
        return 1
    inference_fps = float(inference_fps)
    if inference_fps <= 0:
        return 1
    effective_fps = float(fps) / max(1, int(frame_stride))
    return max(1, int(round(effective_fps / inference_fps)))


def interpolate_sparse_pose_sequence(
    landmarks: np.ndarray,
    visibility: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Fill sparse-predicted frames via linear interpolation over time."""
    if landmarks.ndim != 3 or visibility.ndim != 2:
        return landmarks, visibility
    t = landmarks.shape[0]
    if t <= 1:
        return landmarks, visibility

    out_lm = landmarks.copy()
    out_vis = visibility.copy()
    xs = np.arange(t, dtype=np.float32)

    for j in range(out_lm.shape[1]):
        for d in range(3):
            y = out_lm[:, j, d]
            valid = np.isfinite(y)
            if np.any(valid):
                out_lm[:, j, d] = np.interp(xs, xs[valid], y[valid]).astype(np.float32)
            else:
                out_lm[:, j, d] = 0.0

        v = out_vis[:, j]
        valid_v = np.isfinite(v) & (v > 0.0)
        if np.any(valid_v):
            out_vis[:, j] = np.interp(xs, xs[valid_v], v[valid_v]).astype(np.float32)
        else:
            out_vis[:, j] = 0.0

    out_vis = np.clip(out_vis, 0.0, 1.0).astype(np.float32)
    return out_lm.astype(np.float32), out_vis


def fill_nan_forward(arr: np.ndarray) -> np.ndarray:
    """Forward-fill NaN values along time axis for [T, ...] arrays."""
    out = arr.copy()
    t = out.shape[0]
    for i in range(1, t):
        mask = np.isnan(out[i])
        out[i][mask] = out[i - 1][mask]
    # Backfill head if needed.
    for i in range(t - 2, -1, -1):
        mask = np.isnan(out[i])
        out[i][mask] = out[i + 1][mask]
    return out


def smooth_landmarks_temporal(
    landmarks: np.ndarray,
    alpha: float = 0.72,
    max_jump: float = 0.08,
) -> np.ndarray:
    """EMA smoothing with per-frame motion clamp.

    alpha: stronger smoothing when closer to 1.
    max_jump: max normalized XY movement allowed per frame before clipping.
    """
    if landmarks.shape[0] <= 1:
        return landmarks

    out = landmarks.copy()
    alpha = float(np.clip(alpha, 0.0, 0.999))
    max_jump = float(max(1e-5, max_jump))

    for t in range(1, out.shape[0]):
        prev = out[t - 1]
        cur = out[t].copy()

        # Replace invalid joints with previous frame before smoothing.
        invalid = ~np.isfinite(cur)
        cur[invalid] = prev[invalid]

        delta_xy = cur[:, :2] - prev[:, :2]
        dist = np.linalg.norm(delta_xy, axis=1)
        scale = np.ones_like(dist)
        over = dist > max_jump
        scale[over] = max_jump / np.maximum(dist[over], 1e-6)
        cur[:, :2] = prev[:, :2] + delta_xy * scale[:, None]

        # Z can vary a bit more; still clamp to avoid spikes.
        delta_z = cur[:, 2] - prev[:, 2]
        z_limit = max_jump * 2.0
        delta_z = np.clip(delta_z, -z_limit, z_limit)
        cur[:, 2] = prev[:, 2] + delta_z

        out[t] = alpha * prev + (1.0 - alpha) * cur

    return out


def stabilize_pose_sequence(
    landmarks: np.ndarray,
    visibility: np.ndarray,
    alpha: float = 0.72,
    max_jump: float = 0.08,
    freeze_visibility_threshold: float = 0.12,
    freeze_min_keypoint_ratio: float = 0.35,
    plausibility_jump_factor: float = 1.8,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Stabilize pose sequence with freeze-on-miss and plausibility gating.

    Behavior:
    - If frame has weak presence, keep skeleton fixed to previous frame.
    - If frame has implausible global jump, suppress motion strongly.
    - Always preserve a skeleton output (never drop frame), and output frame confidence.
    """
    if landmarks.shape[0] <= 1:
        conf = (
            np.mean(np.clip(visibility, 0.0, 1.0), axis=1)
            if visibility.ndim == 2
            else np.zeros((landmarks.shape[0],), dtype=np.float32)
        )
        froze = np.zeros((landmarks.shape[0],), dtype=np.float32)
        return landmarks, visibility, conf.astype(np.float32), froze

    out_lm = landmarks.copy()
    out_vis = visibility.copy()

    alpha = float(np.clip(alpha, 0.0, 0.999))
    max_jump = float(max(1e-5, max_jump))
    freeze_th = float(np.clip(freeze_visibility_threshold, 0.0, 1.0))
    freeze_kpt_th = float(np.clip(freeze_min_keypoint_ratio, 0.0, 1.0))
    jump_factor = float(max(1.01, plausibility_jump_factor))

    # Upper-body joints are most relevant and usually visible in this task.
    key_joints = np.array([11, 12, 13, 14, 15, 16, 23, 24], dtype=np.int32)
    torso_joints = np.array([11, 12, 23, 24], dtype=np.int32)
    raw_conf = np.mean(np.clip(out_vis[:, key_joints], 0.0, 1.0), axis=1).astype(np.float32)

    key_xy = out_lm[:, key_joints, :2]
    key_valid_xy = (
        np.isfinite(key_xy[:, :, 0])
        & np.isfinite(key_xy[:, :, 1])
        & (key_xy[:, :, 0] >= 0.0)
        & (key_xy[:, :, 0] <= 1.0)
        & (key_xy[:, :, 1] >= 0.0)
        & (key_xy[:, :, 1] <= 1.0)
    )
    key_valid_ratio = np.mean(key_valid_xy.astype(np.float32), axis=1).astype(np.float32)

    frame_conf = raw_conf.copy()
    froze = np.zeros((out_lm.shape[0],), dtype=np.float32)

    for t in range(1, out_lm.shape[0]):
        prev = out_lm[t - 1]
        cur = out_lm[t].copy()

        invalid = ~np.isfinite(cur)
        cur[invalid] = prev[invalid]

        conf = float(raw_conf[t])
        valid_ratio = float(key_valid_ratio[t])
        presence = 0.65 * conf + 0.35 * valid_ratio
        if conf < freeze_th or valid_ratio < freeze_kpt_th or presence < freeze_th:
            out_lm[t] = prev
            out_vis[t] = np.minimum(out_vis[t - 1], out_vis[t]) * 0.95
            froze[t] = 1.0
            frame_conf[t] = float(np.mean(np.clip(out_vis[t, key_joints], 0.0, 1.0)))
            continue

        prev_torso = prev[torso_joints, :2]
        cur_torso = cur[torso_joints, :2]
        prev_torso_valid = np.isfinite(prev_torso[:, 0]) & np.isfinite(prev_torso[:, 1])
        cur_torso_valid = np.isfinite(cur_torso[:, 0]) & np.isfinite(cur_torso[:, 1])
        if np.sum(prev_torso_valid) >= 2 and np.sum(cur_torso_valid) >= 2:
            prev_center = np.mean(prev_torso[prev_torso_valid], axis=0)
            cur_center = np.mean(cur_torso[cur_torso_valid], axis=0)
            torso_jump = float(np.linalg.norm(cur_center - prev_center))
            if torso_jump > (max_jump * jump_factor * 1.25) and conf < 0.75:
                out_lm[t] = prev
                out_vis[t] = np.minimum(out_vis[t - 1], out_vis[t]) * 0.97
                froze[t] = 1.0
                frame_conf[t] = float(np.mean(np.clip(out_vis[t, key_joints], 0.0, 1.0)))
                continue

        dxy = cur[:, :2] - prev[:, :2]
        dist = np.linalg.norm(dxy, axis=1)

        # Frame-level plausibility: too many joints moving too far in one frame.
        jump_over = dist > (max_jump * jump_factor)
        jump_ratio = float(np.mean(jump_over.astype(np.float32)))
        if jump_ratio > 0.35 and conf < 0.6:
            out_lm[t] = prev
            out_vis[t] = np.minimum(out_vis[t - 1], out_vis[t]) * 0.97
            froze[t] = 1.0
            frame_conf[t] = float(np.mean(np.clip(out_vis[t, key_joints], 0.0, 1.0)))
            continue

        scale = np.ones_like(dist)
        over = dist > max_jump
        scale[over] = max_jump / np.maximum(dist[over], 1e-6)
        cur[:, :2] = prev[:, :2] + dxy * scale[:, None]

        dz = cur[:, 2] - prev[:, 2]
        dz = np.clip(dz, -(max_jump * 2.0), max_jump * 2.0)
        cur[:, 2] = prev[:, 2] + dz

        # Confidence-aware blend: low conf => stronger damping.
        blend = (1.0 - alpha) * (0.35 + 0.65 * conf)
        blend = float(np.clip(blend, 0.01, 1.0))
        out_lm[t] = prev + blend * (cur - prev)

        # Smooth visibility too, keeping low-confidence frames visible for diagnostics.
        out_vis[t] = np.clip(alpha * out_vis[t - 1] + (1.0 - alpha) * out_vis[t], 0.0, 1.0)
        frame_conf[t] = float(np.mean(np.clip(out_vis[t, key_joints], 0.0, 1.0)))

    return out_lm, out_vis, frame_conf, froze
