# archer_video

射箭视频动作分析工具（MVP）。

输入单个视频，自动完成：
1. 射箭分解动作识别（set_up/draw/anchor/aim_expand/release/follow_through）
2. 多次射箭对齐（release 粗对齐 + DTW 精对齐）
3. 骨架动作差异计算与 diff 图输出
4. 带标注视频与 release 关键帧图片输出
5. 可选 VLM（Sub2API/Responses）对 release 事件二次校验

## 目录
- `docs/archery_action_analysis_research.md`：调研和方案
- `docs/manual_stage_labels_1mp4.yaml`：人工阶段标注时间点（回归基准）
- `docs/rust_refactor_performance_plan_2026-02-22.md`：Rust 重构与性能建议
- `src/archer_video/`：核心实现
- `cli-configs/default.yaml`：默认配置（业务参数）

## 安装
```bash
python -m venv .venv
source .venv/bin/activate
pip install -e .
```

## 运行
```bash
archer-video --config cli-configs/default.yaml --verbose
```

或：
```bash
python -m archer_video --config cli-configs/default.yaml --verbose
```

## Rust 标注后端（第一阶段）
Rust 原型位于 `rust/video_annotator_rs/`，可选用于视频标注渲染链。

构建：
```bash
cargo build --release --manifest-path rust/video_annotator_rs/Cargo.toml
```

macOS(Homebrew) 如出现 `opencv4.pc` / `OpenCVConfig.cmake` 找不到，先安装并导出：
```bash
brew install opencv pkg-config
export PKG_CONFIG_PATH="$(brew --prefix opencv)/lib/pkgconfig:$PKG_CONFIG_PATH"
export OpenCV_DIR="$(brew --prefix opencv)/share/opencv4"
```

启用（`cli-configs/default.yaml`）：
```yaml
output:
  annotation_backend: "rust"
  rust_annotator_bin: "rust/video_annotator_rs/target/release/video_annotator_rs"
```

说明：
- Rust 后端当前是第一阶段原型，主要覆盖视频文本叠加与状态标注。
- 在 `1.mp4` 当前实现上，Rust 原型实测总耗时高于 Python 优化版，暂不建议作为默认后端。
- 若 Rust 可执行文件不存在或运行失败，会自动回退到 Python 标注后端。

## 报告服务
启动本地 Web 服务承载分析数据目录（默认 `outputs/`）：
```bash
archer-video-web --root outputs --config cli-configs/default.yaml --host 127.0.0.1 --port 8765 --open
```

打开后可访问：
- `http://127.0.0.1:8765/`：run 列表
- `http://127.0.0.1:8765/run/latest`：最新报告
- `http://127.0.0.1:8765/api/run/latest`：最新报告 JSON
- `http://127.0.0.1:8765/tune/latest`：网页调参并一键重跑（自动更新最新视频）

服务会动态渲染报告页面（不依赖预生成 HTML）。

## 输出
默认输出到 `outputs/<run_name>_<timestamp>/`：
- `summary.json`
- `phase_timeline.png`
- `shot_overlay.png`
- `joint_diff_heatmap.png`
- `shot_scores.png`
- `pose_stability_curve.png`
- `annotated_video.mp4`
- `release_keyframes/*.jpg`
- `stage_regression.json`（基于 `docs/manual_stage_labels_1mp4.yaml` 的阶段回归核对）
- `vlm_validation.json`（启用 VLM 校验时）
- `per_shot_joint_diff.csv`
- `normalized_landmarks.npy`
- `frame_joint_diff.npy`
- `freeze_mask.npy`
- `timings.json`（各模块耗时）

## 说明
- 首次运行会自动下载 MediaPipe `pose_landmarker_heavy.task`（默认高精度）到 `.cache/mediapipe/`。
- 默认 `keep_latest_only: true`，每次运行会删除历史分析目录，仅保留最新结果。
- Web 报告由 `archer-video-web` 动态生成并承载。
- 姿态平滑可调：`analysis.pose_smoothing_alpha` 和 `analysis.pose_smoothing_max_jump`。
- 识别频率可调：`analysis.pose_inference_fps`（默认每秒识别 4 帧，中间帧做插值+平滑，输出视频帧率不变）。
- 弓/弦检测频率可调：`analysis.bow_string_detect_fps`（默认每秒 4 帧，低频检测 + 短时保持，减少抖动并提速）。
- 当当前帧检测不到人或置信过低时，骨架会自动“冻结到上一帧”而不是乱跳。
- 冻结/合理性参数：`analysis.pose_freeze_visibility_threshold`、`analysis.pose_freeze_min_keypoint_ratio`、`analysis.pose_plausibility_jump_factor`。
- 人工阶段回归核对：`analysis.manual_stage_labels_path` 和 `analysis.manual_stage_match_ratio_threshold`。
- 报告会输出姿态置信度与冻结时间线图，网页可直接查看冻结率、最长冻结段。
- `summary.json` 会输出 `performance_hotspots`（耗时模块占比）和 `manual_stage_regression`（阶段命中情况）。
- release 检测默认启用融合：`骨架速度 + 距离变化 + 手部ROI运动能量`。
- release 融合参数可调：`analysis.release_motion_weight`、`analysis.release_score_quantile`、`analysis.motion_roi_radius_norm`。
- 本项目仅做人体姿态估计，不做脸部识别。
- 默认配置下 `vlm_refine_enabled: false`。建议把 VLM 用于“场景画像与报告解释”，不要直接覆盖 release 事件判定。
- 该版本是规则法 MVP，后续可替换为监督式时序分割模型（MS-TCN++ / ActionFormer）提升泛化。
- 业务参数请继续放在 `cli-configs/*.yaml`，CLI 仅保留通用开关。
