# MVP 验证记录（基于 1.mp4）

## 测试时间
- 2026-02-22

## 输入
- 视频：`1.mp4`
- 配置：`cli-configs/default.yaml`

## 执行命令
```bash
.venv/bin/archer-video --config cli-configs/default.yaml --verbose
```

## 本次有效输出
- 输出目录：`outputs/archery_analysis_20260222_135010`
- 网页入口：`outputs/archery_analysis_20260222_135010/index.html`

## 关键结果摘要
- `total_frames`: 4594
- `fps`: 28.99
- `draw_hand`: left（auto 判定）
- `release_frames`: [48, 621, 777, 944, 1403, 1589, 2059, 2735, 3157, 3412, 3652]
- `shot_count`: 11

## 可视化产物
- `outputs/archery_analysis_20260222_135010/annotated_video.mp4`
- `outputs/archery_analysis_20260222_135010/release_keyframes/*.jpg`
- `outputs/archery_analysis_20260222_135010/phase_timeline.png`
- `outputs/archery_analysis_20260222_135010/shot_overlay.png`
- `outputs/archery_analysis_20260222_135010/joint_diff_heatmap.png`
- `outputs/archery_analysis_20260222_135010/shot_scores.png`
- `outputs/archery_analysis_20260222_135010/summary.json`

## 结论
- MVP 已完成“网页可读化”输出：
  1. 标注视频（骨架 + phase + shot + release 事件）
  2. release 关键帧图集
  3. 网页报告整合查看
- 当前 release 检测仍为规则法，后续可升级监督时序分割（MS-TCN++ / ActionFormer）提高稳定性。
