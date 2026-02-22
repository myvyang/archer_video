# Rust 重构与性能建议（基于 1.mp4）

## 结论
- 仅把 Python 逻辑改成 Rust，不会线性提速到“很快”，因为当前最大耗时在底层原生库调用：
  - MediaPipe/TFLite（姿态推理）
  - OpenCV 视频解码/渲染
  - FFmpeg H.264 编码
- 但 Rust 仍然有价值：
  - 把“逐帧视频标注 + 线段检测（弓/弦）+ 编码前处理”移到 Rust，可显著降低 Python 循环开销和内存拷贝。
  - 适合做稳定、可并行的视频处理后端。

## 推荐优先级
1. 先做性能测量闭环（已在 `summary.json` 加 `timings_sec`）。
2. 第一批 Rust 重构：视频标注渲染链（读取帧 -> 画骨架/阶段/弓弦 -> 输出）
3. 第二批 Rust 重构：运动能量计算（ROI 时序）
4. 姿态推理维持现状（MediaPipe），除非整体切模型栈。

## 1.mp4 实测耗时（2026-02-22）
- 优化前（约）：总耗时 `124~126s`
  - pose_extract: `63~65s`
  - annotate_and_encode_video: `52~53s`
- 优化后（当前）：总耗时 `101.39s`
  - pose_extract: `63.56s`（62.7%）
  - annotate_and_encode_video: `29.89s`（29.5%）
  - alignment_metrics: `5.01s`（4.9%）
  - motion_energy: `2.31s`（2.3%）
- Rust 原型后端实测（当前实现）：总耗时 `189.33s`
  - pose_extract: `66.95s`
  - annotate_and_encode_video: `114.11s`
  - 结论：当前 Rust 原型未做骨架/弓弦绘制优化，且 I/O/编码链还不成熟，性能明显落后于 Python 优化版。

说明：
- 当前提速主要来自 Python 标注链优化（减少每帧 PIL 转换、弓弦检测低频采样+保持）。
- 现阶段最大的单点瓶颈仍然是 `pose_extract`（MediaPipe 推理）。
- 当前应继续以 Python 标注后端为默认生产路径；Rust 保持研发分支，优先做“零拷贝帧管线 + 批量绘制”后再切换。

## 预期收益（经验区间）
- 标注渲染链 Rust 化：1.2x ~ 2.0x（取决于分辨率和叠加复杂度）
- 如果推理仍是 MediaPipe，整体总耗时提升通常小于单模块提升。

## 风险
- Rust + OpenCV/FFmpeg 的跨平台构建复杂度上升。
- 与 Python 管线联调成本增加（FFI/子进程协议）。

## 当前阻塞（本机）
- `cargo build --release --manifest-path rust/video_annotator_rs/Cargo.toml` 失败。
- 原因：未检测到系统 OpenCV 开发包（`opencv4.pc` / `OpenCVConfig.cmake`）。
- 处理（macOS/Homebrew）：
  - `brew install opencv pkg-config`
  - `export PKG_CONFIG_PATH="$(brew --prefix opencv)/lib/pkgconfig:$PKG_CONFIG_PATH"`
  - `export OpenCV_DIR="$(brew --prefix opencv)/share/opencv4"`

## 建议实施方式
- 采用“Rust 独立可执行程序 + JSON/NPY 输入输出协议”而不是一开始就 PyO3。
- Python 仍负责编排；Rust 负责高吞吐帧处理。
