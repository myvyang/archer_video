# 射箭视频动作分析工具：调研结论与落地方案

## 1. 目标
输入单个射箭视频，自动完成：
1. 识别并切分每次射箭的动作阶段（分解动作）
2. 将多次射箭按时序对齐
3. 基于人体骨架进行差异比较
4. 输出动作框架差异图（diff）和结构化结果

## 2. 射箭动作分解（Phase）定义
结合射箭训练常用术语与可观测视觉信号，MVP 建议采用 6 阶段：
1. `set_up`：预备/举弓，拉弓手未明显后移
2. `draw`：拉弓，拉弓手向后运动并接近面部
3. `anchor`：锚定，拉弓手稳定在脸部锚点附近
4. `aim_expand`：瞄准与扩张，躯干和上肢微调、速度低
5. `release`：释放，拉弓手出现速度突变（向后/侧后快速运动）
6. `follow_through`：随动，释放后的稳定与回弹阶段

注：`release` 为关键事件点，也是多次动作对齐的锚点。

## 3. 方案总览

### 3.1 MVP（先可用）
- 姿态估计：MediaPipe Pose（2D/3D 关键点）
- 阶段识别：规则 + 状态机
- 多次对齐：关键事件粗对齐 + DTW 精对齐
- 差异可视化：骨架叠加图、关节差异热图、关键轨迹图

### 3.2 增强版（后续）
- 时序动作分割：MS-TCN++ / ActionFormer
- 骨架时空建模：ST-GCN
- 质量评分：结合生物力学特征构建阶段评分模型

## 4. 关键算法设计

### 4.1 人体关键点与派生特征
- 关键点：肩、肘、腕、髋、鼻等
- 派生量：
  - 肩-肘-腕夹角
  - 拉弓手到脸部距离
  - 拉弓手速度/加速度
  - 躯干倾斜角

### 4.2 阶段识别（规则状态机）
- 通过拉弓手位移和速度判断 `draw`
- 通过“手到脸距离低 + 速度低”判断 `anchor`
- 通过“低速稳定窗口”判断 `aim_expand`
- 通过“瞬时速度峰值 + 方向突变”判定 `release`
- `release` 之后固定窗口归入 `follow_through`

### 4.3 次数切分（多箭识别）
- 每个 `release` 事件定义一次射箭核心点
- 以相邻 `release` 中点切分 shot 边界
- 无明确 `release` 时，回退为整段一次 shot

### 4.4 对齐
- 粗对齐：把所有 shot 的 `release` 对齐到相同归一化时间
- 细对齐：对每个 shot 与参考 shot 做 DTW，减少快慢差异影响

### 4.5 骨架差异度量
- 坐标归一：以髋中点为根，按肩宽做尺度归一
- 指标：
  - 逐关节欧氏距离
  - 逐关节角度差
  - 逐时间稳定性差（速度方差）
- 输出：每个 shot 的总分 + 分关节分布

## 5. Diff 图输出
- `phase_timeline.png`：阶段时间线 + release 事件
- `shot_overlay.png`：参考动作与目标动作骨架轨迹叠加
- `joint_diff_heatmap.png`：时间-关节误差热图
- `draw_hand_trajectory.png`：拉弓手轨迹对比

## 6. 工程结构（MVP）
- `src/archer_video/cli.py`：命令入口
- `src/archer_video/config.py`：YAML 配置加载与校验
- `src/archer_video/pose.py`：姿态提取
- `src/archer_video/segmentation.py`：阶段识别与 shot 切分
- `src/archer_video/alignment.py`：DTW 对齐
- `src/archer_video/metrics.py`：骨架差异计算
- `src/archer_video/visualize.py`：图形输出
- `src/archer_video/pipeline.py`：端到端编排

## 7. 配置约定
遵循项目约定：业务参数放在 `cli-configs/*.yaml`，CLI 只保留通用开关。

## 8. 数据与评估建议
- 最少数据：100~300 次完整射箭片段
- 标注最小集：`draw`/`anchor`/`release`/`follow_through` 边界
- 指标：
  - 分段 F1（阶段边界）
  - release 时刻误差（ms）
  - 关键关节误差（角度/位移）
  - 稳定性指标（释放前后窗口）

## 9. 风险与边界
- 侧后机位效果最佳，正面机位对弓弦与拉弓手深度变化不敏感
- 遮挡、多人、低帧率会明显影响 release 检测
- 规则法泛化有限，建议后续升级到监督时序分割

## 10. 参考资料
- World Archery Coaching: https://www.worldarchery.sport/sport/education/coaching
- MediaPipe Pose Landmarker: https://ai.google.dev/edge/mediapipe/solutions/vision/pose_landmarker
- MMPose: https://mmpose.readthedocs.io/en/latest/
- MMAction2: https://github.com/open-mmlab/mmaction2
- MS-TCN++: https://arxiv.org/abs/2006.09220
- ActionFormer: https://arxiv.org/abs/2202.07925
- ST-GCN: https://arxiv.org/abs/1801.07455
- ByteTrack: https://arxiv.org/abs/2110.06864
- DTW (tslearn): https://tslearn.readthedocs.io/en/latest/user_guide/dtw.html
- Soft-DTW: https://arxiv.org/abs/1703.01541
- AI-Based Analysis of Archery Shooting Time (2024): https://doi.org/10.3390/app142411838

