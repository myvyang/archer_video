# Sub2API 多模态能力验证（2026-02-22）

## 结论
- 当前中转站可用于 OpenAI Responses API 多模态（`input_text + input_image`）。
- 现有 key/group 下：
  - `GET /v1/models` 可用
  - `GET /v1/usage` 可用
  - `POST /v1/responses`（结构化 input）可用
  - `POST /v1/chat/completions` 不可用（404）
- 因此，若要接入 OpenAI 多模态大模型，应优先走 `/v1/responses`。

## 本地探测摘要
使用 skill 自带脚本：
```bash
python3 /Users/haha/.codex/skills/sub2api-gateway/scripts/probe_sub2api.py --pretty
```

关键结果：
- provider: `gmn`
- base_url: `https://gmn.chuangzuoli.com`
- model: `gpt-5.3-codex`
- `responses_structured_input.status`: `200`
- `chat_completions.status`: `404`

## 多模态实测

### 1) 单帧姿势点评（成功）
- 输入：`outputs/probe_frame.jpg`
- 请求：`/v1/responses` + `input_text` + `input_image(data URL)`
- 返回：200，模型给出中文要点（身体线条、拉手位置、明显问题）。

### 2) 三帧阶段判断（成功）
- 输入：`f1(draw), f2(release), f3(follow)` 三张图
- 返回：200，模型可输出阶段判断 JSON（draw/release/follow-through）。

## 已接入项目的能力
- 在流水线里新增了 VLM 复核模块：`src/archer_video/vlm_sub2api.py`
- 在配置中新增 VLM 开关与阈值：`analysis.vlm_refine_enabled` 等
- 输出新增：`vlm_validation.json`

## 当前限制（非常重要）
- 在本视频机位/清晰度下，VLM 对“release 瞬间”判断不稳定（常判为 not_release）。
- 原因：release 属于高动态瞬时事件，单帧或低采样三帧缺失弓弦细节与手指脱弦细节。
- 结论：VLM 适合做“语义点评/解释层”，不适合单独承担毫秒级事件检测。

## 精准化建议
1. 采集升级：高帧率（>=120fps）+ 侧后固定机位 + 射手占画面高度 >= 50%。
2. 事件检测升级：引入弓弦区域专门检测（局部光流/边缘突变）+ 手部关键点局部模型。
3. VLM角色调整：用于复核解释与报告，而非唯一 release 判定器。

## 推荐调用模板（可复用）
- 路由：`{base_url}/v1/responses`（当 base_url 不以 `/v1` 结尾）
- 负载：
  - `model`
  - `input`（结构化消息数组）
  - `reasoning` / `text.verbosity`
- 头：
  - `Authorization: Bearer ...`
  - `originator`
  - `version`
  - `User-Agent`

