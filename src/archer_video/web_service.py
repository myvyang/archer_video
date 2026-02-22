from __future__ import annotations

import argparse
import datetime as dt
import html
import json
import mimetypes
import os
import posixpath
import re
import socketserver
import threading
import urllib.parse
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler
from pathlib import Path

from .config import AppConfig, load_config
from .pipeline import run_pipeline


TUNABLE_NUMERIC_RANGES: dict[str, tuple[float, float]] = {
    "pose_inference_fps": (1.0, 30.0),
    "bow_string_detect_fps": (1.0, 30.0),
    "pose_smoothing_alpha": (0.0, 0.98),
    "pose_smoothing_max_jump": (0.01, 0.3),
    "pose_freeze_visibility_threshold": (0.0, 0.9),
    "pose_freeze_min_keypoint_ratio": (0.0, 1.0),
    "pose_plausibility_jump_factor": (1.01, 5.0),
}


class ThreadingHTTPServer(socketserver.ThreadingMixIn, socketserver.TCPServer):
    allow_reuse_address = True
    daemon_threads = True


def _json_bytes(payload: object) -> bytes:
    return json.dumps(payload, ensure_ascii=False, indent=2).encode("utf-8")


class ReportHandler(BaseHTTPRequestHandler):
    server_version = "ArcherVideoWeb/0.2"

    @property
    def reports_root(self) -> Path:
        return self.server.reports_root  # type: ignore[attr-defined]

    @property
    def config_path(self) -> Path:
        return self.server.config_path  # type: ignore[attr-defined]

    @property
    def run_lock(self) -> threading.Lock:
        return self.server.run_lock  # type: ignore[attr-defined]

    @property
    def run_state(self) -> dict:
        return self.server.run_state  # type: ignore[attr-defined]

    def _now_iso(self) -> str:
        return dt.datetime.now().isoformat(timespec="seconds")

    def _read_json_body(self) -> dict | None:
        try:
            n = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            return None
        if n <= 0:
            return None
        try:
            raw = self.rfile.read(n)
            payload = json.loads(raw.decode("utf-8"))
        except Exception:  # noqa: BLE001
            return None
        return payload if isinstance(payload, dict) else None

    def _analysis_defaults(self) -> dict[str, float]:
        cfg = load_config(self.config_path)
        return {
            "pose_inference_fps": float(cfg.analysis.pose_inference_fps),
            "bow_string_detect_fps": float(cfg.analysis.bow_string_detect_fps),
            "pose_smoothing_alpha": float(cfg.analysis.pose_smoothing_alpha),
            "pose_smoothing_max_jump": float(cfg.analysis.pose_smoothing_max_jump),
            "pose_freeze_visibility_threshold": float(cfg.analysis.pose_freeze_visibility_threshold),
            "pose_freeze_min_keypoint_ratio": float(cfg.analysis.pose_freeze_min_keypoint_ratio),
            "pose_plausibility_jump_factor": float(cfg.analysis.pose_plausibility_jump_factor),
        }

    def _parse_tuning_overrides(self, payload: dict) -> tuple[dict[str, float], list[str]]:
        analysis = payload.get("analysis")
        if not isinstance(analysis, dict):
            return {}, ["payload.analysis must be an object"]

        out: dict[str, float] = {}
        errors: list[str] = []
        for key, bounds in TUNABLE_NUMERIC_RANGES.items():
            if key not in analysis:
                continue
            lo, hi = bounds
            try:
                v = float(analysis[key])
            except Exception:  # noqa: BLE001
                errors.append(f"{key} must be a number")
                continue
            if v < lo or v > hi:
                errors.append(f"{key} out of range [{lo}, {hi}]")
                continue
            out[key] = v

        if not out and not errors:
            errors.append("no tunable fields provided")
        return out, errors

    def _write_safely(self, body: bytes) -> None:
        try:
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            # Client closed the tab or interrupted media stream.
            return

    def _send_bytes(
        self,
        status: int,
        body: bytes,
        content_type: str,
        extra_headers: dict[str, str] | None = None,
    ) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-cache")
        if extra_headers:
            for k, v in extra_headers.items():
                self.send_header(k, v)
        self.end_headers()
        self._write_safely(body)

    def _send_text(self, status: int, text: str, content_type: str = "text/html; charset=utf-8") -> None:
        self._send_bytes(status, text.encode("utf-8"), content_type)

    def _send_json(self, status: int, payload: object) -> None:
        self._send_bytes(status, _json_bytes(payload), "application/json; charset=utf-8")

    def _error(self, status: int, message: str) -> None:
        self._send_text(status, f"<h1>{status}</h1><p>{html.escape(message)}</p>")

    def _safe_join(self, *parts: str) -> Path | None:
        candidate = self.reports_root
        for part in parts:
            candidate = candidate / part
        try:
            resolved = candidate.resolve()
            root = self.reports_root.resolve()
            if os.path.commonpath([str(resolved), str(root)]) != str(root):
                return None
            return resolved
        except Exception:  # noqa: BLE001
            return None

    def _list_runs(self) -> list[Path]:
        if not self.reports_root.exists():
            return []
        runs = [p for p in self.reports_root.iterdir() if p.is_dir() and (p / "summary.json").exists()]
        runs.sort(key=lambda p: p.stat().st_mtime, reverse=True)
        return runs

    def _latest_run(self) -> Path | None:
        runs = self._list_runs()
        return runs[0] if runs else None

    def _load_summary(self, run_dir: Path) -> dict:
        summary = run_dir / "summary.json"
        if not summary.exists():
            return {}
        try:
            return json.loads(summary.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            return {}

    def _run_payload(self, run_dir: Path) -> dict:
        data = self._load_summary(run_dir)
        artifacts = data.get("artifacts", {}) if isinstance(data, dict) else {}
        out = {
            "run": run_dir.name,
            "summary": data,
            "assets": {},
        }
        if isinstance(artifacts, dict):
            for k, v in artifacts.items():
                if not v:
                    continue
                if k == "release_keyframes_dir":
                    key_dir = run_dir / str(v)
                    imgs = []
                    if key_dir.exists() and key_dir.is_dir():
                        for p in sorted(key_dir.glob("*.jpg")):
                            imgs.append(f"/files/{urllib.parse.quote(run_dir.name)}/{urllib.parse.quote(str(Path(v) / p.name))}")
                    out["assets"]["release_keyframes"] = imgs
                else:
                    out["assets"][k] = f"/files/{urllib.parse.quote(run_dir.name)}/{urllib.parse.quote(str(v))}"
        return out

    def _state_payload(self) -> dict:
        with self.run_lock:
            state = dict(self.run_state)
        state["tunable_defaults"] = self._analysis_defaults()
        latest = self._latest_run()
        state["latest_run"] = latest.name if latest is not None else None
        return state

    def _launch_tuning_run(self, overrides: dict[str, float]) -> tuple[bool, str]:
        with self.run_lock:
            if self.run_state.get("status") == "running":
                return False, "analysis already running"
            self.run_state.update(
                {
                    "status": "running",
                    "started_at": self._now_iso(),
                    "finished_at": None,
                    "error": None,
                    "message": "running pipeline",
                    "requested_overrides": overrides,
                    "last_summary": None,
                }
            )

        def _job() -> None:
            try:
                cfg: AppConfig = load_config(self.config_path)
                for k, v in overrides.items():
                    setattr(cfg.analysis, k, v)
                summary = run_pipeline(cfg, dry_run=False, verbose=True)
                latest = self._latest_run()
                with self.run_lock:
                    self.run_state.update(
                        {
                            "status": "success",
                            "finished_at": self._now_iso(),
                            "message": "pipeline finished",
                            "error": None,
                            "latest_run": (latest.name if latest is not None else None),
                            "last_summary": summary,
                        }
                    )
            except Exception as exc:  # noqa: BLE001
                with self.run_lock:
                    self.run_state.update(
                        {
                            "status": "error",
                            "finished_at": self._now_iso(),
                            "message": "pipeline failed",
                            "error": repr(exc),
                        }
                    )

        t = threading.Thread(target=_job, daemon=True, name="archer-video-runner")
        t.start()
        return True, "started"

    def _render_home(self) -> str:
        rows = []
        for run in self._list_runs():
            data = self._load_summary(run)
            rows.append(
                "<tr>"
                f"<td><a href=\"/run/{html.escape(run.name)}\">{html.escape(run.name)}</a></td>"
                f"<td>{html.escape(str(data.get('input_video', '-')))}</td>"
                f"<td>{html.escape(str(data.get('shot_count', '-')))}</td>"
                f"<td>{html.escape(str(data.get('fps', '-')))}</td>"
                "</tr>"
            )

        table = "\n".join(rows) if rows else "<tr><td colspan='4'>No analysis run found.</td></tr>"
        latest_link = ""
        latest = self._latest_run()
        if latest is not None:
            latest_link = (
                f'<p><a href="/run/{html.escape(latest.name)}">Open Latest Report</a>'
                ' | <a href="/tune/latest">Tune & Re-run</a></p>'
            )

        return f"""<!doctype html>
<html lang=\"en\"><head>
<meta charset=\"utf-8\"/>
<meta name=\"viewport\" content=\"width=device-width,initial-scale=1\"/>
<title>Archer Video Service</title>
<style>
body{{font-family:Arial,sans-serif;background:#f5f8fb;margin:0;padding:24px;color:#13283a;}}
.card{{max-width:1200px;margin:0 auto;background:#fff;border:1px solid #dbe5ef;border-radius:14px;padding:18px;}}
h1{{margin:0 0 10px;}}
table{{width:100%;border-collapse:collapse;}}
th,td{{border-bottom:1px solid #e6eef6;padding:10px;text-align:left;font-size:14px;}}
th{{background:#eff6fc;}}
a{{color:#0b63a5;text-decoration:none;}}a:hover{{text-decoration:underline;}}
code{{background:#eef3f8;padding:3px 6px;border-radius:6px;}}
</style></head><body>
<div class=\"card\">
<h1>Archer Video Web Service</h1>
<p>Data root: <code>{html.escape(str(self.reports_root))}</code></p>
{latest_link}
<table>
<thead><tr><th>Run</th><th>Input Video</th><th>Shots</th><th>FPS</th></tr></thead>
<tbody>{table}</tbody>
</table>
</div></body></html>"""

    def _render_tune(self) -> str:
        defaults = self._analysis_defaults()
        latest = self._latest_run()
        latest_name = latest.name if latest is not None else ""

        def v(key: str) -> str:
            return str(defaults.get(key, ""))

        return f"""<!doctype html>
<html lang=\"en\"><head>
<meta charset=\"utf-8\"/>
<meta name=\"viewport\" content=\"width=device-width,initial-scale=1\"/>
<title>Archer Tune Runner</title>
<style>
body{{margin:0;padding:20px;background:#f4f8fb;color:#102739;font-family:Arial,sans-serif;}}
.wrap{{max-width:1180px;margin:0 auto;display:grid;grid-template-columns:minmax(320px,420px) 1fr;gap:14px;}}
.card{{background:#fff;border:1px solid #dbe5ef;border-radius:12px;padding:14px;box-shadow:0 3px 12px rgba(8,34,57,0.08);}}
h1{{margin:0 0 8px 0;font-size:24px;}}h3{{margin:8px 0 10px 0;}}
label{{display:block;font-size:13px;font-weight:600;margin:10px 0 6px;}}
input{{width:100%;box-sizing:border-box;border:1px solid #c8d8e8;border-radius:8px;padding:8px 10px;font-size:14px;}}
.hint{{font-size:12px;color:#4b6a83;}}
.desc{{font-size:12px;color:#35536b;line-height:1.45;margin-top:5px;}}
.row{{display:flex;gap:8px;align-items:center;margin-top:12px;}}
button{{border:0;background:#0f5d91;color:#fff;padding:9px 14px;border-radius:8px;font-size:14px;cursor:pointer;}}
button:disabled{{background:#95afc4;cursor:not-allowed;}}
.status{{font-size:13px;white-space:pre-wrap;background:#eef5fc;border:1px solid #d7e4f0;border-radius:8px;padding:10px;}}
a{{color:#0b63a5;text-decoration:none;}}a:hover{{text-decoration:underline;}}
video.preview{{width:100%;height:82vh;border:1px solid #d7e2ed;border-radius:10px;background:#000;object-fit:contain;}}
.video-note{{font-size:12px;color:#4b6a83;margin-top:8px;}}
@media (max-width:1000px){{.wrap{{grid-template-columns:1fr;}} video.preview{{height:70vh;}}}}
</style></head><body>
<div style=\"max-width:1180px;margin:0 auto 10px auto;\"><a href=\"/\">Back</a> | <a id=\"latestLink\" href=\"/run/latest\" target=\"_blank\">Open latest report</a></div>
<div class=\"wrap\">
<section class=\"card\">
<h1>Tune & Run</h1>
<div class=\"hint\">Adjust parameters, click run, then latest report/video updates automatically.</div>

<label for=\"pose_inference_fps\">pose_inference_fps [1, 30]</label>
<input id=\"pose_inference_fps\" type=\"number\" step=\"1\" min=\"1\" max=\"30\" value=\"{html.escape(v('pose_inference_fps'))}\"/>
<div class=\"desc\">识别帧率（每秒识别多少帧）。视频输出帧率不变；值越小越快，但阶段边界会更粗。</div>

<label for=\"bow_string_detect_fps\">bow_string_detect_fps [1, 30]</label>
<input id=\"bow_string_detect_fps\" type=\"number\" step=\"1\" min=\"1\" max=\"30\" value=\"{html.escape(v('bow_string_detect_fps'))}\"/>
<div class=\"desc\">弓/弦线段检测频率（每秒检测多少帧）。低于视频帧率时会用短时保持补齐，可明显提速。</div>

<label for=\"pose_smoothing_alpha\">pose_smoothing_alpha [0, 0.98]</label>
<input id=\"pose_smoothing_alpha\" type=\"number\" step=\"0.01\" min=\"0\" max=\"0.98\" value=\"{html.escape(v('pose_smoothing_alpha'))}\"/>
<div class=\"desc\">时间平滑强度。值越大越平滑、越稳，但也更容易出现“动作跟随慢/拖影感”。</div>

<label for=\"pose_smoothing_max_jump\">pose_smoothing_max_jump [0.01, 0.3]</label>
<input id=\"pose_smoothing_max_jump\" type=\"number\" step=\"0.005\" min=\"0.01\" max=\"0.3\" value=\"{html.escape(v('pose_smoothing_max_jump'))}\"/>
<div class=\"desc\">单帧最大位移限制（归一化坐标）。值越小越抑制突跳；值越大越灵敏但更容易抖动。</div>

<label for=\"pose_freeze_visibility_threshold\">pose_freeze_visibility_threshold [0, 0.9]</label>
<input id=\"pose_freeze_visibility_threshold\" type=\"number\" step=\"0.01\" min=\"0\" max=\"0.9\" value=\"{html.escape(v('pose_freeze_visibility_threshold'))}\"/>
<div class=\"desc\">置信度冻结阈值。当前帧人体可见度低于该值时，骨架冻结到上一帧。调低可减少冻结。</div>

<label for=\"pose_freeze_min_keypoint_ratio\">pose_freeze_min_keypoint_ratio [0, 1]</label>
<input id=\"pose_freeze_min_keypoint_ratio\" type=\"number\" step=\"0.01\" min=\"0\" max=\"1\" value=\"{html.escape(v('pose_freeze_min_keypoint_ratio'))}\"/>
<div class=\"desc\">关键点有效比例阈值。有效点比例过低时触发冻结。调低可让更多低质量帧参与跟踪。</div>

<label for=\"pose_plausibility_jump_factor\">pose_plausibility_jump_factor [1.01, 5]</label>
<input id=\"pose_plausibility_jump_factor\" type=\"number\" step=\"0.05\" min=\"1.01\" max=\"5\" value=\"{html.escape(v('pose_plausibility_jump_factor'))}\"/>
<div class=\"desc\">动作合理性跳变因子。值越大越宽松（少冻结），值越小越严格（更容易冻结防突变）。</div>

<div class=\"row\">
<button id=\"runBtn\">Run Analysis</button>
<button id=\"refreshBtn\" type=\"button\">Refresh Status</button>
</div>
<div class=\"row hint\">Current latest run: <code id=\"latestRun\">{html.escape(latest_name)}</code></div>
<pre class=\"status\" id=\"statusBox\">status: idle</pre>
</section>

<section class=\"card\">
<h3>Latest Annotated Video</h3>
<video id=\"latestVideo\" class=\"preview\" controls preload=\"metadata\" playsinline></video>
<div class=\"video-note\" id=\"videoNote\">Loading latest video...</div>
</section>
</div>
<script>
const fields = [
  "pose_inference_fps",
  "bow_string_detect_fps",
  "pose_smoothing_alpha",
  "pose_smoothing_max_jump",
  "pose_freeze_visibility_threshold",
  "pose_freeze_min_keypoint_ratio",
  "pose_plausibility_jump_factor",
];
const runBtn = document.getElementById("runBtn");
const refreshBtn = document.getElementById("refreshBtn");
const statusBox = document.getElementById("statusBox");
const latestRunEl = document.getElementById("latestRun");
const latestLink = document.getElementById("latestLink");
const latestVideo = document.getElementById("latestVideo");
const videoNote = document.getElementById("videoNote");
let lastSeenRun = "";
let pollTimer = null;

function readPayload() {{
  const analysis = {{}};
  for (const k of fields) {{
    const v = Number(document.getElementById(k).value);
    analysis[k] = v;
  }}
  return {{ analysis }};
}}

function applyStatus(s) {{
  const status = s.status || "idle";
  const msg = s.message || "";
  const err = s.error || "";
  const started = s.started_at || "-";
  const finished = s.finished_at || "-";
  const run = s.latest_run || "";
  lastSeenRun = run;
  latestRunEl.textContent = run;
  latestLink.href = "/run/latest";
  const lines = [
    "status: " + status,
    "started_at: " + started,
    "finished_at: " + finished,
    "message: " + msg,
  ];
  if (err) lines.push("error: " + err);
  statusBox.textContent = lines.join("\\n");
  runBtn.disabled = status === "running";
  if (status === "success") {{
    refreshLatestVideo();
  }}
}}

async function refreshLatestVideo() {{
  try {{
    const res = await fetch("/api/run/latest");
    const data = await res.json();
    const src = data && data.assets ? data.assets.annotated_video : "";
    if (!src) {{
      latestVideo.removeAttribute("src");
      latestVideo.load();
      videoNote.textContent = "No annotated video in latest run.";
      return;
    }}
    const runName = data.run || "";
    if (runName) {{
      latestRunEl.textContent = runName;
    }}
    const withTs = src + (src.includes("?") ? "&" : "?") + "ts=" + Date.now();
    latestVideo.src = withTs;
    latestVideo.load();
    videoNote.textContent = "Latest run video loaded. If browser blocks autoplay, press play.";
  }} catch (e) {{
    videoNote.textContent = "Failed to load latest video.";
  }}
}}

async function fetchStatus() {{
  try {{
    const res = await fetch("/api/tune/status");
    const data = await res.json();
    applyStatus(data);
  }} catch (e) {{
    statusBox.textContent = "status: error\\nmessage: failed to load status";
  }}
}}

async function startRun() {{
  runBtn.disabled = true;
  statusBox.textContent = "status: running\\nmessage: submitted";
  try {{
    const res = await fetch("/api/tune/run", {{
      method: "POST",
      headers: {{ "Content-Type": "application/json" }},
      body: JSON.stringify(readPayload()),
    }});
    const data = await res.json();
    if (!res.ok) {{
      statusBox.textContent = "status: error\\nmessage: " + (data.error || "request failed");
      runBtn.disabled = false;
      return;
    }}
    applyStatus(data);
    if (pollTimer) clearInterval(pollTimer);
    pollTimer = setInterval(fetchStatus, 2500);
  }} catch (e) {{
    statusBox.textContent = "status: error\\nmessage: failed to submit run";
    runBtn.disabled = false;
  }}
}}

runBtn.addEventListener("click", startRun);
refreshBtn.addEventListener("click", fetchStatus);
fetchStatus();
refreshLatestVideo();
</script>
</body></html>"""

    def _render_run(self, run_dir: Path) -> str:
        payload = self._run_payload(run_dir)
        data = payload.get("summary", {})
        assets = payload.get("assets", {})

        rows = []
        for shot in data.get("shots", []):
            seg = shot.get("segment", {})
            phases = shot.get("phases", {})
            sid = seg.get("shot_id", "")
            score_map = data.get("per_shot_score", {})
            score = score_map.get(str(sid), score_map.get(sid, ""))
            rows.append(
                "<tr>"
                f"<td>{html.escape(str(sid))}</td>"
                f"<td>{html.escape(str(seg.get('start', '')))}</td>"
                f"<td>{html.escape(str(seg.get('end', '')))}</td>"
                f"<td>{html.escape(str(seg.get('release', '')))}</td>"
                f"<td>{html.escape(str(score))}</td>"
                f"<td>{html.escape(str(phases.get('draw', '')))}</td>"
                f"<td>{html.escape(str(phases.get('anchor', '')))}</td>"
                "</tr>"
            )

        keyframes = assets.get("release_keyframes", [])
        keyframe_html = "".join(
            f'<a href="{html.escape(u)}" target="_blank"><img src="{html.escape(u)}" loading="lazy"/></a>' for u in keyframes
        )

        def img_card(title: str, key: str) -> str:
            u = assets.get(key)
            if not u:
                return ""
            return (
                '<section class="card">'
                f"<h3>{html.escape(title)}</h3>"
                f"<img src=\"{html.escape(u)}\" loading=\"lazy\"/>"
                "</section>"
            )

        video_tag = ""
        if assets.get("annotated_video"):
            video_src = html.escape(assets["annotated_video"])
            video_tag = (
                "<video controls preload=\"metadata\" playsinline>"
                f"<source src=\"{video_src}\" type=\"video/mp4\"/>"
                "Browser does not support this video. "
                f"<a href=\"{video_src}\" target=\"_blank\">Download video</a>"
                "</video>"
            )

        stage_match_pill = "-"
        stage_eval_card = ""
        stage_eval = data.get("manual_stage_regression", {})
        if isinstance(stage_eval, dict) and stage_eval.get("enabled"):
            match_rate = float(stage_eval.get("match_rate", 0.0))
            stage_match_pill = f"{100.0 * match_rate:.1f}%"
            eval_rows = []
            for item in stage_eval.get("items", []):
                if not isinstance(item, dict):
                    continue
                eval_rows.append(
                    "<tr>"
                    f"<td>{html.escape(str(item.get('id', '')))}</td>"
                    f"<td>{html.escape(str(item.get('stage_target', '')))}</td>"
                    f"<td>{html.escape(str(item.get('start_frame', '')))}-{html.escape(str(item.get('end_frame', '')))}</td>"
                    f"<td>{html.escape(str(item.get('stage_dominant', '')))}</td>"
                    f"<td>{html.escape(str(round(100.0 * float(item.get('stage_match_ratio', 0.0)), 1)))}%</td>"
                    f"<td>{'Y' if bool(item.get('matched', False)) else 'N'}</td>"
                    "</tr>"
                )
            stage_eval_card = (
                "<section class=\"card table-wrap\" style=\"margin-top:14px\">"
                "<h3>Manual Stage Regression</h3>"
                "<table><thead><tr><th>ID</th><th>Target</th><th>Window</th><th>Pred Dominant</th><th>Match</th><th>Pass</th></tr></thead>"
                f"<tbody>{''.join(eval_rows)}</tbody></table>"
                "</section>"
            )

        hotspot_card = ""
        hotspots = data.get("performance_hotspots", [])
        if isinstance(hotspots, list) and hotspots:
            hotspot_rows = []
            for item in hotspots:
                if not isinstance(item, dict):
                    continue
                hotspot_rows.append(
                    "<tr>"
                    f"<td>{html.escape(str(item.get('module', '')))}</td>"
                    f"<td>{html.escape(str(round(float(item.get('seconds', 0.0)), 2)))}s</td>"
                    f"<td>{html.escape(str(round(100.0 * float(item.get('share', 0.0)), 1)))}%</td>"
                    "</tr>"
                )
            hotspot_card = (
                "<section class=\"card table-wrap\" style=\"margin-top:14px\">"
                "<h3>Performance Hotspots</h3>"
                "<table><thead><tr><th>Module</th><th>Time</th><th>Share</th></tr></thead>"
                f"<tbody>{''.join(hotspot_rows)}</tbody></table>"
                "</section>"
            )

        return f"""<!doctype html>
<html lang=\"en\"><head>
<meta charset=\"utf-8\"/>
<meta name=\"viewport\" content=\"width=device-width,initial-scale=1\"/>
<title>Archer Report {html.escape(run_dir.name)}</title>
<style>
body{{margin:0;padding:24px;background:#f4f8fb;color:#102739;font-family:Arial,sans-serif;}}
.wrap{{max-width:1220px;margin:0 auto;}}
.hero{{background:linear-gradient(120deg,#0f5d91,#0b3b5e,#de6e2b);color:#fff;border-radius:16px;padding:18px 20px;}}
.grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(320px,1fr));gap:12px;margin-top:14px;}}
.card{{background:#fff;border:1px solid #dbe5ef;border-radius:12px;padding:12px;box-shadow:0 3px 12px rgba(8,34,57,0.08);}}
video{{width:100%;height:min(78vh,860px);background:#000;object-fit:contain;border-radius:10px;border:1px solid #d7e2ed;}}
img{{width:100%;border-radius:10px;border:1px solid #d7e2ed;}}
.gallery{{display:grid;grid-template-columns:repeat(auto-fill,minmax(180px,1fr));gap:10px;}}
a{{color:#0b63a5;text-decoration:none;}}a:hover{{text-decoration:underline;}}
table{{width:100%;border-collapse:collapse;min-width:760px;}}th,td{{padding:8px;border-bottom:1px solid #e5edf6;font-size:13px;text-align:left;}}
th{{background:#edf5fc;}}
.table-wrap{{overflow:auto;}}
.pills span{{display:inline-block;background:#e8f2fa;border:1px solid #cfe0ef;border-radius:999px;padding:6px 10px;margin:4px 6px 0 0;font-size:12px;}}
</style></head><body><div class=\"wrap\">
<p><a href="/">Back to runs</a> | <a href="/tune/latest">Tune & Re-run</a></p>
<section class=\"hero\">
<h1>Archer Analysis Report</h1>
<p>Run: {html.escape(run_dir.name)} | Video: {html.escape(str(data.get('input_video', '-')))}</p>
<div class=\"pills\">
<span>FPS: {html.escape(str(data.get('fps', '-')))}</span>
<span>Frames: {html.escape(str(data.get('total_frames', '-')))}</span>
<span>Shots: {html.escape(str(data.get('shot_count', '-')))}</span>
<span>Draw hand: {html.escape(str(data.get('draw_hand', '-')))}</span>
<span>Pose conf mean: {html.escape(str(round(float(data.get('pose_confidence_mean', 0.0)), 3) if data.get('pose_confidence_mean') is not None else '-'))}</span>
<span>Freeze ratio: {html.escape(str(round(100.0 * float(data.get('freeze_ratio', 0.0)), 2)))}%</span>
<span>Freeze longest: {html.escape(str(data.get('freeze_longest_streak', '-')))} frames</span>
<span>Manual stage match: {html.escape(stage_match_pill)}</span>
</div>
</section>
<section class=\"card\" style=\"margin-top:14px\">
<h3>Annotated Video</h3>
{video_tag or '<p>No annotated video.</p>'}
</section>
<div class=\"grid\">
{img_card('Phase Timeline', 'phase_timeline')}
{img_card('Trajectory Overlay', 'shot_overlay')}
{img_card('Joint Diff Heatmap', 'joint_diff_heatmap')}
{img_card('Shot Scores', 'shot_scores')}
{img_card('Release Score Curve', 'release_score_curve')}
{img_card('Pose Stability Curve', 'pose_stability_curve')}
</div>
<section class=\"card\" style=\"margin-top:14px\">
<h3>Release Keyframes</h3>
<div class=\"gallery\">{keyframe_html or '<p>No keyframes.</p>'}</div>
</section>
<section class=\"card table-wrap\" style=\"margin-top:14px\">
<h3>Shot Breakdown</h3>
<table><thead><tr><th>Shot</th><th>Start</th><th>End</th><th>Release</th><th>Score</th><th>Draw</th><th>Anchor</th></tr></thead>
<tbody>{''.join(rows)}</tbody></table>
</section>
{stage_eval_card}
{hotspot_card}
</div></body></html>"""

    def _serve_file(self, file_path: Path, head_only: bool = False) -> None:
        size = file_path.stat().st_size
        ctype, _ = mimetypes.guess_type(str(file_path))
        content_type = ctype or "application/octet-stream"

        start = 0
        end = size - 1
        status = HTTPStatus.OK
        extra_headers = {"Accept-Ranges": "bytes"}

        range_header = self.headers.get("Range", "")
        if range_header:
            m = re.match(r"bytes=(\d*)-(\d*)", range_header.strip())
            if m:
                a, b = m.group(1), m.group(2)
                if a:
                    start = int(a)
                if b:
                    end = int(b)
                else:
                    end = size - 1
                if start < 0:
                    start = 0
                if end >= size:
                    end = size - 1
                if start <= end:
                    status = HTTPStatus.PARTIAL_CONTENT
                    extra_headers["Content-Range"] = f"bytes {start}-{end}/{size}"
                else:
                    self.send_response(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE)
                    self.send_header("Content-Range", f"bytes */{size}")
                    self.end_headers()
                    return

        length = end - start + 1
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(length))
        for k, v in extra_headers.items():
            self.send_header(k, v)
        self.end_headers()

        if head_only:
            return

        try:
            with file_path.open("rb") as f:
                f.seek(start)
                remaining = length
                chunk = 1024 * 1024
                while remaining > 0:
                    data = f.read(min(chunk, remaining))
                    if not data:
                        break
                    self._write_safely(data)
                    remaining -= len(data)
        except (BrokenPipeError, ConnectionResetError):
            return

    def _handle_request(self, head_only: bool) -> None:
        parsed = urllib.parse.urlparse(self.path)
        path = urllib.parse.unquote(parsed.path)

        if path in {"", "/"}:
            self._send_text(HTTPStatus.OK, self._render_home())
            return

        if path == "/tune/latest":
            self._send_text(HTTPStatus.OK, self._render_tune())
            return

        if path.startswith("/reports/"):
            # Compatibility for old route shape.
            rest = path[len("/reports/") :].lstrip("/")
            if not rest:
                self.send_response(HTTPStatus.FOUND)
                self.send_header("Location", "/")
                self.end_headers()
                return
            parts = rest.split("/", 1)
            run = parts[0]
            tail = parts[1] if len(parts) > 1 else ""
            if tail:
                tail_safe = "/".join(urllib.parse.quote(seg) for seg in tail.split("/"))
                target = f"/files/{urllib.parse.quote(run)}/{tail_safe}"
            else:
                target = f"/run/{urllib.parse.quote(run)}"
            self.send_response(HTTPStatus.FOUND)
            self.send_header("Location", target)
            self.end_headers()
            return

        if path == "/api/runs":
            data = []
            for r in self._list_runs():
                s = self._load_summary(r)
                data.append(
                    {
                        "run": r.name,
                        "input_video": s.get("input_video"),
                        "shot_count": s.get("shot_count"),
                        "fps": s.get("fps"),
                    }
                )
            self._send_json(HTTPStatus.OK, {"runs": data})
            return

        if path == "/api/tune/status":
            self._send_json(HTTPStatus.OK, self._state_payload())
            return

        if path == "/api/run/latest":
            latest = self._latest_run()
            if latest is None:
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "no runs"})
                return
            self._send_json(HTTPStatus.OK, self._run_payload(latest))
            return

        if path.startswith("/api/run/"):
            run = posixpath.normpath(path[len("/api/run/") :]).lstrip("/")
            run_dir = self._safe_join(run)
            if run_dir is None or not run_dir.exists() or not run_dir.is_dir():
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "run not found"})
                return
            self._send_json(HTTPStatus.OK, self._run_payload(run_dir))
            return

        if path == "/run/latest":
            latest = self._latest_run()
            if latest is None:
                self._error(HTTPStatus.NOT_FOUND, "No run found")
                return
            self._send_text(HTTPStatus.OK, self._render_run(latest))
            return

        if path.startswith("/run/"):
            run = posixpath.normpath(path[len("/run/") :]).lstrip("/")
            run_dir = self._safe_join(run)
            if run_dir is None or not run_dir.exists() or not run_dir.is_dir():
                self._error(HTTPStatus.NOT_FOUND, "Run not found")
                return
            self._send_text(HTTPStatus.OK, self._render_run(run_dir))
            return

        if path.startswith("/files/"):
            rest = posixpath.normpath(path[len("/files/") :]).lstrip("/")
            if not rest or "/" not in rest:
                self._error(HTTPStatus.BAD_REQUEST, "Invalid file path")
                return
            parts = rest.split("/")
            run = parts[0]
            rel = Path(*parts[1:])
            file_path = self._safe_join(run, str(rel))
            if file_path is None or not file_path.exists() or not file_path.is_file():
                self._error(HTTPStatus.NOT_FOUND, "File not found")
                return
            self._serve_file(file_path, head_only=head_only)
            return

        self._error(HTTPStatus.NOT_FOUND, "Not found")

    def _handle_post(self) -> None:
        parsed = urllib.parse.urlparse(self.path)
        path = urllib.parse.unquote(parsed.path)

        if path == "/api/tune/run":
            payload = self._read_json_body()
            if payload is None:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "invalid json body"})
                return

            overrides, errors = self._parse_tuning_overrides(payload)
            if errors:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "; ".join(errors)})
                return

            ok, msg = self._launch_tuning_run(overrides)
            if not ok:
                self._send_json(HTTPStatus.CONFLICT, {"error": msg, **self._state_payload()})
                return
            self._send_json(HTTPStatus.ACCEPTED, {"message": msg, **self._state_payload()})
            return

        self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})

    def do_GET(self) -> None:  # noqa: N802
        self._handle_request(head_only=False)

    def do_HEAD(self) -> None:  # noqa: N802
        self._handle_request(head_only=True)

    def do_POST(self) -> None:  # noqa: N802
        self._handle_post()


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Serve archer-video reports as a local web service")
    p.add_argument("--root", default="outputs", help="Report root directory")
    p.add_argument("--config", default="cli-configs/default.yaml", help="Base YAML config used for web-triggered runs")
    p.add_argument("--host", default="127.0.0.1", help="Bind host")
    p.add_argument("--port", type=int, default=8765, help="Bind port")
    p.add_argument("--open", action="store_true", help="Open browser automatically")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    root = Path(args.root)
    root.mkdir(parents=True, exist_ok=True)
    config_path = Path(args.config)
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with ThreadingHTTPServer((args.host, args.port), ReportHandler) as httpd:
        httpd.reports_root = root  # type: ignore[attr-defined]
        httpd.config_path = config_path  # type: ignore[attr-defined]
        httpd.run_lock = threading.Lock()  # type: ignore[attr-defined]
        httpd.run_state = {  # type: ignore[attr-defined]
            "status": "idle",
            "started_at": None,
            "finished_at": None,
            "message": "idle",
            "error": None,
            "requested_overrides": {},
            "last_summary": None,
            "latest_run": None,
        }
        url = f"http://{args.host}:{args.port}/"
        print(f"[archer-video-web] Serving {root} at {url} (config: {config_path})")

        if args.open:
            threading.Timer(0.4, lambda: webbrowser.open(url)).start()

        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            print("\n[archer-video-web] Stopped")
            return 0
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
