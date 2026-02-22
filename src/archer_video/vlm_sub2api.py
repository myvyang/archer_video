from __future__ import annotations

import base64
import json
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib import error, request

import numpy as np


@dataclass
class RelayConfig:
    base_url: str
    model: str
    api_key: str


def _strip_quotes(v: str) -> str:
    v = v.strip()
    if len(v) >= 2 and v[0] == '"' and v[-1] == '"':
        return v[1:-1]
    return v


def load_codex_relay_config(model_override: str | None = None) -> RelayConfig:
    cfg_path = Path.home() / ".codex" / "config.toml"
    auth_path = Path.home() / ".codex" / "auth.json"

    if not cfg_path.exists():
        raise FileNotFoundError(f"Missing Codex config: {cfg_path}")
    if not auth_path.exists():
        raise FileNotFoundError(f"Missing Codex auth: {auth_path}")

    top: dict[str, str] = {}
    providers: dict[str, dict[str, str]] = {}
    section = ""

    for raw in cfg_path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("[") and line.endswith("]"):
            section = line[1:-1].strip()
            continue
        if "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = _strip_quotes(value)

        if not section:
            top[key] = value
        elif section.startswith("model_providers."):
            name = section.split(".", 1)[1]
            providers.setdefault(name, {})[key] = value

    provider_name = top.get("model_provider", "")
    model = model_override or top.get("model", "gpt-5.3-codex")
    base_url = providers.get(provider_name, {}).get("base_url", "").rstrip("/")

    if not base_url:
        raise ValueError("No base_url found in ~/.codex/config.toml for current model_provider")

    key = str(json.loads(auth_path.read_text(encoding="utf-8")).get("OPENAI_API_KEY", "")).strip()
    if not key:
        raise ValueError("OPENAI_API_KEY missing in ~/.codex/auth.json")

    return RelayConfig(base_url=base_url, model=model, api_key=key)


def _responses_url(base_url: str) -> str:
    if base_url.endswith("/v1"):
        return base_url + "/responses"
    return base_url + "/v1/responses"


def _post_json(
    url: str,
    headers: dict[str, str],
    payload: dict[str, Any],
    timeout_sec: float,
    attempts: int = 3,
) -> tuple[int, dict[str, str], str]:
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    last_err = ""
    for i in range(max(1, attempts)):
        req = request.Request(url, data=data, method="POST")
        for k, v in headers.items():
            req.add_header(k, v)
        try:
            with request.urlopen(req, timeout=timeout_sec) as resp:
                return int(resp.status), dict(resp.headers.items()), resp.read().decode("utf-8", errors="replace")
        except error.HTTPError as e:
            body = e.read().decode("utf-8", errors="replace") if hasattr(e, "read") else str(e)
            # Retry on transient server errors.
            if 500 <= int(e.code) < 600 and i + 1 < attempts:
                time.sleep(0.6 * (i + 1))
                continue
            return int(e.code), dict(e.headers.items()) if e.headers else {}, body
        except Exception as exc:  # noqa: BLE001
            last_err = repr(exc)
            if i + 1 < attempts:
                time.sleep(0.6 * (i + 1))
                continue
    return 0, {}, last_err


def _extract_output_text(js: dict[str, Any]) -> str:
    out = js.get("output_text")
    if isinstance(out, str) and out.strip():
        return out.strip()

    output = js.get("output")
    if isinstance(output, list):
        chunks: list[str] = []
        for it in output:
            if not isinstance(it, dict):
                continue
            content = it.get("content")
            if not isinstance(content, list):
                continue
            for part in content:
                if isinstance(part, dict) and isinstance(part.get("text"), str):
                    chunks.append(part["text"])
        return "\n".join(chunks).strip()
    return ""


def _extract_json_obj(text: str) -> dict[str, Any] | None:
    text = text.strip()
    if not text:
        return None
    try:
        obj = json.loads(text)
        if isinstance(obj, dict):
            return obj
    except Exception:
        pass

    m = re.search(r"\{[\s\S]*\}", text)
    if not m:
        return None
    candidate = m.group(0)
    try:
        obj = json.loads(candidate)
        if isinstance(obj, dict):
            return obj
    except Exception:
        return None
    return None


def _frame_to_data_url(frame_bgr: np.ndarray) -> str:
    import cv2

    h, w = frame_bgr.shape[:2]
    max_dim = 768
    if max(h, w) > max_dim:
        scale = max_dim / float(max(h, w))
        frame_bgr = cv2.resize(frame_bgr, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)

    ok, buf = cv2.imencode(".jpg", frame_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 72])
    if not ok:
        raise RuntimeError("Failed to encode frame to JPEG")
    b64 = base64.b64encode(buf.tobytes()).decode("ascii")
    return "data:image/jpeg;base64," + b64


def _read_frame_at(video_path: str, frame_idx: int) -> np.ndarray | None:
    import cv2

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return None
    cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, int(frame_idx)))
    ok, frame = cap.read()
    cap.release()
    return frame if ok else None


def _dedupe_sorted(values: list[int], min_gap: int) -> list[int]:
    if not values:
        return []
    out = [int(values[0])]
    for v in values[1:]:
        iv = int(v)
        if iv - out[-1] >= min_gap:
            out.append(iv)
    return out


def validate_release_candidates_with_vlm(
    video_path: str,
    release_frames: list[int],
    fps: float,
    min_release_gap_sec: float,
    timeout_sec: float,
    confidence_threshold: float,
    model_override: str | None = None,
    max_candidates: int = 30,
) -> tuple[list[int], list[dict[str, Any]]]:
    if not release_frames:
        return [], []

    relay = load_codex_relay_config(model_override=model_override)
    url = _responses_url(relay.base_url)
    headers = {
        "Authorization": f"Bearer {relay.api_key}",
        "Content-Type": "application/json",
        "originator": "codex-cli",
        "version": "1.0.0",
        "User-Agent": "codex-cli/1.0",
    }

    delta = max(1, int(0.18 * fps))
    candidates = [int(x) for x in release_frames[: max(1, max_candidates)]]

    kept: list[int] = []
    details: list[dict[str, Any]] = []

    for rf in candidates:
        frame_prev = _read_frame_at(video_path, rf - delta)
        frame_mid = _read_frame_at(video_path, rf)
        frame_next = _read_frame_at(video_path, rf + delta)
        if frame_prev is None or frame_mid is None or frame_next is None:
            details.append({"frame": rf, "status": "frame_read_failed"})
            continue

        content = [
            {
                "type": "input_text",
                "text": (
                    "You receive 3 sequential archery frames: pre/mid/post. "
                    "Determine whether the middle frame is release moment. "
                    "Return strict JSON only: "
                    '{"label":"release|not_release","confidence":0-1,"offset":-3..3,"reason":"short"}'
                ),
            },
            {"type": "input_text", "text": "pre"},
            {"type": "input_image", "image_url": _frame_to_data_url(frame_prev)},
            {"type": "input_text", "text": "mid"},
            {"type": "input_image", "image_url": _frame_to_data_url(frame_mid)},
            {"type": "input_text", "text": "post"},
            {"type": "input_image", "image_url": _frame_to_data_url(frame_next)},
        ]

        payload = {
            "model": relay.model,
            "input": [{"role": "user", "content": content}],
            "reasoning": {"effort": "low"},
            "text": {"verbosity": "low"},
            "max_output_tokens": 180,
        }

        status, resp_headers, body = _post_json(url, headers, payload, timeout_sec=timeout_sec)
        ct = resp_headers.get("content-type", "")
        info: dict[str, Any] = {
            "frame": rf,
            "status": status,
            "content_type": ct,
        }

        if status != 200:
            info["error_preview"] = body[:200]
            details.append(info)
            continue

        try:
            js = json.loads(body)
        except Exception:
            info["error_preview"] = body[:200]
            details.append(info)
            continue

        output_text = _extract_output_text(js)
        parsed = _extract_json_obj(output_text)

        if not parsed:
            info["output_text"] = output_text[:260]
            info["parse_failed"] = True
            details.append(info)
            continue

        label = str(parsed.get("label", "")).strip().lower()
        confidence = float(parsed.get("confidence", 0.0))
        offset = int(parsed.get("offset", 0))
        offset = max(-3, min(3, offset))

        info.update(
            {
                "label": label,
                "confidence": confidence,
                "offset": offset,
                "reason": str(parsed.get("reason", "")),
            }
        )

        if label == "release" and confidence >= confidence_threshold:
            kept.append(max(0, rf + offset))
            info["accepted"] = True
        else:
            info["accepted"] = False

        details.append(info)

    min_gap = max(1, int(min_release_gap_sec * fps))
    kept_sorted = _dedupe_sorted(sorted(kept), min_gap=min_gap)
    return kept_sorted, details
