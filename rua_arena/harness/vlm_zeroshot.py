"""Pure VLM Direct-Action Zero-Shot Baseline for RoboRSI-Gen v4.0+.

STRICTLY ZERO HARNESS / ZERO CODEX / ZERO BASH / ZERO PYTHON / ZERO MCP / ZERO SEARCH:
  - Calls gpt-6.2-sol directly via the ChatGPT/Codex OAuth Responses HTTPS endpoint
    (`https://chatgpt.com/backend-api/codex/responses`, reasoning_effort="medium", NO fast tier, NO tools).
  - Observes ONLY: live RGB images + task instruction + current robot EEF state + live /camera_info.
  - Outputs ONLY: structured JSON EEF control action(s) (`move`, `gripper`, `compliance`, `park`, `finish`).
  - Strictly hidden test-time evaluator (`allow_evaluate=False`; host calls `/check` ONCE with `host_secret`
    after the episode terminates).
"""
from __future__ import annotations

import base64
import hashlib
import io
import json
import os
import re
import time
import urllib.request
import urllib.error
from pathlib import Path
from typing import Any

try:
    from PIL import Image  # optional; falls back to native PNG base64 if unavailable
except ImportError:
    Image = None  # type: ignore[assignment]

from codex_seal import find_auth_json

CODEX_RESPONSES_URL = os.environ.get(
    "RG_VLM_RESPONSES_URL", "https://chatgpt.com/backend-api/codex/responses"
)

SYSTEM_INSTRUCTIONS = """\
You are a direct Vision-Language-Action (VLA) robot controller operating a physical robot arm in Isaac Sim.
You have NO shell, NO Python interpreter, NO web search, and NO external tools.
On every turn you receive:
  1. The task instruction and live robot end-effector (EEF) state (world coordinates in meters, degrees, gripper width).
  2. Live camera calibration (`camera_info`: intrinsics `fx,fy,cx,cy` and 4x4 `cam_to_world` extrinsics in USD/OpenGL convention: +X right, +Y up, -Z forward, so ray_cam = [(u-cx)/fx, -(v-cy)/fy, -1], ray_world = R @ ray_cam).
  3. Current live RGB images from the robot cameras (front + wrist / overhead).

Your job is to output ONLY a single valid JSON object specifying the next 1 to 3 atomic EEF control actions, OR finish.
Allowed action objects inside `"actions"`:
  - {"type": "move", "arm": "<arm>", "pos": [x, y, z], "yaw": <deg>, "pitch": <deg>, "roll": <deg>}
    (roll, pitch, yaw are optional; yaw defaults to 0 deg, top-down grasp uses roll=0, pitch=0; x/y/z in meters, table surface is z=0.0)
  - {"type": "gripper", "arm": "<arm>", "state": "open" | "close"}
  - {"type": "compliance", "arm": "<arm>", "value": <0.1..1.0>}
  - {"type": "park", "arm": "<arm>"}
  - {"type": "finish"}

Rules:
  - Output ONLY raw JSON (no markdown fences if possible, or a single ```json block):
    {"thought": "<brief 1-2 sentence spatial reasoning>", "actions": [ ... ]}
  - Use the live RGB images, EEF coordinates, and camera intrinsics/extrinsics to estimate 3D world positions accurately.
  - To pick an object: move above it (z~0.20), open gripper, move down to object height (z~0.015..0.05), close gripper, lift up (z~0.22).
  - To place an object: move above target (z~0.22), move down to placement height, open gripper, lift up (z~0.22).
  - Keep chunks short (1-3 actions per turn) so you get visual closed-loop feedback after grasping/placing.
  - Output {"type": "finish"} as soon as you visually confirm the task is complete.
"""


def _load_oauth() -> tuple[str, str]:
    auth_path = find_auth_json()
    data = json.loads(auth_path.read_text(encoding="utf-8"))
    tokens = data.get("tokens") or {}
    access_token = tokens.get("access_token")
    account_id = tokens.get("account_id")
    if not access_token or not account_id:
        raise RuntimeError(f"Missing Codex OAuth tokens in {auth_path}")
    return str(access_token), str(account_id)


def _img_to_data_url(img_path: Path, max_side: int = 512, quality: int = 85) -> str:
    if Image is not None:
        with Image.open(img_path) as im:
            im = im.convert("RGB")
            if max(im.size) > max_side:
                im.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
            buf = io.BytesIO()
            im.save(buf, format="JPEG", quality=quality)
        return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")
    raw = img_path.read_bytes()
    mime = "image/jpeg" if raw[:2] == b"\xff\xd8" else "image/png"
    return f"data:{mime};base64," + base64.b64encode(raw).decode("ascii")


def _compact_cam_info(cam_info: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for cname, info in (cam_info or {}).items():
        if not isinstance(info, dict):
            continue
        rec: dict[str, Any] = {}
        for k in ("width", "height", "fx", "fy", "cx", "cy", "K", "cam_to_world", "T_cam_world", "pos", "quat"):
            if k in info:
                v = info[k]
                if isinstance(v, list):
                    rec[k] = [[round(float(x), 4) for x in r] if isinstance(r, list) else round(float(r), 4) for r in v]
                elif isinstance(v, (int, float)):
                    rec[k] = round(float(v), 4)
        out[cname] = rec
    return out


def _call_vlm_responses(
    input_items: list[dict[str, Any]],
    *,
    model: str = "gpt-6.2-sol",
    reasoning_effort: str = "medium",
    timeout_s: float = 320.0,
    bridge_url: str | None = None,
    bridge_token: str | None = None,
) -> tuple[str, dict[str, int]]:
    if bridge_url and bridge_token:
        access_token, account_id = bridge_token, "agy_local_bridge"
        target_url = bridge_url
    else:
        access_token, account_id = _load_oauth()
        target_url = CODEX_RESPONSES_URL
    body: dict[str, Any] = {
        "model": model,
        "store": False,
        "stream": True,
        "instructions": SYSTEM_INSTRUCTIONS,
        "input": input_items,
        "tools": [],
        "text": {"verbosity": "low"},
        "reasoning": {"effort": reasoning_effort},
        "prompt_cache_key": hashlib.sha256(
            f"vlm_zeroshot:{model}:{len(input_items)}".encode("utf-8")
        ).hexdigest(),
    }
    headers = {
        "Authorization": f"Bearer {access_token}",
        "chatgpt-account-id": account_id,
        "OpenAI-Beta": "responses=experimental",
        "originator": "roborsigen_zeroshot",
        "User-Agent": "roborsigen-zeroshot (python)",
        "accept": "text/event-stream",
        "content-type": "application/json",
    }
    raw_body = json.dumps(body).encode("utf-8")
    last_err: Exception | None = None
    _backoffs = (3.0, 6.0, 12.0, 24.0, 45.0)
    _opener = urllib.request.build_opener(urllib.request.ProxyHandler({})) if bridge_url else None
    for attempt in range(6):
        text_parts: list[str] = []
        usage: dict[str, int] = {}
        saw_completed = False
        try:
            req = urllib.request.Request(target_url, data=raw_body, headers=headers, method="POST")
            _cm = _opener.open(req, timeout=timeout_s) if _opener is not None else urllib.request.urlopen(req, timeout=timeout_s)
            with _cm as resp:
                buf: list[str] = []
                for raw_line in resp:
                    line = raw_line.decode("utf-8", errors="replace").rstrip("\r\n")
                    if line == "":
                        if not buf:
                            continue
                        data_lines = [l[5:].strip() for l in buf if l.startswith("data:")]
                        buf = []
                        if not data_lines:
                            continue
                        payload = "\n".join(data_lines).strip()
                        if not payload or payload == "[DONE]":
                            continue
                        try:
                            ev = json.loads(payload)
                        except Exception:
                            continue
                        et = ev.get("type", "")
                        if et == "response.output_text.delta":
                            text_parts.append(str(ev.get("delta") or ""))
                        elif et in ("response.failed", "error"):
                            raise RuntimeError(f"VLM SSE {et}: {str(ev)[:240]}")
                        elif et == "response.completed":
                            saw_completed = True
                            u = (ev.get("response") or {}).get("usage") or {}
                            if isinstance(u, dict):
                                usage = {
                                    "input_tokens": int(u.get("input_tokens") or 0),
                                    "output_tokens": int(u.get("output_tokens") or 0),
                                    "total_tokens": int(u.get("total_tokens") or 0),
                                }
                    else:
                        buf.append(line)
                if buf:
                    data_lines = [l[5:].strip() for l in buf if l.startswith("data:")]
                    payload = "\n".join(data_lines).strip()
                    if payload and payload != "[DONE]":
                        try:
                            ev = json.loads(payload)
                        except Exception:
                            ev = {}
                        et = ev.get("type", "")
                        if et == "response.output_text.delta":
                            text_parts.append(str(ev.get("delta") or ""))
                        elif et in ("response.failed", "error"):
                            raise RuntimeError(f"VLM SSE {et}: {str(ev)[:240]}")
                        elif et == "response.completed":
                            saw_completed = True
                            u = (ev.get("response") or {}).get("usage") or {}
                            if isinstance(u, dict):
                                usage = {
                                    "input_tokens": int(u.get("input_tokens") or 0),
                                    "output_tokens": int(u.get("output_tokens") or 0),
                                    "total_tokens": int(u.get("total_tokens") or 0),
                                }
            if not saw_completed:
                raise RuntimeError("VLM SSE truncated stream (EOF before response.completed)")
            return "".join(text_parts).strip(), usage
        except urllib.error.HTTPError as e:
            err_body = e.read().decode("utf-8", errors="ignore")[:300]
            last_err = RuntimeError(f"VLM HTTP {e.code}: {err_body}")
            if e.code in (429, 500, 502, 503, 504) and attempt < len(_backoffs):
                time.sleep(_backoffs[attempt])
                continue
            raise last_err
        except Exception as e:
            last_err = e
            if attempt < len(_backoffs):
                time.sleep(_backoffs[attempt])
                continue
            raise
    raise last_err or RuntimeError("VLM call failed")


def _parse_action_json(raw_text: str) -> dict[str, Any]:
    txt = raw_text.strip()
    m = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", txt, flags=re.S)
    if m:
        txt = m.group(1).strip()
    else:
        i = txt.find("{")
        j = txt.rfind("}")
        if i != -1 and j != -1 and j > i:
            txt = txt[i : j + 1]
    obj = json.loads(txt)
    if not isinstance(obj, dict):
        raise ValueError("Expected JSON object")
    return obj


def _save_b64_images(obs: dict[str, Any], out_dir: Path, turn_idx: int) -> list[tuple[str, Path]]:
    out_dir.mkdir(parents=True, exist_ok=True)
    saved: list[tuple[str, Path]] = []
    imgs = obs.get("images") or {}
    for cname, b64 in imgs.items():
        if not isinstance(b64, str) or not b64:
            continue
        p = out_dir / f"t{turn_idx:02d}_{cname}.png"
        p.write_bytes(base64.b64decode(b64))
        saved.append((cname, p))
    return saved


def run_vlm_zeroshot_episode(
    *,
    sim: Any,
    ep_dir: Path,
    instruction: str,
    arms: list[str],
    cameras: list[str],
    step_budget: int = 35,
    goal_photo_path: str | None = None,
    model: str = "gpt-6.3-astra",
    reasoning_effort: str = "medium",
    max_vlm_turns: int = 35,
    provider: str = "auto",
    api_base: str | None = None,
    api_key_env: str | None = None,
) -> tuple[int, str]:
    """Run one pure VLM direct-action Zero-Shot episode (NO Codex, NO Bash, NO MCP, NO evaluate)."""
    ep_dir = Path(ep_dir).resolve()
    obs_dir = ep_dir / "obs"
    obs_dir.mkdir(parents=True, exist_ok=True)
    log_lines: list[str] = [
        f"[PureVLM-ZeroShot] model={model} effort={reasoning_effort} arms={arms} step_budget={step_budget}"
    ]

    # Query live camera intrinsics & extrinsics ONCE (also refreshed if look includes them)
    try:
        cam_info = sim.req("/camera_info")
    except Exception:
        cam_info = {}
    compact_cams = _compact_cam_info(cam_info.get("cameras") if isinstance(cam_info, dict) and "cameras" in cam_info else cam_info)

    goal_url = None
    if goal_photo_path and Path(goal_photo_path).is_file():
        goal_url = _img_to_data_url(Path(goal_photo_path), max_side=512)

    from agy_seal import is_antigravity_model
    from model_backends import VLMClient, resolve_backend

    agy_bridge = None
    vlm_client: VLMClient | None = None
    if is_antigravity_model(model) and provider in ("auto", "agy_bridge"):
        from agy_responses_bridge import AgyResponsesBridge
        agy_bridge = AgyResponsesBridge(model=model, effort=reasoning_effort or "medium")
        log_lines.append(f"[PureVLM-ZeroShot] Antigravity ACP bridge ready model={agy_bridge.cli_slug} effort={agy_bridge.effort}")
    else:
        backend_cfg = resolve_backend(
            model,
            provider=provider,
            api_base=api_base,
            api_key_env=api_key_env,
            reasoning_effort=reasoning_effort,
        )
        if backend_cfg.provider in ("openai_compat", "anthropic"):
            vlm_client = VLMClient(backend_cfg)
            log_lines.append(
                f"[PureVLM-ZeroShot] Pluggable VLM backend ready provider={backend_cfg.provider} "
                f"model={backend_cfg.model} base={backend_cfg.api_base}"
            )

    history: list[str] = []
    steps_used = 0
    total_tokens = 0
    done = False
    err_str = ""

    try:
        for turn in range(max_vlm_turns):
            if steps_used >= step_budget or done:
                break

            # Capture current RGB + allowlisted robot EEF proprioception + live camera extrinsics (strictly NO depth, NO evaluate)
            look_res = sim.req("/look", {"include_depth": False})
            raw_state = look_res.get("state") or look_res.get("arms") or {}
            _EEF_KEYS = ("x", "y", "z", "roll", "pitch", "yaw", "opening_cm", "compliance")
            if isinstance(raw_state, dict):
                state = {
                    ak: {k: v for k, v in av.items() if k in _EEF_KEYS}
                    for ak, av in raw_state.items()
                    if ak in arms and isinstance(av, dict)
                }
            else:
                state = {}
            try:
                live_cam = sim.req("/camera_info")
                if isinstance(live_cam, dict):
                    compact_cams = _compact_cam_info(live_cam.get("cameras") if "cameras" in live_cam else live_cam)
            except Exception:
                if not compact_cams and isinstance(look_res.get("camera_info"), dict):
                    compact_cams = _compact_cam_info(look_res["camera_info"])
            saved_imgs = _save_b64_images(look_res, obs_dir, turn)

            # Build single stateless-context prompt (current RGB + full state + camera_info + compact action history)
            user_blocks: list[dict[str, Any]] = []
            hdr = (
                f"TASK INSTRUCTION: {instruction}\n"
                f"ARMS: {arms} | STEPS USED: {steps_used}/{step_budget} | TURN: {turn + 1}/{max_vlm_turns}\n"
                f"ROBOT EEF STATE: {json.dumps(state, default=str)}\n"
                f"CAMERA CALIBRATION (K & T_cam_world): {json.dumps(compact_cams)}\n"
            )
            if history:
                hdr += "RECENT ACTION HISTORY (last 10):\n" + "\n".join(history[-10:]) + "\n"
            hdr += "Output ONLY a JSON object with {\"thought\": ..., \"actions\": [...]}."
            user_blocks.append({"type": "input_text", "text": hdr})

            if goal_url is not None:
                user_blocks.append({"type": "input_text", "text": "Reference GOAL PHOTO:"})
                user_blocks.append({"type": "input_image", "image_url": goal_url})

            for cname, img_p in saved_imgs:
                img_url = _img_to_data_url(img_p, max_side=640)
                user_blocks.append({"type": "input_text", "text": f"Camera `{cname}` live RGB:"})
                user_blocks.append({"type": "input_image", "image_url": img_url})

            input_items = [{"role": "user", "content": user_blocks}]
            try:
                if vlm_client is not None:
                    raw_out, usage = vlm_client.complete(SYSTEM_INSTRUCTIONS, user_blocks)
                else:
                    raw_out, usage = _call_vlm_responses(
                        input_items,
                        model=agy_bridge.cli_slug if agy_bridge is not None else model,
                        reasoning_effort=reasoning_effort,
                        bridge_url=agy_bridge.responses_url if agy_bridge is not None else None,
                        bridge_token=agy_bridge.token if agy_bridge is not None else None,
                    )
                total_tokens += int(usage.get("total_tokens") or 0)
                parsed = _parse_action_json(raw_out)
                err_str = ""
            except Exception as e:
                err_str = f"vlm_turn_{turn}_err={e}"
                log_lines.append(f"[turn {turn}] ERROR: {e}")
                history.append(f"turn {turn}: VLM parse/call error ({str(e)[:80]}), retrying")
                if len(history) >= 3 and all("error" in h.lower() for h in history[-3:]):
                    break
                continue

            thought = str(parsed.get("thought") or "")[:240]
            actions = parsed.get("actions")
            if not isinstance(actions, list):
                if "type" in parsed:
                    actions = [parsed]
                else:
                    actions = []
            log_lines.append(f"[turn {turn}] thought={thought} | actions={actions}")

            if not actions:
                history.append(f"turn {turn}: empty actions list")
                continue

            # Execute up to 3 atomic actions per turn within step_budget
            for act in actions[:3]:
                if steps_used >= step_budget:
                    break
                if not isinstance(act, dict):
                    continue
                atype = str(act.get("type") or act.get("action") or "").lower().strip()
                raw_arm = act.get("arm")
                arm = str(raw_arm) if raw_arm is not None else arms[0]
                if atype != "finish" and arm not in arms:
                    history.append(f"step {steps_used}: rejected invalid arm={arm!r} (valid={arms})")
                    continue
                if atype == "finish":
                    done = True
                    history.append(f"step {steps_used}: finish")
                    break
                try:
                    if atype == "move":
                        pos = act.get("pos") or act.get("xyz")
                        if isinstance(pos, list) and len(pos) == 3:
                            x, y, z = float(pos[0]), float(pos[1]), float(pos[2])
                        elif all(k in act for k in ("x", "y", "z")):
                            x, y, z = float(act["x"]), float(act["y"]), float(act["z"])
                        else:
                            history.append(f"step {steps_used}: invalid move pos={pos}")
                            continue
                        payload: dict[str, Any] = {"arm": arm, "x": x, "y": y, "z": z}
                        for ang_k in ("roll", "pitch", "yaw", "speed", "compliance"):
                            if act.get(ang_k) is not None:
                                payload[ang_k] = float(act[ang_k])
                        res = sim.req("/move", payload)
                        if "steps_used" in res or "steps" in res:
                            steps_used = int(res.get("steps_used", res.get("steps", steps_used)))
                        ok_flag = ("error" not in res) and res.get("ok", True)
                        history.append(f"step {steps_used}: move({arm}, {[round(x,3), round(y,3), round(z,3)]}, yaw={payload.get('yaw')}) -> ok={ok_flag} {res.get('error','')[:60]}")
                    elif atype == "gripper":
                        raw_st = act.get("state") if act.get("state") is not None else act.get("command")
                        if raw_st is None and "close" in act:
                            raw_st = "close" if act.get("close") else "open"
                        st = str(raw_st or "").lower().strip()
                        if st not in ("open", "close"):
                            history.append(f"step {steps_used}: rejected invalid gripper state={raw_st!r}")
                            continue
                        g_payload: dict[str, Any] = {"arm": arm, "command": st}
                        if act.get("width_cm") is not None:
                            g_payload["width_cm"] = float(act["width_cm"])
                        res = sim.req("/gripper", g_payload)
                        if "steps_used" in res or "steps" in res:
                            steps_used = int(res.get("steps_used", res.get("steps", steps_used)))
                        history.append(f"step {steps_used}: gripper({arm}, {st}) -> ok={('error' not in res) and res.get('ok', True)}")
                    elif atype == "compliance":
                        val = float(act.get("value", 0.5))
                        res = sim.req("/set_compliance", {"arm": arm, "scale": val})
                        steps_used = int(res.get("steps_used", res.get("steps", steps_used)))
                        history.append(f"step {steps_used}: compliance({arm}, {val}) -> ok={'error' not in res}")
                    elif atype == "park":
                        res = sim.req("/park", {"arm": arm})
                        if "steps_used" in res or "steps" in res:
                            steps_used = int(res.get("steps_used", res.get("steps", steps_used)))
                        history.append(f"step {steps_used}: park({arm})")
                    else:
                        history.append(f"step {steps_used}: ignored unknown action {atype}")
                except Exception as exc:
                    history.append(f"step {steps_used}: action {atype} exception: {str(exc)[:80]}")
                    log_lines.append(f"  action_exc: {exc}")
    finally:
        if agy_bridge is not None:
            agy_bridge.close()
    if history:
        log_lines.append("[PureVLM-ZeroShot HISTORY]\n" + "\n".join(history))
    log_lines.append(f"[PureVLM-ZeroShot DONE] steps={steps_used}/{step_budget} total_tokens={total_tokens} done={done} err={err_str}")
    (ep_dir / "agent.log").write_text("\n".join(log_lines) + "\n", encoding="utf-8")
    return (0 if not err_str else 1), "\n".join(log_lines)
