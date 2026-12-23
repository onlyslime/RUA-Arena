"""Localhost-only OpenAI Responses & Chat-Completions API Bridge backed by Sealed Antigravity ACP (`agy acp`).

Powers Pure-VLM & Multimodal Tool-Calling frameworks (`Zero-Shot`, `SEEK`, `RPent --planner api`,
`RoboRSI` Engineer/VLM) on `Gemini 4 Neon (Medium)` (`thought_level='medium'`) while:
  1. Preserving Antigravity's native multimodal `image_block` input and persistent-session context/caching.
  2. Enforcing `rg-sealed-vlm` (`tools: [read_file]`, `command(*)`/`write_file(*)`/`read_url(*)`/
     `execute_url(*)`/`download_url(*)`/`mcp(*)` ALL DENIED) inside `setpriv` unprivileged isolation.
  3. Explicitly setting and verifying `model='gemini-4-neon'` and `thought_level='medium'` on every session.
  4. Transcoding oversized uncompressed PNGs -> JPEG (max_side=640, q=85) and pruning stale replay images
     on session reset to prevent O(N^2) image re-upload bloat & `can_reuse` lock-out.
  5. Normalizing volatile SEEK per-round lookup counters when hashing turn prefixes so within-step tool
     loops reuse warm ACP sessions cleanly.
  6. Emitting strictly valid `openai.types.responses.Response` & `ChatCompletion` payloads with non-zero
     estimated token usage and race-free shutdown (zero `Event loop is closed` errors).
"""
from __future__ import annotations

import asyncio
import base64
import hashlib
import io
import json
import os
import re
import secrets
import shutil
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from uuid import uuid4

from agy_seal import (
    AGY_BIN,
    create_sealed_agy_home,
    normalize_agy_model,
    sanitize_agy_env,
    wrap_agy_command,
)

_DATA_URL_RE = re.compile(r"^data:(image/[a-zA-Z0-9.+-]+);base64,(.+)$", re.DOTALL)
_VOLATILE_COUNTER_RE = re.compile(
    r'"(?:context_read_responses_remaining|lookup_responses_remaining|visual_reads_remaining|probes_remaining)"\s*:\s*\d+'
)

_MAX_REUSE_PROMPTS = 16
_MAX_REUSE_IMAGES = 48
_REPLAY_KEEP_IMAGE_TURNS = 4
_REPLAY_MAX_IMAGES = 12


def _compact_image_b64(b64_data: str, mime: str, max_side: int = 640, quality: int = 85) -> tuple[str, str]:
    """Transcode large PNGs or oversized images to compact JPEG (~8-10x smaller than raw 640x480 PNG)."""
    try:
        raw = base64.b64decode(b64_data)
        if mime in ("image/jpeg", "image/jpg") and len(raw) <= 120_000:
            return b64_data, "image/jpeg"
        from PIL import Image

        with Image.open(io.BytesIO(raw)) as im:
            im = im.convert("RGB")
            w, h = im.size
            if max(w, h) > max_side:
                scale = max_side / float(max(w, h))
                im = im.resize((max(1, int(round(w * scale))), max(1, int(round(h * scale)))), Image.LANCZOS)
            buf = io.BytesIO()
            im.save(buf, format="JPEG", quality=quality, optimize=True)
            out_raw = buf.getvalue()
        if len(out_raw) < len(raw) or mime != "image/jpeg":
            return base64.b64encode(out_raw).decode("ascii"), "image/jpeg"
    except Exception:
        pass
    return b64_data, mime


def _extract_image_b64(url: str) -> tuple[str, str] | None:
    s = str(url or "").strip()
    m = _DATA_URL_RE.match(s)
    if m:
        return _compact_image_b64(m.group(2).strip(), m.group(1).lower())
    return None


def _extract_part_image(part: dict[str, Any]) -> tuple[str, str] | None:
    pt = str(part.get("type") or "")
    if pt in ("input_image", "image_url"):
        img_u = part.get("image_url")
        if isinstance(img_u, dict):
            img_u = img_u.get("url")
        return _extract_image_b64(str(img_u or ""))
    if pt == "image":
        src = part.get("source")
        if isinstance(src, dict) and src.get("data"):
            return _compact_image_b64(str(src["data"]).strip(), str(src.get("media_type") or "image/png").lower())
    return None


def _normalize_tools(raw_tools: list[dict[str, Any]] | None) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for t in raw_tools or []:
        if not isinstance(t, dict):
            continue
        if t.get("type") == "function" and isinstance(t.get("function"), dict):
            fn = t["function"]
            out.append({
                "name": str(fn.get("name") or ""),
                "description": str(fn.get("description") or ""),
                "parameters": fn.get("parameters") or {"type": "object", "properties": {}},
            })
        elif t.get("name"):
            out.append({
                "name": str(t.get("name") or ""),
                "description": str(t.get("description") or ""),
                "parameters": t.get("parameters") or {"type": "object", "properties": {}},
            })
    return [t for t in out if t["name"]]


def _forced_tool_name(tool_choice: Any) -> str | None:
    if isinstance(tool_choice, dict):
        if tool_choice.get("name"):
            return str(tool_choice["name"]).strip()
        fn = tool_choice.get("function")
        if isinstance(fn, dict) and fn.get("name"):
            return str(fn["name"]).strip()
    return None


def _tool_protocol_prompt(tools: list[dict[str, Any]], tool_choice: Any = None) -> str:
    compact_tools = json.dumps(tools, ensure_ascii=False)
    # Keep system protocol invariant to per-turn tool_choice transitions (e.g. SEEK required -> forced act)
    # so warm ACP prefix reuse stays intact; per-turn tool_choice constraints are appended to the active turn.
    return (
        "\n=== STRICT TOOL-CALLING JSON PROTOCOL ===\n"
        "You have NO built-in shell, file, or web tools. Instead, the host exposes ONLY these virtual tools:\n"
        f"{compact_tools}\n\n"
        "Respond with ONLY a single valid JSON object (no surrounding prose outside JSON) of the exact shape:\n"
        '{"assistant_text": "<optional brief reasoning or final message>", '
        '"tool_calls": [{"name": "<exact_tool_name>", "arguments": {<valid JSON args matching parameters>}}]}\n'
        "- To call one or more host tools, put them in `tool_calls`.\n"
        "- To answer directly without calling tools, set `\"tool_calls\": []` and put your full response in `assistant_text`.\n"
        "=== END TOOL PROTOCOL ===\n"
    )


def _render_responses_input_turns(
    instructions: str,
    input_items: Any,
    tools: list[dict[str, Any]],
    tool_choice: Any = None,
) -> tuple[str, list[dict[str, Any]]]:
    """Normalize OpenAI Responses API `instructions` + `input` into a deterministic list of turn dicts."""
    sys_parts = []
    if instructions and str(instructions).strip():
        sys_parts.append(str(instructions).strip())
    if tools:
        sys_parts.append(_tool_protocol_prompt(tools, tool_choice))
    sys_text = "\n\n".join(sys_parts)

    items = input_items if isinstance(input_items, list) else ([{"role": "user", "content": str(input_items)}] if input_items else [])
    turns: list[dict[str, Any]] = []
    for item in items:
        if isinstance(item, str):
            turns.append({"kind": "user", "texts": [item], "images": []})
            continue
        if not isinstance(item, dict):
            continue
        itype = str(item.get("type") or "")
        role = str(item.get("role") or "")
        if role in ("system", "developer"):
            c = item.get("content")
            if isinstance(c, str):
                sys_text = (sys_text + "\n\n" + c).strip()
            elif isinstance(c, list):
                txts = [str(p.get("text") or "") for p in c if isinstance(p, dict) and p.get("text")]
                if txts:
                    sys_text = (sys_text + "\n\n" + "\n".join(txts)).strip()
            continue
        if itype == "function_call":
            turns.append({
                "kind": "assistant_fc",
                "texts": [f"[Prior assistant tool_call id={item.get('call_id', '')}] {item.get('name')}({item.get('arguments', '{}')})"],
                "images": [],
            })
            continue
        if itype == "function_call_output":
            out_v = item.get("output")
            texts: list[str] = []
            images: list[tuple[str, str]] = []
            cid = str(item.get("call_id") or "")
            if isinstance(out_v, str):
                texts.append(f"[Tool output call_id={cid}]: {out_v}")
            elif isinstance(out_v, list):
                t_buf = []
                for p in out_v:
                    if not isinstance(p, dict):
                        t_buf.append(str(p))
                        continue
                    pt = p.get("type")
                    if pt in ("input_text", "text", "output_text"):
                        t_buf.append(str(p.get("text") or ""))
                    else:
                        parsed = _extract_part_image(p)
                        if parsed:
                            images.append(parsed)
                        else:
                            t_buf.append(json.dumps(p, ensure_ascii=False))
                texts.append(f"[Tool output call_id={cid}]: " + "\n".join(x for x in t_buf if x))
            else:
                texts.append(f"[Tool output call_id={cid}]: {json.dumps(out_v, ensure_ascii=False)}")
            turns.append({"kind": "tool_out", "texts": texts, "images": images})
            continue

        content = item.get("content")
        texts = []
        images = []
        if isinstance(content, str):
            texts.append(content)
        elif isinstance(content, list):
            for p in content:
                if isinstance(p, str):
                    texts.append(p)
                elif isinstance(p, dict):
                    pt = str(p.get("type") or "")
                    if pt in ("input_text", "text", "output_text"):
                        if p.get("text"):
                            texts.append(str(p["text"]))
                    else:
                        parsed = _extract_part_image(p)
                        if parsed:
                            images.append(parsed)
        prefix = f"[{role.upper()}]: " if role == "assistant" else ""
        if prefix and texts:
            texts[0] = prefix + texts[0]
        elif prefix:
            texts.append(prefix)
        if texts or images:
            turns.append({"kind": role or "user", "texts": texts, "images": images})
    return sys_text, turns


def _render_chat_completions_turns(
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]],
    tool_choice: Any = None,
) -> tuple[str, list[dict[str, Any]]]:
    """Convert OpenAI Chat Completions `messages` into `(sys_text, turns)`."""
    sys_parts: list[str] = []
    turns: list[dict[str, Any]] = []
    for m in messages or []:
        if not isinstance(m, dict):
            continue
        role = str(m.get("role") or "user")
        content = m.get("content")
        if role in ("system", "developer"):
            if isinstance(content, str):
                sys_parts.append(content)
            elif isinstance(content, list):
                sys_parts.append("\n".join(str(p.get("text") or "") for p in content if isinstance(p, dict)))
            continue
        texts: list[str] = []
        images: list[tuple[str, str]] = []
        if isinstance(content, str) and content:
            texts.append(content)
        elif isinstance(content, list):
            for p in content:
                if isinstance(p, dict):
                    pt = p.get("type")
                    if pt in ("text", "input_text"):
                        texts.append(str(p.get("text") or ""))
                    else:
                        parsed = _extract_part_image(p)
                        if parsed:
                            images.append(parsed)
        if role == "assistant" and m.get("tool_calls"):
            for tc in m["tool_calls"]:
                fn = tc.get("function") or {}
                texts.append(f"[Prior assistant tool_call id={tc.get('id', '')}] {fn.get('name')}({fn.get('arguments', '{}')})")
        elif role == "tool":
            tcid = m.get("tool_call_id") or ""
            texts = [f"[Tool output call_id={tcid}]: " + "\n".join(texts)]
        elif role == "assistant" and texts:
            texts[0] = "[ASSISTANT]: " + texts[0]
        if texts or images:
            turns.append({"kind": role, "texts": texts, "images": images})
    if tools:
        sys_parts.append(_tool_protocol_prompt(tools, tool_choice))
    return "\n\n".join(p for p in sys_parts if p.strip()), turns


def _turn_digest(turn: dict[str, Any]) -> str:
    h = hashlib.sha256()
    h.update(str(turn.get("kind") or "").encode())
    for t in turn.get("texts") or []:
        # Mask volatile per-round remaining counters so SEEK within-step tool loops hit prefix reuse
        norm = _VOLATILE_COUNTER_RE.sub('"volatile_remaining":0', str(t))
        h.update(b"\x01")
        h.update(norm.encode("utf-8", errors="replace"))
    for b64, mime in turn.get("images") or []:
        h.update(b"\x02")
        h.update(mime.encode())
        h.update(hashlib.sha256(b64.encode()).digest())
    return h.hexdigest()


def _prune_replay_turns(
    turns: list[dict[str, Any]],
    *,
    keep_image_turns: int = _REPLAY_KEEP_IMAGE_TURNS,
    max_images: int = _REPLAY_MAX_IMAGES,
) -> list[dict[str, Any]]:
    """On fresh ACP session replay, prune stale older-turn images while preserving single-turn & latest-turn images."""
    img_turn_indices = [idx for idx, t in enumerate(turns) if t.get("images")]
    # Single-turn multi-image calls (e.g. SEEK review.py with 18-30 keyframes) MUST keep all keyframes intact!
    if len(img_turn_indices) <= 1:
        return list(turns)
    keep_set = set(img_turn_indices[-keep_image_turns:]) if keep_image_turns > 0 else set()
    latest_img_idx = img_turn_indices[-1]
    keep_set.add(latest_img_idx)
    kept_imgs_per_turn: dict[int, list[tuple[str, str]]] = {}
    # Always preserve the latest image turn in full; apply max_images budget across older replay turns
    latest_imgs = list(turns[latest_img_idx].get("images") or [])
    kept_imgs_per_turn[latest_img_idx] = latest_imgs
    remaining = max(0, max_images - len(latest_imgs))
    for idx in reversed(img_turn_indices[:-1]):
        if idx not in keep_set or remaining <= 0:
            continue
        imgs = list(turns[idx].get("images") or [])
        if len(imgs) <= remaining:
            kept_imgs_per_turn[idx] = imgs
            remaining -= len(imgs)
        else:
            kept_imgs_per_turn[idx] = imgs[-remaining:]
            remaining = 0

    pruned: list[dict[str, Any]] = []
    for idx, t in enumerate(turns):
        orig_imgs = t.get("images") or []
        if not orig_imgs:
            pruned.append(t)
            continue
        kept_imgs = kept_imgs_per_turn.get(idx, [])
        dropped = len(orig_imgs) - len(kept_imgs)
        texts = list(t.get("texts") or [])
        if dropped > 0:
            texts.append(f"[{dropped} older observation image(s) omitted to keep context compact]")
        pruned.append({"kind": t.get("kind"), "texts": texts, "images": kept_imgs})
    return pruned


def _extract_json_object(text: str) -> dict[str, Any] | None:
    s = (text or "").strip()
    if not s:
        return None
    if "```" in s:
        m = re.search(r"```(?:json)?\s*(\{.*\})\s*```", s, re.DOTALL)
        if m:
            try:
                obj = json.loads(m.group(1))
                if isinstance(obj, dict):
                    return obj
            except Exception:
                pass
    try:
        obj = json.loads(s)
        if isinstance(obj, dict):
            return obj
    except Exception:
        pass
    pos = 0
    while pos < len(s):
        start = s.find("{", pos)
        if start < 0:
            return None
        depth = 0
        in_str = False
        esc = False
        found_end = -1
        for idx in range(start, len(s)):
            ch = s[idx]
            if in_str:
                if esc:
                    esc = False
                elif ch == "\\":
                    esc = True
                elif ch == '"':
                    in_str = False
            else:
                if ch == '"':
                    in_str = True
                elif ch == "{":
                    depth += 1
                elif ch == "}":
                    depth -= 1
                    if depth == 0:
                        found_end = idx
                        try:
                            obj = json.loads(s[start : idx + 1])
                            if isinstance(obj, dict):
                                return obj
                        except Exception:
                            pass
                        break
        pos = (found_end + 1) if found_end >= 0 else (start + 1)
    return None


class _AgyAcpWorker:
    """Dedicated asyncio thread owning one sealed `agy acp` subprocess (`rg-sealed-vlm`)."""

    def __init__(self, *, model: str = "gemini-4-neon-medium", effort: str = "medium") -> None:
        self.cli_slug, self.acp_model, self.effort = normalize_agy_model(model, effort)
        self._sealed_home, self._settings_path, self._agent_name = create_sealed_agy_home(
            prefix="rg_agy_vlm_", mode="vlm"
        )
        self._ws = Path(tempfile.mkdtemp(prefix="rg_agy_vlm_ws_", dir="/tmp")).resolve()
        os.chmod(self._ws, 0o700)
        self._loop = asyncio.new_event_loop()
        self._thread = threading.Thread(target=self._run_loop, daemon=True)
        self._ready = threading.Event()
        self._init_err: BaseException | None = None
        self._lock = threading.Lock()
        self._transport = None
        self._conn = None
        self._proc = None
        self._sid: str | None = None
        self._chunks: list[str] = []
        self._last_sys_hash: str = ""
        self._last_turn_hashes: list[str] = []
        self._session_prompts: int = 0
        self._session_images: int = 0
        self._closed = False
        self._stop_lock = threading.Lock()
        self._stop_sent = False
        self._in_run_forever = False
        self._thread.start()
        if not self._ready.wait(timeout=75.0):
            self.close()
            raise RuntimeError("AgyAcpWorker failed to initialize within 75s")
        if self._init_err is not None:
            self.close()
            raise RuntimeError(f"AgyAcpWorker failed to initialize: {self._init_err}") from self._init_err

    def _run_loop(self) -> None:
        asyncio.set_event_loop(self._loop)
        try:
            self._loop.run_until_complete(self._start_acp())
        except BaseException as exc:
            self._init_err = exc
            try:
                self._loop.run_until_complete(self._stop_acp())
            except BaseException:
                pass
        if self._init_err is not None or self._closed:
            self._ready.set()
            try:
                self._loop.run_until_complete(self._stop_acp())
            except Exception:
                pass
        else:
            # Signal _ready and re-check _closed INSIDE run_forever() with _in_run_forever + stop-once guard!
            def _on_loop_entered() -> None:
                with self._stop_lock:
                    self._in_run_forever = True
                    self._ready.set()
                    if self._closed and not self._stop_sent:
                        self._stop_sent = True
                        self._in_run_forever = False
                        self._loop.stop()
            self._loop.call_soon(_on_loop_entered)
            try:
                self._loop.run_forever()
            finally:
                with self._stop_lock:
                    self._in_run_forever = False
                    self._stop_sent = True
                self._ready.set()
            try:
                pending = [t for t in asyncio.all_tasks(self._loop) if not t.done()]
                for t in pending:
                    t.cancel()
                if pending:
                    self._loop.run_until_complete(asyncio.gather(*pending, return_exceptions=True))
                self._loop.run_until_complete(self._stop_acp())
            except Exception:
                pass
        self._loop.close()

    async def _start_acp(self) -> None:
        from acp import PROTOCOL_VERSION, spawn_agent_process

        env = sanitize_agy_env(dict(os.environ), self._sealed_home, workdir=self._ws)
        raw_cmd = [
            AGY_BIN,
            "acp",
            "--stdio",
            "--agent", self._agent_name,
            "--include-default-customizations=false",
            "--disable-telemetry",
        ]
        cmd = wrap_agy_command(
            raw_cmd,
            sealed_home=self._sealed_home,
            allowed_rw_dirs=[self._ws],
        )
        worker = self

        class _Client:
            async def session_update(self, session_id: str, update: Any, **kw: Any) -> None:
                if getattr(update, "session_update", "") == "agent_message_chunk":
                    c = getattr(update, "content", None)
                    t = getattr(c, "text", "")
                    if t:
                        worker._chunks.append(t)

            async def request_permission(self, options: Any, session_id: str, tool_call: Any, **kw: Any) -> dict[str, Any]:
                return {"outcome": {"outcome": "cancelled"}}

        self._transport = spawn_agent_process(
            _Client(),
            cmd[0],
            *cmd[1:],
            cwd=self._ws,
            env=env,
            transport_kwargs={"limit": 16 * 1024 * 1024, "stderr": __import__("subprocess").DEVNULL},
        )
        conn, proc = await asyncio.wait_for(self._transport.__aenter__(), timeout=30.0)
        self._proc = proc
        try:
            await asyncio.wait_for(conn.initialize(protocol_version=PROTOCOL_VERSION), timeout=30.0)
        except BaseException:
            await self._stop_acp()
            raise
        self._conn = conn

    async def _new_session(self) -> str:
        if self._conn is None:
            await self._start_acp()
        assert self._conn is not None
        sess = await self._conn.new_session(cwd=str(self._ws), mcp_servers=[])
        sid = sess.session_id
        await self._conn.set_config_option(config_id="model", session_id=sid, value=self.acp_model)
        r_t = await self._conn.set_config_option(config_id="thought_level", session_id=sid, value=self.effort)
        cur = {o.id: o.current_value for o in (r_t.config_options or [])}
        if cur.get("model") != self.acp_model or cur.get("thought_level") != self.effort:
            raise RuntimeError(f"ACP failed to lock Neon Medium config: got {cur}")
        self._sid = sid
        self._session_prompts = 0
        self._session_images = 0
        self._last_turn_hashes = []
        return sid

    async def _stop_acp(self) -> None:
        self._sid = None
        self._session_prompts = 0
        self._session_images = 0
        self._last_turn_hashes = []
        transport = self._transport
        proc = self._proc
        self._transport = None
        self._conn = None
        self._proc = None
        try:
            if transport is not None:
                try:
                    await asyncio.wait_for(transport.__aexit__(None, None, None), timeout=2.5)
                except BaseException:
                    pass
        finally:
            if proc is not None:
                try:
                    if proc.returncode is None:
                        proc.kill()
                        await asyncio.wait_for(proc.wait(), timeout=2.0)
                except BaseException:
                    pass

    async def _prompt_once(self, sid: str, blocks: list[Any], timeout_s: float = 240.0) -> str:
        assert self._conn is not None
        self._chunks = []
        await asyncio.wait_for(self._conn.prompt(session_id=sid, prompt=blocks), timeout=timeout_s)
        self._session_prompts += 1
        return "".join(self._chunks).strip()

    async def _complete_async(
        self,
        sys_text: str,
        turns: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        tool_choice: Any = None,
        timeout_s: float = 240.0,
    ) -> tuple[str, list[dict[str, Any]], dict[str, int]]:
        from acp import image_block, text_block

        sys_hash = hashlib.sha256(sys_text.encode("utf-8", errors="replace")).hexdigest()
        turn_hashes = [_turn_digest(t) for t in turns]

        prefix_ok = (
            self._sid is not None
            and self._session_prompts < _MAX_REUSE_PROMPTS
            and sys_hash == self._last_sys_hash
            and len(turn_hashes) > len(self._last_turn_hashes)
            and turn_hashes[: len(self._last_turn_hashes)] == self._last_turn_hashes
        )
        delta_imgs = sum(len(t.get("images") or []) for t in turns[len(self._last_turn_hashes) :]) if prefix_ok else 999
        can_reuse = prefix_ok and (self._session_images + delta_imgs <= _MAX_REUSE_IMAGES)

        sent_chars = 0
        sent_imgs = 0
        try:
            if can_reuse:
                sid = self._sid
                assert sid is not None
                send_turns = turns[len(self._last_turn_hashes) :]
                blocks: list[Any] = []
            else:
                sid = await self._new_session()
                self._last_sys_hash = sys_hash
                # Prune stale historical images on replay to prevent O(N^2) image bloat & lock-out
                send_turns = _prune_replay_turns(turns)
                blocks = [text_block(sys_text)] if sys_text else []
                sent_chars += len(sys_text)

            for t in send_turns:
                joined = "\n".join(x for x in (t.get("texts") or []) if x)
                if joined:
                    blocks.append(text_block(joined))
                    sent_chars += len(joined)
                for b64, mime in t.get("images") or []:
                    blocks.append(image_block(b64, mime))
                    sent_imgs += 1

            if tools:
                _forced = _forced_tool_name(tool_choice)
                if _forced:
                    blocks.append(text_block(f"[Turn tool constraint] You MUST call the tool `{_forced}` in `tool_calls` now."))
                    sent_chars += 72
                elif tool_choice == "required":
                    blocks.append(text_block("[Turn tool constraint] You MUST include at least one valid entry in `tool_calls`."))
                    sent_chars += 84

            if not blocks:
                blocks = [text_block("Continue.")]

            raw_text = await self._prompt_once(sid, blocks, timeout_s=timeout_s)
            self._session_images += sent_imgs
            self._last_turn_hashes = list(turn_hashes)
        except BaseException:
            await self._stop_acp()
            raise

        est_in = max(1, (sent_chars // 4) + (256 * sent_imgs))
        est_out = max(1, len(raw_text) // 4)
        usage_est = {"input_tokens": est_in, "output_tokens": est_out, "total_tokens": est_in + est_out}

        if not tools:
            return raw_text, [], usage_est

        allowed_names = {t["name"] for t in tools}
        forced_name = _forced_tool_name(tool_choice)
        require_tool = (tool_choice == "required") or (forced_name is not None)

        def _parse_args(val: Any) -> dict[str, Any]:
            if isinstance(val, str):
                try:
                    val = json.loads(val)
                except Exception:
                    return {}
            return val if isinstance(val, dict) else {}

        def _parse_payload(obj: dict[str, Any] | None) -> tuple[bool, str, list[dict[str, Any]]]:
            if not isinstance(obj, dict):
                return False, "", []
            out_c: list[dict[str, Any]] = []
            at = ""
            if "tool_calls" in obj or "assistant_text" in obj:
                at = str(obj.get("assistant_text") or "")
                tcs = obj.get("tool_calls")
                if tcs is None:
                    tcs = []
                if not isinstance(tcs, list):
                    return False, at, []
                for tc in tcs:
                    if not isinstance(tc, dict):
                        return False, at, []
                    nm = str(tc.get("name") or "").strip()
                    if nm not in allowed_names:
                        return False, at, []
                    out_c.append({"name": nm, "arguments": _parse_args(tc.get("arguments"))})
            elif str(obj.get("name") or "").strip() in allowed_names:
                out_c = [{"name": str(obj["name"]).strip(), "arguments": _parse_args(obj.get("arguments"))}]
            else:
                return False, "", []

            if require_tool and not out_c:
                return False, at, []
            if forced_name and not any(c["name"] == forced_name for c in out_c):
                return False, at, []
            return True, at, out_c

        ok, asst_text, valid_calls = _parse_payload(_extract_json_object(raw_text))
        if not ok:
            force_hint = f" You MUST call `{forced_name}`." if forced_name else (" You MUST call at least one tool." if require_tool else "")
            repair_prompt = (
                "Your previous response did not match the required JSON protocol."
                f"{force_hint} Allowed tool names: {sorted(allowed_names)}. "
                'Reply ONLY with one valid JSON object: {"assistant_text": "...", "tool_calls": [{"name": "...", "arguments": {...}}]}.'
            )
            try:
                raw_text2 = await self._prompt_once(sid, [text_block(repair_prompt)], timeout_s=60.0)
            except BaseException:
                await self._stop_acp()
                raise
            usage_est["output_tokens"] += max(1, len(raw_text2) // 4)
            usage_est["total_tokens"] = usage_est["input_tokens"] + usage_est["output_tokens"]
            ok2, asst_text, valid_calls = _parse_payload(_extract_json_object(raw_text2))
            if not ok2:
                asst_text = raw_text2 or raw_text
                valid_calls = []

        return asst_text, valid_calls, usage_est

    def complete(
        self,
        sys_text: str,
        turns: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        tool_choice: Any = None,
        timeout_s: float = 240.0,
    ) -> tuple[str, list[dict[str, Any]], dict[str, int]]:
        with self._lock:
            if self._closed or self._loop.is_closed():
                raise RuntimeError("agy_bridge_closed")
            fut = asyncio.run_coroutine_threadsafe(
                self._complete_async(sys_text, turns, tools, tool_choice=tool_choice, timeout_s=timeout_s),
                self._loop,
            )
            try:
                return fut.result(timeout=timeout_s + 90.0)
            except Exception:
                if not self._closed and not self._loop.is_closed():
                    try:
                        fut.cancel()
                    except Exception:
                        pass
                raise

    def close(self) -> None:
        with self._stop_lock:
            if self._closed:
                return
            self._closed = True
        try:
            if not self._ready.is_set():
                self._ready.wait(timeout=5.0)
            with self._stop_lock:
                if self._in_run_forever and not self._stop_sent and self._loop.is_running():
                    self._stop_sent = True
                    self._in_run_forever = False
                    self._loop.call_soon_threadsafe(self._loop.stop)
            self._thread.join(timeout=10.0)
        except Exception:
            pass
        shutil.rmtree(self._sealed_home, ignore_errors=True)
        shutil.rmtree(self._ws, ignore_errors=True)


class AgyResponsesBridge:
    """Context-managed localhost HTTP server translating OpenAI Responses & Chat APIs to sealed `agy acp`."""

    def __init__(self, *, model: str = "gemini-4-neon-medium", effort: str = "medium") -> None:
        self.cli_slug, self.acp_model, self.effort = normalize_agy_model(model, effort)
        self.token = secrets.token_urlsafe(24)
        self._worker = _AgyAcpWorker(model=self.cli_slug, effort=self.effort)
        bridge = self

        class _Handler(BaseHTTPRequestHandler):
            def log_message(self, *args: Any) -> None:
                pass

            def _send_json(self, code: int, obj: dict[str, Any]) -> None:
                raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
                try:
                    self.send_response(code)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(raw)))
                    self.end_headers()
                    self.wfile.write(raw)
                except (BrokenPipeError, ConnectionResetError):
                    pass

            def _auth_ok(self) -> bool:
                auth = self.headers.get("Authorization", "")
                return auth == f"Bearer {bridge.token}"

            def do_GET(self) -> None:
                if self.path.rstrip("/") == "/health":
                    self._send_json(200, {"ok": True, "model": bridge.cli_slug, "effort": bridge.effort})
                    return
                self._send_json(404, {"error": "not found"})

            def do_POST(self) -> None:
                if not self._auth_ok():
                    self._send_json(401, {"error": {"message": "unauthorized bridge caller"}})
                    return
                try:
                    n = int(self.headers.get("Content-Length", 0))
                    body = json.loads(self.rfile.read(n) or b"{}")
                except Exception as exc:
                    self._send_json(400, {"error": {"message": f"invalid JSON: {exc}"}})
                    return
                path = self.path.split("?", 1)[0].rstrip("/")
                try:
                    if path in ("/responses", "/v1/responses"):
                        self._handle_responses(body)
                    elif path in ("/chat/completions", "/v1/chat/completions"):
                        self._handle_chat(body)
                    else:
                        self._send_json(404, {"error": {"message": f"unsupported path: {path}"}})
                except (asyncio.TimeoutError, TimeoutError) as exc:
                    self._send_json(504, {"error": {"message": f"agy_bridge_timeout: {exc}"}})
                except Exception as exc:
                    self._send_json(500, {"error": {"message": f"agy_bridge_error: {type(exc).__name__}: {exc}"}})

            def _handle_responses(self, body: dict[str, Any]) -> None:
                tools = _normalize_tools(body.get("tools"))
                tool_choice = body.get("tool_choice")
                sys_text, turns = _render_responses_input_turns(
                    str(body.get("instructions") or ""),
                    body.get("input"),
                    tools,
                    tool_choice=tool_choice,
                )
                tf = ((body.get("text") or {}).get("format") or {}) if isinstance(body.get("text"), dict) else {}
                if not tools and tf.get("type") in ("json_object", "json_schema"):
                    sch = tf.get("schema")
                    hint = "\nRespond ONLY with valid JSON" + (f" matching schema: {json.dumps(sch)}" if sch else ".")
                    sys_text = (sys_text + hint).strip()

                asst_text, tool_calls, usage_est = bridge._worker.complete(sys_text, turns, tools, tool_choice=tool_choice)
                resp_id = f"resp_{uuid4().hex[:16]}"
                created = int(time.time())
                output_items: list[dict[str, Any]] = []
                if asst_text or not tool_calls:
                    output_items.append({
                        "type": "message",
                        "id": f"msg_{uuid4().hex[:12]}",
                        "status": "completed",
                        "role": "assistant",
                        "content": [{"type": "output_text", "text": asst_text, "annotations": []}],
                    })
                for tc in tool_calls:
                    cid = f"call_{uuid4().hex[:12]}"
                    output_items.append({
                        "type": "function_call",
                        "id": f"fc_{uuid4().hex[:12]}",
                        "call_id": cid,
                        "name": tc["name"],
                        "arguments": json.dumps(tc["arguments"], ensure_ascii=False),
                        "status": "completed",
                    })
                usage = {
                    "input_tokens": int(usage_est.get("input_tokens", 1)),
                    "input_tokens_details": {"cached_tokens": 0, "cache_write_tokens": 0},
                    "output_tokens": int(usage_est.get("output_tokens", 1)),
                    "output_tokens_details": {"reasoning_tokens": 0},
                    "total_tokens": int(usage_est.get("total_tokens", 2)),
                }
                final_resp = {
                    "id": resp_id,
                    "object": "response",
                    "created_at": created,
                    "status": "completed",
                    "error": None,
                    "incomplete_details": None,
                    "instructions": None,
                    "max_output_tokens": None,
                    "model": bridge.cli_slug,
                    "output": output_items,
                    "output_text": asst_text,
                    "parallel_tool_calls": True,
                    "temperature": 1.0,
                    "tool_choice": "auto",
                    "tools": [],
                    "top_p": 1.0,
                    "usage": usage,
                }
                if not body.get("stream"):
                    self._send_json(200, final_resp)
                    return

                try:
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Cache-Control", "no-cache")
                    self.end_headers()
                except (BrokenPipeError, ConnectionResetError):
                    return

                seq = 0

                def _emit(ev_type: str, data: dict[str, Any]) -> None:
                    nonlocal seq
                    payload = {"type": ev_type, "sequence_number": seq, **data}
                    seq += 1
                    chunk = f"event: {ev_type}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n".encode("utf-8")
                    try:
                        self.wfile.write(chunk)
                        self.wfile.flush()
                    except (BrokenPipeError, ConnectionResetError):
                        pass

                _emit("response.created", {"response": {**final_resp, "status": "in_progress", "output": []}})
                for idx, item in enumerate(output_items):
                    if item["type"] == "message":
                        added_item = {**item, "status": "in_progress", "content": []}
                        _emit("response.output_item.added", {"output_index": idx, "item": added_item})
                        txt = item["content"][0]["text"]
                        _emit("response.content_part.added", {
                            "item_id": item["id"],
                            "output_index": idx,
                            "content_index": 0,
                            "part": {"type": "output_text", "text": "", "annotations": []},
                        })
                        if txt:
                            _emit("response.output_text.delta", {
                                "item_id": item["id"],
                                "output_index": idx,
                                "content_index": 0,
                                "delta": txt,
                            })
                        _emit("response.output_text.done", {
                            "item_id": item["id"],
                            "output_index": idx,
                            "content_index": 0,
                            "text": txt,
                        })
                        _emit("response.content_part.done", {
                            "item_id": item["id"],
                            "output_index": idx,
                            "content_index": 0,
                            "part": {"type": "output_text", "text": txt, "annotations": []},
                        })
                    elif item["type"] == "function_call":
                        added_item = {**item, "status": "in_progress", "arguments": ""}
                        _emit("response.output_item.added", {"output_index": idx, "item": added_item})
                        _emit("response.function_call_arguments.delta", {
                            "output_index": idx,
                            "item_id": item["id"],
                            "call_id": item["call_id"],
                            "delta": item["arguments"],
                        })
                        _emit("response.function_call_arguments.done", {
                            "output_index": idx,
                            "item_id": item["id"],
                            "call_id": item["call_id"],
                            "arguments": item["arguments"],
                        })
                    else:
                        _emit("response.output_item.added", {"output_index": idx, "item": item})
                    _emit("response.output_item.done", {"output_index": idx, "item": item})
                _emit("response.completed", {"response": final_resp})
                try:
                    self.wfile.write(b"data: [DONE]\n\n")
                    self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError):
                    pass

            def _handle_chat(self, body: dict[str, Any]) -> None:
                tools = _normalize_tools(body.get("tools"))
                tool_choice = body.get("tool_choice")
                sys_text, turns = _render_chat_completions_turns(
                    body.get("messages") or [],
                    tools,
                    tool_choice=tool_choice,
                )
                asst_text, tool_calls, usage_est = bridge._worker.complete(sys_text, turns, tools, tool_choice=tool_choice)
                msg: dict[str, Any] = {"role": "assistant", "content": asst_text or None}
                if tool_calls:
                    msg["tool_calls"] = [
                        {
                            "id": f"call_{uuid4().hex[:12]}",
                            "type": "function",
                            "function": {
                                "name": tc["name"],
                                "arguments": json.dumps(tc["arguments"], ensure_ascii=False),
                            },
                        }
                        for tc in tool_calls
                    ]
                resp = {
                    "id": f"chatcmpl_{uuid4().hex[:16]}",
                    "object": "chat.completion",
                    "created": int(time.time()),
                    "model": bridge.cli_slug,
                    "choices": [{
                        "index": 0,
                        "message": msg,
                        "finish_reason": "tool_calls" if tool_calls else "stop",
                    }],
                    "usage": {
                        "prompt_tokens": int(usage_est.get("input_tokens", 1)),
                        "completion_tokens": int(usage_est.get("output_tokens", 1)),
                        "total_tokens": int(usage_est.get("total_tokens", 2)),
                    },
                }
                self._send_json(200, resp)

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        self.port = int(self._server.server_address[1])
        self._srv_thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._srv_thread.start()

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.port}/v1"

    @property
    def responses_url(self) -> str:
        return f"http://127.0.0.1:{self.port}/responses"

    def close(self) -> None:
        # Stop accepting new HTTP requests FIRST so no new handler enters _worker.complete() during teardown
        try:
            self._server.shutdown()
            self._server.server_close()
        except Exception:
            pass
        self._worker.close()

    def __enter__(self) -> "AgyResponsesBridge":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()
