"""Pluggable Vision-Language Model (VLM) backends for RUA-Arena.

Enables evaluating arbitrary foundation models on RUA-Arena without modifying
the simulator or harness protocol:
  - ``openai_compat``: Any OpenAI-compatible ``/v1/chat/completions`` endpoint
    (OpenAI API, Gemini OpenAI-compat, OpenRouter, vLLM, SGLang, Ollama, Qwen-VL, InternVL).
  - ``anthropic``: Native Anthropic Messages API (``/v1/messages``) for Claude models.
  - ``codex_oauth`` / ``agy_bridge``: Official Codex and sealed Antigravity backends.
"""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class ModelBackendConfig:
    """Resolved backend connection settings for a VLM."""

    provider: str  # "openai_compat" | "anthropic" | "codex_oauth" | "agy_bridge"
    model: str
    api_base: str = ""
    api_key: str = ""
    reasoning_effort: str = "medium"
    temperature: float = 0.0
    max_tokens: int = 2048
    timeout_s: float = 300.0


def resolve_backend(
    model: str,
    *,
    provider: str = "auto",
    api_base: str | None = None,
    api_key_env: str | None = None,
    reasoning_effort: str = "medium",
    temperature: float = 0.0,
    max_tokens: int = 2048,
    timeout_s: float = 300.0,
) -> ModelBackendConfig:
    """Resolve model provider, base URL, and API key from arguments or environment."""
    eff_base = (api_base or os.environ.get("RUA_API_BASE") or "").strip().rstrip("/")
    eff_provider = (provider or os.environ.get("RUA_MODEL_PROVIDER") or "auto").strip().lower()
    env_key_name = (api_key_env or os.environ.get("RUA_API_KEY_ENV") or "").strip()

    def _get_key(*candidates: str) -> str:
        for name in candidates:
            if name and os.environ.get(name):
                return os.environ[name].strip()
        return ""

    if eff_provider == "auto":
        if eff_base:
            eff_provider = "openai_compat"
        elif model.lower().startswith("claude-") and _get_key(env_key_name, "ANTHROPIC_API_KEY"):
            eff_provider = "anthropic"
        elif _get_key(env_key_name, "RUA_API_KEY", "OPENAI_API_KEY") and os.environ.get("RUA_USE_CODEX_OAUTH") != "1":
            eff_provider = "openai_compat"
        else:
            eff_provider = "codex_oauth"

    if eff_provider == "openai_compat":
        base = eff_base or "https://api.openai.com/v1"
        key = _get_key(env_key_name, "RUA_API_KEY", "OPENAI_API_KEY")
        return ModelBackendConfig(
            provider="openai_compat",
            model=model,
            api_base=base,
            api_key=key,
            reasoning_effort=reasoning_effort,
            temperature=temperature,
            max_tokens=max_tokens,
            timeout_s=timeout_s,
        )

    if eff_provider == "anthropic":
        base = eff_base or "https://api.anthropic.com/v1"
        key = _get_key(env_key_name, "RUA_API_KEY", "ANTHROPIC_API_KEY")
        return ModelBackendConfig(
            provider="anthropic",
            model=model,
            api_base=base,
            api_key=key,
            reasoning_effort=reasoning_effort,
            temperature=temperature,
            max_tokens=max_tokens,
            timeout_s=timeout_s,
        )

    return ModelBackendConfig(
        provider=eff_provider,
        model=model,
        api_base=eff_base,
        api_key=_get_key(env_key_name, "RUA_API_KEY"),
        reasoning_effort=reasoning_effort,
        temperature=temperature,
        max_tokens=max_tokens,
        timeout_s=timeout_s,
    )


def _convert_blocks_openai(blocks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Convert RUA-Arena input blocks (input_text / input_image) to OpenAI Vision format."""
    out: list[dict[str, Any]] = []
    for blk in blocks:
        btype = blk.get("type", "")
        if btype in ("input_text", "text"):
            out.append({"type": "text", "text": str(blk.get("text", ""))})
        elif btype in ("input_image", "image_url"):
            url = blk.get("image_url")
            if isinstance(url, dict):
                url = url.get("url", "")
            out.append({"type": "image_url", "image_url": {"url": str(url)}})
    return out


def _convert_blocks_anthropic(blocks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Convert RUA-Arena input blocks to Anthropic Messages API content blocks."""
    out: list[dict[str, Any]] = []
    for blk in blocks:
        btype = blk.get("type", "")
        if btype in ("input_text", "text"):
            out.append({"type": "text", "text": str(blk.get("text", ""))})
        elif btype in ("input_image", "image_url"):
            url = blk.get("image_url")
            if isinstance(url, dict):
                url = url.get("url", "")
            url_str = str(url)
            if url_str.startswith("data:") and ";base64," in url_str:
                header, b64_data = url_str.split(";base64,", 1)
                media_type = header.replace("data:", "", 1) or "image/jpeg"
                out.append(
                    {
                        "type": "image",
                        "source": {"type": "base64", "media_type": media_type, "data": b64_data},
                    }
                )
            else:
                out.append({"type": "image", "source": {"type": "url", "url": url_str}})
    return out


def build_openai_chat_payload(
    system_prompt: str,
    user_blocks: list[dict[str, Any]],
    cfg: ModelBackendConfig,
) -> dict[str, Any]:
    """Build a standard OpenAI-compatible /v1/chat/completions JSON body."""
    payload: dict[str, Any] = {
        "model": cfg.model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": _convert_blocks_openai(user_blocks)},
        ],
        "max_tokens": cfg.max_tokens,
    }
    if cfg.temperature is not None:
        payload["temperature"] = cfg.temperature
    if cfg.reasoning_effort and cfg.reasoning_effort != "none":
        # Accepted by OpenAI o/GPT-reasoning models and compatible gateways;
        # omitted cleanly if the caller explicitly sets reasoning_effort="none".
        if any(k in cfg.model.lower() for k in ("o1", "o3", "o4", "gpt-5", "gpt-6", "gemini", "thinking", "reason")):
            payload["reasoning_effort"] = cfg.reasoning_effort
    return payload


def build_anthropic_payload(
    system_prompt: str,
    user_blocks: list[dict[str, Any]],
    cfg: ModelBackendConfig,
) -> dict[str, Any]:
    """Build a native Anthropic /v1/messages JSON body."""
    return {
        "model": cfg.model,
        "system": system_prompt,
        "max_tokens": cfg.max_tokens,
        "temperature": cfg.temperature,
        "messages": [{"role": "user", "content": _convert_blocks_anthropic(user_blocks)}],
    }


class VLMClient:
    """Zero-dependency HTTP client for querying arbitrary VLMs with RGB observations."""

    def __init__(self, cfg: ModelBackendConfig) -> None:
        self.cfg = cfg

    @classmethod
    def from_env(
        cls,
        model: str,
        *,
        provider: str = "auto",
        api_base: str | None = None,
        api_key_env: str | None = None,
        reasoning_effort: str = "medium",
    ) -> "VLMClient":
        return cls(
            resolve_backend(
                model,
                provider=provider,
                api_base=api_base,
                api_key_env=api_key_env,
                reasoning_effort=reasoning_effort,
            )
        )

    def complete(
        self,
        system_prompt: str,
        user_blocks: list[dict[str, Any]],
        *,
        max_retries: int = 4,
    ) -> tuple[str, dict[str, int]]:
        """Query the configured VLM and return ``(text_output, token_usage)``."""
        if self.cfg.provider == "openai_compat":
            return self._call_openai_compat(system_prompt, user_blocks, max_retries=max_retries)
        if self.cfg.provider == "anthropic":
            return self._call_anthropic(system_prompt, user_blocks, max_retries=max_retries)
        raise ValueError(
            f"VLMClient.complete supports 'openai_compat' and 'anthropic' directly; "
            f"got provider={self.cfg.provider!r}."
        )

    def _post_json(
        self,
        url: str,
        payload: dict[str, Any],
        headers: dict[str, str],
        max_retries: int,
    ) -> dict[str, Any]:
        raw = json.dumps(payload).encode("utf-8")
        is_local = any(h in url for h in ("127.0.0.1", "localhost", "0.0.0.0"))
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({})) if is_local else None
        last_err: Exception | None = None
        for attempt in range(max_retries):
            try:
                req = urllib.request.Request(url, data=raw, headers=headers, method="POST")
                cm = opener.open(req, timeout=self.cfg.timeout_s) if opener else urllib.request.urlopen(req, timeout=self.cfg.timeout_s)
                with cm as resp:
                    return json.loads(resp.read().decode("utf-8"))
            except urllib.error.HTTPError as e:
                body = e.read().decode("utf-8", errors="replace")[:300]
                last_err = RuntimeError(f"HTTP {e.code} from {url}: {body}")
                if e.code in (400, 401, 403, 404):
                    raise last_err from e
            except Exception as e:
                last_err = e
            if attempt + 1 < max_retries:
                time.sleep(min(2.0 * (2**attempt), 20.0))
        raise RuntimeError(f"VLM request failed after {max_retries} attempts: {last_err}")

    def _call_openai_compat(
        self,
        system_prompt: str,
        user_blocks: list[dict[str, Any]],
        *,
        max_retries: int,
    ) -> tuple[str, dict[str, int]]:
        base = self.cfg.api_base.rstrip("/")
        url = base if base.endswith("/chat/completions") else f"{base}/chat/completions"
        headers = {"Content-Type": "application/json"}
        if self.cfg.api_key:
            headers["Authorization"] = f"Bearer {self.cfg.api_key}"
        payload = build_openai_chat_payload(system_prompt, user_blocks, self.cfg)
        data = self._post_json(url, payload, headers, max_retries=max_retries)
        choices = data.get("choices") or []
        if not choices:
            raise RuntimeError(f"Empty choices in OpenAI-compatible response: {str(data)[:240]}")
        msg = choices[0].get("message") or {}
        content = msg.get("content") or ""
        if isinstance(content, list):
            content = "".join(str(p.get("text", "")) for p in content if isinstance(p, dict))
        raw_usage = data.get("usage") or {}
        usage = {
            "input_tokens": int(raw_usage.get("prompt_tokens") or raw_usage.get("input_tokens") or 0),
            "output_tokens": int(raw_usage.get("completion_tokens") or raw_usage.get("output_tokens") or 0),
            "total_tokens": int(raw_usage.get("total_tokens") or 0),
        }
        return str(content), usage

    def _call_anthropic(
        self,
        system_prompt: str,
        user_blocks: list[dict[str, Any]],
        *,
        max_retries: int,
    ) -> tuple[str, dict[str, int]]:
        if not self.cfg.api_key:
            raise RuntimeError("Missing ANTHROPIC_API_KEY (or RUA_API_KEY) for Anthropic provider.")
        base = self.cfg.api_base.rstrip("/")
        url = base if base.endswith("/messages") else f"{base}/messages"
        headers = {
            "Content-Type": "application/json",
            "x-api-key": self.cfg.api_key,
            "anthropic-version": "2023-06-01",
        }
        payload = build_anthropic_payload(system_prompt, user_blocks, self.cfg)
        data = self._post_json(url, payload, headers, max_retries=max_retries)
        blocks = data.get("content") or []
        text = "".join(str(b.get("text", "")) for b in blocks if isinstance(b, dict) and b.get("type") == "text")
        raw_usage = data.get("usage") or {}
        in_tok = int(raw_usage.get("input_tokens") or 0)
        out_tok = int(raw_usage.get("output_tokens") or 0)
        usage = {
            "input_tokens": in_tok,
            "output_tokens": out_tok,
            "total_tokens": in_tok + out_tok,
        }
        return text, usage
