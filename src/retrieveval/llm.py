"""Minimal OpenAI-compatible chat client (no SDK).

deepseek-flash via the DeepSeek API by default, thinking disabled (fast,
cheap, deterministic answers). Usage (tokens, served model, provider) is
captured per call for the cost-accuracy study. Key/base URL come from the
provider's env vars (DEEPSEEK_API_KEY / DEEPSEEK_BASE_URL, or
OPENROUTER_API_KEY / OPENROUTER_BASE_URL), from the environment or the repo
.env (gitignored). Network-level failures (server disconnects on huge
prompts, resets, DNS) retry like any other transient error.
"""

from __future__ import annotations

import http.client
import json
import os
import time
import urllib.error
import urllib.request
from pathlib import Path

DEFAULT_MODEL = "deepseek-flash"
DEFAULT_BASE_URL = "https://api.deepseek.com/v1"
MAX_RATE_LIMIT_RETRIES = 30
# provider -> (api key env var, default base url, base url env var)
PROVIDERS = {
    "deepseek": ("DEEPSEEK_API_KEY", DEFAULT_BASE_URL, "DEEPSEEK_BASE_URL"),
    "openrouter": (
        "OPENROUTER_API_KEY",
        "https://openrouter.ai/api/v1",
        "OPENROUTER_BASE_URL",
    ),
}
_ENV_PATH = Path(__file__).resolve().parents[2] / ".env"


def _dotenv() -> dict[str, str]:
    out: dict[str, str] = {}
    if _ENV_PATH.is_file():
        for line in _ENV_PATH.read_text(encoding="utf-8").splitlines():
            if "=" in line and not line.lstrip().startswith("#"):
                key, val = line.split("=", 1)
                out[key.strip()] = val.strip().strip('"').strip("'")
    return out


def _setting(name: str, default: str = "") -> str:
    value = os.environ.get(name, "").strip()
    return value if value else _dotenv().get(name, default)


def _retry_after(exc: urllib.error.HTTPError) -> float:
    try:
        return max(5.0, float(exc.headers.get("Retry-After", "5")))
    except (TypeError, ValueError):
        return 5.0


def chat_turn(
    messages: list[dict],
    *,
    model: str = DEFAULT_MODEL,
    provider: str = "deepseek",
    temperature: float = 0.0,
    max_tokens: int = 2500,
    json_mode: bool = False,
    thinking: bool = False,
    tools: list[dict] | None = None,
    attempts: int = 3,
    max_rate_limit_retries: int = MAX_RATE_LIMIT_RETRIES,
    usage_out: dict | None = None,
    timeout: float = 600.0,
) -> dict:
    """Return the full assistant message: {"content": str, "tool_calls": list | None}.

    Same retry/usage contract as chat(); `tools` enables OpenAI-style function
    calling (supported by deepseek-flash). If usage_out is given, it is filled
    with the response's usage block plus the served model and provider (for
    cost accounting and reproducibility).
    timeout is the socket timeout: million-token prefills can take minutes
    before the first response byte, so the default is generous.
    """
    if provider not in PROVIDERS:
        raise ValueError(f"unknown provider {provider!r}")
    key_var, default_url, base_var = PROVIDERS[provider]
    payload = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    if provider == "deepseek":
        # DeepSeek-specific switch; OpenRouter normalizes its own reasoning knobs.
        payload["thinking"] = {"type": "enabled" if thinking else "disabled"}
    if json_mode:
        payload["response_format"] = {"type": "json_object"}
    if tools:
        payload["tools"] = tools

    key = _setting(key_var)
    if not key:
        raise RuntimeError(f"{key_var} not set (environment or repo .env)")
    url = _setting(base_var, default_url).rstrip("/") + "/chat/completions"

    last_err: Exception | None = None
    attempt = 0
    rate_limited = 0
    while attempt < attempts:
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            if usage_out is not None:
                usage_out.clear()
                usage_out.update(
                    {
                        "usage": data.get("usage") or {},
                        "served_model": data.get("model") or model,
                        "provider": provider,
                    }
                )
            message = data["choices"][0]["message"]
            return {
                "content": message.get("content") or "",
                "tool_calls": message.get("tool_calls") or None,
            }
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", "replace")[:300]
            last_err = RuntimeError(f"HTTP {exc.code}: {body}")
            if exc.code in (400, 401, 403, 404):
                break  # deterministic client errors: retrying cannot help
            if exc.code == 429:
                rate_limited += 1
                if rate_limited > max_rate_limit_retries:
                    break
                time.sleep(_retry_after(exc))
                continue
        except (
            OSError,  # URLError, timeouts, resets, RemoteDisconnected, DNS...
            http.client.HTTPException,
            json.JSONDecodeError,
            KeyError,
            IndexError,
        ) as exc:
            last_err = exc
        attempt += 1
        time.sleep(2 * attempt)
    raise RuntimeError(
        f"chat failed after {attempts} attempts ({rate_limited} rate-limit retries): {last_err}"
    )


def chat(
    messages: list[dict],
    *,
    model: str = DEFAULT_MODEL,
    provider: str = "deepseek",
    temperature: float = 0.0,
    max_tokens: int = 2500,
    json_mode: bool = False,
    thinking: bool = False,
    attempts: int = 3,
    max_rate_limit_retries: int = MAX_RATE_LIMIT_RETRIES,
    usage_out: dict | None = None,
    timeout: float = 600.0,
) -> str:
    """Return the assistant message content for a chat completion (see chat_turn)."""
    return chat_turn(
        messages,
        model=model,
        provider=provider,
        temperature=temperature,
        max_tokens=max_tokens,
        json_mode=json_mode,
        thinking=thinking,
        attempts=attempts,
        max_rate_limit_retries=max_rate_limit_retries,
        usage_out=usage_out,
        timeout=timeout,
    )["content"]
