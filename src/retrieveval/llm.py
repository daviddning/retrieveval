"""Minimal OpenAI-compatible chat client (no SDK).

Default backend is OpenRouter (model z-ai/glm-5.3:free). Two quirks of the
free endpoint are handled here: reasoning is MANDATORY (completion tokens
include the reasoning, so max_tokens must budget for thinking + answer), and
the upstream shared pool is often saturated (429s are retried with the
provider's Retry-After, without consuming an attempt). Key comes from
OPENROUTER_API_KEY, from the environment or the repo .env (gitignored).
"""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from pathlib import Path

DEFAULT_MODEL = "z-ai/glm-5.3:free"
DEFAULT_BASE_URL = "https://openrouter.ai/api/v1"
MAX_RATE_LIMIT_RETRIES = 30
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


def chat(
    messages: list[dict],
    *,
    model: str = DEFAULT_MODEL,
    temperature: float = 0.0,
    max_tokens: int = 2500,
    json_mode: bool = False,
    attempts: int = 3,
    usage_out: dict | None = None,
) -> str:
    """Return the assistant message content for a chat completion.

    If usage_out is given, it is filled with the response's usage block plus
    the served model and provider (for cost accounting and reproducibility).
    """
    payload = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    if json_mode:
        payload["response_format"] = {"type": "json_object"}

    key = _setting("OPENROUTER_API_KEY")
    if not key:
        raise RuntimeError("OPENROUTER_API_KEY not set (environment or repo .env)")
    url = _setting("LLM_BASE_URL", DEFAULT_BASE_URL).rstrip("/") + "/chat/completions"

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
            with urllib.request.urlopen(req, timeout=180) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            if usage_out is not None:
                usage_out.clear()
                usage_out.update(
                    {
                        "usage": data.get("usage") or {},
                        "served_model": data.get("model") or model,
                        "provider": data.get("provider") or "",
                    }
                )
            return data["choices"][0]["message"]["content"] or ""
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", "replace")[:300]
            last_err = RuntimeError(f"HTTP {exc.code}: {body}")
            if exc.code == 429:
                # shared free pool is saturated upstream: honor Retry-After
                # and keep trying without consuming an attempt
                rate_limited += 1
                if rate_limited > MAX_RATE_LIMIT_RETRIES:
                    break
                time.sleep(_retry_after(exc))
                continue
        except (
            urllib.error.URLError,
            TimeoutError,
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
