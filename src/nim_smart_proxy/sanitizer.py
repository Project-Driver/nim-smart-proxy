"""Sanitize NVIDIA NIM / OpenAI-compatible usage dicts and SSE line payloads.

NVIDIA's usage object sometimes carries bogus fields such as ``cached_tokens``
that have no meaning for our clients, and occasionally an inflated
``prompt_tokens`` that dwarfs the actual request size. This module strips
unrecognized usage keys, drops ``cached_tokens`` always, caps
``prompt_tokens`` at the request's declared max_tokens plus a small headroom,
and guarantees total_tokens stays consistent.

It never touches messages, images, tool definitions, or any prompt text: only
the numeric usage envelope that the proxy forwards back to callers.
"""

from __future__ import annotations

from typing import Any, Dict, Optional

# Keys the proxy is allowed to forward from the upstream usage object.
ALLOWED_USAGE_KEYS = {"prompt_tokens", "completion_tokens", "total_tokens"}

# Bogus cached token field NVIDIA sometimes emits; always stripped.
BOGUS_KEYS = {"cached_tokens"}

# Headroom beyond declared max_tokens before we treat prompt_tokens as inflated.
PROMPT_HEADROOM = 64


def sanitize_usage(
    usage: Optional[Dict[str, Any]],
    max_tokens: Optional[int] = None,
) -> Dict[str, int]:
    """Return a cleaned usage dict with only prompt/completion/total tokens.

    * ``cached_tokens`` is always removed.
    * Any key not in ALLOWED_USAGE_KEYS is dropped.
    * Missing keys default to 0.
    * If ``prompt_tokens`` exceeds ``max_tokens + headroom`` it is capped.
    * ``total_tokens`` is recomputed as prompt + completion when the upstream
      value looks inconsistent.
    """
    cleaned: Dict[str, int] = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
    if not isinstance(usage, dict):
        return cleaned

    prompt = int(usage.get("prompt_tokens", 0) or 0)
    completion = int(usage.get("completion_tokens", 0) or 0)
    total = int(usage.get("total_tokens", 0) or 0)

    if max_tokens is not None and prompt > int(max_tokens) + PROMPT_HEADROOM:
        prompt = int(max_tokens) + PROMPT_HEADROOM

    if total < 0:
        total = 0
    if total != prompt + completion:
        total = prompt + completion

    cleaned["prompt_tokens"] = prompt
    cleaned["completion_tokens"] = completion
    cleaned["total_tokens"] = total
    return cleaned


def sanitize_sse_line(line: str, max_tokens: Optional[int] = None) -> str:
    """Sanitize a single SSE ``data: {...}`` line's usage field in place.

    Lines that are not JSON, do not carry ``usage``, or fail to parse are
    returned unchanged. The rest of the JSON payload is preserved verbatim.
    """
    if not line.startswith("data:"):
        return line
    payload = line[len("data:"):].strip()
    if not payload:
        return line
    try:
        import json

        obj = json.loads(payload)
    except (ValueError, TypeError):
        return line
    if not isinstance(obj, dict) or "usage" not in obj:
        return line
    usage = obj.get("usage")
    if not isinstance(usage, dict):
        return line
    max_tokens_value: Optional[int] = None
    if isinstance(obj.get("max_tokens"), (int, float)):
        max_tokens_value = int(obj["max_tokens"])
    elif max_tokens is not None:
        max_tokens_value = max_tokens
    obj["usage"] = sanitize_usage(usage, max_tokens_value)
    try:
        return "data: " + json.dumps(obj, separators=(",", ":"))
    except (TypeError, ValueError):
        return line
