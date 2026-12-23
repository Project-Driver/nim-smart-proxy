"""Opt-in zero-dependency outbound PII & secret redaction shield.

Scrubbed before messages are forwarded to cloud NVIDIA NIM, so no secret text
ever leaves this process. Enabled via REDACT_SECRETS=true.

Every redaction uses a typed placeholder so the model still receives a valid
message shape while the secret never reaches NIM:

  [REDACTED_API_KEY]     API keys / bearer tokens / JWTs
  [REDACTED_EMAIL]       email addresses
  [REDACTED_SSN]         US social security numbers
  [REDACTED_CARD]        credit card numbers (Luhn-checked, 13-16 digits)
  [REDACTED_PRIVATE_IP]  RFC1918 private IPv4 addresses

Redaction counts are tracked in memory and exposed through /health and
/metrics. This module never logs secret text and stores nothing durable.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, Optional

# --------------------------------------------------------------------------- patterns

_API_KEY_PATTERNS = [
    # sk-... OpenAI / Anthropic style keys
    re.compile(r"\bsk-[A-Za-z0-9]{20,}\b"),
    # ghp_ / github_pat_ GitHub tokens
    re.compile(r"\bgh[pousr]_[A-Za-z0-9]{36,}\b"),
    re.compile(r"\bgithub_pat_[A-Za-z0-9_]{20,}\b"),
    # AWS access key ids
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    # NVIDIA nvapi- keys
    re.compile(r"\bnvapi-[A-Za-z0-9\-]{20,}\b"),
    # Bearer / JWT tokens (three dot-separated base64url segments)
    re.compile(r"\bBearer\s+[A-Za-z0-9_\-]+\.[A-Za-z0-9_\-]+\.[A-Za-z0-9_\-]+\b"),
    re.compile(r"\b[A-Za-z0-9_\-]{10,}\.[A-Za-z0-9_\-]{10,}\.[A-Za-z0-9_\-]{10,}\b"),
]

_EMAIL_PATTERN = re.compile(
    r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b"
)

_SSN_PATTERN = re.compile(r"\b\d{3}[\-\s]?\d{2}[\-\s]?\d{4}\b")

_CARD_PATTERN = re.compile(r"\b(?:\d[\s\-]?){13,16}\b")

_PRIVATE_IP_PATTERN = re.compile(
    r"\b(?:"
    r"10\.\d{1,3}\.\d{1,3}\.\d{1,3}|"
    r"172\.(?:1[6-9]|2[0-9]|3[01])\.\d{1,3}\.\d{1,3}|"
    r"192\.168\.\d{1,3}\.\d{1,3}"
    r")\b"
)

_PLACEHOLDERS = {
    "api_key": "[REDACTED_API_KEY]",
    "email": "[REDACTED_EMAIL]",
    "ssn": "[REDACTED_SSN]",
    "card": "[REDACTED_CARD]",
    "private_ip": "[REDACTED_PRIVATE_IP]",
}


def _luhn_valid(digits: str) -> bool:
    """Return True if *digits* passes the Luhn checksum."""
    total = 0
    reverse = digits[::-1]
    for i, ch in enumerate(reverse):
        n = int(ch)
        if i % 2 == 1:
            n *= 2
            if n > 9:
                n -= 9
        total += n
    return total % 10 == 0


def _redact_card(match: "re.Match[str]") -> str:
    raw = match.group(0)
    digits = re.sub(r"\D", "", raw)
    if 13 <= len(digits) <= 16 and _luhn_valid(digits):
        return _PLACEHOLDERS["card"]
    return raw


def redact_text(text: str) -> str:
    """Return *text* with every detectable secret replaced by a typed placeholder."""
    if not text:
        return text

    # Order matters: most specific / longest matches first so nested patterns
    # (e.g. a key inside a URL) are not partially redacted.
    result = text
    for pattern in _API_KEY_PATTERNS:
        result = pattern.sub(_PLACEHOLDERS["api_key"], result)
    result = _EMAIL_PATTERN.sub(_PLACEHOLDERS["email"], result)
    result = _SSN_PATTERN.sub(_PLACEHOLDERS["ssn"], result)
    result = _CARD_PATTERN.sub(_redact_card, result)
    result = _PRIVATE_IP_PATTERN.sub(_PLACEHOLDERS["private_ip"], result)
    return result


@dataclass
class RedactionStats:
    """In-memory counters for /health and /metrics."""

    api_key: int = 0
    email: int = 0
    ssn: int = 0
    card: int = 0
    private_ip: int = 0

    @property
    def total(self) -> int:
        return (
            self.api_key
            + self.email
            + self.ssn
            + self.card
            + self.private_ip
        )

    def as_dict(self) -> Dict[str, int]:
        return {
            "api_key": self.api_key,
            "email": self.email,
            "ssn": self.ssn,
            "card": self.card,
            "private_ip": self.private_ip,
            "total": self.total,
        }


@dataclass
class RedactionShield:
    """Stateful redaction shield. Not thread-safe; serialized by the event loop."""

    enabled: bool = False
    stats: RedactionStats = field(default_factory=RedactionStats)

    def redact(self, text: str) -> str:
        """Redact *text* when enabled; otherwise return it unchanged."""
        if not self.enabled or not text:
            return text

        result = text

        # api keys
        for pattern in _API_KEY_PATTERNS:
            found = len(pattern.findall(result))
            if found:
                result = pattern.sub(_PLACEHOLDERS["api_key"], result)
                self.stats.api_key += found
        found = len(_EMAIL_PATTERN.findall(result))
        if found:
            result = _EMAIL_PATTERN.sub(_PLACEHOLDERS["email"], result)
            self.stats.email += found
        found = len(_SSN_PATTERN.findall(result))
        if found:
            result = _SSN_PATTERN.sub(_PLACEHOLDERS["ssn"], result)
            self.stats.ssn += found
        # cards need Luhn validation before counting
        cards = 0

        def _count_card(m: "re.Match[str]") -> str:
            nonlocal cards
            raw = m.group(0)
            digits = re.sub(r"\D", "", raw)
            if 13 <= len(digits) <= 16 and _luhn_valid(digits):
                cards += 1
                return _PLACEHOLDERS["card"]
            return raw

        result = _CARD_PATTERN.sub(_count_card, result)
        self.stats.card += cards
        found = len(_PRIVATE_IP_PATTERN.findall(result))
        if found:
            result = _PRIVATE_IP_PATTERN.sub(_PLACEHOLDERS["private_ip"], result)
            self.stats.private_ip += found

        return result

    def snapshot(self) -> Dict[str, int]:
        return self.stats.as_dict()


def redact_messages(
    messages: Optional[list], shield: RedactionShield
) -> Optional[list]:
    """Redact the content field of every message in *messages*."""
    if messages is None or not shield.enabled:
        return messages
    cleaned: list = []
    for message in messages:
        if not isinstance(message, dict):
            cleaned.append(message)
            continue
        item = dict(message)
        content = item.get("content")
        if isinstance(content, str):
            item["content"] = shield.redact(content)
        elif isinstance(content, list):
            item["content"] = _redact_content_list(content, shield)
        cleaned.append(item)
    return cleaned


def _redact_content_list(
    content: list, shield: RedactionShield
) -> list:
    cleaned: list = []
    for part in content:
        if not isinstance(part, dict):
            cleaned.append(part)
            continue
        item = dict(part)
        text = item.get("text")
        if isinstance(text, str):
            item["text"] = shield.redact(text)
        cleaned.append(item)
    return cleaned


__all__ = [
    "redact_text",
    "redact_messages",
    "RedactionShield",
    "RedactionStats",
    "_luhn_valid",
]
