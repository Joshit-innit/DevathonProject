"""Removes secrets (API keys, tokens, passwords) from code, logs and documents before they are stored.

Colab cells often contain keys like `openai.api_key = "sk-..."` or `wandb.login(key=...)`. Nothing that
looks like a secret should reach the shared memory, so every piece of text passes through here first.
"""
from __future__ import annotations

import re
from typing import Tuple

MASK = "[REDACTED]"

# (label, pattern). Order matters: specific formats first, generic assignments last.
PATTERNS = [
    ("private key", re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----[\s\S]*?-----END [A-Z ]*PRIVATE KEY-----")),
    ("Anthropic key", re.compile(r"\bsk-ant-[A-Za-z0-9_\-]{10,}")),
    ("OpenAI key", re.compile(r"\bsk-(?:proj-|svcacct-)?[A-Za-z0-9_\-]{20,}")),
    ("Hindsight key", re.compile(r"\bhsk_[A-Za-z0-9_\-]{10,}")),
    ("Groq key", re.compile(r"\bgsk_[A-Za-z0-9]{10,}")),
    ("Hugging Face token", re.compile(r"\bhf_[A-Za-z0-9]{20,}")),
    ("GitHub token", re.compile(r"\b(?:gh[pousr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,})")),
    ("AWS access key", re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b")),
    ("Slack token", re.compile(r"\bxox[abprs]-[A-Za-z0-9-]{10,}")),
    ("Google API key", re.compile(r"\bAIza[0-9A-Za-z_\-]{30,}")),
    ("Band key", re.compile(r"\bthnv_[A-Za-z0-9_\-]{10,}")),
    ("bearer token", re.compile(r"(?i)(bearer\s+)[A-Za-z0-9._\-]{20,}")),
    ("password in URL", re.compile(r"(?i)\b([a-z][a-z0-9+.-]*://[^\s:/@]+:)[^\s@/]{3,}(@)")),
    ("W&B key", re.compile(r"(?i)(wandb\.login\(\s*(?:key\s*=\s*)?['\"])[0-9a-f]{40}(['\"])")),
    ("secret assignment", re.compile(
        r"(?i)\b([\w.]*(?:api[_-]?key|apikey|secret|token|passwd|password|access[_-]?key|auth|credential)s?[\w.]*"
        r"\s*(?:=|:)\s*['\"]?)([^'\"\s,)]{8,})(['\"]?)")),
]


def redact(text: str) -> Tuple[str, int]:
    """Return (clean text, number of secrets removed)."""
    if not text:
        return text or "", 0
    count = 0

    def sub(pattern: re.Pattern, label: str, s: str) -> str:
        nonlocal count

        def repl(m: re.Match) -> str:
            nonlocal count
            groups = m.groups()
            if label == "secret assignment":
                value = groups[1]
                if value.startswith(MASK) or re.fullmatch(r"(?:os\.environ|os\.getenv|userdata\.get|getpass|input|None|True|False)\b.*", value) \
                        or value.isupper() and "_" in value:  # env var names like OPENAI_API_KEY are not secrets
                    return m.group(0)
                count += 1
                return groups[0] + MASK + groups[2]
            count += 1
            if label in ("bearer token",):
                return groups[0] + MASK
            if label in ("password in URL", "W&B key"):
                return groups[0] + MASK + groups[1]
            return MASK
        return pattern.sub(repl, s)

    for label, pattern in PATTERNS:
        text = sub(pattern, label, text)
    return text, count
