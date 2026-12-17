"""Optional LLM: Claude (Anthropic) or Groq. Everything still works without one.

Note: the main advice comes from Hindsight `reflect`, which uses Hindsight's own model.
This LLM only enriches pasted logs and writes the generic "without memory" baseline.
"""
from __future__ import annotations

import json
import re
import time
from typing import Any, Dict, List, Optional

import httpx

from . import config

GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
ANTHROPIC_URL = "https://api.anthropic.com/v1/messages"


def provider() -> str:
    return config.llm_provider()


def available() -> bool:
    p = provider()
    return (p == "anthropic" and bool(config.anthropic_api_key())) or (p == "groq" and bool(config.groq_api_key()))


def label() -> str:
    p = provider()
    if p == "anthropic" and available():
        return f"Claude ({config.anthropic_model()})"
    if p == "groq" and available():
        return f"Groq ({config.groq_model()})"
    return "not set (optional)"


def _anthropic_request(messages: List[Dict[str, str]], temperature: float) -> httpx.Response:
    system = "\n".join(m["content"] for m in messages if m["role"] == "system")
    convo = [{"role": m["role"], "content": m["content"]} for m in messages if m["role"] != "system"]
    payload: Dict[str, Any] = {"model": config.anthropic_model(), "max_tokens": 1024,
                               "temperature": temperature, "messages": convo}
    if system:
        payload["system"] = system
    headers = {"x-api-key": config.anthropic_api_key(), "anthropic-version": "2023-06-01",
               "content-type": "application/json"}
    return httpx.post(ANTHROPIC_URL, json=payload, headers=headers, timeout=60.0)


def _anthropic_text(data: Dict[str, Any]) -> str:
    return "".join(b.get("text", "") for b in data.get("content", []) if b.get("type") == "text")


def _groq_request(messages: List[Dict[str, str]], temperature: float) -> httpx.Response:
    payload = {"model": config.groq_model(), "messages": messages, "temperature": temperature}
    headers = {"Authorization": f"Bearer {config.groq_api_key()}"}
    return httpx.post(GROQ_URL, json=payload, headers=headers, timeout=45.0)


def _groq_text(data: Dict[str, Any]) -> str:
    return data["choices"][0]["message"].get("content") or ""


last_error: Optional[str] = None


def chat(messages: List[Dict[str, str]], temperature: float = 0.2, retries: int = 2) -> Optional[str]:
    """Return the model's text, or None on any failure (callers have a fallback)."""
    global last_error
    if not available():
        return None
    is_claude = provider() == "anthropic"
    for attempt in range(retries + 1):
        try:
            r = _anthropic_request(messages, temperature) if is_claude else _groq_request(messages, temperature)
            if r.status_code == 200:
                text = (_anthropic_text(r.json()) if is_claude else _groq_text(r.json())).strip()
                last_error = None
                return text or None
            last_error = f"{provider()} HTTP {r.status_code}: {r.text[:200]}"
            if r.status_code in (429, 500, 502, 503, 529):
                time.sleep(1.5 * (attempt + 1))
                continue
            return None
        except Exception as exc:
            last_error = f"{provider()}: {exc}"
            time.sleep(1.0)
    return None


def extract_json(text: Optional[str]) -> Optional[Dict[str, Any]]:
    if not text:
        return None
    m = re.search(r"\{.*\}", text, re.DOTALL)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except json.JSONDecodeError:
        return None


def baseline_advice(plan_text: str) -> Optional[str]:
    """What a generic assistant says with NO access to the team's history."""
    return chat([
        {"role": "system", "content": "You are a generic ML assistant. You know nothing about this team's past "
                                       "experiments. Give 3 short, generic tips for the planned run. Max 70 words."},
        {"role": "user", "content": f"I am about to train: {plan_text}. Any advice?"},
    ])


def enrich_parse(log_text: str, found: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Ask the LLM to fill gaps a regex cannot (root cause, plain-English symptom)."""
    prompt = (
        "Read this ML training log. Reply with ONLY a JSON object with keys: model, dataset, optimizer, "
        "learning_rate (number), batch_size (number), epochs (number), symptom (one sentence), "
        "likely_root_cause (one sentence). Use null if unknown. Already detected: "
        + json.dumps(found) + "\n\nLOG:\n" + log_text[-6000:]
    )
    return extract_json(chat([{"role": "user", "content": prompt}]))


def transcribe_images(images: List[bytes], media_type: str = "image/png") -> Optional[str]:
    """Read scanned pages or photos of notes with Claude's vision. Returns None without a Claude key."""
    global last_error
    if provider() != "anthropic" or not available() or not images:
        return None
    import base64
    content: List[Dict[str, Any]] = []
    for img in images[:10]:
        content.append({"type": "image", "source": {"type": "base64", "media_type": media_type,
                                                    "data": base64.b64encode(img).decode()}})
    content.append({"type": "text", "text": "Transcribe all text on these pages exactly, in reading order. Keep tables as "
                                            "Markdown tables and 'Key: value' lines as they are. Output only the text."})
    payload = {"model": config.anthropic_model(), "max_tokens": 4096, "messages": [{"role": "user", "content": content}]}
    headers = {"x-api-key": config.anthropic_api_key(), "anthropic-version": "2023-06-01", "content-type": "application/json"}
    try:
        r = httpx.post(ANTHROPIC_URL, json=payload, headers=headers, timeout=120.0)
        if r.status_code == 200:
            return _anthropic_text(r.json()).strip() or None
        last_error = f"anthropic HTTP {r.status_code}: {r.text[:200]}"
    except Exception as exc:
        last_error = f"anthropic: {exc}"
    return None
