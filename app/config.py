"""Settings. Reads environment variables, and a .env file in the project root."""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _load_env() -> None:
    path = ROOT / ".env"
    if not path.exists():
        return
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


_load_env()


def get(name: str, default: str = "") -> str:
    return os.environ.get(name, default).strip()


def hindsight_api_key() -> str:
    return get("HINDSIGHT_API_KEY")


def hindsight_base_url() -> str:
    return get("HINDSIGHT_BASE_URL", "https://api.hindsight.vectorize.io")


def hindsight_bank() -> str:
    return get("HINDSIGHT_BANK_ID", "runmemory-team")


def anthropic_api_key() -> str:
    return get("ANTHROPIC_API_KEY")


def anthropic_model() -> str:
    return get("ANTHROPIC_MODEL", "claude-sonnet-5-5")


def llm_provider() -> str:
    """'anthropic' or 'groq'. Set LLM_PROVIDER to force one; otherwise Claude wins if its key is set."""
    forced = get("LLM_PROVIDER").lower()
    if forced in ("anthropic", "groq"):
        return forced
    if anthropic_api_key():
        return "anthropic"
    if groq_api_key():
        return "groq"
    return "none"


def groq_api_key() -> str:
    return get("GROQ_API_KEY")


def groq_model() -> str:
    return get("GROQ_MODEL", "openai/gpt-oss-120b")


def db_path() -> Path:
    custom = get("DB_PATH")
    if custom:
        return Path(custom)
    data = ROOT / "data"
    data.mkdir(exist_ok=True)
    return data / "ledger.db"
