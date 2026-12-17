"""Setup check: are the keys in .env real, and do Hindsight and the LLM actually answer?

Used by `python -m scripts.check_setup` and the "Check setup" button on the Dashboard.
It uses a separate, temporary memory bank so it never touches the team's memory.
"""
from __future__ import annotations

import time
import uuid
from typing import Any, Dict, List

from . import config, ledger, llm


def _step(name: str, fn) -> Dict[str, Any]:
    t = time.time()
    try:
        detail = fn()
        return {"name": name, "ok": True, "detail": detail, "seconds": round(time.time() - t, 2)}
    except Exception as exc:  # report every failure in plain words
        return {"name": name, "ok": False, "detail": _explain(exc), "seconds": round(time.time() - t, 2)}


def _explain(exc: Exception) -> str:
    text = str(exc)
    low = text.lower()
    if "401" in low or "unauthorized" in low or "invalid" in low and "key" in low:
        return f"The key was rejected. Copy it again from the provider's dashboard. ({text[:160]})"
    if "403" in low:
        return f"Access refused (403). The key may lack permission, or a network rule blocks this host. ({text[:160]})"
    if "402" in low or "credit" in low or "billing" in low or "balance" in low:
        return f"Out of credits. Add credit in the provider's billing page. ({text[:160]})"
    if "timed out" in low or "timeout" in low:
        return f"No answer in time. Check your internet connection. ({text[:160]})"
    if "name or service not known" in low or "nodename" in low or "connect" in low:
        return f"Could not reach the server. Check HINDSIGHT_BASE_URL and your internet connection. ({text[:160]})"
    return text[:300]


def run(full: bool = True) -> Dict[str, Any]:
    steps: List[Dict[str, Any]] = []
    steps.append(_step("Local ledger", lambda: f"{ledger.count_runs()} runs, {len(ledger.list_documents())} documents"))

    if not config.hindsight_api_key():
        steps.append({"name": "Hindsight key", "ok": False, "seconds": 0,
                      "detail": "HINDSIGHT_API_KEY is empty in .env. The app is using the local fallback."})
    else:
        from hindsight_client import Hindsight
        client = Hindsight(base_url=config.hindsight_base_url(), api_key=config.hindsight_api_key(), timeout=60.0)
        bank = f"runmemory-check-{uuid.uuid4().hex[:6]}"
        steps.append(_step("Hindsight reachable", lambda: (client.list_memories(bank_id=config.hindsight_bank(), limit=1), "connected, key accepted")[1]))
        if not steps[-1]["ok"]:
            try:
                client.close()
            except Exception:
                pass
            return {"ok": False, "steps": steps}
        if full:
            steps.append(_step("Create a temporary bank", lambda: (client.create_bank(bank_id=bank, name="setup check"), bank)[1]))
            steps.append(_step("retain", lambda: (client.retain(
                bank_id=bank, content="Arjun trained resnet18 on cifar-100 with Adam lr 3e-4; it reached 68.9% accuracy.",
                document_id="check-1"), "stored one memory")[1]))
            steps.append(_step("recall", lambda: f"{len(client.recall(bank_id=bank, query='resnet18 cifar-100 accuracy').results or [])} memories found"))
            steps.append(_step("reflect", lambda: (client.reflect(bank_id=bank, query='What accuracy did resnet18 reach on cifar-100?').text or "")[:160]))
            steps.append(_step("Delete the temporary bank", lambda: (client.delete_bank(bank_id=bank), "cleaned up")[1]))
        bank_id = config.hindsight_bank()
        steps.append(_step(f"Team bank '{bank_id}'", lambda: f"{client.list_memories(bank_id=bank_id, limit=1).total} memories stored"))
        try:
            client.close()
        except Exception:
            pass

    if llm.available():
        steps.append(_step(f"LLM ({llm.label()})", lambda: (llm.chat([{"role": "user", "content": "Reply with the single word OK."}], retries=0)
                                                           or (_ for _ in ()).throw(RuntimeError(llm.last_error or "no answer")))[:40]))
    else:
        steps.append({"name": "LLM", "ok": True, "seconds": 0,
                      "detail": "No Claude or Groq key set (optional). Rule-based reading is used."})
    return {"ok": all(s["ok"] for s in steps), "steps": steps}
