"""The memory layer. Hindsight is the real backend; a local fallback keeps the demo alive without a key."""
from __future__ import annotations

import re
from datetime import datetime
from typing import Any, Dict, List, Optional

from . import auth, config, ledger


def run_to_text(run: Dict[str, Any]) -> str:
    """Write a run as plain sentences. Hindsight extracts facts from natural language."""
    when = (run.get("created_at") or "")[:10]
    label = f" ({run['name']})" if run.get("name") else ""
    parts = [f"Training run {run['run_id']}{label} by {run.get('author', 'unknown')} on {when}."]
    if run.get("task"):
        parts.append(f"Task: {run['task']}.")
    setup = []
    if run.get("model"):
        setup.append(f"model {run['model']}")
    if run.get("dataset"):
        setup.append(f"dataset {run['dataset']}")
    if run.get("optimizer"):
        setup.append(f"optimizer {run['optimizer']}")
    if run.get("learning_rate"):
        setup.append(f"learning rate {run['learning_rate']:g}")
    if run.get("batch_size"):
        setup.append(f"batch size {run['batch_size']}")
    if run.get("epochs"):
        setup.append(f"{run['epochs']} epochs")
    if run.get("gpu"):
        setup.append(f"GPU {run['gpu']}")
    if setup:
        parts.append("Setup: " + ", ".join(setup) + ".")
    if run.get("status") == "success":
        parts.append("Outcome: the run succeeded.")
    else:
        parts.append(f"Outcome: the run {run.get('status', 'failed')} with failure type {run.get('failure_type')}.")
    if run.get("symptom"):
        parts.append(f"Symptom: {run['symptom']}.")
    if run.get("root_cause"):
        parts.append(f"Root cause: {run['root_cause']}.")
    if run.get("techniques"):
        parts.append("Techniques used: " + ", ".join(run["techniques"]) + ".")
    if run.get("gpu_hours"):
        parts.append(f"Training cost: {run['gpu_hours']:g} GPU-hours.")
    if run.get("checkpoint"):
        parts.append(f"Trained model saved at: {run['checkpoint']}.")
    if run.get("parent_model"):
        parts.append(f"Fine-tuned from: {run['parent_model']}.")
    if run.get("doc_ids"):
        parts.append("Documented in: " + ", ".join(run["doc_ids"]) + ".")
    if run.get("fix"):
        how = (f" (detected automatically by comparing with the follow-up run {run['fixed_by']})"
               if run.get("fix_source") == "auto" and run.get("fixed_by") else "")
        parts.append(f"Fix that worked{how}: {run['fix']}.")
    for t in run.get("tried") or []:
        parts.append(f"Attempt that did NOT fix it: {t}.")
    if run.get("follows"):
        parts.append(f"This run was a follow-up attempt after {run['follows']}.")
    metrics = run.get("metrics") or {}
    if metrics:
        parts.append("Metrics: " + ", ".join(f"{k}={v}" for k, v in metrics.items()) + ".")
    if run.get("notes"):
        parts.append(f"Notes: {run['notes']}")
    return " ".join(parts)


def _parse_dt(value: Optional[str]) -> Optional[datetime]:
    if not value:
        return None
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None


def document_to_text(doc: Dict[str, Any], limit: int = 60_000) -> str:
    head = (f"Document {doc['doc_id']} titled '{doc.get('title')}' ({doc.get('kind')}), uploaded by "
            f"{doc.get('uploaded_by', 'unknown')} on {(doc.get('created_at') or '')[:10]}.")
    if doc.get("model_ids"):
        head += " It documents training runs: " + ", ".join(doc["model_ids"]) + "."
    if doc.get("datasets"):
        head += " Datasets mentioned: " + ", ".join(doc["datasets"]) + "."
    if doc.get("people"):
        head += " People mentioned: " + ", ".join(doc["people"]) + "."
    return head + "\n\n" + (doc.get("text") or "")[:limit]


_STOP = {"the", "a", "an", "of", "on", "in", "for", "to", "we", "do", "is", "and", "or", "with", "what", "our",
         "have", "has", "any", "which", "how", "did", "does", "model", "models", "run", "runs", "about"}


def _words(text: str) -> set:
    return {w for w in re.findall(r"[a-z0-9][a-z0-9.\-]*", text.lower()) if w not in _STOP}


class LocalMemory:
    """No-key fallback: ranks runs and documents by word overlap. No reasoning, no fact graph."""

    name = "local"
    label = "Local fallback (no Hindsight key set)"

    def ensure_bank(self) -> None:
        return None

    def retain_run(self, run: Dict[str, Any], bulk: bool = False) -> None:
        return None  # the ledger already stores it

    def retain_document(self, doc: Dict[str, Any]) -> None:
        return None

    def recall(self, query: str, limit: int = 6) -> List[Dict[str, Any]]:
        q = _words(query)
        scored = []
        for run in ledger.list_runs():
            text = run_to_text(run)
            overlap = len(q & _words(text))
            if overlap:
                scored.append((overlap, {"text": text, "type": "experience", "run_id": run["run_id"]}))
        for doc in ledger.list_documents():
            body = document_to_text(doc, 20_000)
            words = _words(body)
            overlap = len(q & words)
            if overlap:
                # show the paragraph that matches best, not the whole document
                paras = [p.strip() for p in re.split(r"\n\s*\n", doc.get("text") or "") if p.strip()]
                best = max(paras, key=lambda p: len(q & _words(p)), default=doc.get("summary", ""))
                scored.append((overlap + 1, {"text": f"[{doc.get('title')}] " + re.sub(r"\s+", " ", best)[:400],
                                             "type": "document", "doc_id": doc["doc_id"]}))
        scored.sort(key=lambda t: -t[0])
        return [m for _, m in scored[:limit]]

    def reflect(self, query: str, context: Optional[str] = None) -> Optional[str]:
        return None


class HindsightMemory:
    """Stores each run with `retain`, searches with `recall`, reasons with `reflect`."""

    name = "hindsight"

    def __init__(self, client: Any = None) -> None:
        self.bank_id = config.hindsight_bank()
        self.base_url = config.hindsight_base_url()
        self.label = f"Hindsight ({self.base_url.replace('https://', '')}, bank '{self.bank_id}')"
        self._client = client
        self._bank_ready = False

    @property
    def client(self) -> Any:
        if self._client is None:
            from hindsight_client import Hindsight  # imported late so the app starts without it
            self._client = Hindsight(base_url=self.base_url, api_key=config.hindsight_api_key(), timeout=60.0)
        return self._client

    def ensure_bank(self) -> None:
        if self._bank_ready:
            return
        try:
            self.client.create_bank(
                bank_id=self.bank_id,
                name="RunMemory team bank",
                mission=("Remember every ML model this organization has trained and every document about them: "
                         "the setup (model, dataset, optimizer, learning rate, batch size, GPU), results, cost in "
                         "GPU-hours, where the trained model is saved, who owns it, whether it failed, the root cause "
                         "and the fix that worked. Use it to stop people retraining models that already exist and "
                         "to warn them before they repeat a past mistake."),
            )
        except Exception:
            pass  # most likely it already exists; retain/recall will surface real errors
        self._bank_ready = True

    def retain_run(self, run: Dict[str, Any], bulk: bool = False) -> None:
        self.ensure_bank()
        kwargs: Dict[str, Any] = dict(
            bank_id=self.bank_id,
            content=run_to_text(run),
            context="ML training run log from a team experiment tracker",
            document_id=run["run_id"],  # same id later = the lesson replaces the old version
            metadata={
                "run_id": str(run["run_id"]), "author": str(run.get("author", "")),
                "status": str(run.get("status", "")), "failure_type": str(run.get("failure_type", "")),
                "model": str(run.get("model", "")), "dataset": str(run.get("dataset", "")),
            },
            retain_async=bulk,
            tags=auth.memory_tags(run),
        )
        ts = _parse_dt(run.get("created_at"))
        if ts is not None:
            kwargs["timestamp"] = ts
        self.client.retain(**kwargs)

    def retain_document(self, doc: Dict[str, Any]) -> None:
        """The whole document goes into the bank. Hindsight extracts its facts and links the entities
        (models, datasets, people) to everything else it already knows: that is the documentation graph."""
        self.ensure_bank()
        kwargs: Dict[str, Any] = dict(
            bank_id=self.bank_id,
            content=document_to_text(doc),
            context=f"internal ML model documentation ({doc.get('kind', 'document')})",
            document_id=doc["doc_id"],
            metadata={"doc_id": str(doc["doc_id"]), "title": str(doc.get("title", ""))[:200],
                      "kind": str(doc.get("kind", "")), "uploaded_by": str(doc.get("uploaded_by", "")),
                      "run_ids": ",".join(doc.get("model_ids") or [])},
            retain_async=True,  # documents can be long: let Hindsight process them in the background
            tags=auth.memory_tags(doc),
        )
        ts = _parse_dt(doc.get("created_at"))
        if ts is not None:
            kwargs["timestamp"] = ts
        self.client.retain(**kwargs)

    def recall(self, query: str, limit: int = 6) -> List[Dict[str, Any]]:
        self.ensure_bank()
        tags = auth.allowed_tags()
        extra: Dict[str, Any] = {"tags": tags, "tags_match": "any"} if tags else {}
        resp = self.client.recall(bank_id=self.bank_id, query=query, max_tokens=2048, budget="mid", **extra)
        out = []
        for r in (getattr(resp, "results", None) or [])[:limit]:
            md = getattr(r, "metadata", None) or {}
            md = md if isinstance(md, dict) else {}
            out.append({
                "text": getattr(r, "text", ""),
                "type": getattr(r, "type", "") or "",
                "run_id": md.get("run_id"),
                "doc_id": md.get("doc_id"),
                "document_id": getattr(r, "document_id", None),
            })
        return out

    def reflect(self, query: str, context: Optional[str] = None) -> Optional[str]:
        self.ensure_bank()
        tags = auth.allowed_tags()
        extra: Dict[str, Any] = {"tags": tags, "tags_match": "any"} if tags else {}
        if context:
            extra["context"] = context  # exact facts from the ledger (counts, best models) to ground the answer
        answer = self.client.reflect(bank_id=self.bank_id, query=query, budget="low", **extra)
        return getattr(answer, "text", None)


_backend: Any = None


def get_memory() -> Any:
    """Hindsight when a key is configured, otherwise the local fallback."""
    global _backend
    if _backend is None:
        _backend = HindsightMemory() if config.hindsight_api_key() else LocalMemory()
    return _backend


def reset_backend() -> None:
    global _backend
    _backend = None
