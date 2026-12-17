"""Turns an uploaded document into linked memory: stored file, extracted models, Hindsight memories."""
from __future__ import annotations

import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from . import documents, ledger, memory, redact

# Fields a document may fill on an existing run, without overwriting what the run already has.
FILLABLE = ("name", "task", "model", "dataset", "dataset_version", "optimizer", "learning_rate", "batch_size", "epochs", "gpu",
            "gpu_hours", "checkpoint", "parent_model", "root_cause", "fix", "symptom")


def _date_iso(value: Optional[str]) -> Optional[str]:
    if not value:
        return None
    m = re.search(r"(\d{4})-(\d{2})-(\d{2})", value)
    if not m:
        return None
    try:
        return datetime(int(m.group(1)), int(m.group(2)), int(m.group(3)), 10, 0, tzinfo=timezone.utc).isoformat()
    except ValueError:
        return None


def _safe_name(filename: str) -> str:
    name = Path(filename).name
    return re.sub(r"[^\w.\- ]", "_", name)[:120] or "document.txt"


def ingest(filename: str, data: bytes, uploaded_by: str = "", text: Optional[str] = None,
           visibility: Optional[str] = None) -> Dict[str, Any]:
    """Store a document, extract its models, link them, and retain everything in memory.

    Returns {"document", "created", "linked", "duplicate", "memory_error"}.
    """
    sha = documents.sha256(data)
    existing = ledger.find_document_by_hash(sha)
    if existing:
        return {"document": existing, "created": [], "linked": [], "duplicate": True, "memory_error": None}

    ocr_method = None
    if text is None:
        text, ocr_method = documents.extract_text_ocr(filename, data)
    text, secrets = redact.redact(text)
    if secrets and Path(filename).suffix.lower() not in (".pdf", ".docx") + documents.IMAGES:
        data = text.encode("utf-8")  # text files: keep only the cleaned copy
    runs = ledger.list_runs()
    known_people = sorted({r.get("author", "") for r in runs if r.get("author") and r["author"] != "unknown"})
    analysis = documents.analyze(text, filename, known_people)

    doc = ledger.add_document({
        "title": analysis["title"], "filename": _safe_name(filename), "kind": analysis["kind"],
        "summary": analysis["summary"], "uploaded_by": uploaded_by or "unknown", "sha256": sha,
        "size": len(data), "people": analysis["people"], "datasets": analysis["datasets"],
        "model_names": analysis["model_names"], "techniques": analysis["techniques"],
        "run_ids_mentioned": analysis["run_ids"], "model_ids": [], "text": text, "secrets_removed": secrets,
        "ocr": ocr_method, "needs_ocr": documents.OCR_MARK in text, "visibility": visibility,
    })
    folder = ledger.docs_dir() / doc["doc_id"]
    folder.mkdir(parents=True, exist_ok=True)
    (folder / doc["filename"]).write_bytes(data)

    by_id = {r["run_id"]: r for r in runs}
    created: List[str] = []
    linked: List[str] = []
    errors: List[str] = []
    for rec in analysis["models"]:
        target = by_id.get(rec.get("run_id") or "")
        if target:  # the document describes a run we already know: enrich it, don't duplicate it
            updated = dict(target)
            for k in FILLABLE:
                if rec.get(k) not in (None, "", {}) and updated.get(k) in (None, "", {}):
                    updated[k] = rec[k]
            updated["metrics"] = {**(rec.get("metrics") or {}), **(updated.get("metrics") or {})}
            updated["doc_ids"] = list(updated.get("doc_ids") or []) + [doc["doc_id"]]
            saved = ledger.add_run(updated)
            linked.append(saved["run_id"])
        else:
            new = {k: v for k, v in rec.items() if k in ledger.RUN_FIELDS and k != "run_id"}
            new.update(source="document", doc_ids=[doc["doc_id"]], visibility=doc.get("visibility"),
                       author=rec.get("author") or uploaded_by or "unknown",
                       created_at=_date_iso(rec.get("date")) or None,
                       notes=(rec.get("notes") or f"From document: {doc['title']}"))
            if rec.get("hyperparams"):
                new["hyperparams"] = rec["hyperparams"]
            saved = ledger.add_run(new)
            created.append(saved["run_id"])
        try:
            memory.get_memory().retain_run(saved)
        except Exception as exc:
            errors.append(str(exc))

    doc["model_ids"] = created + linked
    doc = ledger.add_document(doc)
    try:
        memory.get_memory().retain_document(doc)
    except Exception as exc:
        errors.append(str(exc))
    return {"document": doc, "created": created, "linked": linked, "duplicate": False,
            "memory_error": errors[0] if errors else None}
