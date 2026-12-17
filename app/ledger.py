"""Small SQLite ledger: the exact, structured record of every run and every pre-flight check.

Hindsight holds the long-term semantic memory. The ledger holds the exact numbers
("3 of 4 similar runs diverged") that an LLM should not be trusted to count.
"""
from __future__ import annotations

import json
import sqlite3
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from . import auth, config

RUN_FIELDS = [
    "run_id", "author", "created_at", "model", "dataset", "optimizer",
    "learning_rate", "batch_size", "epochs", "gpu", "status", "failure_type",
    "symptom", "root_cause", "fix", "metrics", "log_tail", "notes",
    # captured automatically / filled by auto-lesson detection
    "code", "techniques", "experiment", "runtime", "num_classes",
    "fix_source",      # "human" (typed), "auto" (detected from the next run), "confirmed" (auto, then approved)
    "fix_confidence",  # "high" (one change) or "medium" (several changes, one of them fixed it)
    "fixed_by", "fix_diff", "follows", "tried",
    # model registry fields (from documents or the Colab helper)
    "name", "task", "gpu_hours", "checkpoint", "doc_ids", "source", "parent_model", "hyperparams",
    "dataset_version", "dataset_size",
    "owner", "team", "visibility",
]


def _conn() -> sqlite3.Connection:
    conn = sqlite3.connect(str(config.db_path()))
    conn.row_factory = sqlite3.Row
    conn.execute(
        "CREATE TABLE IF NOT EXISTS runs (run_id TEXT PRIMARY KEY, created_at TEXT, data TEXT)"
    )
    conn.execute(
        "CREATE TABLE IF NOT EXISTS preflights (id INTEGER PRIMARY KEY AUTOINCREMENT,"
        " created_at TEXT, data TEXT)"
    )
    conn.execute("CREATE TABLE IF NOT EXISTS documents (doc_id TEXT PRIMARY KEY, created_at TEXT, data TEXT)")
    return conn


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def new_run_id() -> str:
    return "run-" + uuid.uuid4().hex[:6]


def normalize_run(run: Dict[str, Any]) -> Dict[str, Any]:
    out: Dict[str, Any] = {k: run.get(k) for k in RUN_FIELDS}
    out["run_id"] = out["run_id"] or new_run_id()
    out["created_at"] = out["created_at"] or now_iso()
    out["author"] = out["author"] or "unknown"
    out["status"] = out["status"] or "success"
    out["failure_type"] = out["failure_type"] or ("none" if out["status"] == "success" else "other")
    out["metrics"] = out["metrics"] or {}
    for key in ("learning_rate",):
        if out[key] not in (None, ""):
            out[key] = float(out[key])
        else:
            out[key] = None
    if out["gpu_hours"] not in (None, ""):
        try:
            out["gpu_hours"] = round(float(out["gpu_hours"]), 2)
        except (TypeError, ValueError):
            out["gpu_hours"] = None
    else:
        out["gpu_hours"] = None
    for key in ("batch_size", "epochs", "dataset_size"):
        if out[key] not in (None, ""):
            out[key] = int(out[key])
        else:
            out[key] = None
    for key in ("symptom", "root_cause", "fix", "log_tail", "notes", "model", "dataset",
                "optimizer", "gpu", "code", "experiment", "fix_source", "fix_confidence", "fixed_by",
                "fix_diff", "follows", "name", "task", "checkpoint", "source", "parent_model", "dataset_version",
                "owner", "team"):
        out[key] = (out[key] or "").strip() if isinstance(out[key], str) or out[key] is None else str(out[key])
    out["techniques"] = sorted(set(out["techniques"] or []))
    out["tried"] = list(out["tried"] or [])
    out["runtime"] = out["runtime"] or {}
    out["hyperparams"] = out["hyperparams"] or {}
    out["doc_ids"] = list(dict.fromkeys(out["doc_ids"] or []))
    out["source"] = out["source"] or "log"
    if out["visibility"] not in auth.VISIBILITIES:
        out["visibility"] = None
    if out["fix"] and not out["fix_source"]:
        out["fix_source"] = "human"
    return out


def add_run(run: Dict[str, Any]) -> Dict[str, Any]:
    run = normalize_run(run)
    user = auth.current()
    if user and not run.get("owner"):  # a new run belongs to whoever is signed in
        run["owner"], run["team"] = user["username"], run.get("team") or user["team"]
    if run.get("visibility") not in auth.VISIBILITIES:
        run["visibility"] = auth.default_visibility()
    with _conn() as conn:
        conn.execute(
            "INSERT OR REPLACE INTO runs (run_id, created_at, data) VALUES (?, ?, ?)",
            (run["run_id"], run["created_at"], json.dumps(run)),
        )
    return run


def get_run(run_id: str) -> Optional[Dict[str, Any]]:
    with _conn() as conn:
        row = conn.execute("SELECT data FROM runs WHERE run_id = ?", (run_id,)).fetchone()
    run = json.loads(row["data"]) if row else None
    return run if run and auth.can_see(run) else None


def list_runs() -> List[Dict[str, Any]]:
    """Only the runs the current user may see (all of them when logins are off)."""
    with _conn() as conn:
        rows = conn.execute("SELECT data FROM runs ORDER BY created_at ASC").fetchall()
    return [r for r in (json.loads(x["data"]) for x in rows) if auth.can_see(r)]


def update_run(run_id: str, fields: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    run = get_run(run_id)
    if not run:
        return None
    run.update({k: v for k, v in fields.items() if k in RUN_FIELDS and k != "run_id"})
    return add_run(run)


def count_runs() -> int:
    return len(list_runs())


def add_preflight(entry: Dict[str, Any]) -> int:
    entry = dict(entry)
    entry["created_at"] = entry.get("created_at") or now_iso()
    with _conn() as conn:
        cur = conn.execute(
            "INSERT INTO preflights (created_at, data) VALUES (?, ?)",
            (entry["created_at"], json.dumps(entry)),
        )
        return int(cur.lastrowid)


def update_preflight(check_id: int, fields: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    with _conn() as conn:
        row = conn.execute("SELECT data FROM preflights WHERE id = ?", (check_id,)).fetchone()
        if not row:
            return None
        data = {**json.loads(row["data"]), **fields}
        conn.execute("UPDATE preflights SET data = ? WHERE id = ?", (json.dumps(data), check_id))
    return data


# ------------------------------------------------------------------ documents
def add_document(doc: Dict[str, Any]) -> Dict[str, Any]:
    doc = auth.stamp(dict(doc))
    doc["doc_id"] = doc.get("doc_id") or "doc-" + uuid.uuid4().hex[:6]
    doc["created_at"] = doc.get("created_at") or now_iso()
    with _conn() as conn:
        conn.execute("INSERT OR REPLACE INTO documents (doc_id, created_at, data) VALUES (?, ?, ?)",
                     (doc["doc_id"], doc["created_at"], json.dumps(doc)))
    return doc


def get_document(doc_id: str) -> Optional[Dict[str, Any]]:
    with _conn() as conn:
        row = conn.execute("SELECT data FROM documents WHERE doc_id = ?", (doc_id,)).fetchone()
    doc = json.loads(row["data"]) if row else None
    return doc if doc and auth.can_see(doc) else None


def list_documents() -> List[Dict[str, Any]]:
    with _conn() as conn:
        rows = conn.execute("SELECT data FROM documents ORDER BY created_at ASC").fetchall()
    return [d for d in (json.loads(r["data"]) for r in rows) if auth.can_see(d)]


def find_document_by_hash(sha: str) -> Optional[Dict[str, Any]]:
    with _conn() as conn:
        rows = conn.execute("SELECT data FROM documents").fetchall()
    for d in (json.loads(r["data"]) for r in rows):
        if d.get("sha256") == sha:
            return d
    return None


def list_preflights() -> List[Dict[str, Any]]:
    with _conn() as conn:
        rows = conn.execute("SELECT data FROM preflights ORDER BY id ASC").fetchall()
    return [json.loads(r["data"]) for r in rows]


def reset() -> None:
    with _conn() as conn:
        conn.execute("DELETE FROM runs")
        conn.execute("DELETE FROM preflights")
        conn.execute("DELETE FROM documents")
    import shutil
    shutil.rmtree(docs_dir(), ignore_errors=True)


def docs_dir():
    """Where original uploaded files are kept: next to the ledger, in docs/."""
    d = config.db_path().parent / "docs"
    d.mkdir(parents=True, exist_ok=True)
    return d
