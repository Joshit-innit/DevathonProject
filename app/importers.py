"""Import from where teams already keep their work: MLflow, Weights & Biases, Hugging Face, GitHub.

RunMemory sits on top of these tools: trackers keep the numbers, RunMemory turns them into memory that
can answer "has anyone trained this?" and "what went wrong last time?". Re-importing updates, never duplicates
(runs get stable ids like mlf-<id> / wb-<id>, documents are de-duplicated by content).
"""
from __future__ import annotations

import os
import re
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

import httpx

from . import codeparse, documents, ingest, ledger, memory, redact

TIMEOUT = 30.0


def _norm_key(k: str) -> str:
    return re.sub(r"[_\-.]+", " ", str(k)).strip().lower()


def map_params(params: Dict[str, Any], metrics: Dict[str, Any]) -> Tuple[Dict[str, Any], Dict[str, float]]:
    """Tracker params/metrics (any naming style) -> run fields + metrics."""
    rec: Dict[str, Any] = {}
    out_metrics: Dict[str, float] = {}
    for k, v in (params or {}).items():
        if v in (None, "", "None"):
            continue
        label = _norm_key(k)
        label = {"lr": "learning rate", "bs": "batch size", "arch": "architecture", "model name": "architecture",
                 "num epochs": "epochs", "n epochs": "epochs", "max epochs": "epochs", "data": "dataset",
                 "dataset name": "dataset", "optim": "optimizer"}.get(label, label)
        field = documents._LABEL_TO_FIELD.get(label)
        if field and field not in rec and field not in ("name", "notes"):
            documents._set_field(rec, field, str(v))
        else:
            rec.setdefault("hyperparams", {})[str(k)] = v if isinstance(v, (int, float, bool)) else str(v)[:120]
    for k, v in (metrics or {}).items():
        try:
            val = float(v)
        except (TypeError, ValueError):
            continue
        label = _norm_key(k)
        name = documents._LABEL_TO_METRIC.get(label) or documents._LABEL_TO_METRIC.get(label.replace("eval ", "val "))
        if name:
            out_metrics[name] = round(val if any(x in name for x in documents.UNSCALED_METRICS) or val <= 1 else val / 100, 4)
        elif not label.startswith("_") and len(out_metrics) < 20:
            out_metrics[label.replace(" ", "_")] = round(val, 4)
    return rec, out_metrics


def _save_runs(runs: List[Dict[str, Any]]) -> Dict[str, Any]:
    saved, errors = [], []
    for r in runs:
        r = ledger.add_run(r)
        saved.append(r["run_id"])
        try:
            memory.get_memory().retain_run(r, bulk=True)
        except Exception as exc:
            if len(errors) < 3:
                errors.append(str(exc))
    return {"imported": len(saved), "run_ids": saved, "memory_error": errors[0] if errors else None}


# ------------------------------------------------------------------------------------------- MLflow
def import_mlflow(tracking_uri: str, experiment: str = "", token: str = "", max_runs: int = 200,
                  client: Optional[httpx.Client] = None) -> Dict[str, Any]:
    base = tracking_uri.rstrip("/")
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    c = client or httpx.Client(timeout=TIMEOUT, headers=headers)
    exps = c.post(f"{base}/api/2.0/mlflow/experiments/search", json={"max_results": 1000}).json().get("experiments", [])
    if experiment:
        exps = [e for e in exps if experiment in (e.get("name"), e.get("experiment_id"))]
        if not exps:
            raise ValueError(f"No MLflow experiment named '{experiment}'")
    ids = [e["experiment_id"] for e in exps]
    names = {e["experiment_id"]: e.get("name") for e in exps}
    resp = c.post(f"{base}/api/2.0/mlflow/runs/search", json={"experiment_ids": ids, "max_results": max_runs}).json()
    runs = []
    for item in resp.get("runs", []):
        info, data = item.get("info", {}), item.get("data", {})
        params = {p["key"]: p["value"] for p in data.get("params", [])}
        metrics = {m["key"]: m["value"] for m in data.get("metrics", [])}
        tags = {t["key"]: t["value"] for t in data.get("tags", [])}
        rec, mets = map_params(params, metrics)
        start, end = info.get("start_time"), info.get("end_time")
        hours = round((end - start) / 3_600_000, 2) if start and end else None
        status = {"FINISHED": "success", "FAILED": "failed", "KILLED": "failed"}.get(info.get("status"), "documented")
        runs.append({**rec, "run_id": "mlf-" + info["run_id"][:10], "metrics": mets, "status": status,
                     "failure_type": "none" if status == "success" else "other",
                     "name": tags.get("mlflow.runName") or info.get("run_name"),
                     "author": tags.get("mlflow.user") or info.get("user_id") or "unknown",
                     "created_at": datetime.fromtimestamp(start / 1000, tz=timezone.utc).isoformat() if start else None,
                     "gpu_hours": rec.get("gpu_hours") or (hours if rec.get("gpu", "").upper() != "CPU" else None),
                     "checkpoint": rec.get("checkpoint") or info.get("artifact_uri"), "source": "mlflow",
                     "notes": f"Imported from MLflow experiment '{names.get(info.get('experiment_id'))}'",
                     "symptom": redact.redact(tags.get("mlflow.note.content", ""))[0][:300] if status != "success" else ""})
    return _save_runs(runs)


# ------------------------------------------------------------------------------------------- W&B
def import_wandb(path: str, api_key: str = "", max_runs: int = 200, api: Any = None) -> Dict[str, Any]:
    """path: 'entity/project'. Needs `pip install wandb` (or pass api= for tests)."""
    if api is None:
        try:
            import wandb  # type: ignore
        except ImportError as exc:
            raise ValueError("Install the W&B client first: pip install wandb") from exc
        if api_key:
            os.environ["WANDB_API_KEY"] = api_key
        api = wandb.Api(timeout=TIMEOUT)
    runs = []
    for i, r in enumerate(api.runs(path)):
        if i >= max_runs:
            break
        config = {k: v for k, v in dict(r.config).items() if not str(k).startswith("_")}
        summary = {k: v for k, v in dict(r.summary).items() if isinstance(v, (int, float)) and not str(k).startswith("_")}
        rec, mets = map_params(config, summary)
        runtime = dict(r.summary).get("_runtime")
        state = getattr(r, "state", "")
        status = {"finished": "success", "crashed": "failed", "failed": "failed", "killed": "failed"}.get(state, "documented")
        user = getattr(getattr(r, "user", None), "username", None) or "unknown"
        runs.append({**rec, "run_id": "wb-" + str(r.id)[:10], "metrics": mets, "status": status,
                     "failure_type": "none" if status == "success" else "other", "name": getattr(r, "name", None),
                     "author": user, "created_at": str(getattr(r, "created_at", "") or "") or None,
                     "gpu_hours": rec.get("gpu_hours") or (round(runtime / 3600, 2) if isinstance(runtime, (int, float)) else None),
                     "source": "wandb", "notes": f"Imported from W&B {path} ({getattr(r, 'url', '')})"})
    return _save_runs(runs)


# ------------------------------------------------------------------------------------------- Hugging Face
def import_huggingface(model_id: str, uploaded_by: str = "", client: Optional[httpx.Client] = None) -> Dict[str, Any]:
    model_id = re.sub(r"^https?://(huggingface|hf)\.co/", "", model_id.strip()).strip("/")
    token = os.environ.get("HF_TOKEN", "")
    c = client or httpx.Client(timeout=TIMEOUT, headers={"Authorization": f"Bearer {token}"} if token else {}, follow_redirects=True)
    meta = c.get(f"https://huggingface.co/api/models/{model_id}")
    if meta.status_code == 404:
        raise ValueError(f"Hugging Face model '{model_id}' not found (or it's private: set HF_TOKEN)")
    info = meta.json() if meta.status_code == 200 else {}
    card = c.get(f"https://huggingface.co/{model_id}/raw/main/README.md")
    text = card.text if card.status_code == 200 else ""
    card_data = info.get("cardData") or {}
    header = [f"# {model_id} (Hugging Face)", "", f"- Model name: {model_id}", f"- Checkpoint: hf://{model_id}"]
    if info.get("pipeline_tag"):
        header.append(f"- Task: {info['pipeline_tag']}")
    ds = card_data.get("datasets")
    if ds:
        header.append(f"- Dataset: {ds[0] if isinstance(ds, list) else ds}")
    base = card_data.get("base_model")
    if base:
        header.append(f"- Fine-tuned from: {base[0] if isinstance(base, list) else base}")
    arch = (info.get("config") or {}).get("model_type") or codeparse.canonical_model(model_id.split("/")[-1])
    header.append(f"- Architecture: {arch}")
    for res in (card_data.get("model-index") or [{}])[0].get("results", []) if card_data.get("model-index") else []:
        for m in res.get("metrics", [])[:4]:
            if m.get("type") and m.get("value") is not None:
                header.append(f"- {m['type']}: {m['value']}")
    body = re.sub(r"^---[\s\S]*?---\s*", "", text)  # drop the YAML front matter, keep the prose
    full = "\n".join(header) + "\n\n" + body
    return ingest.ingest(f"hf-{model_id.replace('/', '__')}.md", full.encode("utf-8"), uploaded_by or "Hugging Face import", text=full)


# ------------------------------------------------------------------------------------------- GitHub
MODEL_DOC_RE = re.compile(r"(model[_\- ]?card|README|MODEL|experiments?|results?)[^/]*\.(md|markdown|txt|ipynb)$", re.IGNORECASE)


def import_github(url: str, uploaded_by: str = "", token: str = "", client: Optional[httpx.Client] = None,
                  max_files: int = 10) -> Dict[str, Any]:
    """A repo URL (imports README and model cards in the root and docs/) or a link to one file."""
    token = token or os.environ.get("GITHUB_TOKEN", "")
    c = client or httpx.Client(timeout=TIMEOUT, follow_redirects=True,
                               headers={"Authorization": f"Bearer {token}"} if token else {})
    m = re.match(r"https?://github\.com/([^/]+)/([^/#?]+)(?:/(?:blob|tree)/([^/]+)/?(.*))?", url.strip())
    if not m:
        raise ValueError("Give a GitHub link like https://github.com/owner/repo or a link to a file in it")
    owner, repo, ref, path = m.group(1), m.group(2).removesuffix(".git"), m.group(3), (m.group(4) or "")
    files: List[Tuple[str, str]] = []  # (path, ref)
    if path and "." in path.split("/")[-1]:
        files.append((path, ref or "HEAD"))
    else:
        for folder in ([path] if path else ["", "docs"]):
            api = f"https://api.github.com/repos/{owner}/{repo}/contents/{folder}" + (f"?ref={ref}" if ref else "")
            resp = c.get(api)
            if resp.status_code != 200:
                if folder == "" or path:
                    raise ValueError(f"Could not list {owner}/{repo} (HTTP {resp.status_code}). Private repo? Set GITHUB_TOKEN.")
                continue
            for item in resp.json():
                if item.get("type") == "file" and MODEL_DOC_RE.search(item.get("name", "")):
                    files.append((item["path"], ref or "HEAD"))
    results = []
    for fpath, fref in files[:max_files]:
        raw = c.get(f"https://raw.githubusercontent.com/{owner}/{repo}/{fref}/{fpath}")
        if raw.status_code != 200:
            continue
        res = ingest.ingest(f"{repo}__{fpath.replace('/', '__')}", raw.content, uploaded_by or f"GitHub {owner}/{repo}")
        results.append({"file": fpath, "doc_id": res["document"]["doc_id"], "title": res["document"]["title"],
                        "created": res["created"], "linked": res["linked"], "duplicate": res["duplicate"]})
    return {"repo": f"{owner}/{repo}", "files": results}
