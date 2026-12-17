"""RunMemory API + web UI.  Start with:  uvicorn app.main:app --reload"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

import httpx
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi import Request, Response
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from . import auth, autolesson, codeparse, config, documents, graph, health, ingest, ledger, llm, logparser, memory, preflight, redact, registry

app = FastAPI(title="RunMemory", description="A shared memory for ML experiments, powered by Hindsight.")
STATIC = Path(__file__).parent / "static"
OPEN_PATHS = ("/api/auth/", "/api/status")


@app.middleware("http")
async def sign_in_required(request: Request, call_next):
    """With AUTH=on, every API call needs a session cookie or an API token, and the ledger then only
    shows what that user may see. With auth off (default) nothing changes."""
    if not auth.enabled():
        return await call_next(request)
    token = request.cookies.get("rm_session", "")
    header = request.headers.get("authorization", "")
    if header.lower().startswith("bearer "):
        token = header[7:].strip()
    user = auth.user_for_token(token)
    path = request.url.path
    if path.startswith("/api/") and not path.startswith(OPEN_PATHS) and user is None:
        return JSONResponse({"detail": "Please sign in"}, status_code=401)
    tok = auth.set_current(user)
    try:
        return await call_next(request)
    finally:
        auth.reset_current(tok)


class RunIn(BaseModel):
    author: Optional[str] = None
    model: Optional[str] = None
    dataset: Optional[str] = None
    optimizer: Optional[str] = None
    learning_rate: Optional[float] = None
    batch_size: Optional[int] = None
    epochs: Optional[int] = None
    gpu: Optional[str] = None
    status: Optional[str] = "success"
    failure_type: Optional[str] = None
    symptom: Optional[str] = None
    root_cause: Optional[str] = None
    fix: Optional[str] = None
    metrics: Optional[Dict[str, Any]] = None
    log_tail: Optional[str] = None
    notes: Optional[str] = None
    code: Optional[str] = None
    experiment: Optional[str] = None
    visibility: Optional[str] = None
    name: Optional[str] = None
    task: Optional[str] = None
    checkpoint: Optional[str] = None
    gpu_hours: Optional[float] = None
    dataset_version: Optional[str] = None


class ParseIn(BaseModel):
    log_text: str = ""
    code: Optional[str] = None


class AutoRunIn(BaseModel):
    """What the Colab helper sends after a run. Everything except author is optional and detected."""
    author: Optional[str] = None
    experiment: Optional[str] = None
    config: Dict[str, Any] = {}          # anything the developer set explicitly (wins over detection)
    runtime: Dict[str, Any] = {}         # what the helper found in live objects (optimizer, loader, GPU)
    code: Optional[str] = None           # the training cell / script source
    log_text: str = ""
    history: Optional[List[Dict[str, Any]]] = None
    root_cause: Optional[str] = None
    fix: Optional[str] = None
    notes: Optional[str] = None
    visibility: Optional[str] = None


class AutoPreflightIn(BaseModel):
    code: Optional[str] = None
    config: Dict[str, Any] = {}
    runtime: Dict[str, Any] = {}
    quick: bool = True


class LessonIn(BaseModel):
    root_cause: Optional[str] = None
    fix: Optional[str] = None
    failure_type: Optional[str] = None
    status: Optional[str] = None


class PreflightIn(BaseModel):
    use_memory: bool = True         # the demo switch: False shows what an assistant without memory says
    text: Optional[str] = None      # a plan in plain words, e.g. "resnet18 on cifar-100, adam lr 3e-3"
    model: Optional[str] = None
    dataset: Optional[str] = None
    optimizer: Optional[str] = None
    learning_rate: Optional[float] = None
    batch_size: Optional[int] = None
    epochs: Optional[int] = None
    gpu: Optional[str] = None
    notes: Optional[str] = ""


class AskIn(BaseModel):
    question: str
    language: str = "auto"
    use_memory: bool = True


class DocTextIn(BaseModel):
    title: str = "Pasted notes"
    text: str
    uploaded_by: Optional[str] = ""
    visibility: Optional[str] = None


class LoginIn(BaseModel):
    username: str
    password: str
    team: Optional[str] = ""


class VisibilityIn(BaseModel):
    visibility: str


class ReuseIn(BaseModel):
    run_id: str


class ImportIn(BaseModel):
    source: str                      # mlflow | wandb | huggingface | github
    target: str                      # tracking URI, entity/project, model id, or GitHub URL
    experiment: Optional[str] = ""   # MLflow experiment name (optional)
    token: Optional[str] = ""        # optional access token; used for this request only, never stored
    uploaded_by: Optional[str] = ""


class SeedIn(BaseModel):
    reset: bool = False


def detect_setup(code: Optional[str], log_text: str = "", runtime: Optional[Dict[str, Any]] = None,
                 explicit: Optional[Dict[str, Any]] = None, history: Optional[List[Dict[str, Any]]] = None) -> Dict[str, Any]:
    """Merge every source of truth. Priority: explicit > live objects > code > log."""
    parsed_log = logparser.parse_log(log_text, history)
    parsed_code = codeparse.parse_code(code or "")
    rt = runtime or {}
    fields = {**parsed_log["fields"], **parsed_code["fields"], **codeparse.from_runtime(rt)}
    if not fields.get("model") and codeparse.runtime_model(rt):
        fields["model"] = codeparse.runtime_model(rt)
    fields.update({k: v for k, v in (explicit or {}).items() if v not in (None, "")})
    techniques = sorted(set(parsed_code["techniques"]) | set(codeparse.runtime_techniques(rt)))
    return {"fields": fields, "techniques": techniques, "log": parsed_log}


def _retain(run: Dict[str, Any], bulk: bool = False) -> Optional[str]:
    try:
        memory.get_memory().retain_run(run, bulk=bulk)
        return None
    except Exception as exc:
        return str(exc)


def _clean(run: Dict[str, Any]) -> int:
    """Strip secrets from every free-text field before anything is stored."""
    removed = 0
    for key in ("code", "log_tail", "notes", "symptom", "root_cause", "fix"):
        if isinstance(run.get(key), str) and run[key]:
            run[key], n = redact.redact(run[key])
            removed += n
    return removed


def _save(run: Dict[str, Any], bulk: bool = False) -> Dict[str, Any]:
    """Save a run, work out lessons from the developer's earlier attempts, and retain everything in memory.
    A memory failure never loses the run: the ledger is written first. Secrets are removed first."""
    secrets = _clean(run)
    saved = ledger.add_run(run)
    linked = autolesson.link(saved, ledger.list_runs())
    saved = ledger.add_run(linked["new"])
    errors = [e for e in [_retain(saved, bulk)] if e]
    for prev in linked["updated"]:
        prev = ledger.add_run(prev)
        err = _retain(prev)
        if err:
            errors.append(err)
    return {"run": saved, "auto_lessons": linked["lessons"], "memory_backend": memory.get_memory().name,
            "memory_error": errors[0] if errors else None, "secrets_removed": secrets}


@app.get("/api/status")
def status() -> Dict[str, Any]:
    backend = memory.get_memory()
    return {
        "memory_backend": backend.name,
        "memory_label": backend.label,
        "llm": llm.provider() if llm.available() else "none",
        "llm_label": llm.label(),
        "llm_error": llm.last_error,
        "runs": ledger.count_runs(),
        "documents": len(ledger.list_documents()),
        "auth": auth.enabled(),
    }


@app.get("/api/fixes")
def fixes() -> Dict[str, List[str]]:
    """Common fixes per failure type; the UI offers them as one-click suggestions."""
    return logparser.SUGGESTED_FIXES


# ------------------------------------------------------------------------------------------- sign-in
def _set_session(response: Response, token: str) -> None:
    response.set_cookie("rm_session", token, httponly=True, samesite="lax", max_age=auth.SESSION_DAYS * 86400)


@app.get("/api/auth/me")
def me(request: Request) -> Dict[str, Any]:
    if not auth.enabled():
        return {"enabled": False, "user": None}
    return {"enabled": True, "user": auth.user_for_token(request.cookies.get("rm_session", ""))}


@app.post("/api/auth/register")
def register(body: LoginIn, response: Response) -> Dict[str, Any]:
    if not auth.enabled():
        raise HTTPException(400, "Logins are off (set AUTH=on in .env)")
    try:
        user = auth.register(body.username, body.password, body.team or "")
    except ValueError as exc:
        raise HTTPException(400, str(exc))
    _set_session(response, auth.new_session(user["username"]))
    return {"user": user}


@app.post("/api/auth/login")
def login(body: LoginIn, response: Response) -> Dict[str, Any]:
    user = auth.check_password(body.username, body.password)
    if not user:
        raise HTTPException(401, "Wrong user name or password")
    _set_session(response, auth.new_session(user["username"]))
    return {"user": user}


@app.post("/api/auth/logout")
def logout(request: Request, response: Response) -> Dict[str, Any]:
    auth.end_session(request.cookies.get("rm_session", ""))
    response.delete_cookie("rm_session")
    return {"ok": True}


@app.post("/api/tokens")
def create_api_token() -> Dict[str, Any]:
    """An API token for the Colab helper, the MCP server and the BAND agent. Shown once."""
    user = auth.current()
    if not user:
        raise HTTPException(400, "Logins are off, so no token is needed")
    return {"token": auth.new_session(user["username"], kind="api", days=365), "expires_in_days": 365}


@app.post("/api/runs/{run_id}/visibility")
def set_run_visibility(run_id: str, body: VisibilityIn) -> Dict[str, Any]:
    return _set_visibility(ledger.get_run(run_id), body.visibility, "run")


@app.post("/api/documents/{doc_id}/visibility")
def set_doc_visibility(doc_id: str, body: VisibilityIn) -> Dict[str, Any]:
    return _set_visibility(ledger.get_document(doc_id), body.visibility, "doc")


def _set_visibility(item: Optional[Dict[str, Any]], vis: str, kind: str) -> Dict[str, Any]:
    if not item:
        raise HTTPException(404, "not found")
    if vis not in auth.VISIBILITIES:
        raise HTTPException(400, "visibility must be org, team or private")
    user = auth.current()
    if user and user["role"] != "admin" and item.get("owner") and item["owner"] != user["username"]:
        raise HTTPException(403, "Only the owner can change who sees this")
    item["visibility"] = vis
    saved = ledger.add_run(item) if kind == "run" else ledger.add_document(item)
    try:  # re-tag in Hindsight so recall/reflect respect the new visibility
        memory.get_memory().retain_run(saved) if kind == "run" else memory.get_memory().retain_document(saved)
    except Exception:
        pass
    return {"visibility": vis}


@app.get("/api/learned")
def get_learned(refresh: bool = False) -> Dict[str, Any]:
    """Playbook pages and beliefs the memory built by itself (Hindsight pages and observations)."""
    from . import learned
    return learned.learned(refresh=refresh)


@app.get("/api/health")
def health_check(full: bool = False) -> Dict[str, Any]:
    """Do the keys work? full=true also runs retain/recall/reflect in a temporary bank."""
    return health.run(full=full)


@app.post("/api/parse-log")
def parse_log(body: ParseIn) -> Dict[str, Any]:
    body.log_text = redact.redact(body.log_text or "")[0]
    body.code = redact.redact(body.code or "")[0] if body.code else body.code
    result = logparser.parse_log(body.log_text)
    if body.code:
        pc = codeparse.parse_code(body.code)
        result["fields"] = {**result["fields"], **pc["fields"]}
        result["techniques"] = pc["techniques"]
    enriched = llm.enrich_parse(body.log_text, result["fields"]) if llm.available() else None
    if enriched:
        for key in ("model", "dataset", "optimizer", "learning_rate", "batch_size", "epochs"):
            if enriched.get(key) is not None and key not in result["fields"]:
                result["fields"][key] = enriched[key]
        result["llm_symptom"] = enriched.get("symptom")
        result["llm_root_cause"] = enriched.get("likely_root_cause")
    return result


@app.post("/api/runs")
def add_run(body: RunIn) -> Dict[str, Any]:
    run = body.model_dump()
    if run.get("code"):
        pc = codeparse.parse_code(run["code"])
        for k, v in pc["fields"].items():
            if run.get(k) in (None, ""):
                run[k] = v
        run["techniques"] = pc["techniques"]
    return _save(run)


@app.post("/api/runs/auto")
def add_run_auto(body: AutoRunIn) -> Dict[str, Any]:
    body.code = redact.redact(body.code or "")[0]
    body.log_text = redact.redact(body.log_text or "")[0]
    setup = detect_setup(body.code, body.log_text, body.runtime, body.config, body.history)
    parsed = setup["log"]
    run = {
        **setup["fields"],
        "techniques": setup["techniques"],
        "code": (body.code or "")[-20000:],
        "runtime": body.runtime,
        "experiment": body.experiment,
        "author": body.author,
        "status": parsed["status"],
        "failure_type": parsed["failure_type"],
        "symptom": parsed["symptom"],
        "root_cause": body.root_cause,
        "fix": body.fix,
        "metrics": parsed["metrics"],
        "log_tail": body.log_text[-1500:],
        "notes": body.notes,
        "visibility": body.visibility,
    }
    dur = (body.runtime or {}).get("duration_s")
    if isinstance(dur, (int, float)) and dur > 0 and str(setup["fields"].get("gpu", "")).upper() != "CPU":
        run["gpu_hours"] = round(dur / 3600.0, 3)
    if body.config.get("checkpoint"):
        run["checkpoint"] = body.config["checkpoint"]
    run["source"] = "colab"
    out = _save(run)
    out["detected"] = {**setup["fields"], "techniques": setup["techniques"]}
    out["needs_lesson"] = parsed["status"] != "success" and not body.fix
    out["suggested_fixes"] = parsed["suggested_fixes"]
    return out


@app.get("/api/runs")
def runs() -> List[Dict[str, Any]]:
    return list(reversed(ledger.list_runs()))


@app.post("/api/runs/{run_id}/lesson")
def add_lesson(run_id: str, body: LessonIn) -> Dict[str, Any]:
    fields = {k: v for k, v in body.model_dump().items() if v}
    if fields.get("fix"):
        fields["fix_source"] = "human"
    updated = ledger.update_run(run_id, fields)
    if not updated:
        raise HTTPException(404, "run not found")
    err = None
    try:
        memory.get_memory().retain_run(updated)
    except Exception as exc:
        err = str(exc)
    return {"run": updated, "memory_error": err}


@app.post("/api/runs/{run_id}/lesson/confirm")
def confirm_lesson(run_id: str) -> Dict[str, Any]:
    """The developer agrees with an auto-detected fix. One click, no typing."""
    run = ledger.get_run(run_id)
    if not run:
        raise HTTPException(404, "run not found")
    if not run.get("fix"):
        raise HTTPException(400, "this run has no lesson to confirm")
    updated = ledger.update_run(run_id, {"fix_source": "confirmed"})
    return {"run": updated, "memory_error": _retain(updated)}


@app.post("/api/preflight/auto")
def preflight_auto(body: AutoPreflightIn) -> Dict[str, Any]:
    """Pre-flight from code: the Colab helper sends the cell before it runs; we read the setup ourselves."""
    setup = detect_setup(body.code, "", body.runtime, body.config)
    plan = {k: setup["fields"].get(k) for k in ("model", "dataset", "optimizer", "learning_rate", "batch_size",
                                               "epochs", "gpu")}
    out = preflight.run_preflight(plan, quick=body.quick)
    out["detected"] = {**{k: v for k, v in plan.items() if v not in (None, "")}, "techniques": setup["techniques"]}
    return out


@app.post("/api/preflight")
@app.post("/api/check")
def run_preflight(body: PreflightIn) -> Dict[str, Any]:
    """Check before training: already trained? similar? what went wrong before?"""
    data = body.model_dump()
    notes = data.pop("notes") or ""
    text = data.pop("text") or ""
    use_memory = data.pop("use_memory")
    if text.strip():
        parsed = registry.plan_from_text(text, ledger.list_runs())
        for k, v in parsed.items():
            if k in data and data.get(k) in (None, ""):
                data[k] = v
    if not use_memory:
        return preflight.run_without_memory(data)
    return preflight.run_preflight(data, notes)


@app.post("/api/checks/{check_id}/reuse")
def reuse(check_id: int, body: ReuseIn) -> Dict[str, Any]:
    """The developer reused an existing model instead of retraining: record the money saved."""
    try:
        return preflight.mark_reused(check_id, body.run_id)
    except KeyError:
        raise HTTPException(404, "check or model not found")


# ------------------------------------------------------------------------------------- documents
def _doc_summary(d: Dict[str, Any], g: Optional[graph.Graph] = None) -> Dict[str, Any]:
    out = {k: v for k, v in d.items() if k != "text"}
    out["words"] = len((d.get("text") or "").split())
    if g is not None:
        out["related_count"] = len(g.related_docs(d["doc_id"]))
    return out


@app.post("/api/documents")
async def upload_documents(files: List[UploadFile] = File(...), uploaded_by: str = Form(""),
                           visibility: str = Form("")) -> Dict[str, Any]:
    results = []
    for f in files:
        name = f.filename or "document.txt"
        data = await f.read()
        if not name.lower().endswith(documents.SUPPORTED):
            results.append({"filename": name, "error": "unsupported file type"})
            continue
        if len(data) > 25 * 1024 * 1024:
            results.append({"filename": name, "error": "file larger than 25 MB"})
            continue
        try:
            res = ingest.ingest(name, data, uploaded_by, visibility=visibility or None)
        except Exception as exc:  # a broken file must not break the rest of the upload
            results.append({"filename": name, "error": f"could not read this file: {exc}"})
            continue
        results.append({"filename": name, "document": _doc_summary(res["document"]), "created": res["created"],
                        "linked": res["linked"], "duplicate": res["duplicate"], "memory_error": res["memory_error"]})
    return {"results": results}


@app.post("/api/import")
def import_from(body: ImportIn) -> Dict[str, Any]:
    from . import importers
    try:
        if body.source == "mlflow":
            return {"source": "mlflow", **importers.import_mlflow(body.target, body.experiment or "", body.token or "")}
        if body.source == "wandb":
            return {"source": "wandb", **importers.import_wandb(body.target, body.token or "")}
        if body.source == "huggingface":
            res = importers.import_huggingface(body.target, body.uploaded_by or "")
            return {"source": "huggingface", "document": _doc_summary(res["document"]), "created": res["created"],
                    "linked": res["linked"], "duplicate": res["duplicate"]}
        if body.source == "github":
            return {"source": "github", **importers.import_github(body.target, body.uploaded_by or "", body.token or "")}
    except ValueError as exc:
        raise HTTPException(400, str(exc))
    except httpx.HTTPError as exc:
        raise HTTPException(502, f"Could not reach {body.source}: {exc}")
    raise HTTPException(400, "source must be mlflow, wandb, huggingface or github")


@app.post("/api/documents/text")
def upload_text(body: DocTextIn) -> Dict[str, Any]:
    if not body.text.strip():
        raise HTTPException(400, "empty text")
    text = body.text if body.text.lstrip().startswith("#") else f"# {body.title}\n\n{body.text}"
    res = ingest.ingest(f"{body.title}.md", text.encode("utf-8"), body.uploaded_by or "", text=text,
                        visibility=body.visibility)
    return {"document": _doc_summary(res["document"]), "created": res["created"], "linked": res["linked"],
            "duplicate": res["duplicate"], "memory_error": res["memory_error"]}


@app.get("/api/documents")
def list_documents() -> List[Dict[str, Any]]:
    g = graph.Graph(ledger.list_runs(), ledger.list_documents())
    return [_doc_summary(d, g) for d in reversed(ledger.list_documents())]


@app.get("/api/documents/{doc_id}")
def get_document(doc_id: str) -> Dict[str, Any]:
    d = ledger.get_document(doc_id)
    if not d:
        raise HTTPException(404, "document not found")
    runs = ledger.list_runs()
    docs = ledger.list_documents()
    g = graph.Graph(runs, docs)
    by_id = {r["run_id"]: r for r in runs}
    docs_by_id = {x["doc_id"]: x for x in docs}
    mentioned = [i for i in d.get("run_ids_mentioned") or [] if i in by_id and i not in (d.get("model_ids") or [])]
    return {**_doc_summary(d), "text": d.get("text", ""),
            "models": [registry.card(by_id[i], docs_by_id, runs=runs) for i in d.get("model_ids") or [] if i in by_id],
            "mentioned": [{"run_id": i, "label": by_id[i].get("name") or f"{by_id[i].get('model')} / {by_id[i].get('dataset')}",
                           "status": by_id[i].get("status"), "author": by_id[i].get("author")} for i in mentioned],
            "related": g.related_docs(doc_id), "graph": g.neighborhood(f"doc:{doc_id}")}


@app.get("/api/documents/{doc_id}/file")
def document_file(doc_id: str) -> FileResponse:
    d = ledger.get_document(doc_id)
    if not d:
        raise HTTPException(404, "document not found")
    path = ledger.docs_dir() / doc_id / d["filename"]
    if not path.exists():
        raise HTTPException(404, "original file not stored")
    return FileResponse(path, filename=d["filename"])


@app.get("/api/runs/{run_id}")
def get_run(run_id: str) -> Dict[str, Any]:
    r = ledger.get_run(run_id)
    if not r:
        raise HTTPException(404, "run not found")
    runs = ledger.list_runs()
    docs = ledger.list_documents()
    g = graph.Graph(runs, docs)
    docs_by_id = {x["doc_id"]: x for x in docs}
    return {"run": {k: v for k, v in r.items() if k != "code"}, "card": registry.card(r, docs_by_id, runs=runs),
            "related_models": g.related_models(run_id), "graph": g.neighborhood(f"model:{run_id}"),
            "has_code": bool(r.get("code"))}


@app.get("/api/graph/all")
def whole_graph(include_failed: bool = True) -> Dict[str, Any]:
    return graph.Graph(ledger.list_runs(), ledger.list_documents()).whole(include_failed)


@app.get("/api/graph")
def get_graph(node: str) -> Dict[str, Any]:
    g = graph.Graph(ledger.list_runs(), ledger.list_documents())
    out = g.neighborhood(node)
    if out["center"] is None:
        raise HTTPException(404, "node not found")
    return out


@app.post("/api/ask")
def ask(body: AskIn) -> Dict[str, Any]:
    return preflight.ask(body.question, body.language, body.use_memory)


@app.get("/api/experts")
def find_experts(q: str) -> List[Dict[str, Any]]:
    from . import experts
    return experts.find(q)


@app.get("/api/stats")
def stats() -> Dict[str, Any]:
    return preflight.stats()


@app.get("/api/learning-curve")
def learning_curve(model: str = "resnet18", dataset: str = "cifar-100", optimizer: str = "Adam",
                   learning_rate: float = 0.003, batch_size: int = 128) -> Dict[str, Any]:
    probe = {"model": model, "dataset": dataset, "optimizer": optimizer,
             "learning_rate": learning_rate, "batch_size": batch_size}
    return {"probe": probe, "points": preflight.learning_curve(probe)}


@app.post("/api/seed")
def seed(body: SeedIn) -> Dict[str, Any]:
    from seed.loader import load_seed
    return load_seed(reset=body.reset)


@app.get("/runlog.py")
def runlog_helper() -> FileResponse:
    """Colab can fetch the helper straight from the server: !wget https://SERVER/runlog.py"""
    return FileResponse(Path(__file__).parent.parent / "colab" / "runlog.py", media_type="text/x-python")


@app.get("/")
def index() -> FileResponse:
    return FileResponse(STATIC / "index.html")


app.mount("/static", StaticFiles(directory=str(STATIC)), name="static")
app.mount("/templates", StaticFiles(directory=str(Path(__file__).parent.parent / "templates")), name="templates")
