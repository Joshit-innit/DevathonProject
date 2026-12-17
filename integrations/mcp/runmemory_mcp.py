"""RunMemory as an MCP server: AI coding agents check the organization's memory before they train.

Claude Code, Cursor, Claude Desktop, Codex, or agents coordinated in BAND get these tools:
  check_before_training  "has anyone trained this?" + what went wrong on similar setups
  ask_memory             questions about any model, document, dataset or person
  find_experts           who knows about a topic
  get_model              full record of one model (results, checkpoint, documents, reuse code)
  log_training_run       save a finished run (code + output); fixes are learned automatically
  add_document           save notes or a model card to the organization's memory

It talks to a running RunMemory server (RUNMEMORY_URL, default http://localhost:8000).
Run:  python integrations/mcp/runmemory_mcp.py          (stdio, for local agents)
"""
from __future__ import annotations

import json
import logging
import os
from typing import Any, Dict, Optional

import httpx

try:  # mcp 2.x
    from mcp.server.mcpserver import MCPServer
except ImportError:  # mcp 1.x
    from mcp.server.fastmcp import FastMCP as MCPServer  # type: ignore

logging.getLogger("httpx").setLevel(logging.WARNING)  # keep the agent's tool channel quiet
URL = os.environ.get("RUNMEMORY_URL", "http://localhost:8000").rstrip("/")
AUTHOR = os.environ.get("RUNMEMORY_AUTHOR", "coding-agent")
TOKEN = os.environ.get("RUNMEMORY_TOKEN", "")
_client: Optional[httpx.Client] = None


def client() -> httpx.Client:
    global _client
    if _client is None:
        _client = httpx.Client(base_url=URL, timeout=90.0,
                               headers={"Authorization": f"Bearer {TOKEN}"} if TOKEN else {})
    return _client


def _post(path: str, body: Dict[str, Any]) -> Dict[str, Any]:
    r = client().post(path, json=body)
    r.raise_for_status()
    return r.json()


def _get(path: str, **params: Any) -> Any:
    r = client().get(path, params=params)
    r.raise_for_status()
    return r.json()


def _pct(m: Optional[Dict[str, Any]]) -> str:
    if not m:
        return ""
    v = m.get("value")
    return f"{v * 100:.1f}% {m.get('name')}" if isinstance(v, (int, float)) and v <= 1 else f"{v} {m.get('name')}"


mcp = MCPServer(
    name="runmemory",
    instructions=("RunMemory is this organization's memory of every ML model it has trained. BEFORE writing or "
                  "launching any model training or fine-tuning code, call check_before_training with the planned "
                  "model, dataset and settings. If it says ALREADY TRAINED, tell the user and offer the reuse code "
                  "instead of training. If it lists warnings, apply the fixes that worked. After a training run "
                  "finishes or fails, call log_training_run so the team remembers it."),
)


@mcp.tool()
def check_before_training(plan: str) -> str:
    """Check whether the organization already trained this model, before spending GPU time.
    plan: the model, dataset and settings in plain words, e.g. 'fine-tune distilbert on sst-2, adamw lr 5e-5, batch 32, 3 epochs'.
    Returns ALREADY TRAINED (with results, owner, checkpoint, documents and code to reuse it), SIMILAR EXISTS
    (with the differences) or NEW, plus failures seen on similar setups and the fixes that worked."""
    r = _post("/api/check", {"text": plan})
    out = []
    if r["verdict"] == "already_trained":
        m = r["exact"][0]
        out.append(f"ALREADY TRAINED: {m['name']} ({m['run_id']}) by {m['author']} on {m['date']}, {_pct(m.get('metric'))}.")
        if m.get("checkpoint"):
            out.append(f"Saved at: {m['checkpoint']}")
        if r.get("savings"):
            out.append(f"Reusing it saves about {r['savings']['gpu_hours']} GPU-hours (~₹{r['savings']['inr']:.0f}).")
        for d in m.get("documents", []):
            out.append(f"Documented in: {d['title']} ({d['doc_id']})")
        if m.get("better"):
            out.append(f"Note: a better model exists on this dataset: {m['better']['name']} ({m['better']['run_id']}), {_pct(m['better']['metric'])}.")
        if m.get("reuse_code"):
            out.append("Code to reuse it:\n```python\n" + m["reuse_code"] + "\n```")
    elif r["verdict"] == "similar_exists":
        out.append("SIMILAR MODELS EXIST (not identical):")
        for m in r["similar_models"][:3]:
            diffs = ", ".join(f"{d['label']}: yours {d['yours']} vs {d['theirs']}" for d in m.get("differences", []))
            out.append(f"- {m['name']} ({m['run_id']}) by {m['author']}, {_pct(m.get('metric'))}; differs in {diffs or 'nothing recorded'}; saved at {m.get('checkpoint') or '?'}")
    else:
        out.append("NEW: nobody in the organization has trained this yet.")
    for w in r.get("warnings", [])[:4]:
        out.append(f"WARNING: {w['count']} of {w['of_similar']} similar runs: {w['label']}." + (f" Fix that worked: {w['fix']}." if w.get("fix") else ""))
        for t in w.get("did_not_work", [])[:1]:
            out.append(f"  (did not help: {t})")
    out.append(f"(Plan understood as: {r.get('plan')})")
    return "\n".join(out)


@mcp.tool()
def ask_memory(question: str) -> str:
    """Ask the organization's memory anything about its models, documents, datasets or people.
    Example: 'What is our best CIFAR-100 model and where is it saved?'"""
    r = _post("/api/ask", {"question": question})
    src = "; ".join(f"{s['title']} ({s['id']})" for s in r.get("sources", []))
    return r["answer"] + (f"\n\nSources: {src}" if src else "")


@mcp.tool()
def find_experts(topic: str) -> str:
    """Who in the organization knows most about a topic (from the models they trained and documents they wrote)."""
    people = _get("/api/experts", q=topic)
    if not people:
        return "Nobody has worked on this yet."
    return "\n".join(f"- {p['person']}: " + "; ".join(e["title"] for e in p["evidence"][:3]) for p in people)


@mcp.tool()
def get_model(run_id: str) -> str:
    """Full record of one trained model or run (results, settings, checkpoint, documents, lessons, reuse code)."""
    r = _get(f"/api/runs/{run_id}")
    return json.dumps({"card": r["card"], "lesson": {k: r["run"].get(k) for k in ("status", "failure_type", "symptom",
                       "root_cause", "fix", "tried")}, "related": r["related_models"][:5]}, indent=2, default=str)


@mcp.tool()
def log_training_run(output: str, code: str = "", author: str = "", notes: str = "") -> str:
    """Save a finished or failed training run so the team remembers it.
    output: the printed training log or error; code: the training code (secrets are removed automatically).
    If an earlier attempt by the same person failed, the fix is learned automatically by comparing the two."""
    r = _post("/api/runs/auto", {"author": author or AUTHOR, "code": code, "log_text": output, "notes": notes})
    run = r["run"]
    msg = [f"Saved {run['run_id']}: {run['status']}" + (f" ({run['failure_type']}: {run['symptom']})" if run["status"] != "success" else "")]
    for l in r.get("auto_lessons", []):
        msg.append(f"Learned: {l['run_id']} was fixed by: {l['fix']}" if "fix" in l else f"Noted: {l.get('tried')}")
    if r.get("secrets_removed"):
        msg.append(f"Removed {r['secrets_removed']} secret(s) before saving.")
    return "\n".join(msg)


@mcp.tool()
def add_document(title: str, text: str, author: str = "") -> str:
    """Save notes, a model card or an experiment write-up to the organization's memory (Markdown or plain text).
    Lines like 'Model: resnet18', 'Dataset: CIFAR-100', 'Val accuracy: 71%', 'Checkpoint: s3://...' are read automatically."""
    r = _post("/api/documents/text", {"title": title, "text": text, "uploaded_by": author or AUTHOR})
    d = r["document"]
    return f"Saved '{d['title']}' ({d['doc_id']}). Models found: {', '.join(r['created'] + r['linked']) or 'none'}."


if __name__ == "__main__":
    mcp.run()
