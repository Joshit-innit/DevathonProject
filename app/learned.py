"""What the organization has learned: knowledge the memory builds by itself, without anyone writing it.

With Hindsight:
  * Playbook pages: living documents Hindsight writes about a question ("our CIFAR-100 playbook") and
    rebuilds after every consolidation, so they improve as runs and documents arrive.
  * Beliefs: Hindsight's observations, consolidated from many facts, each with its evidence and history.
Without a key, the same views are built from the local ledger (so the demo still works).
"""
from __future__ import annotations

from collections import defaultdict
from typing import Any, Dict, List, Optional

from . import config, ledger, registry
from .similarity import FAILURE_LABELS, is_failure, model_family, norm_dataset

PLAYBOOKS = [
    {"key": "cifar100", "name": "CIFAR-100 playbook",
     "query": "What works and what fails when training image classifiers on CIFAR-100 in this organization? List the best "
              "trained models with results and where they are saved, the settings that failed and the fixes that worked.",
     "match": {"dataset": "cifar-100"}},
    {"key": "t4", "name": "Training on a T4 GPU",
     "query": "What have we learned about training on 16 GB T4 GPUs: batch sizes and models that ran out of memory, "
              "mixed precision, and the settings that work?",
     "match": {"gpu": "T4"}},
    {"key": "nlp", "name": "Sentiment and language models",
     "query": "Which sentiment and NLP models do we already have, for which languages and datasets, which should be used "
              "when, and what went wrong while training them?",
     "match": {"task_contains": "sentiment"}},
    {"key": "failures", "name": "Most common training failures",
     "query": "Which training failures happen most often in this team, why, and what fixes worked? Include repeated mistakes.",
     "match": {"failures": True}},
]


# ------------------------------------------------------------------------------------------- local
def _matches(r: Dict[str, Any], m: Dict[str, Any]) -> bool:
    if "dataset" in m:
        return norm_dataset(r.get("dataset", "")) == norm_dataset(m["dataset"])
    if "gpu" in m:
        return (r.get("gpu") or "").upper() == m["gpu"]
    if "task_contains" in m:
        return m["task_contains"] in (r.get("task") or "").lower() or r.get("dataset") in ("imdb", "sst-2", "telugu-reviews", "hindi-reviews")
    if m.get("failures"):
        return is_failure(r)
    return False


def _fmt_metric(r: Dict[str, Any]) -> str:
    hm = registry.headline_metric(r.get("metrics") or {})
    if not hm:
        return "-"
    return f"{hm[1] * 100:.1f}% {hm[0].replace('_', ' ')}" if hm[1] <= 1 and "loss" not in hm[0] else f"{hm[1]} {hm[0]}"


def local_page(pb: Dict[str, Any]) -> str:
    runs = [r for r in ledger.list_runs() if _matches(r, pb["match"])]
    lines = [f"# {pb['name']}", "", f"*Built from {len(runs)} runs in the team's memory. It updates as new runs and documents arrive.*", ""]
    trained = sorted([r for r in runs if registry.is_trained(r)],
                     key=lambda r: -(registry.headline_metric(r.get("metrics") or {}) or ("", 0))[1])
    if trained:
        lines += ["## Models you can reuse", "", "| Model | Result | Owner | Saved at |", "|---|---|---|---|"]
        for r in trained[:6]:
            lines.append(f"| {r.get('name') or r.get('model')} ({r['run_id']}) | {_fmt_metric(r)} | {r.get('author')} | {r.get('checkpoint') or '-'} |")
        lines.append("")
    groups: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in runs:
        if is_failure(r) and r.get("failure_type") not in (None, "other"):
            groups[r["failure_type"]].append(r)
    if groups:
        lines += ["## What goes wrong, and the fix", ""]
        for ftype, rs in sorted(groups.items(), key=lambda kv: -len(kv[1])):
            fixes = [r["fix"] for r in rs if r.get("fix")]
            causes = [r["root_cause"] for r in rs if r.get("root_cause")]
            people = sorted({r.get("author") for r in rs})
            lines.append(f"- **{FAILURE_LABELS.get(ftype, ftype)}**: {len(rs)} runs ({', '.join(people)})."
                         + (f" Cause: {causes[0]}." if causes else "") + (f" **Fix:** {fixes[0]}." if fixes else " No fix recorded yet."))
        lines.append("")
    if not trained and not groups:
        lines.append("Nothing recorded on this topic yet.")
    return "\n".join(lines)


def local_beliefs() -> List[Dict[str, Any]]:
    """Patterns consolidated from many runs, with evidence and how the belief changed over time."""
    groups: Dict[tuple, List[Dict[str, Any]]] = defaultdict(list)
    for r in ledger.list_runs():
        if is_failure(r) and r.get("failure_type") not in (None, "other"):
            groups[(model_family(r.get("model", "")) or "?", norm_dataset(r.get("dataset", "")), r["failure_type"])].append(r)
    beliefs = []
    for (fam, ds, ftype), rs in groups.items():
        if len(rs) < 2:
            continue
        rs.sort(key=lambda r: r.get("created_at") or "")
        fixed = [r for r in rs if r.get("fix")]
        nice = {"resnet": "ResNet", "vit": "ViT", "cnn": "CNN", "lstm": "LSTM", "bert": "BERT", "mlp": "MLP",
                "gbdt": "Gradient-boosted tree", "efficientnet": "EfficientNet", "mobilenet": "MobileNet"}.get(fam, fam.title())
        text = (f"{nice} models on {rs[0].get('dataset')} tend to fail with "
                f"{FAILURE_LABELS.get(ftype, ftype)} ({len(rs)} runs, {len({r.get('author') for r in rs})} people).")
        if fixed:
            text += f" What fixes it: {fixed[0]['fix']}."
        history = [{"date": (rs[0].get("created_at") or "")[:10], "change": f"first seen in {rs[0]['run_id']} ({rs[0].get('author')})"}]
        if fixed:
            history.append({"date": (fixed[0].get("created_at") or "")[:10], "change": f"fix learned from {fixed[0]['run_id']}"})
        if len(rs) > 2:
            history.append({"date": (rs[-1].get("created_at") or "")[:10], "change": f"still repeated: {rs[-1]['run_id']} ({rs[-1].get('author')})"})
        beliefs.append({"text": text, "evidence": [r["run_id"] for r in rs], "evidence_count": len(rs), "history": history})
    beliefs.sort(key=lambda b: -b["evidence_count"])
    return beliefs


# ------------------------------------------------------------------------------------------- Hindsight
def _client():
    from .memory import get_memory
    backend = get_memory()
    return backend if backend.name == "hindsight" else None


def hindsight_pages(backend: Any, create_missing: bool = True) -> List[Dict[str, Any]]:
    c, bank = backend.client, backend.bank_id
    backend.ensure_bank()
    tree = c.get_page_tree(bank_id=bank)
    existing: Dict[str, Any] = {}

    def walk(nodes: List[Any]) -> None:
        for n in nodes or []:
            if getattr(n, "kind", "") != "folder":
                existing[getattr(n, "name", "")] = n
            walk(getattr(n, "children", None) or [])
    walk(getattr(tree, "roots", None) or [])
    out = []
    for pb in PLAYBOOKS:
        node = existing.get(pb["name"])
        if node is None and create_missing:
            res = c.create_page(bank_id=bank, name=pb["name"], source_query=pb["query"])
            out.append({"key": pb["key"], "name": pb["name"], "page_id": res.page_id, "markdown": "",
                        "status": "building", "source": "hindsight"})
            continue
        if node is None:
            continue
        page = c.get_page(bank_id=bank, page_id=node.id)
        out.append({"key": pb["key"], "name": pb["name"], "page_id": node.id, "markdown": getattr(page, "markdown", "") or "",
                    "status": "stale" if getattr(node, "is_stale", False) else "ready",
                    "updated": str(getattr(node, "timestamp", "") or ""), "source": "hindsight"})
    return out


def hindsight_beliefs(backend: Any, limit: int = 40) -> List[Dict[str, Any]]:
    resp = backend.client.list_memories(bank_id=backend.bank_id, type="observation", limit=limit)
    out = []
    for m in getattr(resp, "items", None) or []:
        hist = []
        for h in getattr(m, "history", None) or []:
            hist.append({"date": str(getattr(h, "changed_at", None) or getattr(h, "date", None) or (h.get("changed_at") if isinstance(h, dict) else ""))[:10],
                         "change": str(getattr(h, "previous_text", None) or (h.get("previous_text") if isinstance(h, dict) else h))[:200]})
        ev = list(getattr(m, "source_memory_ids", None) or [])
        out.append({"text": getattr(m, "text", ""), "evidence": ev[:10], "evidence_count": len(ev), "history": hist,
                    "updated": str(getattr(m, "consolidated_at", None) or getattr(m, "var_date", None) or "")[:10]})
    out.sort(key=lambda b: -b["evidence_count"])
    return out


def learned(refresh: bool = False) -> Dict[str, Any]:
    backend = _client()
    if backend is not None:
        try:
            pages = hindsight_pages(backend)
            if refresh:
                for p in pages:
                    if p.get("page_id"):
                        try:
                            backend.client.refresh_mental_model(bank_id=backend.bank_id, mental_model_id=p["page_id"])
                            p["status"] = "refreshing"
                        except Exception:
                            pass
            beliefs = hindsight_beliefs(backend)
            # pages are built in the background: show the local version until Hindsight's is ready
            for p in pages:
                if not p["markdown"]:
                    pb = next(x for x in PLAYBOOKS if x["key"] == p["key"])
                    p["markdown"] = local_page(pb) + "\n\n*Hindsight is still writing this page; this is the local preview.*"
            return {"source": "hindsight", "pages": pages, "beliefs": beliefs or local_beliefs(),
                    "beliefs_source": "hindsight" if beliefs else "local", "error": None}
        except Exception as exc:
            error = str(exc)
    else:
        error = None
    return {"source": "local", "pages": [{"key": pb["key"], "name": pb["name"], "markdown": local_page(pb),
                                          "status": "ready", "source": "local"} for pb in PLAYBOOKS],
            "beliefs": local_beliefs(), "beliefs_source": "local", "error": error}
