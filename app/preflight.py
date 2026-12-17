"""The pre-flight check: compares a planned run against everything the team has learned."""
from __future__ import annotations

import re
from typing import Any, Dict, List

from . import experts, ledger, llm, memory, registry, similarity

STATIC_BASELINE = (
    "Generic advice (no team history): tune the learning rate, normalize your inputs, watch validation "
    "loss, use early stopping, and keep the batch size within GPU memory."
)


def structured_advice(analysis: Dict[str, Any]) -> str:
    """Plain-English summary built from exact counts, used when Hindsight reflect is unavailable."""
    if analysis["risk"] == "unknown":
        return "No similar runs in team memory yet, so there is nothing specific to warn about."
    if not analysis["warnings"]:
        return (f"{analysis['similar_count']} similar past run(s) found and none failed. "
                "Your plan matches setups that have worked for this team.")
    lines = []
    for w in analysis["warnings"]:
        line = (f"{w['count']} of {analysis['similar_count']} similar runs: {w['label']}"
                + (f" (symptom: {w['symptom']})" if w["symptom"] else "") + ".")
        if w["root_cause"]:
            line += f" Cause: {w['root_cause']}."
        if w["fix"]:
            line += f" Fix that worked: {w['fix']}."
        if w.get("did_not_work"):
            line += " Tried without success: " + "; ".join(w["did_not_work"]) + "."
        lines.append(line)
    return "\n".join(lines)


def run_without_memory(planned: Dict[str, Any]) -> Dict[str, Any]:
    """Demo switch: what a generic assistant says with no organizational memory at all."""
    plan_text = similarity.describe_plan(planned)
    baseline = llm.baseline_advice(plan_text)
    return {"memory_off": True, "plan": plan_text, "verdict": "unknown", "risk": "unknown", "warnings": [],
            "exact": [], "similar_models": [], "alternatives": [], "savings": None, "similar_count": 0,
            "failed_count": 0, "evidence": [], "memories_used": [], "reflect": None, "structured_advice": "",
            "without_memory": baseline or STATIC_BASELINE, "without_memory_source": "llm" if baseline else "static",
            "memory_backend": "off", "memory_label": "Memory switched off", "memory_error": None, "check_id": None}


def run_preflight(planned: Dict[str, Any], notes: str = "", quick: bool = False) -> Dict[str, Any]:
    """quick=True skips the slower Hindsight reflect and LLM baseline (used by the Colab helper before training)."""
    runs = ledger.list_runs()
    analysis = similarity.analyze(planned, runs)
    plan_text = similarity.describe_plan(planned)
    backend = memory.get_memory()

    query = f"ML training run plan: {plan_text}. {notes}".strip()
    recalled: List[Dict[str, Any]] = []
    memory_error = None
    reflect_text = None
    try:
        recalled = [] if quick else backend.recall(query)
    except Exception as exc:
        memory_error = f"recall failed: {exc}"
    try:
        reflect_text = None if quick else backend.reflect(
            f"A teammate is about to start this ML training run: {plan_text}. {notes} "
            "First: has anyone in this organization already trained this model (same architecture, dataset "
            "and settings)? If so, say who, when, its results, its cost in GPU-hours, where the trained model is "
            "saved and which document describes it. Then, from past runs, list failures with similar setups, "
            "what fixed them, and what to change before starting. If nothing relevant was recorded, say so plainly."
        )
    except Exception as exc:
        memory_error = (memory_error + "; " if memory_error else "") + f"reflect failed: {exc}"

    baseline = None if quick else llm.baseline_advice(plan_text)
    baseline_source = "llm" if baseline else "static"

    evidence = [
        {k: r.get(k) for k in ("run_id", "author", "created_at", "model", "dataset", "optimizer",
                              "learning_rate", "batch_size", "status", "failure_type", "symptom",
                              "fix", "similarity")}
        for r in analysis["similar"][:8]
    ]
    result = {
        "plan": plan_text,
        "risk": analysis["risk"],
        "similar_count": analysis["similar_count"],
        "failed_count": analysis["failed_count"],
        "warnings": analysis["warnings"],
        "evidence": evidence,
        "structured_advice": structured_advice(analysis),
        "memory_backend": backend.name,
        "memory_label": backend.label,
        "memories_used": recalled,
        "reflect": reflect_text,
        "memory_error": memory_error,
        "without_memory": baseline or STATIC_BASELINE,
        "without_memory_source": baseline_source,
        "memory_size": len(runs),
    }
    dup = registry.check(planned, runs, ledger.list_documents())
    result.update(verdict=dup["verdict"], exact=dup["exact"], similar_models=dup["similar"],
                  alternatives=dup["alternatives"], savings=dup["savings"])
    result["check_id"] = ledger.add_preflight({
        "plan": plan_text, "risk": result["risk"], "warnings": len(result["warnings"]),
        "matched_failures": result["failed_count"], "memory_size": len(runs), "verdict": dup["verdict"],
        "potential_gpu_hours": (dup["savings"] or {}).get("gpu_hours"), "potential_inr": (dup["savings"] or {}).get("inr"),
        "reused": None,
    })
    return result


def mark_reused(check_id: int, run_id: str) -> Dict[str, Any]:
    """The developer chose to reuse an existing model instead of training: count the saving."""
    run = ledger.get_run(run_id)
    if not run:
        raise KeyError(run_id)
    hours = run.get("gpu_hours") or 0
    inr = round(hours * registry.gpu_rate(run.get("gpu")), 0) if hours else 0
    entry = ledger.update_preflight(check_id, {"reused": run_id, "saved_gpu_hours": hours, "saved_inr": inr})
    if entry is None:
        raise KeyError(str(check_id))
    return entry


def _sources(recalled: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Turn recalled memories into clickable sources (documents and models), de-duplicated."""
    docs = {d["doc_id"]: d for d in ledger.list_documents()}
    runs = {r["run_id"]: r for r in ledger.list_runs()}
    out, seen = [], set()
    for m in recalled:
        ids = []
        if m.get("doc_id"):
            ids.append(("doc", m["doc_id"]))
        if m.get("run_id"):
            ids.append(("model", m["run_id"]))
        if m.get("document_id") and not ids:
            did = m["document_id"]
            ids.append(("doc", did) if did in docs else ("model", did))
        for kind, i in ids:
            if (kind, i) in seen:
                continue
            if kind == "doc" and i in docs:
                out.append({"kind": "doc", "id": i, "title": docs[i].get("title")})
            elif kind == "model" and i in runs:
                r = runs[i]
                out.append({"kind": "model", "id": i, "title": r.get("name") or f"{r.get('model')} / {r.get('dataset')} ({i})"})
            else:
                continue
            seen.add((kind, i))
    return out[:8]


def exact_facts(question: str) -> List[str]:
    """Things a database answers better than a language model: the best model on a dataset, models trained twice."""
    q = question.lower()
    facts: List[str] = []
    runs = ledger.list_runs()
    if re.search(r"\b(best|top|highest|most accurate)\b", q):
        ds = registry.plan_from_text(question, runs).get("dataset")
        if ds:
            trained = [r for r in runs if registry.is_trained(r) and similarity.norm_dataset(r.get("dataset", "")) == similarity.norm_dataset(ds)]
            ranked = sorted([r for r in trained if registry.headline_metric(r.get("metrics") or {})],
                            key=lambda r: -registry.headline_metric(r["metrics"])[1])
            for i, r in enumerate(ranked[:3]):
                name, val = registry.headline_metric(r["metrics"])
                facts.append(f"{'Best' if i == 0 else 'Next'} model on {ds}: {r.get('name') or r.get('model')} ({r['run_id']}) by "
                             f"{r.get('author')}, {val * 100:.1f}% {name.replace('_', ' ')}, saved at {r.get('checkpoint') or 'unknown'}.")
    if re.search(r"\b(twice|duplicat\w*|retrain\w*|trained again|same model again)\b", q):
        dupes = stats()["past_duplicates"]
        facts += [f"{d['name']}: {d['author']} retrained {d['duplicate_of']} (by {d['duplicate_of_author']}) as {d['run_id']}, "
                  f"wasting {d['gpu_hours']} GPU-hours." for d in dupes] or ["No model has been trained twice with identical settings."]
    return facts


LANG_NAMES = {"hi": "Hindi", "te": "Telugu", "ta": "Tamil", "kn": "Kannada", "en": "English"}


def detect_language(text: str) -> str:
    if re.search(r"[\u0C00-\u0C7F]", text or ""):
        return "te"
    if re.search(r"[\u0900-\u097F]", text or ""):
        return "hi"
    if re.search(r"[\u0B80-\u0BFF]", text or ""):
        return "ta"
    if re.search(r"[\u0C80-\u0CFF]", text or ""):
        return "kn"
    return "en"


def ask(question: str, language: str = "auto", use_memory: bool = True) -> Dict[str, Any]:
    lang = detect_language(question) if language in ("", "auto", None) else language
    lang_note = "" if lang == "en" else f" Answer in {LANG_NAMES.get(lang, lang)}, keeping model names, numbers and file paths as they are."
    if not use_memory:
        ans = llm.chat([{"role": "user", "content": question + lang_note}]) if llm.available() else None
        return {"answer": ans or "Without memory I have no idea what your organization has trained or written down.",
                "memories_used": [], "sources": [], "experts": [], "memory_backend": "off", "error": None, "language": lang}
    who = experts.find(question) if experts.is_who_question(question) else []
    facts = exact_facts(question)
    backend = memory.get_memory()
    error = None
    answer = None
    recalled: List[Dict[str, Any]] = []
    try:
        recalled = backend.recall(question, limit=8)
    except Exception as exc:
        error = f"recall failed: {exc}"
    try:
        answer = backend.reflect(question + " Name the documents and run ids your answer is based on." + lang_note,
                                 context=("Exact facts from the model registry:\n" + "\n".join(facts)) if facts else None)
    except Exception as exc:
        error = (error + "; " if error else "") + f"reflect failed: {exc}"
    if not answer and recalled and llm.available():
        context = "\n".join([f"- {f}" for f in facts] + [f"- {m['text'][:600]}" for m in recalled[:8]])
        answer = llm.chat([
            {"role": "system", "content": "Answer using ONLY the organization's memory below. Be specific: who, "
                                          "which run id, results, GPU-hours, where the model is saved, which "
                                          "document. If the memory does not contain the answer, say so."},
            {"role": "user", "content": f"Memory:\n{context}\n\nQuestion: {question}{lang_note}"}])
    if not answer and facts:
        answer = "\n".join(facts)
    if not answer and who:
        answer = "People who know most about this:\n" + "\n".join(
            f"- {e['person']}: " + "; ".join(x["title"] for x in e["evidence"][:3]) for e in who)
    if not answer:
        answer = ("(Local fallback, no reasoning layer.) Most relevant memories:\n"
                  + "\n".join("- " + m["text"][:300] for m in recalled[:3])) if recalled else \
            "Nothing relevant found in the organization's memory."
    if lang != "en" and backend.name == "local" and not llm.available():
        answer += f"\n\n(Answers in {LANG_NAMES.get(lang, lang)} need Hindsight or a Claude key.)"
    return {"answer": answer, "memories_used": recalled, "sources": _sources(recalled), "experts": who,
            "memory_backend": backend.name, "error": error, "language": lang}


def stats() -> Dict[str, Any]:
    runs = ledger.list_runs()
    pre = ledger.list_preflights()
    failed = [r for r in runs if r.get("status") in ("failed", "unstable")]
    by_type: Dict[str, int] = {}
    for r in failed:
        by_type[r["failure_type"]] = by_type.get(r["failure_type"], 0) + 1
    with_fix = [r for r in failed if r.get("fix")]
    caught = [p for p in pre if p.get("warnings", 0) > 0 and p.get("risk") in ("high", "medium")]
    auto = [r for r in failed if r.get("fix_source") in ("auto", "confirmed")]
    trained = sorted([r for r in runs if registry.is_trained(r)], key=lambda r: r.get("created_at") or "")
    past_dupes = []
    for i, r in enumerate(trained):
        earlier = [e for e in trained[:i] if registry.is_exact(r, e)]
        if earlier:
            past_dupes.append({"run_id": r["run_id"], "author": r.get("author"), "duplicate_of": earlier[0]["run_id"],
                               "duplicate_of_author": earlier[0].get("author"), "gpu_hours": r.get("gpu_hours") or 0,
                               "name": r.get("name") or f"{r.get('model')} / {r.get('dataset')}"})
    checks = [p for p in pre if p.get("verdict")]
    dupes = [p for p in checks if p.get("verdict") == "already_trained"]
    reused = [p for p in checks if p.get("reused")]
    return {
        "models_trained": sum(1 for r in runs if registry.is_trained(r)),
        "documents": len(ledger.list_documents()),
        "duplicates_caught": len(dupes),
        "reused": len(reused),
        "gpu_hours_saved": round(sum(p.get("saved_gpu_hours") or 0 for p in reused), 2),
        "inr_saved": round(sum(p.get("saved_inr") or 0 for p in reused)),
        "gpu_hours_total": round(sum(r.get("gpu_hours") or 0 for r in runs), 1),
        "gpu_hours_failed": round(sum(r.get("gpu_hours") or 0 for r in runs if r.get("status") in ("failed", "unstable")), 1),
        "past_duplicates": past_dupes,
        "past_duplicate_gpu_hours": round(sum(d["gpu_hours"] for d in past_dupes), 2),
        "runs": len(runs),
        "failed": len(failed),
        "lessons": len(with_fix),
        "auto_lessons": len(auto),
        "failure_types": by_type,
        "preflights": len(pre),
        "mistakes_caught": len(caught),
        "authors": sorted({r.get("author", "") for r in runs}),
        "preflight_history": [{"memory_size": p.get("memory_size", 0), "warnings": p.get("warnings", 0),
                               "risk": p.get("risk")} for p in pre[-30:]],
    }


def learning_curve(probe: Dict[str, Any], steps: int = 8) -> List[Dict[str, Any]]:
    """Replays history: how much does the agent know about this plan after N runs?"""
    runs = ledger.list_runs()
    if not runs:
        return []
    points = []
    marks = sorted({0, *[round(len(runs) * i / steps) for i in range(1, steps + 1)]})
    for n in marks:
        a = similarity.analyze(probe, runs[:n])
        fixes = sum(1 for w in a["warnings"] if w["fix"])
        points.append({"runs_in_memory": n, "similar_runs": a["similar_count"],
                       "failures_matched": a["failed_count"], "fixes_known": fixes, "risk": a["risk"]})
    return points
