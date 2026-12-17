"""Works out what fixed a failed run, so the developer never has to type it.

When a developer logs a new run, we look back at their earlier attempts at the same thing (same person,
same model family and dataset, or the same named experiment). If the earlier attempts failed:

* the new run SUCCEEDED (or got past that failure): the difference between the runs is the fix.
  It is written onto each failed attempt as an auto-detected lesson.
* the new run failed THE SAME WAY: the change is remembered as "tried this, did not help".

The difference covers settings (learning rate, batch size, optimizer, epochs), techniques found in the
code (gradient clipping, mixed precision, warmup, normalization...) and the raw code diff. With an LLM
key, the LLM turns that into a one-line fix and cause; otherwise a rule-based summary is used.
A lesson a human typed or confirmed is never overwritten.
"""
from __future__ import annotations

import difflib
from typing import Any, Dict, List, Optional, Tuple

from . import llm
from .similarity import FAILURE_LABELS, is_failure, is_trivial_crash, model_family, norm_dataset

MAX_CHAIN = 5

SETTING_LABELS = {"learning_rate": "learning rate", "batch_size": "batch size", "optimizer": "optimizer",
                  "epochs": "epochs", "num_classes": "output classes", "model": "model"}

# (failure type, change) -> likely root cause, for the no-LLM path
CAUSE_HINTS: List[Tuple[str, str, str]] = [
    ("diverged_nan", "lr_down", "learning rate was too high"),
    ("diverged_nan", "gradient clipping", "gradients were exploding"),
    ("diverged_nan", "learning-rate warmup", "early updates were too large without warmup"),
    ("oom", "batch_down", "the batch did not fit in GPU memory"),
    ("oom", "mixed precision", "fp32 activations used too much GPU memory"),
    ("oom", "gradient checkpointing", "activations used too much GPU memory"),
    ("no_learning", "input normalization", "inputs were not normalized"),
    ("no_learning", "lr_up", "learning rate was too low"),
    ("overfitting", "early stopping", "the model memorized the training data"),
    ("overfitting", "weight decay", "the model memorized the training data"),
    ("overfitting", "dropout", "the model memorized the training data"),
    ("overfitting", "data augmentation", "the model memorized the training data"),
    ("overfitting", "epochs_down", "it trained for too many epochs"),
    ("label_mismatch", "num_classes", "the output layer size did not match the number of classes"),
    ("class_imbalance", "class weighting", "the minority class was under-weighted"),
    ("data_leakage", "deduplicated / grouped split", "the same entities were in train and validation"),
]


def _fmt(v: Any) -> str:
    if isinstance(v, float):
        return f"{v:g}"
    return str(v)


def same_thread(a: Dict[str, Any], b: Dict[str, Any]) -> bool:
    """Are these two attempts at the same piece of work by the same person?"""
    if (a.get("author") or "").lower() != (b.get("author") or "").lower() or not a.get("author"):
        return False
    if a.get("experiment") and b.get("experiment"):
        return a["experiment"].lower() == b["experiment"].lower()
    fam_a, fam_b = model_family(a.get("model", "")), model_family(b.get("model", ""))
    ds_a, ds_b = norm_dataset(a.get("dataset", "")), norm_dataset(b.get("dataset", ""))
    if not (fam_a and fam_b) and not (ds_a and ds_b):
        return False
    if fam_a and fam_b and fam_a != fam_b:
        return False
    if ds_a and ds_b and ds_a != ds_b:
        return False
    return True


def failure_chain(new: Dict[str, Any], runs: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """The developer's consecutive failed attempts right before `new`, most recent first."""
    earlier = [r for r in runs if r["run_id"] != new["run_id"] and (r.get("created_at") or "") <= (new.get("created_at") or "")
               and same_thread(r, new)]
    earlier.sort(key=lambda r: r.get("created_at") or "", reverse=True)
    chain = []
    for r in earlier:
        if not is_failure(r):
            break
        if is_trivial_crash(r):
            continue  # a typo between attempts is not an attempt
        chain.append(r)
        if len(chain) >= MAX_CHAIN:
            break
    return chain


def diff_runs(old: Dict[str, Any], new: Dict[str, Any]) -> Dict[str, Any]:
    settings = []
    for key in ("learning_rate", "batch_size", "optimizer", "epochs", "num_classes"):
        a, b = old.get(key), new.get(key)
        if a in (None, "") or b in (None, ""):
            continue
        if isinstance(a, (int, float)) and isinstance(b, (int, float)):
            if abs(float(a) - float(b)) <= 1e-12 * max(abs(float(a)), 1.0):
                continue
        elif str(a).lower() == str(b).lower():
            continue
        settings.append({"field": key, "before": a, "after": b})
    t_old, t_new = set(old.get("techniques") or []), set(new.get("techniques") or [])
    code_diff = ""
    if old.get("code") and new.get("code") and old["code"] != new["code"]:
        lines = [l for l in difflib.unified_diff(old["code"].splitlines(), new["code"].splitlines(), lineterm="", n=0)
                 if (l.startswith("+") or l.startswith("-")) and not l.startswith(("+++", "---")) and l[1:].strip()]
        code_diff = "\n".join(lines[:40])
    return {"settings": settings, "added": sorted(t_new - t_old), "removed": sorted(t_old - t_new),
            "code_diff": code_diff}


def has_changes(d: Dict[str, Any]) -> bool:
    return bool(d["settings"] or d["added"] or d["removed"] or d["code_diff"])


def change_count(d: Dict[str, Any]) -> int:
    n = len(d["settings"]) + len(d["added"]) + len(d["removed"])
    return n if n else (1 if d["code_diff"] else 0)


def describe(d: Dict[str, Any]) -> str:
    parts = [f"{SETTING_LABELS.get(s['field'], s['field'])} {_fmt(s['before'])} → {_fmt(s['after'])}" for s in d["settings"]]
    if d["added"]:
        parts.append("added " + ", ".join(d["added"]))
    if d["removed"]:
        parts.append("removed " + ", ".join(d["removed"]))
    if not parts and d["code_diff"]:
        changed = [l for l in d["code_diff"].splitlines() if l.startswith("+")][:2]
        parts.append("code change: " + "; ".join(l[1:].strip() for l in changed) if changed else "code change")
    return "; ".join(parts)


def _change_tags(d: Dict[str, Any]) -> List[str]:
    tags = list(d["added"])
    for s in d["settings"]:
        a, b = s["before"], s["after"]
        if s["field"] == "num_classes":
            tags.append("num_classes")
        if isinstance(a, (int, float)) and isinstance(b, (int, float)):
            short = {"learning_rate": "lr", "batch_size": "batch", "epochs": "epochs"}.get(s["field"])
            if short:
                tags.append(f"{short}_{'down' if b < a else 'up'}")
    return tags


def rule_cause(failure_type: str, d: Dict[str, Any]) -> str:
    tags = set(_change_tags(d))
    causes = []
    for ftype, tag, cause in CAUSE_HINTS:
        if ftype == failure_type and tag in tags and cause not in causes:
            causes.append(cause)
    return ("Likely: " + " and ".join(causes)) if causes else ""


def llm_lesson(old: Dict[str, Any], new: Dict[str, Any], d: Dict[str, Any]) -> Optional[Dict[str, str]]:
    if not llm.available():
        return None
    prompt = (
        "An ML training run failed. The same developer then changed something and ran again.\n"
        f"Failed run: {old.get('model')} on {old.get('dataset')}, failure: "
        f"{FAILURE_LABELS.get(old.get('failure_type'), old.get('failure_type'))}; symptom: {old.get('symptom')}\n"
        f"Log tail of failed run:\n{(old.get('log_tail') or '')[-1200:]}\n\n"
        f"Next run outcome: {new.get('status')} ({new.get('failure_type')})\n"
        f"Detected changes: {describe(d)}\n"
        f"Code diff (- removed, + added):\n{d['code_diff'][:3000]}\n\n"
        "Reply with ONLY a JSON object: {\"fix\": one short sentence naming the concrete change that fixed it, "
        "\"root_cause\": one short sentence on why the first run failed}. Be specific (numbers, function names). "
        "If several changes were made and you cannot tell which mattered, say so in fix."
    )
    out = llm.extract_json(llm.chat([{"role": "user", "content": prompt}], temperature=0.1))
    if out and out.get("fix"):
        return {"fix": str(out["fix"]).strip(), "root_cause": str(out.get("root_cause") or "").strip()}
    return None


def editable(run: Dict[str, Any]) -> bool:
    return not run.get("fix") or run.get("fix_source") == "auto"


def link(new: Dict[str, Any], runs: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Compare `new` with the developer's earlier failed attempts.

    Returns {"new": updated new run, "updated": [changed earlier runs], "lessons": [summaries for the UI]}.
    Nothing is saved here; the caller saves.
    """
    result: Dict[str, Any] = {"new": dict(new), "updated": [], "lessons": []}
    if is_trivial_crash(new) or new.get("source") == "document":
        return result  # typos teach nothing; documents describe finished work, not a new attempt  # a typo teaches the team nothing and proves nothing about earlier runs
    chain = failure_chain(new, runs)
    if not chain:
        return result
    new = result["new"]
    new["follows"] = chain[0]["run_id"]
    llm_used = False
    # The change between the last failed attempt and this run is what tipped it over.
    decisive = diff_runs(chain[0], new)
    decisive_text = describe(decisive) if has_changes(decisive) else ""

    for idx, old in enumerate(chain):
        d = diff_runs(old, new)
        if not has_changes(d):
            continue
        change = describe(d)
        # Only a run that actually trained proves the old failure is gone: it succeeded, or it ran to the
        # end with a different, quality-level problem (status "unstable": overfitting, imbalance...).
        # A different crash (a typo, a NameError) proves nothing, so it is recorded as an attempt instead.
        resolved = new.get("status") == "success" or (
            new.get("status") == "unstable" and (new.get("failure_type") or "none") != old.get("failure_type"))
        old = dict(old)
        if resolved:
            if not editable(old):
                continue
            human_cause = old.get("root_cause") if old.get("fix_source") != "auto" else ""
            lesson = llm_lesson(old, new, d) if not llm_used else None
            if lesson:
                llm_used = True  # one LLM call per save keeps logging fast
            fix = lesson["fix"] if lesson else change
            if not lesson and idx > 0 and decisive_text and decisive_text != change:
                fix += f" (the change that made it work: {decisive_text})"
            if new.get("status") != "success":
                fix += f" (then hit a different problem: {FAILURE_LABELS.get(new.get('failure_type'), new.get('failure_type'))})"
            old["fix"] = fix
            old["fix_source"] = "auto"
            old["fix_confidence"] = "high" if change_count(d) == 1 or (idx > 0 and change_count(decisive) == 1) else "medium"
            old["fixed_by"] = new["run_id"]
            old["fix_diff"] = d["code_diff"][:2000]
            old["root_cause"] = (human_cause or (lesson or {}).get("root_cause")
                                 or rule_cause(old.get("failure_type", ""), d) or "")
            result["updated"].append(old)
            result["lessons"].append({"run_id": old["run_id"], "failure": FAILURE_LABELS.get(old.get("failure_type"), ""),
                                      "fix": old["fix"], "root_cause": old["root_cause"],
                                      "confidence": old["fix_confidence"], "source": "llm" if lesson else "rules"})
        else:
            # Did not work: remember the attempt on the original failure (the oldest in the chain).
            root = dict(chain[-1])
            prev = chain[0]
            step = diff_runs(prev, new)
            if not has_changes(step):
                break
            label = FAILURE_LABELS.get(new.get("failure_type"), "failing")
            same = new.get("failure_type") == root.get("failure_type")
            entry = f"{describe(step)}: {'still ' + label if same else 'then failed differently: ' + label} ({new['run_id']})"
            if entry not in (root.get("tried") or []):
                root["tried"] = list(root.get("tried") or []) + [entry]
                result["updated"].append(root)
                result["lessons"].append({"run_id": root["run_id"], "tried": entry})
            break
    note = ""
    if any("fix" in l for l in result["lessons"]):
        note = "Fixed " + ", ".join(l["run_id"] for l in result["lessons"] if "fix" in l) + "."
    elif result["lessons"]:
        note = f"Another attempt at {chain[-1]['run_id']}."
    if note:
        new["notes"] = (new.get("notes", "") + " " + note).strip()
    return result
