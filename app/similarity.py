"""Finds past runs that look like a planned run, and turns them into warnings."""
from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from typing import Any, Dict, List, Optional

FAILURE_LABELS = {
    "diverged_nan": "training diverged (loss became NaN or exploded)",
    "oom": "ran out of GPU memory",
    "no_learning": "the model did not learn",
    "overfitting": "overfitting (validation got worse while training improved)",
    "data_leakage": "data leakage (suspiciously perfect validation score)",
    "label_mismatch": "labels did not match the output size",
    "shape_mismatch": "tensor shape mismatch",
    "class_imbalance": "class imbalance (high accuracy but minority class missed)",
    "other": "another failure",
}

_FAMILIES = [
    ("resnet", "resnet"), ("efficientnet", "efficientnet"), ("vit", "vit"),
    ("distilbert", "bert"), ("indicbert", "bert"), ("muril", "bert"), ("xlm-roberta", "roberta"), ("bert", "bert"), ("lstm", "lstm"), ("gru", "lstm"),
    ("xgboost", "gbdt"), ("lightgbm", "gbdt"), ("catboost", "gbdt"),
    ("mobilenet", "mobilenet"), ("cnn", "cnn"), ("mlp", "mlp"), ("transformer", "transformer"),
]


def is_failure(run: Dict[str, Any]) -> bool:
    return run.get("status") in ("failed", "unstable")


TRIVIAL_CRASHES = ("NameError", "SyntaxError", "IndentationError", "TabError", "KeyboardInterrupt")


def is_trivial_crash(run: Dict[str, Any]) -> bool:
    """A typo or syntax error before training: not an ML failure, not a training attempt."""
    if run.get("failure_type") != "other":
        return False
    text = (run.get("symptom") or "") + " " + (run.get("log_tail") or "")[-400:]
    return any(t in text for t in TRIVIAL_CRASHES)


def model_family(model: str) -> str:
    m = (model or "").lower()
    for key, fam in _FAMILIES:
        if key in m:
            return fam
    return re.sub(r"[^a-z0-9]", "", m.split("-")[0]) if m else ""


def norm_dataset(dataset: str) -> str:
    return re.sub(r"[^a-z0-9]", "", (dataset or "").lower())


def norm_optimizer(opt: str) -> str:
    return re.sub(r"[^a-z0-9]", "", (opt or "").lower())


def _lr_match(a: Optional[float], b: Optional[float]) -> float:
    if not a or not b or a <= 0 or b <= 0:
        return 0.0
    d = abs(math.log10(a / b))
    if d <= 0.3:
        return 1.0
    if d <= 0.7:
        return 0.7
    if d <= 1.0:
        return 0.35
    return 0.0


def _batch_match(a: Optional[int], b: Optional[int]) -> float:
    if not a or not b:
        return 0.0
    d = abs(math.log2(a / b))
    if d < 0.5:
        return 1.0
    if d < 1.5:
        return 0.6
    if d < 2.5:
        return 0.2
    return 0.0


WEIGHTS = {"model": 0.30, "dataset": 0.25, "optimizer": 0.10, "lr": 0.20, "batch": 0.10, "gpu": 0.05}


def similarity(planned: Dict[str, Any], run: Dict[str, Any]) -> float:
    parts = {}
    if planned.get("model") and run.get("model"):
        parts["model"] = 1.0 if model_family(planned["model"]) == model_family(run["model"]) else 0.0
    if planned.get("dataset") and run.get("dataset"):
        parts["dataset"] = 1.0 if norm_dataset(planned["dataset"]) == norm_dataset(run["dataset"]) else 0.0
    if planned.get("optimizer") and run.get("optimizer"):
        parts["optimizer"] = 1.0 if norm_optimizer(planned["optimizer"]) == norm_optimizer(run["optimizer"]) else 0.0
    if planned.get("learning_rate") and run.get("learning_rate"):
        parts["lr"] = _lr_match(planned["learning_rate"], run["learning_rate"])
    if planned.get("batch_size") and run.get("batch_size"):
        parts["batch"] = _batch_match(planned["batch_size"], run["batch_size"])
    if planned.get("gpu") and run.get("gpu"):
        parts["gpu"] = 1.0 if planned["gpu"].lower() == run["gpu"].lower() else 0.0
    if "model" not in parts and "dataset" not in parts:
        return 0.0
    total_w = sum(WEIGHTS[k] for k in parts)
    score = sum(WEIGHTS[k] * v for k, v in parts.items()) / total_w if total_w else 0.0
    if parts.get("model") == 0.0:
        score *= 0.7  # a different model family says little about this plan (a ViT OOM is not an EfficientNet OOM)
    return score


def find_similar(planned: Dict[str, Any], runs: List[Dict[str, Any]], min_sim: float = 0.55,
                 limit: int = 12) -> List[Dict[str, Any]]:
    scored = []
    for run in runs:
        if is_trivial_crash(run):
            continue
        s = similarity(planned, run)
        if s >= min_sim:
            scored.append({**run, "similarity": round(s, 2)})
    scored.sort(key=lambda r: (-r["similarity"], r.get("created_at", "")))
    return scored[:limit]


def analyze(planned: Dict[str, Any], runs: List[Dict[str, Any]], min_sim: float = 0.55) -> Dict[str, Any]:
    """Counts similar runs, groups failures, and collects the fixes that worked."""
    similar = find_similar(planned, runs, min_sim)
    failed = [r for r in similar if is_failure(r)]
    groups: Dict[str, Dict[str, Any]] = defaultdict(
        lambda: {"count": 0, "runs": [], "symptoms": Counter(), "fixes": Counter(), "causes": Counter(),
                 "tried": [], "auto": Counter()}
    )
    for r in failed:
        g = groups[r.get("failure_type") or "other"]
        g["count"] += 1
        g["runs"].append(r["run_id"])
        if r.get("symptom"):
            g["symptoms"][r["symptom"]] += 1
        if r.get("fix"):
            g["fixes"][r["fix"]] += 1
            if r.get("fix_source") == "auto":
                g["auto"][r["fix"]] += 1
        for t in r.get("tried") or []:
            if t not in g["tried"]:
                g["tried"].append(t)
        if r.get("root_cause"):
            g["causes"][r["root_cause"]] += 1

    warnings = []
    for ftype, g in sorted(groups.items(), key=lambda kv: -kv[1]["count"]):
        warnings.append({
            "failure_type": ftype,
            "label": FAILURE_LABELS.get(ftype, ftype),
            "count": g["count"],
            "of_similar": len(similar),
            "run_ids": g["runs"],
            "symptom": g["symptoms"].most_common(1)[0][0] if g["symptoms"] else "",
            "root_cause": g["causes"].most_common(1)[0][0] if g["causes"] else "",
            "fix": g["fixes"].most_common(1)[0][0] if g["fixes"] else "",
            "all_fixes": [f for f, _ in g["fixes"].most_common(3)],
            "fix_auto": bool(g["fixes"] and g["auto"].get(g["fixes"].most_common(1)[0][0])),
            "did_not_work": g["tried"][:3],
        })

    n = len(similar)
    if n == 0:
        risk = "unknown"
    else:
        rate = len(failed) / n
        top_failed = bool(similar and is_failure(similar[0]) and similar[0]["similarity"] >= 0.85)
        if (n >= 2 and rate >= 0.5) or top_failed:
            risk = "high"
        elif failed:
            risk = "medium"
        else:
            risk = "low"
    return {
        "similar": similar,
        "similar_count": n,
        "failed_count": len(failed),
        "warnings": warnings,
        "risk": risk,
    }


def describe_plan(p: Dict[str, Any]) -> str:
    bits = []
    if p.get("model"):
        bits.append(f"model {p['model']}")
    if p.get("dataset"):
        bits.append(f"dataset {p['dataset']}")
    if p.get("optimizer"):
        bits.append(f"optimizer {p['optimizer']}")
    if p.get("learning_rate"):
        bits.append(f"learning rate {p['learning_rate']:g}")
    if p.get("batch_size"):
        bits.append(f"batch size {p['batch_size']}")
    if p.get("epochs"):
        bits.append(f"{p['epochs']} epochs")
    if p.get("gpu"):
        bits.append(f"GPU {p['gpu']}")
    return ", ".join(bits) or "an unspecified training run"
