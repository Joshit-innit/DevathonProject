"""Check before you train: has this organization already trained this model?

Three answers:
  already_trained  same architecture, same dataset, and every setting you gave matches a trained model
  similar_exists   same model family and dataset, a few settings differ (shown side by side)
  new              nothing like it has been trained (then the lessons from failures still apply)

Every match comes with its results, owner, documents, checkpoint and the GPU-hours (and money) that
reusing it would save. Rates are assumptions and can be changed in .env (GPU_RATES).
"""
from __future__ import annotations

import math
import re
from typing import Any, Dict, List, Optional, Tuple

from . import codeparse, config, logparser
from .similarity import model_family, norm_dataset, norm_optimizer, similarity

COMPARED = ("model", "dataset", "dataset_version", "dataset_size", "optimizer", "learning_rate", "batch_size", "epochs")
FIELD_LABELS = {"model": "model", "dataset": "dataset", "dataset_version": "data version", "dataset_size": "dataset size",
                "optimizer": "optimizer", "learning_rate": "learning rate", "batch_size": "batch size", "epochs": "epochs"}
STALE_DAYS_DEFAULT = 90

# Assumed cost of one GPU-hour in INR (rough on-demand cloud prices). Override in .env, e.g. GPU_RATES=T4=40,A100=300
DEFAULT_RATES = {"T4": 35.0, "L4": 70.0, "P100": 90.0, "V100": 150.0, "A10G": 110.0, "A10": 110.0,
                 "A100": 300.0, "H100": 550.0, "CPU": 5.0}
DEFAULT_RATE = 100.0
METRIC_ORDER = ["val_acc", "final_val_acc", "test_acc", "accuracy", "f1", "auc", "pr_auc", "final_val_pr_auc",
                "map", "bleu", "rouge_l", "recall", "final_val_recall", "wer", "rmse", "val_loss", "final_val_loss"]


def rates() -> Dict[str, float]:
    out = dict(DEFAULT_RATES)
    for part in config.get("GPU_RATES").split(","):
        if "=" in part:
            k, v = part.split("=", 1)
            try:
                out[k.strip().upper()] = float(v)
            except ValueError:
                pass
    return out


def gpu_rate(gpu: Optional[str]) -> float:
    return rates().get((gpu or "").upper(), DEFAULT_RATE)


def headline_metric(metrics: Dict[str, Any]) -> Optional[Tuple[str, float]]:
    metrics = metrics or {}
    for k in METRIC_ORDER:
        v = metrics.get(k)
        if isinstance(v, (int, float)):
            return k.replace("final_", ""), float(v)
    for k, v in metrics.items():
        if isinstance(v, (int, float)) and k not in ("epochs_seen",):
            return k, float(v)
    return None


def _exact_model(a: str, b: str) -> bool:
    return re.sub(r"[^a-z0-9]", "", (a or "").lower()) == re.sub(r"[^a-z0-9]", "", (b or "").lower())


def _same_value(field: str, a: Any, b: Any) -> bool:
    if field == "model":
        return _exact_model(a, b)
    if field == "dataset":
        return norm_dataset(a) == norm_dataset(b)
    if field == "optimizer":
        return norm_optimizer(a) == norm_optimizer(b)
    if field == "learning_rate":
        try:
            return math.isclose(float(a), float(b), rel_tol=1e-6)
        except (TypeError, ValueError):
            return False
    try:
        return int(a) == int(b)
    except (TypeError, ValueError):
        return str(a).lower() == str(b).lower()


def differences(plan: Dict[str, Any], run: Dict[str, Any]) -> List[Dict[str, Any]]:
    diffs = []
    for f in COMPARED:
        a, b = plan.get(f), run.get(f)
        if a in (None, "") or b in (None, ""):
            continue
        if not _same_value(f, a, b):
            diffs.append({"field": f, "label": FIELD_LABELS[f], "yours": a, "theirs": b})
    return diffs


def is_trained(run: Dict[str, Any]) -> bool:
    """A model you could reuse: the run succeeded (or a document reports results/weights)."""
    return run.get("status") == "success" and bool(run.get("metrics") or run.get("checkpoint") or run.get("gpu_hours"))


def is_exact(plan: Dict[str, Any], run: Dict[str, Any]) -> bool:
    if not (plan.get("model") and plan.get("dataset") and run.get("model") and run.get("dataset")):
        return False
    if not (_exact_model(plan["model"], run["model"]) and norm_dataset(plan["dataset"]) == norm_dataset(run["dataset"])):
        return False
    return not differences(plan, run)


def _ident(name: str) -> str:
    return re.sub(r"[^0-9a-zA-Z_]", "_", name or "model").lower()


def reuse_snippet(run: Dict[str, Any]) -> str:
    """Ready-to-run Python that loads this trained model instead of training it again."""
    ck = (run.get("checkpoint") or "").strip()
    model = (run.get("model") or "").lower()
    if not ck:
        return ""
    lines: List[str] = []
    local = ck
    if ck.startswith("s3://"):
        bucket, _, key = ck[5:].partition("/")
        local = key.split("/")[-1]
        lines += ["import boto3", f"boto3.client('s3').download_file('{bucket}', '{key}', '{local}')"]
    elif ck.startswith("gs://"):
        local = ck.split("/")[-1]
        lines += ["import gcsfs", f"gcsfs.GCSFileSystem().get('{ck}', '{local}')"]
    if ck.startswith(("hf://", "https://huggingface.co/", "https://hf.co/")):
        repo = re.sub(r"^(hf://|https://(huggingface|hf)\.co/)", "", ck).strip("/")
        task = (run.get("task") or "").lower()
        auto = "AutoModelForSequenceClassification" if ("classif" in task or "sentiment" in task) else "AutoModel"
        return "\n".join([f"from transformers import AutoTokenizer, {auto}",
                          f"tokenizer = AutoTokenizer.from_pretrained('{repo}')",
                          f"model = {auto}.from_pretrained('{repo}')"])
    if model == "xgboost" or local.endswith(".json") and "xgb" in (model + ck).lower():
        lines += ["import xgboost as xgb", "model = xgb.XGBClassifier()", f"model.load_model('{local}')"]
    elif local.endswith((".joblib", ".pkl")):
        lines += ["import joblib", f"model = joblib.load('{local}')"]
    elif local.endswith(".safetensors"):
        lines += ["from safetensors.torch import load_file", f"state = load_file('{local}')"]
    elif local.endswith(".onnx"):
        lines += ["import onnxruntime as ort", f"session = ort.InferenceSession('{local}')"]
    else:  # PyTorch checkpoint
        tv = {"resnet18": "resnet18", "resnet34": "resnet34", "resnet50": "resnet50", "vit-b16": "vit_b_16",
              "efficientnet-b0": "efficientnet_b0", "mobilenet": "mobilenet_v3_small"}.get(model)
        n = run.get("num_classes") or {"cifar-100": 100, "cifar-10": 10, "mnist": 10, "fashion-mnist": 10}.get(run.get("dataset") or "")
        hf_base = {"distilbert": "distilbert-base-uncased", "bert-base": "bert-base-uncased", "roberta": "roberta-base",
                   "indicbert": "ai4bharat/indic-bert", "muril": "google/muril-base-cased", "xlm-roberta": "xlm-roberta-base"}.get(model)
        lines += ["import torch"]
        if hf_base:
            labels = run.get("num_classes") or 2
            lines += ["from transformers import AutoModelForSequenceClassification",
                      f"model = AutoModelForSequenceClassification.from_pretrained('{hf_base}', num_labels={labels})"]
        elif tv:
            lines += ["import torchvision", f"model = torchvision.models.{tv}({'num_classes=' + str(n) if n else ''})"]
        else:
            lines += [f"model = ...  # build the same {run.get('model') or 'model'} architecture first"]
        lines += [f"state = torch.load('{local}', map_location='cpu')",
                  "model.load_state_dict(state.get('model_state_dict', state) if isinstance(state, dict) else state)",
                  "model.eval()"]
    return "\n".join(lines)


def age_days(run: Dict[str, Any]) -> Optional[int]:
    from datetime import datetime, timezone
    try:
        dt = datetime.fromisoformat((run.get("created_at") or "").replace("Z", "+00:00"))
        if dt.tzinfo is None:  # imported runs (W&B, MLflow) can come without a time zone
            dt = dt.replace(tzinfo=timezone.utc)
        return (datetime.now(timezone.utc) - dt).days
    except ValueError:
        return None


def better_model(run: Dict[str, Any], runs: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """A trained model on the same dataset (and task) with a better score on the same metric."""
    mine = headline_metric(run.get("metrics") or {})
    if not mine or not run.get("dataset"):
        return None
    lower_better = any(k in mine[0] for k in ("loss", "wer", "rmse"))
    best = None
    for r in runs:
        if r["run_id"] == run["run_id"] or not is_trained(r):
            continue
        if norm_dataset(r.get("dataset", "")) != norm_dataset(run["dataset"]):
            continue
        if run.get("task") and r.get("task") and run["task"] != r["task"]:
            continue
        theirs = headline_metric(r.get("metrics") or {})
        if not theirs or theirs[0] != mine[0]:
            continue
        gain = (mine[1] - theirs[1]) if lower_better else (theirs[1] - mine[1])
        if gain > 0.005 and (best is None or gain > best[0]):
            best = (gain, r, theirs)
    if not best:
        return None
    _, r, theirs = best
    return {"run_id": r["run_id"], "name": r.get("name") or f"{r.get('model')} on {r.get('dataset')}",
            "author": r.get("author"), "metric": {"name": theirs[0], "value": theirs[1]},
            "yours": {"name": mine[0], "value": mine[1]}}


def card(run: Dict[str, Any], docs_by_id: Dict[str, Dict[str, Any]], plan: Optional[Dict[str, Any]] = None,
         runs: Optional[List[Dict[str, Any]]] = None) -> Dict[str, Any]:
    hm = headline_metric(run.get("metrics") or {})
    hours = run.get("gpu_hours")
    age = age_days(run)
    stale_after = int(config.get("STALE_DAYS") or STALE_DAYS_DEFAULT)
    return {
        "reuse_code": reuse_snippet(run),
        "age_days": age,
        "stale": bool(age is not None and age > stale_after),
        "better": better_model(run, runs) if runs else None,
        "dataset_version": run.get("dataset_version"),
        "visibility": run.get("visibility"),
        "run_id": run["run_id"], "name": run.get("name") or f"{run.get('model')} on {run.get('dataset')}",
        "author": run.get("author"), "date": (run.get("created_at") or "")[:10], "model": run.get("model"),
        "dataset": run.get("dataset"), "optimizer": run.get("optimizer"), "learning_rate": run.get("learning_rate"),
        "batch_size": run.get("batch_size"), "epochs": run.get("epochs"), "gpu": run.get("gpu"),
        "task": run.get("task"), "metric": {"name": hm[0], "value": hm[1]} if hm else None,
        "metrics": run.get("metrics") or {}, "gpu_hours": hours,
        "cost_inr": round(hours * gpu_rate(run.get("gpu")), 0) if hours else None,
        "checkpoint": run.get("checkpoint"), "techniques": run.get("techniques") or [],
        "documents": [{"doc_id": d, "title": docs_by_id[d].get("title")} for d in run.get("doc_ids") or [] if d in docs_by_id],
        "differences": differences(plan, run) if plan else [],
        "similarity": run.get("similarity"),
    }


def plan_from_text(text: str, runs: Optional[List[Dict[str, Any]]] = None) -> Dict[str, Any]:
    """'resnet18 on cifar-100 with adam, lr 3e-3, batch 128, 30 epochs on a T4' -> fields.
    Model and dataset names already in the registry (e.g. an internal 'telugu-reviews') are recognised too."""
    fields = dict(codeparse.parse_code(text)["fields"])
    fields.update({k: v for k, v in logparser.parse_log(text)["fields"].items() if k not in fields})
    low = text.lower()
    if "learning_rate" not in fields:
        m = re.search(r"\b(?:lr|learning rate)\s*(?:of|=|:)?\s*([0-9.]+(?:e-?\d+)?)", low)
        if m:
            fields["learning_rate"] = float(m.group(1))
    if "batch_size" not in fields:
        m = re.search(r"\bbatch(?: size)?\s*(?:of|=|:)?\s*(\d+)", low)
        if m:
            fields["batch_size"] = int(m.group(1))
    if "epochs" not in fields:
        m = re.search(r"(\d+)\s*epochs?", low)
        if m:
            fields["epochs"] = int(m.group(1))
    if "optimizer" not in fields:
        m = re.search(r"\b(adamw|adam|sgd|rmsprop|adagrad)\b", low)
        if m:
            fields["optimizer"] = {"adamw": "AdamW", "adam": "Adam", "sgd": "SGD", "rmsprop": "RMSprop",
                                   "adagrad": "Adagrad"}[m.group(1)]
    if "model" not in fields:
        m = re.search(r"\b(unet|yolo\w*|indicbert|muril|xlm-?r\w*|t5[\w-]*|gpt-?2|llama[\w.-]*)\b", low)
        if m:
            fields["model"] = m.group(1)
    for key in ("model", "dataset"):
        if key in fields or not runs:
            continue
        names = sorted({r.get(key) for r in runs if r.get(key)}, key=len, reverse=True)
        for name in names:
            if len(name) >= 3 and re.search(r"(?<![\w-])" + re.escape(name.lower()) + r"(?![\w-])", low):
                fields[key] = name
                break
    if "dataset" not in fields:
        m = re.search(r"\bon\s+(?:the\s+|our\s+)?([a-z][\w-]{2,})", low)
        if m and m.group(1) not in ("a", "the", "colab", "gpu", "t4", "a100", "v100", "l4", "h100", "cpu", "kaggle"):
            fields["dataset"] = m.group(1)
    if fields.get("optimizer"):
        fields["optimizer"] = {"adamw": "AdamW", "adam": "Adam", "sgd": "SGD", "rmsprop": "RMSprop"}.get(
            str(fields["optimizer"]).lower(), fields["optimizer"])
    return fields


def check(plan: Dict[str, Any], runs: List[Dict[str, Any]], docs: List[Dict[str, Any]]) -> Dict[str, Any]:
    docs_by_id = {d["doc_id"]: d for d in docs}
    trained = [r for r in runs if is_trained(r)]
    exact = sorted([r for r in trained if is_exact(plan, r)],
                   key=lambda r: -(headline_metric(r.get("metrics") or {}) or ("", 0))[1])
    exact_ids = {r["run_id"] for r in exact}
    close = []
    for r in trained:
        if r["run_id"] in exact_ids:
            continue
        s = similarity(plan, r)
        same_family = plan.get("model") and model_family(plan.get("model", "")) == model_family(r.get("model", ""))
        same_data = plan.get("dataset") and norm_dataset(plan.get("dataset", "")) == norm_dataset(r.get("dataset", ""))
        if same_family and same_data and s >= 0.6:
            close.append({**r, "similarity": round(s, 2)})
    close.sort(key=lambda r: (-r["similarity"], -(headline_metric(r.get("metrics") or {}) or ("", 0))[1]))
    alternatives = []
    if plan.get("dataset"):
        seen = exact_ids | {r["run_id"] for r in close}
        for r in trained:
            if r["run_id"] in seen or norm_dataset(r.get("dataset", "")) != norm_dataset(plan["dataset"]):
                continue
            alternatives.append(r)
        alternatives.sort(key=lambda r: -(headline_metric(r.get("metrics") or {}) or ("", 0))[1])

    verdict = "already_trained" if exact else "similar_exists" if close else "new"
    best = exact[0] if exact else None
    hours = (best or {}).get("gpu_hours")
    savings = None
    if best and hours:
        savings = {"gpu_hours": hours, "gpu": best.get("gpu"), "rate_inr": gpu_rate(best.get("gpu")),
                   "inr": round(hours * gpu_rate(best.get("gpu")), 0)}
    return {
        "verdict": verdict,
        "exact": [card(r, docs_by_id, plan, runs) for r in exact[:3]],
        "similar": [card(r, docs_by_id, plan, runs) for r in close[:4]],
        "alternatives": [card(r, docs_by_id, plan, runs) for r in alternatives[:3]],
        "savings": savings,
        "plan": plan,
    }
