"""Reads raw training logs and error messages and extracts what a developer would otherwise type by hand."""
from __future__ import annotations

import re
from typing import Any, Dict, List, Optional

SUGGESTED_FIXES = {
    "diverged_nan": [
        "Lower the learning rate (about 10x)",
        "Add gradient clipping (max norm 1.0)",
        "Add a learning-rate warmup for the first few hundred steps",
        "Check inputs for NaN or inf values",
    ],
    "oom": [
        "Reduce the batch size and use gradient accumulation",
        "Turn on mixed precision (fp16 / bf16)",
        "Use gradient checkpointing or a smaller model",
        "Free memory between runs (restart the runtime)",
    ],
    "no_learning": [
        "Normalize inputs (scale pixels to 0-1, then mean/std)",
        "Check that labels line up with inputs",
        "Try a larger learning rate or a different optimizer",
    ],
    "overfitting": [
        "Add early stopping on validation loss",
        "Add weight decay or dropout",
        "Reduce epochs or model size; add data augmentation",
    ],
    "data_leakage": [
        "Remove duplicates before splitting train/validation",
        "Split by group (user, patient, session), not by row",
        "Re-check that no label-derived feature is in the inputs",
    ],
    "label_mismatch": [
        "Set the final layer size to the real number of classes",
        "Check that labels run from 0 to num_classes - 1",
    ],
    "shape_mismatch": [
        "Print tensor shapes before the failing layer",
        "Check the flatten size after the conv layers",
    ],
    "class_imbalance": [
        "Use class weights or scale_pos_weight",
        "Track precision / recall / PR-AUC, not accuracy",
        "Resample the minority class",
    ],
    "other": ["Note the exact error and what you changed to get past it"],
}

_NUM = r"([-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?|nan|inf|-inf)"
_METRIC_KEYS = {
    "train_loss": "train_loss", "loss": "train_loss", "val_loss": "val_loss",
    "validation_loss": "val_loss", "train_acc": "train_acc", "acc": "train_acc",
    "accuracy": "train_acc", "val_acc": "val_acc", "val_accuracy": "val_acc",
    "validation_accuracy": "val_acc", "test_acc": "val_acc",
}
_METRIC_RE = re.compile(
    r"\b(train_loss|val_loss|validation_loss|loss|train_acc|val_acc|val_accuracy|"
    r"validation_accuracy|test_acc|accuracy|acc)\b\s*[:=]\s*" + _NUM, re.IGNORECASE)
_EPOCH_RE = re.compile(r"\bepoch\b\s*\[?\s*(\d+)(?:\s*/\s*(\d+))?", re.IGNORECASE)

_MODELS = [
    "resnet18", "resnet34", "resnet50", "resnet101", "efficientnet", "mobilenet", "vit", "distilbert",
    "bert", "roberta", "lstm", "gru", "xgboost", "lightgbm", "catboost", "cnn", "mlp", "transformer",
]
_DATASETS = [
    ("cifar-100", r"cifar[-_ ]?100"), ("cifar-10", r"cifar[-_ ]?10\b"), ("fashion-mnist", r"fashion[-_ ]?mnist"),
    ("mnist", r"\bmnist\b"), ("imdb", r"\bimdb\b"), ("sst-2", r"sst[-_ ]?2"), ("churn", r"\bchurn\b"),
    ("imagenet", r"imagenet"), ("ag-news", r"ag[-_ ]?news"),
]


def parse_epochs(text: str) -> List[Dict[str, Any]]:
    rows: Dict[int, Dict[str, Any]] = {}
    for line in text.splitlines():
        m = _EPOCH_RE.search(line)
        if not m:
            continue
        ep = int(m.group(1))
        row = rows.setdefault(ep, {"epoch": ep})
        for key, val in _METRIC_RE.findall(line):
            norm = _METRIC_KEYS.get(key.lower())
            if not norm:
                continue
            try:
                row[norm] = float(val)
            except ValueError:
                row[norm] = float("nan")
    return [rows[k] for k in sorted(rows)]


def _isnan(x: Any) -> bool:
    return isinstance(x, float) and (x != x or x in (float("inf"), float("-inf")))


def _last_error_line(text: str) -> str:
    lines = [l.strip() for l in text.splitlines() if l.strip()]
    for line in reversed(lines):
        if re.search(r"(Error|Exception|Assertion|out of memory|RuntimeError)", line):
            return line[:240]
    return ""


def detect_failure(text: str, epochs: List[Dict[str, Any]]) -> Dict[str, Any]:
    low = text.lower()
    if "out of memory" in low or "cuda oom" in low:
        return {"failure_type": "oom", "status": "failed",
                "symptom": _last_error_line(text) or "CUDA out of memory"}
    if re.search(r"n_classes|out of bounds|index .* is out of range|target \d+ is out of bounds|device-side assert", low):
        return {"failure_type": "label_mismatch", "status": "failed",
                "symptom": _last_error_line(text) or "label index out of range for output size"}
    if re.search(r"shapes? cannot be multiplied|size mismatch|shape mismatch|shapes .* not aligned", low):
        return {"failure_type": "shape_mismatch", "status": "failed",
                "symptom": _last_error_line(text) or "tensor shape mismatch"}

    nan_epoch = next((e["epoch"] for e in epochs
                      if any(_isnan(e.get(k)) for k in ("train_loss", "val_loss"))), None)
    if nan_epoch is not None or re.search(r"loss (is|became) (nan|inf)|loss[:=]\s*nan", low):
        where = f" at epoch {nan_epoch}" if nan_epoch is not None else ""
        return {"failure_type": "diverged_nan", "status": "failed",
                "symptom": f"loss became NaN{where}"}

    clean = [e for e in epochs if "val_loss" in e and "train_loss" in e]
    if len(clean) >= 4:
        best = min(clean, key=lambda e: e["val_loss"])
        last = clean[-1]
        if (last["epoch"] - best["epoch"] >= 2 and last["val_loss"] > best["val_loss"] * 1.15
                and last["train_loss"] < clean[0]["train_loss"]):
            return {"failure_type": "overfitting", "status": "unstable",
                    "symptom": f"val loss best at epoch {best['epoch']}, then rose to {last['val_loss']:.2f} "
                               f"while train loss kept falling"}
    if clean:
        first_val_acc = next((e.get("val_acc") for e in epochs if "val_acc" in e), None)
        if first_val_acc is not None and first_val_acc >= 0.985:
            return {"failure_type": "data_leakage", "status": "unstable",
                    "symptom": f"validation accuracy {first_val_acc:.3f} from the first epoch (suspicious)"}
    losses = [e["train_loss"] for e in epochs if "train_loss" in e and not _isnan(e["train_loss"])]
    if len(losses) >= 4 and losses[0] > 0 and abs(losses[-1] - losses[0]) / losses[0] < 0.03:
        return {"failure_type": "no_learning", "status": "unstable",
                "symptom": f"train loss stayed near {losses[-1]:.2f} for {len(losses)} epochs"}
    if re.search(r"traceback \(most recent call last\)", low):
        return {"failure_type": "other", "status": "failed", "symptom": _last_error_line(text) or "uncaught exception"}
    return {"failure_type": "none", "status": "success", "symptom": ""}


def _first(pattern: str, text: str, flags: int = re.IGNORECASE) -> Optional[str]:
    m = re.search(pattern, text, flags)
    return m.group(1) if m else None


def parse_log(text: str, history: Optional[List[Dict[str, Any]]] = None) -> Dict[str, Any]:
    """Return the fields we could find, a detected failure, and suggested fixes.

    `history` is an optional list of per-epoch metric dicts (from the Colab helper).
    """
    text = text or ""
    fields: Dict[str, Any] = {}

    lr = _first(r"(?:learning[_ ]rate|\blr)\s*[=:]\s*([0-9.]+(?:e-?\d+)?)", text)
    if lr:
        try:
            fields["learning_rate"] = float(lr)
        except ValueError:
            pass
    bs = _first(r"(?:batch[_ ]?size|\bbs)\s*[=:]\s*(\d+)", text)
    if bs:
        fields["batch_size"] = int(bs)
    ep = _first(r"\bepochs?\s*[=:]\s*(\d+)", text)
    if ep:
        fields["epochs"] = int(ep)
    else:
        total = _first(r"\bepoch\b\s*\[?\s*\d+\s*/\s*(\d+)", text)
        if total:
            fields["epochs"] = int(total)
    opt = _first(r"\b(AdamW|Adam|SGD|RMSprop|Adagrad)\b", text)
    if opt:
        fields["optimizer"] = opt
    low = text.lower()
    for name in _MODELS:
        if re.search(r"\b" + re.escape(name), low):
            fields["model"] = name
            break
    for name, pat in _DATASETS:
        if re.search(pat, low):
            fields["dataset"] = name
            break
    gpu = _first(r"\b(T4|A100|V100|L4|P100|RTX\s?\d{4}|H100)\b", text)
    if gpu:
        fields["gpu"] = gpu.upper().replace(" ", "")

    epochs = parse_epochs(text)
    if history:
        epochs = []
        for i, row in enumerate(history, 1):
            clean: Dict[str, Any] = {"epoch": int(row.get("epoch", i))}
            for key, norm in _METRIC_KEYS.items():
                if key in row and row[key] is not None:
                    try:
                        clean[norm] = float(row[key])
                    except (TypeError, ValueError):
                        pass
            epochs.append(clean)
    verdict = detect_failure(text, epochs)
    metrics: Dict[str, Any] = {}
    if epochs:
        last = epochs[-1]
        for k in ("train_loss", "val_loss", "train_acc", "val_acc"):
            if k in last and not _isnan(last[k]):
                metrics["final_" + k] = round(last[k], 4)
        metrics["epochs_seen"] = len(epochs)

    return {
        "fields": fields,
        "epochs": epochs,
        "metrics": metrics,
        **verdict,
        "suggested_fixes": SUGGESTED_FIXES.get(verdict["failure_type"], []),
    }
