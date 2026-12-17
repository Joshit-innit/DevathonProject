"""Synthetic team history: four teammates, six weeks, with repeat mistakes planted for the agent to find.

The order is chronological on purpose: early runs repeat mistakes, later ones benefit from lessons.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Tuple

PRIYA, ARJUN, MEERA, ROHAN = "Priya", "Arjun", "Meera", "Rohan"
T4 = "T4"


def _fmt(x: Any) -> str:
    return x if isinstance(x, str) else f"{x:.4f}"


def epochs(rows: List[Tuple[Any, Any, Any, Any]], total: int) -> str:
    out = []
    for i, (tl, ta, vl, va) in enumerate(rows, 1):
        out.append(f"Epoch {i}/{total} - loss: {_fmt(tl)} - acc: {_fmt(ta)} - val_loss: {_fmt(vl)} - val_acc: {_fmt(va)}")
    return "\n".join(out)


def header(model: str, dataset: str, opt: str, lr: float, bs: int, ep: int, gpu: str) -> str:
    return (f"model={model} dataset={dataset} optimizer={opt} learning_rate={lr:g} "
            f"batch_size={bs} epochs={ep} device=cuda ({gpu})")


def nan_log(h: str, total: int, at: int, start_loss: float) -> str:
    rows = []
    for i in range(1, at):
        rows.append((start_loss - 0.12 * i + (0.4 if i == at - 1 else 0), 0.05 + 0.03 * i,
                     start_loss - 0.08 * i + (0.9 if i == at - 1 else 0), 0.04 + 0.02 * i))
    rows.append(("nan", "0.0100", "nan", "0.0100"))
    return h + "\n" + epochs(rows, total) + "\nWARNING: loss is nan, stopping."


def oom_log(h: str, gpu_total: str, tried: str) -> str:
    return (h + "\nTraceback (most recent call last):\n  File \"train.py\", line 88, in <module>\n"
            "    loss.backward()\n"
            f"torch.cuda.OutOfMemoryError: CUDA out of memory. Tried to allocate {tried} "
            f"(GPU 0; {gpu_total} GiB total capacity; 13.9 GiB already allocated)")


def label_log(h: str, n: int) -> str:
    return (h + "\n/pytorch/aten/src/ATen/native/cuda/Loss.cu:242: nll_loss_forward_reduce_cuda_kernel_2d: "
            "block: [0,0,0], thread: [0,0,0] Assertion `t >= 0 && t < n_classes` failed.\n"
            f"RuntimeError: CUDA error: device-side assert triggered (model has {n} outputs)")


def good_log(h: str, total: int, final_val_acc: float, start: float = 2.3) -> str:
    rows, n = [], min(total, 5)
    for i in range(1, n + 1):
        f = i / n
        rows.append((start * (1 - 0.7 * f), 0.2 + (final_val_acc - 0.25) * f + 0.03,
                     start * (1 - 0.65 * f) + 0.05, 0.18 + (final_val_acc - 0.2) * f))
    return h + "\n" + epochs(rows, total)


def _run(author: str, model: str, dataset: str, opt: str, lr: float, bs: int, ep: int, gpu: str,
         kind: str, **kw: Any) -> Dict[str, Any]:
    h = header(model, dataset, opt, lr, bs, ep, gpu)
    base = dict(author=author, model=model, dataset=dataset, optimizer=opt, learning_rate=lr,
                batch_size=bs, epochs=ep, gpu=gpu, status="failed", failure_type=kind,
                symptom="", root_cause="", fix="", metrics={}, notes="")
    base.update(kw)
    base["_header"] = h
    return base


def scenarios() -> List[Dict[str, Any]]:
    S: List[Dict[str, Any]] = []
    add = S.append
    NAN_FIX = "lr 3e-4 with gradient clipping at 1.0 and a 500-step warmup"
    NAN_CAUSE = "Adam learning rate too high for this ResNet with no warmup; gradients exploded"

    # --- Week 1: people independently hit the same walls -------------------------------------------
    r = _run(ARJUN, "resnet18", "cifar-100", "Adam", 0.003, 128, 30, T4, "diverged_nan",
             symptom="loss became NaN at epoch 5", root_cause=NAN_CAUSE, fix=NAN_FIX)
    r["log_tail"] = nan_log(r["_header"], 30, 5, 4.4); add(r)

    r = _run(MEERA, "vit-b16", "cifar-10", "AdamW", 0.0003, 256, 20, T4, "oom",
             symptom="CUDA out of memory when allocating 1.50 GiB",
             root_cause="batch 256 does not fit a 16 GB T4 for ViT-B/16 in fp32",
             fix="batch size 64 with gradient accumulation x4 and fp16 mixed precision")
    r["log_tail"] = oom_log(r["_header"], "14.75", "1.50 GiB"); add(r)

    r = _run(ROHAN, "cnn", "cifar-10", "SGD", 0.01, 64, 15, T4, "no_learning",
             symptom="train loss stayed near 2.30 for 15 epochs; accuracy about 10 percent",
             root_cause="inputs were raw 0-255 pixels, never normalized",
             fix="scale pixels to 0-1 then normalize with dataset mean/std")
    r["log_tail"] = r["_header"] + "\n" + epochs([(2.3026 - 0.0004 * i, 0.10, 2.3028, 0.10) for i in range(1, 6)], 15)
    add(r)

    r = _run(PRIYA, "xgboost", "churn", "none", 0.1, 0, 50, "CPU", "data_leakage", status="unstable",
             symptom="validation accuracy 0.996 from the first epoch (suspicious)",
             root_cause="the same customers appeared in both train and validation rows",
             fix="drop duplicates by customer_id and split by customer group")
    r["optimizer"] = "gbdt"; r["batch_size"] = None
    r["log_tail"] = r["_header"] + "\n" + epochs([(0.18, 0.97, 0.02, 0.996), (0.12, 0.98, 0.02, 0.997)], 50)
    add(r)

    r = _run(PRIYA, "resnet18", "cifar-100", "Adam", 0.001, 256, 30, T4, "diverged_nan",
             symptom="loss became NaN at epoch 7", root_cause=NAN_CAUSE, fix=NAN_FIX)
    r["log_tail"] = nan_log(r["_header"], 30, 7, 4.2); add(r)

    r = _run(ARJUN, "resnet18", "cifar-100", "Adam", 0.0003, 128, 30, T4, "none", status="success",
             failure_type="none", metrics={"final_val_acc": 0.689, "final_val_loss": 1.31},
             notes="clipping at 1.0 plus warmup, stable training")
    r["log_tail"] = good_log(r["_header"], 30, 0.689, 4.4); add(r)

    r = _run(ROHAN, "vit-b16", "cifar-10", "AdamW", 0.0003, 256, 20, T4, "oom",
             symptom="CUDA out of memory when allocating 1.50 GiB",
             root_cause="batch 256 does not fit a 16 GB T4 for ViT-B/16 in fp32",
             fix="batch size 64 with gradient accumulation x4 and fp16 mixed precision")
    r["log_tail"] = oom_log(r["_header"], "14.75", "1.50 GiB"); add(r)

    r = _run(MEERA, "distilbert", "sst-2", "AdamW", 5e-5, 32, 20, T4, "overfitting", status="unstable",
             symptom="val loss best at epoch 3, then rose to 0.91 while train loss kept falling",
             root_cause="only 2,000 training samples with 20 epochs; model memorized them",
             fix="3 epochs with early stopping on val loss and weight decay 0.01")
    vl = [0.52, 0.41, 0.38, 0.44, 0.55, 0.68, 0.79, 0.91]
    r["log_tail"] = r["_header"] + "\n" + epochs(
        [(0.62 - 0.07 * i, 0.70 + 0.03 * i, vl[i - 1], 0.80 - 0.01 * i) for i in range(1, 9)], 20)
    add(r)

    r = _run(ARJUN, "resnet18", "cifar-100", "Adam", 0.005, 128, 30, T4, "diverged_nan",
             symptom="loss became NaN at epoch 4", root_cause=NAN_CAUSE, fix=NAN_FIX)
    r["log_tail"] = nan_log(r["_header"], 30, 4, 4.5); add(r)

    r = _run(MEERA, "resnet18", "cifar-100", "SGD", 0.1, 128, 30, T4, "label_mismatch",
             symptom="Assertion `t >= 0 && t < n_classes` failed",
             root_cause="final layer was still built for 10 classes (copied from the CIFAR-10 script)",
             fix="set the final fully connected layer to 100 outputs")
    r["log_tail"] = label_log(r["_header"], 10); add(r)

    # --- Week 2: some lessons are written down; others are not read -----------------------------
    r = _run(ROHAN, "cnn", "cifar-10", "SGD", 0.01, 64, 15, T4, "none", status="success", failure_type="none",
             metrics={"final_val_acc": 0.78, "final_val_loss": 0.66}, notes="normalized with mean/std; fine now")
    r["log_tail"] = good_log(r["_header"], 15, 0.78); add(r)

    r = _run(PRIYA, "lstm", "imdb", "Adam", 0.01, 64, 10, T4, "diverged_nan",
             symptom="loss became NaN at epoch 2",
             root_cause="exploding gradients on long sequences (length 400) with a high learning rate",
             fix="clip gradient norm at 1.0 and lower lr to 1e-3")
    r["log_tail"] = nan_log(r["_header"], 10, 2, 0.8); add(r)

    r = _run(ARJUN, "xgboost", "churn", "gbdt", 0.1, None, 200, "CPU", "data_leakage", status="unstable",
             symptom="validation accuracy 0.994 from the first epoch (suspicious)",
             root_cause="duplicate customer rows across train and validation",
             fix="drop duplicates by customer_id and split by customer group")
    r["batch_size"] = None
    r["log_tail"] = r["_header"] + "\n" + epochs([(0.2, 0.97, 0.03, 0.994)], 200); add(r)

    r = _run(MEERA, "vit-b16", "cifar-10", "AdamW", 0.0003, 128, 20, T4, "oom",
             symptom="CUDA out of memory when allocating 768 MiB",
             root_cause="batch 128 in fp32 still too large for a 16 GB T4",
             fix="batch size 64 with gradient accumulation x4 and fp16 mixed precision")
    r["log_tail"] = oom_log(r["_header"], "14.75", "768.00 MiB"); add(r)

    r = _run(PRIYA, "bert-base", "imdb", "AdamW", 2e-5, 32, 3, T4, "oom",
             symptom="CUDA out of memory when allocating 2.00 GiB",
             root_cause="max sequence length 512 with batch 32 does not fit a T4",
             fix="max_len 256, batch size 16 and fp16")
    r["log_tail"] = oom_log(r["_header"], "14.75", "2.00 GiB"); add(r)

    r = _run(ROHAN, "resnet18", "cifar-100", "Adam", 0.003, 128, 30, T4, "diverged_nan",
             symptom="loss became NaN at epoch 5", root_cause=NAN_CAUSE, fix=NAN_FIX)
    r["log_tail"] = nan_log(r["_header"], 30, 5, 4.4); add(r)

    r = _run(ARJUN, "distilbert", "sst-2", "AdamW", 5e-5, 32, 3, T4, "none", status="success",
             failure_type="none", metrics={"final_val_acc": 0.905, "final_val_loss": 0.29},
             notes="3 epochs with early stopping and weight decay 0.01")
    r["log_tail"] = good_log(r["_header"], 3, 0.905, 0.7); add(r)

    r = _run(ROHAN, "xgboost", "churn", "gbdt", 0.1, None, 200, "CPU", "class_imbalance", status="unstable",
             symptom="accuracy 0.96 but recall on churners only 0.03",
             root_cause="only 4 percent of customers churn; model predicts the majority class",
             fix="scale_pos_weight about 24 and evaluate with PR-AUC instead of accuracy")
    r["batch_size"] = None
    r["log_tail"] = r["_header"] + "\n" + epochs([(0.12, 0.96, 0.13, 0.96)], 200) + "\nrecall(churn)=0.03"
    add(r)

    r = _run(MEERA, "vit-b16", "cifar-10", "AdamW", 0.0003, 64, 20, T4, "none", status="success",
             failure_type="none", metrics={"final_val_acc": 0.912, "final_val_loss": 0.31},
             notes="batch 64 x accumulation 4 with fp16; fits in about 11 GB")
    r["log_tail"] = good_log(r["_header"], 20, 0.912, 1.6); add(r)

    r = _run(ROHAN, "resnet18", "cifar-100", "SGD", 0.1, 128, 30, T4, "label_mismatch",
             symptom="Assertion `t >= 0 && t < n_classes` failed",
             root_cause="final layer was still built for 10 classes (copied from the CIFAR-10 script)",
             fix="set the final fully connected layer to 100 outputs")
    r["log_tail"] = label_log(r["_header"], 10); add(r)

    # --- Week 3-4: repeats keep happening to people who did not check ---------------------------
    r = _run(MEERA, "resnet34", "cifar-100", "Adam", 0.002, 128, 40, T4, "none", status="success",
             failure_type="none", metrics={"final_val_acc": 0.712, "final_val_loss": 1.18},
             notes="warmup 500 steps, clip 1.0")
    r["log_tail"] = good_log(r["_header"], 40, 0.712, 4.4); add(r)

    r = _run(PRIYA, "lstm", "imdb", "Adam", 0.001, 64, 10, T4, "none", status="success", failure_type="none",
             metrics={"final_val_acc": 0.872, "final_val_loss": 0.33}, notes="clip norm 1.0")
    r["log_tail"] = good_log(r["_header"], 10, 0.872, 0.7); add(r)

    r = _run(ARJUN, "distilbert", "sst-2", "AdamW", 5e-5, 32, 20, T4, "overfitting", status="unstable",
             symptom="val loss best at epoch 3, then rose to 0.88 while train loss kept falling",
             root_cause="2,000 samples, 20 epochs; memorized training data",
             fix="3 epochs with early stopping on val loss and weight decay 0.01")
    vl = [0.50, 0.40, 0.37, 0.43, 0.52, 0.66, 0.77, 0.88]
    r["log_tail"] = r["_header"] + "\n" + epochs(
        [(0.60 - 0.07 * i, 0.71 + 0.03 * i, vl[i - 1], 0.81 - 0.01 * i) for i in range(1, 9)], 20)
    add(r)

    r = _run(ROHAN, "lstm", "imdb", "Adam", 0.01, 64, 10, T4, "diverged_nan",
             symptom="loss became NaN at epoch 3",
             root_cause="exploding gradients on long sequences with a high learning rate",
             fix="clip gradient norm at 1.0 and lower lr to 1e-3")
    r["log_tail"] = nan_log(r["_header"], 10, 3, 0.8); add(r)

    r = _run(PRIYA, "cnn", "cifar-10", "SGD", 0.01, 128, 15, T4, "no_learning",
             symptom="train loss stayed near 2.30 for 15 epochs; accuracy about 10 percent",
             root_cause="inputs were raw 0-255 pixels, never normalized",
             fix="scale pixels to 0-1 then normalize with dataset mean/std")
    r["log_tail"] = r["_header"] + "\n" + epochs([(2.3026 - 0.0003 * i, 0.10, 2.3029, 0.10) for i in range(1, 6)], 15)
    add(r)

    r = _run(MEERA, "xgboost", "churn", "gbdt", 0.1, None, 200, "CPU", "none", status="success",
             failure_type="none", metrics={"final_val_pr_auc": 0.61, "final_val_recall": 0.58},
             notes="deduped by customer_id, group split, scale_pos_weight=24")
    r["batch_size"] = None
    r["log_tail"] = r["_header"] + "\nEpoch 1/200 - loss: 0.31 - acc: 0.88 - val_loss: 0.33 - val_acc: 0.87"
    add(r)

    r = _run(ARJUN, "resnet18", "cifar-100", "SGD", 0.1, 128, 30, T4, "none", status="success",
             failure_type="none", metrics={"final_val_acc": 0.742, "final_val_loss": 1.04},
             notes="num_classes=100; cosine schedule")
    r["log_tail"] = good_log(r["_header"], 30, 0.742, 4.4); add(r)

    r = _run(ROHAN, "efficientnet-b0", "cifar-100", "AdamW", 0.001, 128, 30, T4, "none", status="success",
             failure_type="none", metrics={"final_val_acc": 0.768, "final_val_loss": 0.98})
    r["log_tail"] = good_log(r["_header"], 30, 0.768, 4.0); add(r)

    r = _run(PRIYA, "mlp", "mnist", "Adam", 0.001, 128, 10, "CPU", "none", status="success",
             failure_type="none", metrics={"final_val_acc": 0.978, "final_val_loss": 0.08})
    r["log_tail"] = good_log(r["_header"], 10, 0.978, 2.3); add(r)

    r = _run(MEERA, "cnn", "mnist", "Adam", 0.001, 64, 10, T4, "none", status="success", failure_type="none",
             metrics={"final_val_acc": 0.991, "final_val_loss": 0.03})
    r["log_tail"] = good_log(r["_header"], 10, 0.991, 2.3); add(r)

    r = _run(ARJUN, "bert-base", "imdb", "AdamW", 2e-5, 16, 3, T4, "none", status="success",
             failure_type="none", metrics={"final_val_acc": 0.934, "final_val_loss": 0.19},
             notes="max_len 256, batch 16, fp16")
    r["log_tail"] = good_log(r["_header"], 3, 0.934, 0.7); add(r)

    r = _run(ROHAN, "resnet18", "cifar-100", "Adam", 0.002, 256, 30, T4, "diverged_nan",
             symptom="loss became NaN at epoch 6", root_cause=NAN_CAUSE, fix=NAN_FIX)
    r["log_tail"] = nan_log(r["_header"], 30, 6, 4.3); add(r)

    r = _run(PRIYA, "resnet18", "cifar-10", "SGD", 0.1, 128, 30, T4, "none", status="success",
             failure_type="none", metrics={"final_val_acc": 0.936, "final_val_loss": 0.22})
    r["log_tail"] = good_log(r["_header"], 30, 0.936, 2.3); add(r)

    r = _run(MEERA, "vit-b16", "cifar-100", "AdamW", 0.0003, 64, 20, T4, "none", status="success",
             failure_type="none", metrics={"final_val_acc": 0.803, "final_val_loss": 0.74},
             notes="fp16, accumulation 4")
    r["log_tail"] = good_log(r["_header"], 20, 0.803, 4.0); add(r)

    r = _run(ROHAN, "distilbert", "sst-2", "AdamW", 5e-5, 32, 3, T4, "none", status="success",
             failure_type="none", metrics={"final_val_acc": 0.899, "final_val_loss": 0.30})
    r["log_tail"] = good_log(r["_header"], 3, 0.899, 0.7); add(r)

    r = _run(ARJUN, "efficientnet-b0", "cifar-10", "AdamW", 0.001, 128, 20, T4, "none", status="success",
             failure_type="none", metrics={"final_val_acc": 0.957, "final_val_loss": 0.15})
    r["log_tail"] = good_log(r["_header"], 20, 0.957, 2.3); add(r)

    r = _run(PRIYA, "xgboost", "churn", "gbdt", 0.05, None, 400, "CPU", "none", status="success",
             failure_type="none", metrics={"final_val_pr_auc": 0.63, "final_val_recall": 0.60})
    r["batch_size"] = None
    r["log_tail"] = r["_header"] + "\nEpoch 1/400 - loss: 0.30 - acc: 0.88 - val_loss: 0.32 - val_acc: 0.87"
    add(r)

    r = _run(MEERA, "lstm", "imdb", "Adam", 0.001, 64, 10, T4, "none", status="success", failure_type="none",
             metrics={"final_val_acc": 0.881, "final_val_loss": 0.31})
    r["log_tail"] = good_log(r["_header"], 10, 0.881, 0.7); add(r)

    r = _run(ROHAN, "cnn", "cifar-10", "Adam", 0.001, 128, 20, T4, "none", status="success", failure_type="none",
             metrics={"final_val_acc": 0.812, "final_val_loss": 0.55})
    r["log_tail"] = good_log(r["_header"], 20, 0.812, 2.3); add(r)

    return S


# Rough T4 hours per epoch, used to give every run a realistic training cost.
HOURS_PER_EPOCH = {"resnet18": 0.08, "resnet34": 0.12, "vit-b16": 0.3, "efficientnet-b0": 0.1, "cnn": 0.02,
                   "mlp": 0.004, "lstm": 0.05, "distilbert": 0.18, "bert-base": 0.6}
NAMES = {
    "run-006": "ResNet18 CIFAR-100 baseline", "run-011": "Small CNN CIFAR-10 (normalized)",
    "run-017": "DistilBERT SST-2 sentiment", "run-019": "ViT-B/16 CIFAR-10 (fp16)",
    "run-021": "ResNet34 CIFAR-100", "run-022": "LSTM IMDB sentiment", "run-026": "Churn XGBoost v2",
    "run-027": "ResNet18 CIFAR-100 SGD", "run-028": "EfficientNet-B0 CIFAR-100", "run-031": "BERT-base IMDB sentiment",
    "run-033": "ResNet18 CIFAR-10", "run-034": "ViT-B/16 CIFAR-100 (fp16)", "run-035": "DistilBERT SST-2 (re-run)",
    "run-036": "EfficientNet-B0 CIFAR-10", "run-037": "Churn XGBoost v3", "run-038": "LSTM IMDB sentiment (re-run)",
}


def _cost(run: Dict[str, Any]) -> float:
    if run.get("gpu") == "CPU":
        return 0.0
    per = HOURS_PER_EPOCH.get(run.get("model", ""), 0.05)
    epochs = run.get("epochs") or 10
    if run.get("status") == "failed":
        epochs = 0.2 if run.get("failure_type") in ("oom", "label_mismatch", "shape_mismatch") else min(epochs, 6)
    return round(per * epochs, 2)


def generate_runs() -> List[Dict[str, Any]]:
    base = datetime(2026, 11, 2, 9, 0, tzinfo=timezone.utc)
    runs = []
    for i, s in enumerate(scenarios(), 1):
        s = dict(s)
        s.pop("_header", None)
        s["run_id"] = f"run-{i:03d}"
        s["created_at"] = (base + timedelta(hours=20 * (i - 1) + (i * 7) % 5)).replace(microsecond=0).isoformat()
        s["gpu_hours"] = _cost(s)
        s["source"] = "colab"
        if s["run_id"] in NAMES:
            s["name"] = NAMES[s["run_id"]]
        if s.get("status") == "success":
            ext = "model.json" if s.get("model") == "xgboost" else "best.pt"
            s["checkpoint"] = f"s3://acme-ml/checkpoints/{s['run_id']}/{ext}"
            s["task"] = ("tabular churn prediction" if s.get("model") == "xgboost" else
                         "sentiment classification" if s.get("dataset") in ("imdb", "sst-2") else "image classification")
        runs.append(s)
    return runs
