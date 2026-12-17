"""Reads training code and pulls out the setup and the techniques it uses, so nobody has to type them."""
from __future__ import annotations

import re
from typing import Any, Dict, List, Optional

# Each technique is recognised by any of these patterns (comments are stripped first).
TECHNIQUES: Dict[str, List[str]] = {
    "gradient clipping": [r"clip_grad_norm_?\(", r"clip_grad_value_?\(", r"\bclipnorm\s*=", r"\bclipvalue\s*=",
                          r"gradient_clip_val\s*=", r"max_grad_norm\s*=\s*[0-9.]",
                          r"\bclip(?:_norm|_grad|_value)?\s*=\s*[0-9.]"],
    "mixed precision": [r"autocast\(", r"GradScaler\(", r"mixed_precision", r"\bfp16\s*=\s*True",
                        r"\bbf16\s*=\s*True", r"\.half\(\)", r"\b(?:amp|autocast|use_amp)\s*=\s*True", r"precision\s*=\s*['\"]?(16|bf16)"],
    "learning-rate warmup": [r"warmup", r"\bLinearLR\(", r"get_linear_schedule_with_warmup"],
    "learning-rate schedule": [r"lr_scheduler\.", r"CosineAnnealing", r"OneCycleLR", r"\bStepLR\(",
                               r"ReduceLROnPlateau", r"get_cosine_schedule"],
    "input normalization": [r"\bNormalize\(", r"/\s*255(\.0*)?\b", r"StandardScaler\(", r"MinMaxScaler\(",
                            r"\bnormalize\s*=\s*True"],
    "early stopping": [r"EarlyStopping", r"early_stopping", r"\bpatience\s*="],
    "dropout": [r"\bDropout\(\s*(?:p\s*=\s*)?0?\.[1-9]", r"\bdropout\s*=\s*0?\.[1-9]"],
    "data augmentation": [r"RandomCrop|RandomHorizontalFlip|RandomResizedCrop|ColorJitter|RandAugment|AutoAugment|\bMixup|CutMix"],
    "gradient accumulation": [r"accumulat\w*\s*=", r"gradient_accumulation_steps", r"accum_steps"],
    "class weighting": [r"class_weight", r"\bpos_weight", r"scale_pos_weight", r"WeightedRandomSampler"],
    "deduplicated / grouped split": [r"drop_duplicates", r"GroupKFold|GroupShuffleSplit|StratifiedGroupKFold", r"\bgroups\s*="],
    "gradient checkpointing": [r"checkpoint_sequential|gradient_checkpointing"],
}

_MODEL_PATTERNS = [
    (r"\bresnet(18|34|50|101|152)\b", lambda m: f"resnet{m.group(1)}"),
    (r"\bvit_b_?16\b|vit-base-patch16|\bvit_base_patch16", lambda m: "vit-b16"),
    (r"\befficientnet[_-]?(b\d)\b", lambda m: f"efficientnet-{m.group(1).lower()}"),
    (r"\bmobilenet[_-]?v?(\d)?", lambda m: "mobilenet"),
    (r"distilbert", lambda m: "distilbert"),
    (r"indic-?bert", lambda m: "indicbert"),
    (r"\bmuril\b", lambda m: "muril"),
    (r"xlm-?roberta|\bxlm-r\b", lambda m: "xlm-roberta"),
    (r"roberta", lambda m: "roberta"),
    (r"\bbert-base|\bbert_base|BertFor|BertModel", lambda m: "bert-base"),
    (r"XGB(?:Classifier|Regressor)|\bxgboost\b|\bxgb\.train", lambda m: "xgboost"),
    (r"LGBM(?:Classifier|Regressor)|\blightgbm\b", lambda m: "lightgbm"),
    (r"CatBoost", lambda m: "catboost"),
    (r"nn\.LSTM\(|layers\.LSTM\(|\bLSTM\(", lambda m: "lstm"),
    (r"nn\.GRU\(|layers\.GRU\(", lambda m: "gru"),
    (r"nn\.Transformer|TransformerEncoder", lambda m: "transformer"),
    (r"timm\.create_model\(\s*['\"]([\w.-]+)", lambda m: m.group(1).lower()),
]
_DATASET_PATTERNS = [
    (r"CIFAR[-_ ]?100", "cifar-100"), (r"CIFAR[-_ ]?10\b", "cifar-10"), (r"FashionMNIST|fashion[-_]mnist", "fashion-mnist"),
    (r"\bMNIST\b|\bmnist\b", "mnist"), (r"['\"]imdb['\"]|\bIMDB\b", "imdb"), (r"sst-?2", "sst-2"),
    (r"ImageNet", "imagenet"), (r"ag_news|ag-news", "ag-news"), (r"churn", "churn"),
]
_OPTIMIZERS = ["AdamW", "Adam", "SGD", "RMSprop", "Adagrad", "Adadelta", "Nadam", "LAMB", "Lion"]

# Generic class names that say nothing useful about the model.
GENERIC_MODEL_NAMES = {"sequential", "module", "net", "model", "mymodel", "network", "classifier", "functional"}


def strip_comments(code: str) -> str:
    out = []
    for line in (code or "").splitlines():
        s = line.lstrip()
        if s.startswith("#"):
            continue
        out.append(re.sub(r"\s+#.*$", "", line))
    return "\n".join(out)


def _assignments(code: str) -> Dict[str, str]:
    """Top-level NAME = number assignments, so `lr=LR` can be resolved."""
    found = {}
    for name, val in re.findall(r"^\s*([A-Za-z_]\w*)\s*=\s*([0-9][0-9._]*(?:[eE][-+]?\d+)?)\s*$", code, re.M):
        found[name] = val.replace("_", "")
    return found


def _num(token: Optional[str], env: Dict[str, str]) -> Optional[float]:
    if token is None:
        return None
    token = token.strip()
    token = env.get(token, token)
    try:
        return float(token)
    except ValueError:
        return None


def canonical_model(name: str) -> str:
    if not name:
        return ""
    for pat, fn in _MODEL_PATTERNS:
        m = re.search(pat, name, re.IGNORECASE)
        if m:
            return fn(m)
    return name.lower()


def canonical_dataset(name: str) -> str:
    if not name:
        return ""
    for pat, canon in _DATASET_PATTERNS:
        if re.search(pat, name, re.IGNORECASE):
            return canon
    return name.lower()


def detect_techniques(code: str) -> List[str]:
    clean = strip_comments(code)
    found = [t for t, pats in TECHNIQUES.items() if any(re.search(p, clean, re.IGNORECASE) for p in pats)]
    env = _assignments(clean)
    decays = [_num(v, env) for v in re.findall(r"weight_decay\s*=\s*([\w.+-]+)", clean)]
    if any(d and d > 0 for d in decays):
        found.append("weight decay")
    return found


def parse_code(code: str) -> Dict[str, Any]:
    """Return {fields: {...setup...}, techniques: [...]} found in the code. Missing things are left out."""
    clean = strip_comments(code or "")
    env = _assignments(clean)
    fields: Dict[str, Any] = {}
    if not clean.strip():
        return {"fields": fields, "techniques": []}

    # Optimizer and its learning rate, e.g. torch.optim.Adam(model.parameters(), lr=LR)
    m = re.search(r"(?:optim|optimizers)\.(" + "|".join(_OPTIMIZERS) + r")\s*\(([^)]*)\)", clean, re.IGNORECASE)
    if m:
        fields["optimizer"] = next(o for o in _OPTIMIZERS if o.lower() == m.group(1).lower())
        lr_m = re.search(r"\b(?:lr|learning_rate)\s*=\s*([\w.+-]+)", m.group(2))
        lr = _num(lr_m.group(1), env) if lr_m else None
        if lr is not None:
            fields["learning_rate"] = lr
    else:
        m = re.search(r"optimizer\s*=\s*['\"](adamw|adam|sgd|rmsprop)['\"]", clean, re.IGNORECASE)
        if m:
            fields["optimizer"] = next(o for o in _OPTIMIZERS if o.lower() == m.group(1).lower())
    if "learning_rate" not in fields:
        m = re.search(r"\b(?:lr|learning_rate|LR|LEARNING_RATE)\s*=\s*([\w.+-]+)", clean)
        lr = _num(m.group(1), env) if m else None
        if lr is not None and 0 < lr < 100:
            fields["learning_rate"] = lr

    m = (re.search(r"\w*train\w*batch_size\s*=\s*(\w+)", clean)
         or re.search(r"\b\w*(?:batch_size|BATCH_SIZE)\s*=\s*(\w+)", clean)
         or re.search(r"\bbs\s*=\s*(\w+)", clean))
    bs = _num(m.group(1), env) if m else None
    if bs:
        fields["batch_size"] = int(bs)

    m = re.search(r"\b(?:epochs|num_epochs|n_epochs|EPOCHS|NUM_EPOCHS|num_train_epochs)\s*=\s*(\w+)", clean)
    ep = _num(m.group(1), env) if m else None
    if ep is None:
        m = re.search(r"for\s+\w*epoch\w*\s+in\s+(?:tqdm\()?range\(([^)]*)\)", clean)
        if m:
            args = [a.strip() for a in m.group(1).split(",")]

            def _val(tok: str) -> Optional[float]:
                plus = re.match(r"^(\w[\w.]*)\s*\+\s*(\d+)$", tok)
                if plus:
                    base = _num(plus.group(1), env)
                    return base + int(plus.group(2)) if base is not None else None
                return _num(tok, env)
            end = _val(args[1] if len(args) >= 2 else args[0])
            start = _val(args[0]) if len(args) >= 2 else 0
            if end is not None and start is not None:
                ep = end - start
    if ep:
        fields["epochs"] = int(ep)

    for pat, fn in _MODEL_PATTERNS:
        mm = re.search(pat, clean, re.IGNORECASE)
        if mm:
            fields["model"] = fn(mm)
            break
    if "model" not in fields:
        m = re.search(r"from_pretrained\(\s*['\"]([\w/.-]+)['\"]", clean)
        if m:
            fields["model"] = canonical_model(m.group(1).split("/")[-1])
        elif re.search(r"Conv2d\(|Conv2D\(", clean):
            fields["model"] = "cnn"
        elif re.search(r"nn\.Linear\(|layers\.Dense\(", clean):
            fields["model"] = "mlp"

    for pat, canon in _DATASET_PATTERNS:
        if re.search(pat, clean, re.IGNORECASE if canon not in ("mnist",) else 0):
            fields["dataset"] = canon
            break
    if "dataset" not in fields:
        m = re.search(r"load_dataset\(\s*['\"]([\w/.-]+)['\"](?:\s*,\s*['\"]([\w.-]+)['\"])?", clean)
        if m:
            fields["dataset"] = canonical_dataset(m.group(2) or m.group(1).split("/")[-1])
        else:
            m = re.search(r"read_csv\(\s*['\"][^'\"]*?([\w-]+)\.csv['\"]", clean)
            if m:
                fields["dataset"] = canonical_dataset(m.group(1))

    m = re.search(r"\b(?:num_classes|n_classes|n_out|num_labels|out_features)\s*=\s*(\w+)", clean)
    nc = _num(m.group(1), env) if m else None
    if nc is None:
        outs = re.findall(r"nn\.Linear\(\s*[\w.*+ ]+\s*,\s*(\w+)\s*\)", clean)
        nc = _num(outs[-1], env) if outs else None
    if nc:
        fields["num_classes"] = int(nc)

    return {"fields": fields, "techniques": detect_techniques(clean)}


def from_runtime(rt: Dict[str, Any]) -> Dict[str, Any]:
    """Map what the Colab helper found in live Python objects onto run fields."""
    out: Dict[str, Any] = {}
    if not rt:
        return out
    if rt.get("optimizer"):
        out["optimizer"] = rt["optimizer"]
    if isinstance(rt.get("learning_rate"), (int, float)) and rt["learning_rate"] > 0:
        out["learning_rate"] = float(rt["learning_rate"])
    if isinstance(rt.get("batch_size"), int) and rt["batch_size"] > 0:
        out["batch_size"] = rt["batch_size"]
    if rt.get("dataset_class"):
        ds = canonical_dataset(rt["dataset_class"])
        if ds and ds.lower() not in ("tensordataset", "subset", "dataset", "concatdataset"):
            out["dataset"] = ds
    if isinstance(rt.get("dataset_size"), int) and rt["dataset_size"] > 0:
        out["dataset_size"] = rt["dataset_size"]
    if rt.get("gpu"):
        g = str(rt["gpu"])
        for key in ("T4", "A100", "V100", "L4", "P100", "H100", "CPU"):
            if key.lower() in g.lower():
                g = key
                break
        out["gpu"] = g
    return out


def runtime_model(rt: Dict[str, Any]) -> str:
    name = (rt or {}).get("model_class") or ""
    if not name or name.lower() in GENERIC_MODEL_NAMES:
        return ""
    return canonical_model(name)


def runtime_techniques(rt: Dict[str, Any]) -> List[str]:
    t = []
    if (rt or {}).get("mixed_precision"):
        t.append("mixed precision")
    wd = (rt or {}).get("weight_decay")
    if isinstance(wd, (int, float)) and wd > 0:
        t.append("weight decay")
    return t
