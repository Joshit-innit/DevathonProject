"""Reads model documentation (PDF, Word, Markdown, text, notebooks) and pulls out every model it describes.

A document can describe one model (a model card) or many (an experiment report with a results table).
For each model we try to find: name, task, architecture, dataset, optimizer, learning rate, batch size,
epochs, GPU and GPU-hours, metrics, checkpoint location, owner, date, status, and any failure/fix notes.

Rule-based extraction always runs (key: value lines, markdown tables, code, logs). With an LLM key, the
LLM reads the document too and its answer fills the gaps. A document that names an existing run id
("Run ID: run-006") is linked to that run instead of creating a duplicate.
"""
from __future__ import annotations

import hashlib
import io
import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from . import codeparse, llm, logparser

SUPPORTED = (".pdf", ".docx", ".md", ".markdown", ".txt", ".ipynb", ".py", ".log", ".csv", ".json", ".rst", ".html",
             ".png", ".jpg", ".jpeg", ".webp")
IMAGES = (".png", ".jpg", ".jpeg", ".webp")
OCR_MARK = "[RunMemory: this file is a scan or a photo. Add a Claude key, or install Tesseract, to read its text.]"


def _render_pdf(data: bytes, max_pages: int = 10) -> List[bytes]:
    import pypdfium2 as pdfium
    pdf = pdfium.PdfDocument(data)
    out = []
    for i in range(min(len(pdf), max_pages)):
        img = pdf[i].render(scale=2).to_pil()
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        out.append(buf.getvalue())
    return out


def _ocr_cleanup(text: str) -> str:
    """OCR often splits file extensions and URLs: 'best. pt' -> 'best.pt', 's3: //' -> 's3://'."""
    text = re.sub(r"\.\s+(pt|pth|ckpt|safetensors|bin|json|onnx|pkl|joblib|h5|keras)\b", r".\1", text)
    return re.sub(r"\b(s3|gs|hf|https?)\s*:\s*/\s*/", r"\1://", text)


def ocr(images: List[bytes], media_type: str = "image/png") -> Tuple[str, str]:
    """Scanned pages -> text. Claude vision first (best for tables and handwriting), then Tesseract, else nothing."""
    text = llm.transcribe_images(images, media_type)
    if text:
        return _ocr_cleanup(text), "claude-vision"
    try:
        import pytesseract
        from PIL import Image
        parts = [pytesseract.image_to_string(Image.open(io.BytesIO(b))) for b in images]
        joined = "\n\n".join(p for p in parts if p.strip())
        if joined.strip():
            return _ocr_cleanup(joined), "tesseract"
    except Exception:
        pass
    return "", "none"


def extract_text_ocr(filename: str, data: bytes) -> Tuple[str, Optional[str]]:
    """Like extract_text, but reads scans and photos too. Returns (text, ocr_method or None)."""
    ext = Path(filename).suffix.lower()
    if ext in IMAGES:
        mt = {".png": "image/png", ".webp": "image/webp"}.get(ext, "image/jpeg")
        text, how = ocr([data], mt)
        return (text or OCR_MARK), how
    text = extract_text(filename, data)
    if ext == ".pdf":
        try:
            from pypdf import PdfReader
            pages = max(len(PdfReader(io.BytesIO(data)).pages), 1)
        except Exception:
            pages = 1
        if len(text.strip()) < 40 * pages:  # almost no text layer: a scan
            try:
                imgs = _render_pdf(data)
            except Exception:
                imgs = []
            scanned, how = ocr(imgs) if imgs else ("", "none")
            if scanned:
                return scanned, how
            return (text + "\n\n" + OCR_MARK).strip(), "none"
    return text, None
MAX_TEXT = 200_000


# ----------------------------------------------------------------------------------------- text
def extract_text(filename: str, data: bytes) -> str:
    ext = Path(filename).suffix.lower()
    if ext == ".pdf":
        from pypdf import PdfReader
        reader = PdfReader(io.BytesIO(data))
        return "\n\n".join((p.extract_text() or "") for p in reader.pages)[:MAX_TEXT]
    if ext == ".docx":
        import docx  # python-docx
        d = docx.Document(io.BytesIO(data))
        parts = []
        for p in d.paragraphs:
            style = (p.style.name if p.style is not None else "").lower()
            if style == "title" or style.startswith("heading 1"):
                parts.append("# " + p.text)
            elif style.startswith("heading"):
                parts.append("## " + p.text)
            else:
                parts.append(p.text)
        for t in d.tables:  # keep tables as markdown so the table parser can read them
            rows = [[c.text.strip() for c in r.cells] for r in t.rows]
            if rows:
                parts.append("| " + " | ".join(rows[0]) + " |")
                parts.append("|" + "---|" * len(rows[0]))
                parts.extend("| " + " | ".join(r) + " |" for r in rows[1:])
        return "\n".join(parts)[:MAX_TEXT]
    if ext == ".ipynb":
        nb = json.loads(data.decode("utf-8", errors="replace"))
        parts = []
        for cell in nb.get("cells", []):
            src = "".join(cell.get("source", []))
            parts.append(src)
            for out in cell.get("outputs", []) or []:
                if "text" in out:
                    parts.append("".join(out["text"]))
                elif "data" in out and "text/plain" in out["data"]:
                    parts.append("".join(out["data"]["text/plain"]))
        return "\n\n".join(parts)[:MAX_TEXT]
    if ext == ".html":
        txt = data.decode("utf-8", errors="replace")
        return re.sub(r"<[^>]+>", " ", txt)[:MAX_TEXT]
    return data.decode("utf-8", errors="replace")[:MAX_TEXT]


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


# ----------------------------------------------------------------------------------------- fields
# Label in the document -> our field name.
KEY_ALIASES = {
    "name": ["model name", "name", "model id", "title"],
    "run_id": ["run id", "run", "experiment id"],
    "task": ["task", "problem", "use case"],
    "model": ["architecture", "model", "base model", "backbone", "algorithm"],
    "dataset_version": ["dataset version", "data version", "dataset snapshot", "data snapshot"],
    "dataset": ["dataset", "training data", "data", "trained on"],
    "optimizer": ["optimizer", "optimiser"],
    "learning_rate": ["learning rate", "lr", "learning_rate"],
    "batch_size": ["batch size", "batch_size", "batch"],
    "epochs": ["epochs", "num epochs", "training epochs"],
    "gpu": ["gpu", "hardware", "accelerator", "device"],
    "gpu_hours": ["gpu hours", "gpu-hours", "compute", "training time", "train time", "time"],
    "checkpoint": ["checkpoint", "weights", "artifact", "model path", "model file", "location", "registry path"],
    "author": ["owner", "author", "trained by", "contact", "maintainer"],
    "date": ["date", "trained on date", "created"],
    "status": ["status", "outcome", "result status"],
    "parent_model": ["fine-tuned from", "finetuned from", "fine tuned from", "initialized from", "parent model", "based on"],
    "notes": ["notes", "remarks", "comments"],
    "symptom": ["symptom", "what went wrong", "problem seen"],
    "root_cause": ["root cause", "cause", "why it failed"],
    "fix": ["fix", "fix that worked", "resolution", "what fixed it"],
}
METRIC_ALIASES = {
    "val_acc": ["val accuracy", "validation accuracy", "val acc", "val_acc", "accuracy", "acc", "top-1", "top1 accuracy"],
    "test_acc": ["test accuracy", "test acc"],
    "f1": ["f1", "f1 score", "macro f1", "f1-score"],
    "auc": ["auc", "roc auc", "roc-auc"],
    "pr_auc": ["pr auc", "pr-auc", "average precision"],
    "recall": ["recall"],
    "precision": ["precision"],
    "map": ["map", "map@50", "mean average precision"],
    "bleu": ["bleu"],
    "rouge_l": ["rouge-l", "rougel", "rouge l"],
    "wer": ["wer", "word error rate"],
    "val_loss": ["val loss", "validation loss", "val_loss"],
    "rmse": ["rmse"],
}
_LABEL_TO_FIELD = {a: f for f, aliases in KEY_ALIASES.items() for a in aliases}
_LABEL_TO_METRIC = {a: m for m, aliases in METRIC_ALIASES.items() for a in aliases}


def _norm_label(label: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[*_`#>]", "", label)).strip().lower().rstrip(":")


def _to_float(text: str) -> Optional[float]:
    m = re.search(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", text or "")
    return float(m.group(0)) if m else None


UNSCALED_METRICS = ("loss", "rmse", "mae", "wer", "perplexity", "bleu")


def parse_metric_value(text: str, metric: str = "") -> Optional[float]:
    """'68.9%' -> 0.689, '0.83' -> 0.83. Losses and error metrics are never rescaled."""
    v = _to_float(text)
    if v is None:
        return None
    if any(u in metric for u in UNSCALED_METRICS):
        return round(v, 4)
    if "%" in text or (1.0 < v <= 100.0):
        return round(v / 100.0, 4)
    return round(v, 4)


def parse_gpu_hours(text: str) -> Optional[float]:
    t = (text or "").lower()
    m = re.search(r"(\d+(?:\.\d+)?)\s*(?:gpu[- ]?hours?|gpu[- ]?hrs?)", t)
    if m:
        return float(m.group(1))
    hours = re.search(r"(\d+(?:\.\d+)?)\s*(?:h|hr|hrs|hours?)\b", t)
    mins = re.search(r"(\d+)\s*(?:m|min|mins|minutes?)\b", t)
    gpus = re.search(r"(\d+)\s*[x×]\s*(?:gpu|t4|a100|v100|l4|h100)|on\s+(\d+)\s+(?:gpus|t4s|a100s)", t)
    total = (float(hours.group(1)) if hours else 0.0) + (float(mins.group(1)) / 60.0 if mins else 0.0)
    if total == 0.0:
        return None
    n = int(next(g for g in gpus.groups() if g)) if gpus else 1
    return round(total * n, 2)


CHECKPOINT_RE = re.compile(r"((?:s3|gs|hf|az|abfs|dbfs)://[^\s|,)`'\"]+|https?://[^\s|,)`'\"]*(?:huggingface\.co|hf\.co)[^\s|,)`'\"]*"
                           r"|[\w./~-]+\.(?:pt|pth|ckpt|safetensors|bin|joblib|pkl|onnx|h5|keras))")
RUN_ID_RE = re.compile(r"\brun-[0-9a-f]{3,8}\b")


def _set_field(rec: Dict[str, Any], field: str, value: str) -> None:
    value = value.strip().strip("|").strip()
    if not value or value in ("-", "—", "n/a", "N/A"):
        return
    if field == "learning_rate":
        v = _to_float(value)
        if v is not None:
            rec[field] = v
    elif field in ("batch_size", "epochs"):
        v = _to_float(value)
        if v is not None:
            rec[field] = int(v)
    elif field == "gpu_hours":
        v = parse_gpu_hours(value) if not re.fullmatch(r"\s*\d+(\.\d+)?\s*", value) else float(value)
        if v is not None:
            rec[field] = v
    elif field == "gpu":
        g = re.search(r"\b(T4|A100|V100|L4|P100|H100|A10G?|RTX\s?\d{4}|CPU)\b", value, re.IGNORECASE)
        rec[field] = g.group(1).upper().replace(" ", "") if g else value[:40]
        n = re.search(r"(\d+)\s*[x×]", value)
        if n:
            rec.setdefault("hyperparams", {})["num_gpus"] = int(n.group(1))
    elif field == "model":
        rec[field] = codeparse.canonical_model(value)
        rec.setdefault("name", value)
    elif field == "dataset":
        base = re.split(r"\s*[(,;]", value)[0].strip() or value
        ver = re.search(r"(?:\s+|@|:)(v\d+(?:\.\d+)*|\d{4}-\d{2}(?:-\d{2})?)\s*$", base, re.IGNORECASE)
        if ver:
            rec.setdefault("dataset_version", ver.group(1).lower())
            base = base[:ver.start()].strip()
        rec[field] = codeparse.canonical_dataset(base)
    elif field == "dataset_version":
        rec[field] = value.strip().lower()[:40]
    elif field == "checkpoint":
        m = CHECKPOINT_RE.search(value)
        rec[field] = m.group(1) if m else value[:300]
    elif field == "run_id":
        m = RUN_ID_RE.search(value)
        if m:
            rec[field] = m.group(0)
    elif field == "status":
        low = value.lower()
        rec[field] = ("failed" if re.search(r"fail|crash|diverg|oom|nan", low) else
                      "unstable" if re.search(r"overfit|unstable|leak", low) else "success")
    elif field == "author":
        rec[field] = re.split(r"[,(<]", value)[0].strip()[:60]
    else:
        rec[field] = value[:500]


def parse_key_values(text: str) -> Tuple[Dict[str, Any], Dict[str, float]]:
    """`Key: value` lines (also `- **Key**: value` and `Key = value`)."""
    rec: Dict[str, Any] = {}
    metrics: Dict[str, float] = {}
    for line in text.splitlines():
        m = re.match(r"^\s*(?:[-*•]\s*)?(?:\*\*)?([A-Za-z][A-Za-z0-9 _./@()-]{0,40}?)(?:\*\*)?\s*[:=]\s*(.+)$", line)
        if not m:
            continue
        label, value = _norm_label(m.group(1)), m.group(2).strip()
        if label in _LABEL_TO_METRIC:
            v = parse_metric_value(value, _LABEL_TO_METRIC[label])
            if v is not None:
                metrics[_LABEL_TO_METRIC[label]] = v
        elif label in _LABEL_TO_FIELD:
            field = _LABEL_TO_FIELD[label]
            if field not in rec:
                _set_field(rec, field, value)
    return rec, metrics


def parse_tables(text: str) -> List[Dict[str, Any]]:
    """Markdown tables whose header names models/metrics: one record per row."""
    records: List[Dict[str, Any]] = []
    lines = text.splitlines()
    i = 0
    while i < len(lines):
        if lines[i].strip().startswith("|") and i + 1 < len(lines) and re.match(r"^\s*\|?\s*:?-{2,}", lines[i + 1]):
            header = [_norm_label(h) for h in lines[i].strip().strip("|").split("|")]
            fields = [_LABEL_TO_FIELD.get(h) or ("metric:" + _LABEL_TO_METRIC[h] if h in _LABEL_TO_METRIC else None)
                      for h in header]
            i += 2
            if not any(f in ("model", "run_id", "name") for f in fields):
                continue
            while i < len(lines) and lines[i].strip().startswith("|"):
                cells = [c.strip() for c in lines[i].strip().strip("|").split("|")]
                rec: Dict[str, Any] = {"metrics": {}}
                for f, cell in zip(fields, cells):
                    if not f:
                        continue
                    if f.startswith("metric:"):
                        v = parse_metric_value(cell, f[7:])
                        if v is not None:
                            rec["metrics"][f[7:]] = v
                    else:
                        _set_field(rec, f, cell)
                if rec.get("model") or rec.get("run_id"):
                    records.append(rec)
                i += 1
        else:
            i += 1
    return records


def find_people(text: str, known: List[str]) -> List[str]:
    found = []
    for name in known:
        if name and re.search(r"\b" + re.escape(name) + r"\b", text):
            found.append(name)
    for m in re.finditer(r"(?:author|owner|trained by|written by|contact)\s*[:=-]\s*([A-Z][a-z]+(?: [A-Z][a-z]+)?)", text, re.I):
        if m.group(1) not in found:
            found.append(m.group(1))
    return found


def find_datasets(text: str) -> List[str]:
    found = []
    for pat, canon in codeparse._DATASET_PATTERNS:
        if re.search(pat, text, re.IGNORECASE if canon != "mnist" else 0) and canon not in found:
            found.append(canon)
    return found


def find_models(text: str) -> List[str]:
    found = []
    for pat, fn in codeparse._MODEL_PATTERNS:
        for m in re.finditer(pat, text, re.IGNORECASE):
            name = fn(m)
            if name not in found:
                found.append(name)
    return found


def _title(text: str, filename: str) -> str:
    for line in text.splitlines():
        m = re.match(r"^\s*#\s+(.+)$", line)
        if m:
            return m.group(1).strip()[:120]
    first = next((l.strip() for l in text.splitlines() if l.strip()), "")
    if 3 < len(first) < 100 and not re.search(r"[:=|]", first):
        return first
    return Path(filename).stem.replace("_", " ").replace("-", " ")[:120]


def _kind(text: str, n_models: int, filename: str) -> str:
    low = text.lower()
    if filename.lower().endswith(".ipynb"):
        return "notebook"
    if n_models > 1 or "results" in low and "|" in text:
        return "experiment report"
    if "model card" in low or n_models == 1:
        return "model card"
    if "postmortem" in low or "incident" in low:
        return "postmortem"
    return "notes"


def _summary(text: str) -> str:
    paras = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    for p in paras:
        if not p.startswith(("#", "|", "-", "*")) and len(p) > 40 and ":" not in p[:25]:
            return re.sub(r"\s+", " ", p)[:300]
    return re.sub(r"\s+", " ", text[:300])


def _finish_record(rec: Dict[str, Any], doc_metrics: Dict[str, float]) -> Dict[str, Any]:
    rec = dict(rec)
    rec["metrics"] = {**doc_metrics, **(rec.get("metrics") or {})}
    if not rec.get("status"):
        rec["status"] = "success" if (rec["metrics"] or rec.get("checkpoint")) else "documented"
    if rec.get("status") in ("failed", "unstable"):
        rec.setdefault("failure_type", "other")
    else:
        rec["failure_type"] = "none"
    return rec


def rule_extract(text: str, filename: str, known_people: List[str]) -> Dict[str, Any]:
    table_recs = parse_tables(text)
    kv, doc_metrics = parse_key_values(text)
    code = codeparse.parse_code(text)
    records: List[Dict[str, Any]] = []
    if table_recs:
        shared = {k: v for k, v in kv.items() if k in ("author", "dataset", "gpu", "task", "date")}
        records = [_finish_record({**shared, **r}, {}) for r in table_recs]
    elif kv.get("model") or kv.get("run_id") or (kv.get("name") and (doc_metrics or kv.get("checkpoint"))):
        rec = {**{k: v for k, v in code["fields"].items() if k in ("optimizer", "learning_rate", "batch_size",
                                                                    "epochs", "num_classes")}, **kv}
        if not rec.get("gpu_hours"):
            gh = parse_gpu_hours(text)
            if gh:
                rec["gpu_hours"] = gh
        if not rec.get("checkpoint"):
            m = CHECKPOINT_RE.search(text)
            if m:
                rec["checkpoint"] = m.group(1)
        if not rec.get("status"):
            verdict = logparser.detect_failure(text, logparser.parse_epochs(text))
            if verdict["status"] != "success" and not doc_metrics:
                rec.update(status=verdict["status"], failure_type=verdict["failure_type"],
                           symptom=rec.get("symptom") or verdict["symptom"])
        records = [_finish_record(rec, doc_metrics)]
        records[0]["techniques"] = code["techniques"]
    return {
        "title": _title(text, filename),
        "summary": _summary(text),
        "models": records,
        "people": find_people(text, known_people),
        "datasets": find_datasets(text),
        "model_names": find_models(text),
        "techniques": codeparse.detect_techniques(text),
        "run_ids": sorted(set(RUN_ID_RE.findall(text))),
    }


LLM_FIELDS = ("name", "task", "model", "dataset", "dataset_version", "optimizer", "learning_rate", "batch_size", "epochs", "gpu",
              "gpu_hours", "checkpoint", "author", "date", "status", "parent_model", "symptom", "root_cause", "fix",
              "run_id")


def llm_extract(text: str) -> Optional[Dict[str, Any]]:
    if not llm.available():
        return None
    prompt = (
        "You read internal ML model documentation. Extract every trained model or training run it describes.\n"
        "Reply with ONLY JSON: {\"title\": str, \"summary\": one or two sentences, \"models\": [{"
        "\"name\", \"task\", \"model\" (architecture, e.g. resnet18), \"dataset\", \"optimizer\", \"learning_rate\" "
        "(number), \"batch_size\" (number), \"epochs\" (number), \"gpu\", \"gpu_hours\" (number, total), "
        "\"metrics\" ({name: number, accuracies as 0-1}), \"checkpoint\" (path or URL), \"author\", \"date\", "
        "\"status\" (success|failed|unstable|documented), \"parent_model\", \"symptom\", \"root_cause\", \"fix\", "
        "\"run_id\" (only if a run id like run-006 is written)}]}. Use null for unknown values. Do not invent values.\n\n"
        "DOCUMENT:\n" + text[:14000]
    )
    return llm.extract_json(llm.chat([{"role": "user", "content": prompt}], temperature=0.0))


def merge_llm(rule: Dict[str, Any], ai: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    if not ai or not isinstance(ai.get("models"), list):
        return rule
    out = dict(rule)
    if ai.get("summary"):
        out["summary"] = str(ai["summary"])[:400]
    ai_models = []
    for m in ai["models"]:
        if not isinstance(m, dict):
            continue
        rec: Dict[str, Any] = {}
        for k in LLM_FIELDS:
            v = m.get(k)
            if v in (None, "", "null"):
                continue
            if k in ("learning_rate", "gpu_hours"):
                num = _to_float(str(v))
                if num is not None:
                    rec[k] = num
            else:
                _set_field(rec, k, str(v))
        if isinstance(m.get("metrics"), dict):
            mets = {}
            for k, v in m["metrics"].items():
                key = str(k).lower().replace(" ", "_")
                val = parse_metric_value(str(v), key)
                if val is not None:
                    mets[key] = val
            rec["metrics"] = mets
        if rec.get("model") or rec.get("name") or rec.get("run_id"):
            ai_models.append(_finish_record(rec, {}))
    if not rule["models"]:
        out["models"] = ai_models
    elif len(ai_models) == len(rule["models"]):
        out["models"] = [{**a, **{k: v for k, v in r.items() if v not in (None, "", {}, [])}}
                         for r, a in zip(rule["models"], ai_models)]
    return out


def analyze(text: str, filename: str, known_people: List[str]) -> Dict[str, Any]:
    rule = rule_extract(text, filename, known_people)
    result = merge_llm(rule, llm_extract(text))
    result["kind"] = _kind(text, len(result["models"]), filename)
    return result
