"""Load the synthetic team history into the ledger and into memory.

    python -m seed.loader --reset
"""
from __future__ import annotations

import sys
from typing import Any, Dict

from pathlib import Path

from app import ingest, ledger, memory

from .seed_data import generate_runs

DOCS = Path(__file__).parent / "docs"
DOC_AUTHORS = {"resnet18_cifar100_model_card.md": "Arjun", "vit_on_t4_memory_notes.md": "Meera",
               "sentiment_models_comparison.md": "Arjun", "telugu_review_sentiment_indicbert.md": "Rohan",
               "colab_training_guide.md": "Priya", "churn_model_report.docx": "Priya",
               "q4_vision_summary.pdf": "Rohan"}


def load_seed(reset: bool = False) -> Dict[str, Any]:
    if reset:
        ledger.reset()
    backend = memory.get_memory()
    runs = generate_runs()
    errors = []
    for run in runs:
        saved = ledger.add_run(run)
        try:
            backend.retain_run(saved, bulk=True)  # async on Hindsight: returns fast, processes in background
        except Exception as exc:
            errors.append(f"{saved['run_id']}: {exc}")
            if len(errors) >= 3:  # no point hammering a broken connection
                break
    docs_loaded = 0
    for path in sorted(DOCS.glob("*")):
        if path.name.startswith("."):
            continue
        try:
            res = ingest.ingest(path.name, path.read_bytes(), DOC_AUTHORS.get(path.name, "unknown"))
            docs_loaded += 0 if res["duplicate"] else 1
            if res.get("memory_error") and len(errors) < 3:
                errors.append(f"{path.name}: {res['memory_error']}")
        except Exception as exc:
            errors.append(f"{path.name}: {exc}")
    return {"loaded": len(runs), "documents": docs_loaded, "memory_backend": backend.name, "memory_errors": errors[:3]}


if __name__ == "__main__":
    result = load_seed(reset="--reset" in sys.argv)
    print(f"Loaded {result['loaded']} runs and {result['documents']} documents. Memory backend: {result['memory_backend']}.")
    if result["memory_errors"]:
        print("Memory errors (ledger is still fine):")
        for e in result["memory_errors"]:
            print("  ", e)
    elif result["memory_backend"] == "hindsight":
        print("Runs were sent to Hindsight asynchronously. Give it a minute to extract facts before demoing.")
