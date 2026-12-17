"""Who knows about X? Ranks people by the models they trained, the lessons they wrote and the documents
they authored that match the topic, and shows the evidence."""
from __future__ import annotations

import re
from collections import defaultdict
from typing import Any, Dict, List

from . import ledger

_STOP = {"who", "knows", "about", "expert", "experts", "the", "a", "an", "on", "in", "for", "to", "is", "with",
         "can", "help", "me", "ask", "should", "i", "training", "train", "model", "models", "what", "our", "we"}
WHO_RE = re.compile(r"\b(who (knows|is (the |an )?expert|can help|should i ask|to ask|has (worked|trained))|expert (on|in)|"
                    r"कौन|ఎవరు)\b", re.IGNORECASE)


def topic_words(q: str) -> List[str]:
    return [w for w in re.findall(r"[a-z0-9][a-z0-9.\-/]*", q.lower()) if w not in _STOP and len(w) > 1]


def is_who_question(q: str) -> bool:
    return bool(WHO_RE.search(q or ""))


def find(query: str, limit: int = 5) -> List[Dict[str, Any]]:
    words = topic_words(query)
    if not words:
        return []
    score: Dict[str, float] = defaultdict(float)
    evidence: Dict[str, List[Dict[str, str]]] = defaultdict(list)
    runs = ledger.list_runs()

    def blob_of(r: Dict[str, Any]) -> str:
        return (" ".join(str(r.get(k) or "") for k in ("name", "model", "dataset", "task", "optimizer", "gpu", "fix",
                                                        "root_cause", "symptom", "notes")) + " " + " ".join(r.get("techniques") or [])).lower()
    import math
    n = max(len(runs), 1)
    # rare words say more about expertise than words every run shares (like "t4")
    idf = {w: math.log((n + 1) / (1 + sum(1 for r in runs if w in blob_of(r)))) + 0.1 for w in words}

    def hits(text: str) -> float:
        low = (text or "").lower()
        return sum(idf[w] for w in words if w in low)

    for r in runs:
        who = r.get("author")
        if not who or who == "unknown":
            continue
        h = hits(blob_of(r))
        if h < 0.5:
            continue
        weight = 1.0 if r.get("status") == "success" else 0.6  # fixing a failure is real expertise too
        if r.get("fix") and r.get("fix_source") in ("human", "confirmed", "auto"):
            weight += 0.4
        score[who] += h * weight
        evidence[who].append({"kind": "model", "id": r["run_id"],
                              "title": r.get("name") or f"{r.get('model')} / {r.get('dataset')} ({r.get('status')})"})
    for d in ledger.list_documents():
        who = d.get("uploaded_by")
        if not who or who == "unknown":
            continue
        h = hits(d.get("title", "") + " " + (d.get("text") or "")[:20000])
        if h >= 0.5:
            score[who] += 1.5 * h  # writing it down is the strongest signal
            evidence[who].append({"kind": "doc", "id": d["doc_id"], "title": d.get("title", "")})
    ranked = sorted(score.items(), key=lambda kv: -kv[1])[:limit]
    return [{"person": p, "score": round(s, 1), "evidence": evidence[p][:5]} for p, s in ranked if s > 0]
