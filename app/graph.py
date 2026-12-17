"""The documentation graph: how documents, models (runs), datasets and people connect.

Nodes:  doc:<doc_id>   model:<run_id>   dataset:<name>   person:<name>
Edges (with a plain-English label):
  doc -> model        "documents"          the document describes this model (or names its run id)
  model -> dataset    "trained on"
  model -> person     "trained by"
  doc -> person       "written by" / "mentions"
  doc -> dataset      "about"
  model -> model      "fine-tuned from" / "fixed by" / "follow-up of" / "variant of"
  doc -> doc          "related" (shares models, datasets or people; the reason is given)

Hindsight builds its own entity graph from the same documents (it links facts that mention the same
model, dataset or person). This module makes those links explicit and clickable in the UI.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Set, Tuple

from .similarity import model_family, norm_dataset, similarity

Edge = Tuple[str, str, str]


def _label_model(r: Dict[str, Any]) -> str:
    return r.get("name") or f"{r['run_id']} · {r.get('model') or '?'}"


class Graph:
    def __init__(self, runs: List[Dict[str, Any]], docs: List[Dict[str, Any]]) -> None:
        self.runs = {r["run_id"]: r for r in runs}
        self.docs = {d["doc_id"]: d for d in docs}
        self.nodes: Dict[str, Dict[str, Any]] = {}
        self.edges: List[Edge] = []
        self._build()

    def _node(self, nid: str, kind: str, label: str, **extra: Any) -> None:
        if nid not in self.nodes:
            self.nodes[nid] = {"id": nid, "kind": kind, "label": label, **extra}

    def _edge(self, a: str, b: str, label: str) -> None:
        if a != b and (a, b, label) not in self.edges:
            self.edges.append((a, b, label))

    def _build(self) -> None:
        for r in self.runs.values():
            mid = f"model:{r['run_id']}"
            self._node(mid, "model", _label_model(r), status=r.get("status"), run_id=r["run_id"])
            if r.get("dataset"):
                did = f"dataset:{norm_dataset(r['dataset'])}"
                self._node(did, "dataset", r["dataset"])
                self._edge(mid, did, "trained on")
            if r.get("author") and r["author"] != "unknown":
                pid = f"person:{r['author']}"
                self._node(pid, "person", r["author"])
                self._edge(mid, pid, "trained by")
            for d in r.get("doc_ids") or []:
                self._edge(f"doc:{d}", mid, "documents")
            if r.get("fixed_by") and r["fixed_by"] in self.runs:
                self._edge(mid, f"model:{r['fixed_by']}", "fixed by")
            elif r.get("follows") and r["follows"] in self.runs:
                self._edge(mid, f"model:{r['follows']}", "follow-up of")
            if r.get("parent_model"):
                parent = self._find_model(r["parent_model"])
                if parent:
                    self._edge(mid, f"model:{parent}", "fine-tuned from")
        for d in self.docs.values():
            nid = f"doc:{d['doc_id']}"
            self._node(nid, "doc", d.get("title") or d["doc_id"], doc_kind=d.get("kind"), doc_id=d["doc_id"])
            for m in d.get("model_ids") or []:
                if m in self.runs:
                    self._edge(nid, f"model:{m}", "documents")
            for m in d.get("run_ids_mentioned") or []:
                if m in self.runs and m not in (d.get("model_ids") or []):
                    self._edge(nid, f"model:{m}", "mentions")
            for ds in d.get("datasets") or []:
                did = f"dataset:{norm_dataset(ds)}"
                self._node(did, "dataset", ds)
                self._edge(nid, did, "about")
            if d.get("uploaded_by") and d["uploaded_by"] != "unknown":
                pid = f"person:{d['uploaded_by']}"
                self._node(pid, "person", d["uploaded_by"])
                self._edge(nid, pid, "written by")
            for p in d.get("people") or []:
                if p != d.get("uploaded_by"):
                    self._node(f"person:{p}", "person", p)
                    self._edge(nid, f"person:{p}", "mentions")
        # make sure every edge end exists (e.g. doc nodes referenced from runs)
        for a, b, _ in list(self.edges):
            for n in (a, b):
                if n not in self.nodes and n.startswith("doc:") and n[4:] in self.docs:
                    d = self.docs[n[4:]]
                    self._node(n, "doc", d.get("title") or n[4:], doc_kind=d.get("kind"), doc_id=n[4:])
        self.edges = [e for e in self.edges if e[0] in self.nodes and e[1] in self.nodes]

    def _find_model(self, ref: str) -> Optional[str]:
        ref_low = ref.lower()
        if ref in self.runs:
            return ref
        for r in self.runs.values():
            if r.get("name") and r["name"].lower() == ref_low:
                return r["run_id"]
        return None

    # ------------------------------------------------------------------ queries
    def neighbors(self, nid: str) -> List[Tuple[str, str, str]]:
        """(other node, label, direction) for every edge touching nid."""
        out = []
        for a, b, label in self.edges:
            if a == nid:
                out.append((b, label, "out"))
            elif b == nid:
                out.append((a, label, "in"))
        return out

    def neighborhood(self, nid: str, limit: int = 14) -> Dict[str, Any]:
        if nid not in self.nodes:
            return {"center": None, "nodes": [], "edges": []}
        neigh = self.neighbors(nid)
        # documents first, then models, datasets, people
        order = {"doc": 0, "model": 1, "dataset": 2, "person": 3}
        strength = {"documents": 0, "fixed by": 0, "fine-tuned from": 0, "trained on": 1, "trained by": 1,
                    "written by": 1, "about": 2, "follow-up of": 2, "related": 2, "mentions": 3}
        neigh.sort(key=lambda t: (strength.get(t[1], 2), order.get(self.nodes[t[0]]["kind"], 9), self.nodes[t[0]]["label"]))
        neigh = neigh[:limit]
        nodes = [self.nodes[nid]] + [self.nodes[n] for n, _, _ in neigh]
        edges = [{"from": nid if d == "out" else n, "to": n if d == "out" else nid, "label": label}
                 for n, label, d in neigh]
        if self.nodes[nid]["kind"] == "doc":
            for rel in self.related_docs(nid[4:])[:4]:
                rid = f"doc:{rel['doc_id']}"
                if rid not in {x["id"] for x in nodes}:
                    nodes.append(self.nodes[rid])
                edges.append({"from": nid, "to": rid, "label": "related"})
        return {"center": self.nodes[nid], "nodes": nodes, "edges": edges}

    def _doc_keys(self, doc_id: str) -> Dict[str, Set[str]]:
        d = self.docs[doc_id]
        models = {m for m in (d.get("model_ids") or []) + (d.get("run_ids_mentioned") or []) if m in self.runs}
        fams = {model_family(self.runs[m].get("model", "")) for m in models} | {model_family(n) for n in d.get("model_names") or []}
        data = {norm_dataset(x) for x in d.get("datasets") or []} | {norm_dataset(self.runs[m].get("dataset", "")) for m in models}
        people = set(d.get("people") or []) | ({d["uploaded_by"]} if d.get("uploaded_by") not in (None, "", "unknown") else set())
        return {"models": models, "families": {f for f in fams if f}, "datasets": {x for x in data if x}, "people": people}

    def related_docs(self, doc_id: str) -> List[Dict[str, Any]]:
        """Other documents worth reading with this one, strongest connection first, with the reason."""
        if doc_id not in self.docs:
            return []
        mine = self._doc_keys(doc_id)
        out = []
        for other in self.docs:
            if other == doc_id:
                continue
            theirs = self._doc_keys(other)
            reasons, score = [], 0.0
            same_models = mine["models"] & theirs["models"]
            if same_models:
                reasons.append("both describe " + ", ".join(sorted(same_models)))
                score += 3 * len(same_models)
            fams, data = mine["families"] & theirs["families"], mine["datasets"] & theirs["datasets"]
            if fams and data:
                reasons.append(f"same model family ({', '.join(sorted(fams))}) on {', '.join(sorted(data))}")
                score += 2
            elif data:
                reasons.append("same dataset: " + ", ".join(sorted(data)))
                score += 1
            elif fams:
                reasons.append("same model family: " + ", ".join(sorted(fams)))
                score += 0.5
            people = mine["people"] & theirs["people"]
            if people and score:
                reasons.append("same people: " + ", ".join(sorted(people)))
                score += 0.25
            if score:
                d = self.docs[other]
                out.append({"doc_id": other, "title": d.get("title"), "kind": d.get("kind"), "score": score,
                            "reason": "; ".join(reasons)})
        out.sort(key=lambda x: -x["score"])
        return out

    def related_models(self, run_id: str, limit: int = 6) -> List[Dict[str, Any]]:
        if run_id not in self.runs:
            return []
        me = self.runs[run_id]
        out = []
        for r in self.runs.values():
            if r["run_id"] == run_id:
                continue
            s = similarity(me, r)
            if s >= 0.7:
                out.append({"run_id": r["run_id"], "label": _label_model(r), "status": r.get("status"),
                            "author": r.get("author"), "similarity": round(s, 2)})
        out.sort(key=lambda x: -x["similarity"])
        return out[:limit]


    def whole(self, include_failed: bool = True) -> Dict[str, Any]:
        """Every node and edge, for the organization map."""
        keep = {nid for nid, n in self.nodes.items()
                if include_failed or n["kind"] != "model" or n.get("status") not in ("failed", "unstable")}
        edges = [{"from": a, "to": b, "label": l} for a, b, l in self.edges if a in keep and b in keep]
        degree: Dict[str, int] = {}
        for e in edges:
            degree[e["from"]] = degree.get(e["from"], 0) + 1
            degree[e["to"]] = degree.get(e["to"], 0) + 1
        nodes = [{**self.nodes[n], "degree": degree.get(n, 0)} for n in keep]
        return {"nodes": nodes, "edges": edges}
