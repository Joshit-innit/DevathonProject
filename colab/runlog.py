"""RunMemory helper for Google Colab, Jupyter and plain Python scripts. Nothing to fill in.

In a notebook (once):
    import runlog
    runlog.setup("https://YOUR-SERVER-URL", author="Priya")

Then put this line at the top of any training cell:
    %%runlog

That is all. For every run it captures, automatically:
  * the cell's code (or your script file), so the next attempt can be compared with this one
  * the settings: read from the code AND from the live optimizer, model and data loader
  * everything printed, the loss/accuracy lines, and any crash (NaN, out of memory, shape errors...)
  * the GPU and its peak memory
Before the cell runs it warns you if your team has failed with this setup before.
After a failed run, just fix it and run again: RunMemory compares the two attempts and records
what fixed it. Nobody types a lesson.

Other ways to use it:
    with runlog.track():            # wrap any block instead of using %%runlog
        train()
    %%runlog model=resnet18 experiment=baseline-v2     # optional overrides on the magic line
    runlog.log(epoch=1, loss=0.9, val_acc=0.71)       # optional: exact metrics instead of parsing prints
    runlog.lesson("run-abc123", "lr 3e-4 plus clipping")  # optional: write a lesson yourself

Only needs `requests`, which Colab already has.
"""
from __future__ import annotations

import io
import json
import os
import subprocess
import sys
import time
import traceback
from contextlib import contextmanager
from typing import Any, Dict, List, Optional

import re

import requests

# Secrets never leave the notebook: keys and tokens are masked before anything is sent (the server masks again).
_SECRET_PATTERNS = [
    re.compile(r"\bsk-ant-[A-Za-z0-9_\-]{10,}"), re.compile(r"\bsk-(?:proj-)?[A-Za-z0-9_\-]{20,}"),
    re.compile(r"\bhsk_[A-Za-z0-9_\-]{10,}"), re.compile(r"\bgsk_[A-Za-z0-9]{10,}"), re.compile(r"\bhf_[A-Za-z0-9]{20,}"),
    re.compile(r"\bgh[pousr]_[A-Za-z0-9]{20,}"), re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b"),
    re.compile(r"\bxox[abprs]-[A-Za-z0-9-]{10,}"), re.compile(r"\bAIza[0-9A-Za-z_\-]{30,}"),
]
_ASSIGN = re.compile(r"(?i)\b([\w.]*(?:api[_-]?key|apikey|secret|token|passwd|password|access[_-]?key)s?[\w.]*\s*(?:=|:)\s*['\"])([^'\"\s]{8,})(['\"])")


def _mask(text: str) -> str:
    for p in _SECRET_PATTERNS:
        text = p.sub("[REDACTED]", text)
    return _ASSIGN.sub(lambda m: m.group(1) + "[REDACTED]" + m.group(3), text)


_STATE: Dict[str, Any] = {"server": None, "author": None, "experiment": None, "preflight": True,
                          "tracker": None, "timeout": 30}


# --------------------------------------------------------------------------------------- setup
def setup(server: str, author: str, experiment: Optional[str] = None, preflight: bool = True,
          token: Optional[str] = None, visibility: Optional[str] = None) -> None:
    """Call once per notebook. Registers the %%runlog cell magic when running inside IPython/Colab.
    token: your RunMemory API token, only needed when the server has logins on (Colab secret: userdata.get(...)).
    visibility: 'org' (default), 'team' or 'private' for the runs logged from this notebook."""
    _STATE.update(server=server.rstrip("/"), author=author, experiment=experiment, preflight=preflight,
                  token=token or os.environ.get("RUNMEMORY_TOKEN", ""), visibility=visibility)
    ip = _ipython()
    if ip is not None:
        ip.register_magic_function(_runlog_magic, magic_kind="cell", magic_name="runlog")
        print(f"[RunMemory] ready for {author}. Put %%runlog at the top of a training cell.")
    else:
        print(f"[RunMemory] ready for {author}. Wrap training in: with runlog.track(): ...")
    try:
        s = requests.get(_STATE["server"] + "/api/status", timeout=10, headers=_headers()).json()
        print(f"[RunMemory] connected: {s.get('runs', '?')} team runs in memory ({s.get('memory_label', '')}).")
    except Exception as exc:
        print(f"[RunMemory] warning: cannot reach {server} ({exc}). Runs will be printed so you can paste them.")


def _ipython():
    try:
        from IPython import get_ipython  # type: ignore
        return get_ipython()
    except Exception:
        return None


def _parse_line(line: str) -> Dict[str, Any]:
    """`%%runlog model=resnet18 lr=3e-4 experiment=v2 notes="..."` -> dict."""
    opts: Dict[str, Any] = {}
    import shlex
    try:
        parts = shlex.split(line or "")
    except ValueError:
        parts = (line or "").split()
    for p in parts:
        if "=" not in p:
            continue
        k, v = p.split("=", 1)
        k = {"lr": "learning_rate", "bs": "batch_size"}.get(k, k)
        for cast in (int, float):
            try:
                v = cast(v)
                break
            except ValueError:
                continue
        opts[k] = v
    return opts


def _runlog_magic(line: str, cell: str) -> None:
    ip = _ipython()
    opts = _parse_line(line)
    experiment = opts.pop("experiment", None)
    notes = opts.pop("notes", "")
    src = ip.transform_cell(cell)
    _STATE["cells"] = _STATE.get("cells", 0) + 1
    fname = f"<runlog cell {_STATE['cells']}>"
    import linecache
    linecache.cache[fname] = (len(src), None, src.splitlines(True), fname)  # real source lines in tracebacks
    with track(code=cell, experiment=experiment, notes=notes, **opts):
        exec(compile(src, fname, "exec"), ip.user_ns)


# --------------------------------------------------------------------------------------- capture
class _Tee(io.TextIOBase):
    def __init__(self, real: Any, buf: List[str]) -> None:
        self.real, self.buf = real, buf

    def write(self, s: str) -> int:
        self.buf.append(s)
        return self.real.write(s)

    def flush(self) -> None:
        self.real.flush()

    def isatty(self) -> bool:  # keeps tqdm progress bars happy
        return getattr(self.real, "isatty", lambda: False)()


class Tracker:
    def __init__(self) -> None:
        self.history: List[Dict[str, Any]] = []

    def log(self, **metrics: Any) -> None:
        self.history.append(metrics)
        e = metrics.get("epoch", len(self.history))
        parts = [f"{k}: {float(v):.4f}" if _is_number(v) else f"{k}: {v}" for k, v in metrics.items() if k != "epoch"]
        print(f"Epoch {e} - " + " - ".join(parts))


def log(**metrics: Any) -> None:
    """Record one epoch's metrics exactly (optional; printed loss lines are read anyway)."""
    t = _STATE.get("tracker")
    if t is not None:
        t.log(**metrics)
    else:
        print(" - ".join(f"{k}: {v}" for k, v in metrics.items()))


def _is_number(v: Any) -> bool:
    try:
        float(v)
        return not isinstance(v, bool)
    except (TypeError, ValueError):
        return False


def _current_code() -> str:
    ip = _ipython()
    if ip is not None:
        hist = ip.user_ns.get("In") or []
        if hist:
            return str(hist[-1])
    main = sys.modules.get("__main__")
    path = getattr(main, "__file__", None)
    if path and os.path.exists(path):
        try:
            return open(path, encoding="utf-8", errors="replace").read()
        except OSError:
            return ""
    return ""


def _git_info() -> Dict[str, str]:
    try:
        commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, timeout=3)
        if commit.returncode == 0:
            return {"commit": commit.stdout.strip()}
    except Exception:
        pass
    return {}


def _namespace() -> Dict[str, Any]:
    ip = _ipython()
    if ip is not None:
        return ip.user_ns
    main = sys.modules.get("__main__")
    return vars(main) if main else {}


def _introspect() -> Dict[str, Any]:
    """Look at live objects for the real settings. Never raises."""
    out: Dict[str, Any] = {}
    try:
        ns = dict(_namespace())
    except Exception:
        return out
    try:
        import torch  # type: ignore
    except Exception:
        torch = None  # type: ignore
    best_params = -1
    for name, v in ns.items():
        if name.startswith("_"):
            continue
        try:
            if torch is not None:
                if isinstance(v, torch.optim.Optimizer) and "optimizer" not in out:
                    pg = v.param_groups[0]
                    out["optimizer"] = type(v).__name__
                    lr = pg.get("initial_lr", pg.get("lr"))
                    if _is_number(lr):
                        out["learning_rate"] = float(lr)
                    if _is_number(pg.get("weight_decay")):
                        out["weight_decay"] = float(pg["weight_decay"])
                elif isinstance(v, torch.nn.Module):
                    n = sum(p.numel() for p in v.parameters())
                    if n > best_params:
                        best_params = n
                        out["model_class"] = type(v).__name__
                        out["model_params"] = int(n)
                elif isinstance(v, torch.utils.data.DataLoader):
                    if "batch_size" not in out or "train" in name.lower():
                        if v.batch_size:
                            out["batch_size"] = int(v.batch_size)
                        try:
                            out["dataset_size"] = int(len(v.dataset))
                        except Exception:
                            pass
                        ds = v.dataset
                        for _ in range(5):
                            if hasattr(ds, "dataset"):
                                ds = ds.dataset
                        out["dataset_class"] = type(ds).__name__
                elif type(v).__name__ == "GradScaler":
                    out["mixed_precision"] = True
            # Keras / TensorFlow model
            if "model_class" not in out and hasattr(v, "fit") and hasattr(v, "optimizer") and hasattr(v, "layers"):
                out["model_class"] = getattr(v, "name", type(v).__name__)
                opt = getattr(v, "optimizer", None)
                if opt is not None:
                    out["optimizer"] = type(opt).__name__
                    lr = getattr(opt, "learning_rate", None)
                    try:
                        out["learning_rate"] = float(lr.numpy() if hasattr(lr, "numpy") else lr)
                    except Exception:
                        pass
        except Exception:
            continue
    try:
        if torch is not None and torch.cuda.is_available():
            out["gpu"] = torch.cuda.get_device_name(0)
            out["peak_gpu_mem_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
        elif torch is not None:
            out["gpu"] = "CPU"
    except Exception:
        pass
    return out


def _json_safe(obj: Any) -> Any:
    """NaN/inf are not valid JSON: send them as strings the server understands."""
    if isinstance(obj, dict):
        return {k: _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if _is_number(obj) and not isinstance(obj, (str, int)):
        f = float(obj)
        if f != f:
            return "nan"
        if f in (float("inf"), float("-inf")):
            return "inf" if f > 0 else "-inf"
        return f
    return obj


def _headers() -> Dict[str, str]:
    return {"Authorization": f"Bearer {_STATE['token']}"} if _STATE.get("token") else {}


def _post(path: str, body: Dict[str, Any], timeout: Optional[int] = None) -> Dict[str, Any]:
    r = requests.post(_STATE["server"] + path, data=json.dumps(_json_safe(body), allow_nan=False),
                      headers={"Content-Type": "application/json", **_headers()}, timeout=timeout or _STATE["timeout"])
    r.raise_for_status()
    return r.json()


# --------------------------------------------------------------------------------------- main API
def preflight(code: Optional[str] = None, **config: Any) -> Optional[Dict[str, Any]]:
    """Warn before training, using only the code (or explicit settings)."""
    if not _STATE["server"]:
        return None
    try:
        res = _post("/api/preflight/auto", {"code": _mask(code if code is not None else _current_code()),
                                            "config": config, "quick": True}, timeout=15)
    except Exception as exc:
        print(f"[RunMemory] pre-flight skipped ({exc}).")
        return None
    det = res.get("detected", {})
    seen = ", ".join(f"{k}={v}" for k, v in det.items() if k != "techniques" and v not in (None, ""))
    if res.get("verdict") == "already_trained" and res.get("exact"):
        m = res["exact"][0]
        metric = m.get("metric") or {}
        val = metric.get("value")
        shown = f"{val * 100:.1f}% {metric.get('name')}" if isinstance(val, float) and val <= 1 else f"{val} {metric.get('name', '')}"
        print(f"[RunMemory] ★ ALREADY TRAINED: {m['name']} ({m['run_id']}) by {m['author']} on {m['date']}"
              + (f", {shown}" if metric else "") + ".")
        if m.get("checkpoint"):
            print(f"   Saved at: {m['checkpoint']}")
        for d in m.get("documents", [])[:2]:
            print(f"   Documented in: {d['title']}")
        sv = res.get("savings") or {}
        if sv:
            print(f"   Reusing it saves about {sv['gpu_hours']} GPU-hours (≈ ₹{sv['inr']:.0f}). Training anyway...")
    elif res.get("verdict") == "similar_exists" and res.get("similar_models"):
        m = res["similar_models"][0]
        diffs = ", ".join(f"{d['label']} {d['theirs']}" for d in m.get("differences", [])[:3])
        print(f"[RunMemory] Close match exists: {m['name']} ({m['run_id']}, by {m['author']}) differs in: {diffs}.")
    if res["risk"] in ("high", "medium"):
        print(f"[RunMemory] ⚠ {res['risk'].upper()} RISK for {seen}: "
              f"{res['failed_count']} of {res['similar_count']} similar team runs had problems.")
        for w in res["warnings"][:3]:
            print(f"   • {w['count']}x {w['label']}" + (f" → fix that worked: {w['fix']}" if w["fix"] else ""))
            for t in w.get("did_not_work", [])[:1]:
                print(f"     (did not help: {t})")
    elif res["risk"] == "low":
        print(f"[RunMemory] ✓ {res['similar_count']} similar team runs worked with this setup.")
    else:
        print(f"[RunMemory] new territory: no similar runs in team memory yet ({seen or 'setup not detected'}).")
    return res


@contextmanager
def track(code: Optional[str] = None, experiment: Optional[str] = None, notes: str = "",
          server: Optional[str] = None, author: Optional[str] = None, **config: Any):
    """Capture a training run. Works as `with runlog.track():` or via the %%runlog cell magic."""
    if server or author:
        _STATE.update(server=(server or _STATE["server"]).rstrip("/"), author=author or _STATE["author"])
    if not _STATE["server"] or not _STATE["author"]:
        raise RuntimeError('Call runlog.setup("https://SERVER", author="Your name") first.')
    code = code if code is not None else _current_code()
    if _STATE["preflight"]:
        preflight(code, **config)

    tracker = Tracker()
    _STATE["tracker"] = tracker
    buf: List[str] = []
    old_out, old_err = sys.stdout, sys.stderr
    sys.stdout, sys.stderr = _Tee(old_out, buf), _Tee(old_err, buf)
    error: Optional[BaseException] = None
    start = time.time()
    try:
        yield tracker
    except BaseException as exc:  # noqa: BLE001 - recorded, then re-raised
        error = exc
        buf.append("\nTraceback (most recent call last):\n"
                   + "".join(traceback.format_exception(type(exc), exc, exc.__traceback__)))
    finally:
        sys.stdout, sys.stderr = old_out, old_err
        _STATE["tracker"] = None
        runtime = _introspect()
        runtime["duration_s"] = round(time.time() - start, 1)
        runtime.update(_git_info())
        _send(code, "".join(buf), tracker, runtime, config, experiment or _STATE["experiment"], notes)
    if error is not None:
        raise error


def _send(code: str, text: str, tracker: Tracker, runtime: Dict[str, Any], config: Dict[str, Any],
          experiment: Optional[str], notes: str) -> None:
    body = {"author": _STATE["author"], "experiment": experiment, "config": config, "runtime": runtime,
            "code": _mask(code[-20000:]), "log_text": _mask(text[-8000:]), "history": tracker.history or None, "notes": notes,
            "visibility": _STATE.get("visibility")}
    try:
        res = _post("/api/runs/auto", body)
    except Exception as exc:
        print(f"\n[RunMemory] could not save this run ({exc}).")
        print("[RunMemory] Paste the output below into the web app's 'Log a run' tab:\n")
        print(text[-3000:])
        return
    run = res["run"]
    if run["status"] == "success":
        print(f"\n[RunMemory] ✓ saved {run['run_id']} (worked).")
    else:
        print(f"\n[RunMemory] ✗ saved {run['run_id']}: {run['failure_type']} - {run['symptom']}")
    for l in res.get("auto_lessons", []):
        if "fix" in l:
            print(f"[RunMemory] Learned: {l['run_id']} ({l['failure']}) was fixed by: {l['fix']}")
            if l.get("root_cause"):
                print(f"            {l['root_cause']}. Saved to team memory.")
        elif "tried" in l:
            print(f"[RunMemory] Noted: {l['tried']}")
    if res.get("memory_error"):
        print(f"[RunMemory] memory service said: {res['memory_error']} (the run is safe in the ledger)")
    if run["status"] != "success" and not res.get("auto_lessons"):
        print("[RunMemory] Fix it and run the cell again. RunMemory will compare the two runs and record "
              "what fixed it for your team.")


def lesson(run_id: str, fix: str, root_cause: str = "") -> None:
    """Optional: write or correct a lesson yourself."""
    _post(f"/api/runs/{run_id}/lesson", {"fix": fix, "root_cause": root_cause})
    print(f"[RunMemory] lesson saved on {run_id}.")


def load_ipython_extension(ip: Any) -> None:  # allows `%load_ext runlog`
    ip.register_magic_function(_runlog_magic, magic_kind="cell", magic_name="runlog")
