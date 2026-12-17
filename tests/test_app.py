import os
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


@pytest.fixture(autouse=True)
def isolated(monkeypatch):
    tmp = tempfile.mkdtemp()
    monkeypatch.setenv("DB_PATH", os.path.join(tmp, "t.db"))
    for k in ("HINDSIGHT_API_KEY", "GROQ_API_KEY", "ANTHROPIC_API_KEY", "LLM_PROVIDER"):
        monkeypatch.delenv(k, raising=False)
    from app import memory
    memory.reset_backend()
    yield
    memory.reset_backend()


@pytest.fixture
def client():
    from fastapi.testclient import TestClient
    from app.main import app
    return TestClient(app)


# ---------- log parser ----------
def test_parser_detects_nan_and_settings():
    from app.logparser import parse_log
    log = ("model=resnet18 dataset=cifar-100 optimizer=Adam learning_rate=0.003 batch_size=128 epochs=30\n"
           "Epoch 1/30 - loss: 4.30 - acc: 0.05 - val_loss: 4.2 - val_acc: 0.06\n"
           "Epoch 5/30 - loss: nan - acc: 0.01 - val_loss: nan - val_acc: 0.01")
    p = parse_log(log)
    assert p["failure_type"] == "diverged_nan" and p["status"] == "failed"
    assert p["fields"]["learning_rate"] == 0.003 and p["fields"]["batch_size"] == 128
    assert p["fields"]["dataset"] == "cifar-100" and p["fields"]["optimizer"] == "Adam"
    assert "epoch 5" in p["symptom"]


def test_parser_detects_oom_label_and_overfit():
    from app.logparser import parse_log
    assert parse_log("torch.cuda.OutOfMemoryError: CUDA out of memory. Tried to allocate 2 GiB")["failure_type"] == "oom"
    assert parse_log("IndexError: Target 57 is out of bounds.")["failure_type"] == "label_mismatch"
    rows = [(0.5, 0.7, 0.50, 0.8), (0.4, 0.8, 0.40, 0.8), (0.3, 0.85, 0.37, 0.8),
            (0.2, 0.9, 0.45, 0.79), (0.1, 0.95, 0.60, 0.78), (0.05, 0.98, 0.80, 0.77)]
    log = "\n".join(f"Epoch {i}/20 - loss: {a} - acc: {b} - val_loss: {c} - val_acc: {d}"
                    for i, (a, b, c, d) in enumerate(rows, 1))
    assert parse_log(log)["failure_type"] == "overfitting"


def test_parser_clean_run_is_success():
    from app.logparser import parse_log
    log = "\n".join(f"Epoch {i}/5 - loss: {2 - 0.3 * i:.2f} - val_loss: {2.1 - 0.3 * i:.2f} - val_acc: {0.2 + 0.1 * i}" for i in range(1, 6))
    assert parse_log(log)["status"] == "success"


def test_parser_handles_empty_and_garbage():
    from app.logparser import parse_log
    assert parse_log("")["status"] == "success"
    assert parse_log("hello world\n\n")["fields"] == {}


# ---------- similarity ----------
def test_similarity_and_risk():
    from app import ledger
    from app.similarity import analyze
    from seed.seed_data import generate_runs
    for r in generate_runs():
        ledger.add_run(r)
    a = analyze({"model": "resnet18", "dataset": "cifar-100", "optimizer": "Adam", "learning_rate": 0.003,
                 "batch_size": 128}, ledger.list_runs())
    assert a["risk"] == "high"
    top = a["warnings"][0]
    assert top["failure_type"] == "diverged_nan" and top["count"] >= 3 and "clipping" in top["fix"]
    unknown = analyze({"model": "unet", "dataset": "kitti"}, ledger.list_runs())
    assert unknown["risk"] == "unknown" and unknown["warnings"] == []


def test_low_risk_when_similar_runs_succeeded():
    from app import ledger
    from app.similarity import analyze
    from seed.seed_data import generate_runs
    for r in generate_runs():
        ledger.add_run(r)
    a = analyze({"model": "efficientnet-b0", "dataset": "cifar-10", "optimizer": "AdamW", "learning_rate": 0.001,
                 "batch_size": 128}, ledger.list_runs())
    assert a["risk"] in ("low", "unknown")


# ---------- API ----------
def test_status_uses_local_backend_without_key(client):
    s = client.get("/api/status").json()
    assert s["memory_backend"] == "local" and s["llm"] == "none"


def test_seed_preflight_and_stats(client):
    assert client.post("/api/seed", json={"reset": True}).json()["loaded"] >= 35
    r = client.post("/api/preflight", json={"model": "vit-b16", "dataset": "cifar-10", "optimizer": "AdamW",
                                           "learning_rate": 0.0003, "batch_size": 256, "gpu": "T4"}).json()
    assert r["risk"] == "high" and r["warnings"][0]["failure_type"] == "oom"
    assert "gradient accumulation" in r["warnings"][0]["fix"]
    assert r["without_memory"] and r["memory_backend"] == "local"
    stats = client.get("/api/stats").json()
    assert stats["preflights"] == 1 and stats["mistakes_caught"] == 1
    curve = client.get("/api/learning-curve").json()["points"]
    assert curve[0]["runs_in_memory"] == 0 and curve[-1]["failures_matched"] > curve[0]["failures_matched"]


def test_log_run_then_lesson_changes_next_preflight(client):
    plan = {"model": "unet", "dataset": "kitti", "optimizer": "Adam", "learning_rate": 0.0001, "batch_size": 8}
    assert client.post("/api/preflight", json=plan).json()["risk"] == "unknown"
    saved = client.post("/api/runs", json={**plan, "author": "Meera", "status": "failed", "failure_type": "oom",
                                          "symptom": "CUDA out of memory"}).json()
    rid = saved["run"]["run_id"]
    second = client.post("/api/preflight", json=plan).json()
    assert second["risk"] == "high" and second["warnings"][0]["fix"] == ""
    client.post(f"/api/runs/{rid}/lesson", json={"fix": "crop images to 256x256", "root_cause": "full-res inputs"})
    third = client.post("/api/preflight", json=plan).json()
    assert third["warnings"][0]["fix"] == "crop images to 256x256"


def test_auto_endpoint_for_colab_helper(client):
    log = "Traceback (most recent call last):\ntorch.cuda.OutOfMemoryError: CUDA out of memory. Tried to allocate 2 GiB"
    r = client.post("/api/runs/auto", json={"author": "Priya", "config": {"model": "resnet18", "dataset": "cifar-10",
                                                                         "batch_size": 8192, "learning_rate": None},
                                            "log_text": log}).json()
    assert r["run"]["failure_type"] == "oom" and r["needs_lesson"] is True and r["run"]["batch_size"] == 8192
    assert r["suggested_fixes"]


def test_auto_endpoint_with_history_detects_nan(client):
    hist = [{"epoch": 1, "loss": 2.0}, {"epoch": 2, "loss": float("nan")}]
    import json
    body = json.loads(json.dumps({"author": "A", "config": {"model": "cnn"}, "log_text": "", "history": [
        {"epoch": 1, "loss": 2.0}, {"epoch": 2, "loss": "nan"}]}))
    r = client.post("/api/runs/auto", json=body).json()
    assert r["run"]["failure_type"] == "diverged_nan"


def test_parse_log_endpoint_and_fixes(client):
    p = client.post("/api/parse-log", json={"log_text": "lr=0.01 batch_size=64\nCUDA out of memory"}).json()
    assert p["failure_type"] == "oom" and p["fields"]["batch_size"] == 64
    assert "oom" in client.get("/api/fixes").json()


def test_lesson_404_and_ui_served(client):
    assert client.post("/api/runs/nope/lesson", json={"fix": "x"}).status_code == 404
    assert "RunMemory" in client.get("/").text
    assert "def setup(" in client.get("/runlog.py").text
    assert client.get("/static/app.js").status_code == 200


def test_ask_local_fallback(client):
    client.post("/api/seed", json={"reset": True})
    r = client.post("/api/ask", json={"question": "out of memory T4 vit"}).json()
    assert r["memory_backend"] == "local" and r["answer"]


# ---------- Hindsight adapter against a fake client ----------
class FakeHindsight:
    def __init__(self):
        self.calls = []

    def create_bank(self, **kw):
        self.calls.append(("create_bank", kw))

    def retain(self, **kw):
        self.calls.append(("retain", kw))

    def recall(self, **kw):
        self.calls.append(("recall", kw))
        return SimpleNamespace(results=[SimpleNamespace(text="run-001 diverged", type="experience",
                                                        metadata={"run_id": "run-001"}, document_id="run-001")])

    def reflect(self, **kw):
        self.calls.append(("reflect", kw))
        return SimpleNamespace(text="Lower the learning rate and clip gradients.")


def test_hindsight_adapter_calls_documented_api(monkeypatch):
    from app import ledger, memory, preflight
    from seed.seed_data import generate_runs
    fake = FakeHindsight()
    monkeypatch.setattr(memory, "_backend", memory.HindsightMemory(client=fake))
    run = ledger.add_run(generate_runs()[0])
    memory.get_memory().retain_run(run)
    name, kw = next(c for c in fake.calls if c[0] == "retain")
    assert kw["bank_id"] == "runmemory-team" and kw["document_id"] == run["run_id"]
    assert "Fix that worked" in kw["content"] and kw["metadata"]["failure_type"] == "diverged_nan"
    assert all(isinstance(v, str) for v in kw["metadata"].values())  # Hindsight needs string metadata
    assert kw["retain_async"] is False and kw["timestamp"].year == 2026
    for r in generate_runs():
        ledger.add_run(r)
    out = preflight.run_preflight({"model": "resnet18", "dataset": "cifar-100", "optimizer": "Adam",
                                   "learning_rate": 0.003, "batch_size": 128})
    assert out["memory_backend"] == "hindsight" and out["reflect"].startswith("Lower")
    assert out["memories_used"][0]["run_id"] == "run-001"
    kinds = [c[0] for c in fake.calls]
    assert kinds.count("create_bank") == 1 and "recall" in kinds and "reflect" in kinds


def test_memory_outage_does_not_lose_run_or_break_preflight(monkeypatch, client):
    from app import memory

    class Broken(FakeHindsight):
        def retain(self, **kw): raise RuntimeError("503 from hindsight")
        def recall(self, **kw): raise RuntimeError("503 from hindsight")
        def reflect(self, **kw): raise RuntimeError("503 from hindsight")

    monkeypatch.setattr(memory, "_backend", memory.HindsightMemory(client=Broken()))
    saved = client.post("/api/runs", json={"model": "cnn", "dataset": "mnist", "status": "success"}).json()
    assert saved["memory_error"] and saved["run"]["run_id"]
    assert client.get("/api/runs").json()[0]["run_id"] == saved["run"]["run_id"]
    pf = client.post("/api/preflight", json={"model": "cnn", "dataset": "mnist"}).json()
    assert pf["memory_error"] and pf["structured_advice"]


def test_claude_request_shape(monkeypatch):
    from app import llm
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test")
    monkeypatch.setenv("GROQ_API_KEY", "gsk-test")
    seen = {}

    class Resp:
        status_code = 200
        text = ""
        def json(self):
            return {"content": [{"type": "text", "text": "Tune the learning rate."}]}

    def fake_post(url, json=None, headers=None, timeout=None):
        seen.update(url=url, body=json, headers=headers)
        return Resp()
    monkeypatch.setattr(llm.httpx, "post", fake_post)
    assert llm.provider() == "anthropic" and "Claude" in llm.label()
    out = llm.chat([{"role": "system", "content": "be brief"}, {"role": "user", "content": "hi"}])
    assert out == "Tune the learning rate."
    assert seen["url"].endswith("/v1/messages") and seen["headers"]["x-api-key"] == "sk-ant-test"
    assert seen["body"]["system"] == "be brief" and seen["body"]["messages"] == [{"role": "user", "content": "hi"}]
    assert seen["body"]["max_tokens"] > 0 and seen["body"]["model"].startswith("claude")


def test_llm_error_is_reported_not_raised(monkeypatch):
    from app import llm
    monkeypatch.setenv("ANTHROPIC_API_KEY", "bad")

    class Resp:
        status_code = 401
        text = "invalid x-api-key"
    monkeypatch.setattr(llm.httpx, "post", lambda *a, **k: Resp())
    assert llm.chat([{"role": "user", "content": "hi"}]) is None
    assert "401" in llm.last_error


# ---------- automatic understanding: code parsing ----------
def test_code_parser_reads_setup_and_techniques():
    from app.codeparse import parse_code
    code = """
LR = 3e-4
BATCH = 128
train = torchvision.datasets.CIFAR100("data", transform=T.Compose([T.ToTensor(), T.Normalize(m, s)]))
dl = DataLoader(train, batch_size=BATCH)
model = torchvision.models.resnet18(num_classes=100)
opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.05)
scaler = torch.cuda.amp.GradScaler()
# torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)   <- commented out: must not count
for epoch in range(1, 31):
    pass
"""
    p = parse_code(code)
    f = p["fields"]
    assert f == {**f, "optimizer": "AdamW", "learning_rate": 3e-4, "batch_size": 128, "epochs": 30,
                 "model": "resnet18", "dataset": "cifar-100", "num_classes": 100}
    assert set(p["techniques"]) == {"input normalization", "weight decay", "mixed precision"}


def test_code_parser_huggingface_and_zero_weight_decay():
    from app.codeparse import parse_code
    p = parse_code("m = AutoModel.from_pretrained('distilbert-base-uncased')\nds = load_dataset('glue', 'sst2')\n"
                   "a = TrainingArguments(learning_rate=5e-5, per_device_train_batch_size=32, num_train_epochs=3, "
                   "weight_decay=0.0, fp16=True)")
    assert p["fields"]["model"] == "distilbert" and p["fields"]["dataset"] == "sst-2"
    assert p["fields"]["batch_size"] == 32 and p["fields"]["epochs"] == 3
    assert "weight decay" not in p["techniques"] and "mixed precision" in p["techniques"]


# ---------- automatic understanding: lessons from consecutive runs ----------
CODE_V1 = """LR = 3e-3
model = torchvision.models.resnet18(num_classes=100)
train = torchvision.datasets.CIFAR100("data")
opt = torch.optim.Adam(model.parameters(), lr=LR)
for epoch in range(30):
    loss.backward(); opt.step()"""
NAN = "Epoch 1/30 - loss: 4.3\nEpoch 2/30 - loss: 4.1\nEpoch 3/30 - loss: nan"
OK = "\n".join(f"Epoch {i}/30 - loss: {4 - 0.5 * i:.2f} - val_loss: {4.1 - 0.5 * i:.2f} - val_acc: {0.1 * i:.2f}" for i in range(1, 6))


def _auto(client, author, code, log, **extra):
    return client.post("/api/runs/auto", json={"author": author, "code": code, "log_text": log, **extra}).json()


def test_fix_is_learned_from_the_next_successful_run(client):
    r1 = _auto(client, "Priya", CODE_V1, NAN)
    assert r1["run"]["failure_type"] == "diverged_nan" and r1["auto_lessons"] == []
    assert r1["detected"]["model"] == "resnet18" and r1["detected"]["learning_rate"] == 0.003
    fixed = CODE_V1.replace("LR = 3e-3", "LR = 3e-4").replace(
        "loss.backward(); opt.step()", "loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()")
    r2 = _auto(client, "Priya", fixed, OK)
    assert r2["run"]["status"] == "success" and r2["run"]["follows"] == r1["run"]["run_id"]
    lesson = r2["auto_lessons"][0]
    assert lesson["run_id"] == r1["run"]["run_id"]
    assert "learning rate 0.003 → 0.0003" in lesson["fix"] and "gradient clipping" in lesson["fix"]
    assert "learning rate was too high" in lesson["root_cause"] and lesson["confidence"] == "medium"
    first = [r for r in client.get("/api/runs").json() if r["run_id"] == r1["run"]["run_id"]][0]
    assert first["fix_source"] == "auto" and first["fixed_by"] == r2["run"]["run_id"]
    assert "+" in first["fix_diff"] and "clip_grad_norm_" in first["fix_diff"]
    # the next teammate's pre-flight now carries the learned fix
    pf = client.post("/api/preflight/auto", json={"code": CODE_V1}).json()
    assert pf["risk"] == "high" and pf["warnings"][0]["fix_auto"] is True


def test_failed_attempts_are_remembered_and_decisive_change_named(client):
    r1 = _auto(client, "Arjun", CODE_V1, NAN)
    r2 = _auto(client, "Arjun", CODE_V1.replace("3e-3", "1e-3"), NAN)
    assert "still training diverged" in r2["auto_lessons"][0]["tried"]
    _auto(client, "Arjun", CODE_V1.replace("3e-3", "1e-3").replace("opt.step()", "clip_grad_norm_(p, 1.0); opt.step()"), OK)
    runs = {r["run_id"]: r for r in client.get("/api/runs").json()}
    first = runs[r1["run"]["run_id"]]
    assert "the change that made it work: added gradient clipping" in first["fix"]
    assert first["fix_confidence"] == "high" and len(first["tried"]) == 1
    assert runs[r2["run"]["run_id"]]["fix"] == "added gradient clipping"


def test_typos_and_other_people_do_not_count(client):
    r1 = _auto(client, "Meera", CODE_V1, NAN)
    typo = _auto(client, "Meera", CODE_V1 + "\ntrian()", "Traceback (most recent call last):\nNameError: name 'trian' is not defined")
    assert typo["auto_lessons"] == []
    other = _auto(client, "Rohan", CODE_V1.replace("3e-3", "3e-4"), OK)  # a different person's run
    assert other["auto_lessons"] == []
    first = [r for r in client.get("/api/runs").json() if r["run_id"] == r1["run"]["run_id"]][0]
    assert first["fix"] == "" and first["tried"] == []
    pf = client.post("/api/preflight", json={"model": "resnet18", "dataset": "cifar-100"}).json()
    assert all(w["failure_type"] != "other" for w in pf["warnings"])  # typo is not a team warning


def test_human_lesson_is_never_overwritten_and_confirm_works(client):
    r1 = _auto(client, "Priya", CODE_V1, NAN)
    rid = r1["run"]["run_id"]
    client.post(f"/api/runs/{rid}/lesson", json={"fix": "use warmup", "root_cause": "my own words"})
    _auto(client, "Priya", CODE_V1.replace("3e-3", "3e-4"), OK)
    run = [r for r in client.get("/api/runs").json() if r["run_id"] == rid][0]
    assert run["fix"] == "use warmup" and run["fix_source"] == "human"
    r3 = _auto(client, "Meera", CODE_V1, NAN)
    _auto(client, "Meera", CODE_V1.replace("3e-3", "3e-4"), OK)
    confirmed = client.post(f"/api/runs/{r3['run']['run_id']}/lesson/confirm").json()["run"]
    assert confirmed["fix_source"] == "confirmed" and "0.0003" in confirmed["fix"]
    assert client.post(f"/api/runs/{rid}x/lesson/confirm").status_code == 404


def test_different_crash_is_not_a_fix_but_overfitting_after_nan_is(client):
    r1 = _auto(client, "Priya", CODE_V1, NAN)
    oom = _auto(client, "Priya", CODE_V1.replace("3e-3", "3e-4"), "torch.cuda.OutOfMemoryError: CUDA out of memory")
    assert "then failed differently" in oom["auto_lessons"][0]["tried"]
    over = "\n".join(f"Epoch {i}/30 - loss: {1 - 0.15 * i:.2f} - val_loss: {v} - val_acc: 0.6"
                      for i, v in enumerate([0.9, 0.7, 0.6, 0.75, 0.9, 1.1], 1))
    r3 = _auto(client, "Priya", CODE_V1.replace("3e-3", "3e-4").replace("resnet18(", "resnet18(weights=None, "), over)
    assert r3["run"]["failure_type"] == "overfitting"
    fixed_ids = {l["run_id"] for l in r3["auto_lessons"] if "fix" in l}
    assert r1["run"]["run_id"] in fixed_ids


def test_llm_writes_the_lesson_when_available(monkeypatch, client):
    from app import llm
    monkeypatch.setattr(llm, "available", lambda: True)
    monkeypatch.setattr(llm, "chat", lambda *a, **k: '{"fix": "Lowered Adam lr to 3e-4", "root_cause": "lr 3e-3 too high for ResNet18"}')
    _auto(client, "Priya", CODE_V1, NAN)
    r2 = _auto(client, "Priya", CODE_V1.replace("3e-3", "3e-4"), OK)
    assert r2["auto_lessons"][0]["fix"] == "Lowered Adam lr to 3e-4" and r2["auto_lessons"][0]["source"] == "llm"


def test_colab_magic_end_to_end(monkeypatch, client):
    """Real IPython shell: setup, %%runlog a failing cell, fix it, run again: lesson learned with no typing."""
    pytest.importorskip("IPython")
    import builtins
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "colab"))
    import runlog
    from IPython.core.interactiveshell import InteractiveShell

    def fake_post(url, data=None, json=None, headers=None, timeout=None):
        import json as j
        j.loads(data)  # must be strict JSON (NaN sent as a string)
        r = client.post(url.replace("http://srv", ""), content=data, headers=headers)
        r.raise_for_status = lambda: None
        return r
    monkeypatch.setattr(runlog.requests, "post", fake_post)
    monkeypatch.setattr(runlog.requests, "get", lambda url, timeout=None: client.get(url.replace("http://srv", "")))
    monkeypatch.setattr(builtins, "input", lambda *a: (_ for _ in ()).throw(AssertionError("must not prompt")))
    ip = InteractiveShell.instance()
    runlog.setup("http://srv", author="Priya")
    ip.user_ns["runlog"] = runlog
    ip.run_cell("def train(lr, clip=None):\n    for e in range(1, 5):\n"
                "        loss = float('nan') if (lr > 1e-3 and clip is None and e == 3) else 2.0 / e\n"
                "        runlog.log(epoch=e, loss=loss)\n        if loss != loss: break")
    ip.run_cell("%%runlog model=resnet18 dataset=cifar-100\ntrain(lr=3e-3)")
    ip.run_cell("%%runlog model=resnet18 dataset=cifar-100\ntrain(lr=3e-3, clip=1.0)")
    runs = client.get("/api/runs").json()
    assert [r["status"] for r in runs] == ["success", "failed"]
    assert runs[1]["failure_type"] == "diverged_nan" and runs[1]["fix"] == "added gradient clipping"
    assert runs[1]["fix_source"] == "auto"


# ---------- model memory bank: documents, duplicate check, linking ----------
CARD = """# Fraud detector v1 - model card

Flags suspicious UPI transactions.

- Model name: Fraud detector v1
- Architecture: XGBoost
- Dataset: upi-transactions (internal, 2M rows)
- Learning rate: 0.05
- GPU: CPU
- Training time: 1h 30m
- Checkpoint: s3://acme-ml/fraud/v1/model.json
- Owner: Priya
- Date: 2026-12-01
- PR AUC: 0.71
- Recall: 64%
"""


def test_document_parsing_rules():
    from app.documents import analyze, parse_gpu_hours, parse_metric_value
    a = analyze(CARD, "fraud.md", ["Priya"])
    m = a["models"][0]
    assert a["title"] == "Fraud detector v1 - model card" and a["kind"] == "model card"
    assert m["model"] == "xgboost" and m["dataset"] == "upi-transactions" and m["learning_rate"] == 0.05
    assert m["checkpoint"] == "s3://acme-ml/fraud/v1/model.json" and m["author"] == "Priya"
    assert m["metrics"] == {"pr_auc": 0.71, "recall": 0.64} and m["status"] == "success"
    assert parse_gpu_hours("5h 30m on 2x A100") == 11.0 and parse_gpu_hours("2.4 GPU hours") == 2.4
    assert parse_metric_value("1.31", "val_loss") == 1.31 and parse_metric_value("68.9%", "val_acc") == 0.689


def test_table_report_creates_one_model_per_row():
    from app.documents import analyze
    report = ("# Results\n\n| Model | Dataset | Val accuracy | GPU hours | Checkpoint |\n|---|---|---|---|---|\n"
              "| resnet50 | CIFAR-100 | 78.1% | 9 | s3://x/r50.pt |\n| vit-b16 | CIFAR-100 | 80.3% | 6 | s3://x/vit.pt |\n")
    a = analyze(report, "r.md", [])
    assert [m["model"] for m in a["models"]] == ["resnet50", "vit-b16"]
    assert a["models"][0]["gpu_hours"] == 9 and a["models"][1]["metrics"]["val_acc"] == 0.803


def test_upload_pdf_docx_md_and_link_to_existing_runs(client):
    client.post("/api/seed", json={"reset": True})
    docs = client.get("/api/documents").json()
    assert len(docs) == 7 and {d["kind"] for d in docs} >= {"model card", "experiment report", "notes"}
    titles = {d["title"] for d in docs}
    assert "Customer churn model: v2 and v3 report" in titles and "Q4 vision experiments summary" in titles
    runs = {r["run_id"]: r for r in client.get("/api/runs").json()}
    assert runs["run-028"]["doc_ids"] and runs["run-026"]["doc_ids"]   # PDF and Word documents were linked
    telugu = [r for r in runs.values() if r.get("dataset") == "telugu-reviews"][0]
    assert telugu["source"] == "document" and telugu["checkpoint"].startswith("hf://")
    # upload a new one
    r = client.post("/api/documents", files=[("files", ("fraud.md", CARD.encode(), "text/markdown"))],
                    data={"uploaded_by": "Priya"}).json()["results"][0]
    assert r["created"] and not r["linked"]
    again = client.post("/api/documents", files=[("files", ("fraud.md", CARD.encode(), "text/markdown"))]).json()
    assert again["results"][0]["duplicate"] is True
    bad = client.post("/api/documents", files=[("files", ("x.exe", b"MZ", "application/octet-stream"))]).json()
    assert "unsupported" in bad["results"][0]["error"]
    doc = client.get(f"/api/documents/{r['document']['doc_id']}").json()
    assert doc["models"][0]["cost_inr"] == 8.0  # 1.5 h at the assumed CPU rate
    assert client.get(f"/api/documents/{r['document']['doc_id']}/file").content == CARD.encode()


def test_check_finds_exact_similar_and_new_and_counts_savings(client):
    client.post("/api/seed", json={"reset": True})
    dup = client.post("/api/check", json={"text": "fine-tune distilbert on sst-2 with adamw, lr 5e-5, batch 32, 3 epochs"}).json()
    assert dup["verdict"] == "already_trained" and dup["exact"][0]["run_id"] == "run-017"
    assert dup["exact"][0]["documents"][0]["title"].startswith("Sentiment models")
    assert dup["savings"]["gpu_hours"] == 0.54
    saved = client.post(f"/api/checks/{dup['check_id']}/reuse", json={"run_id": "run-017"}).json()
    assert saved["saved_gpu_hours"] == 0.54
    close = client.post("/api/check", json={"model": "resnet18", "dataset": "cifar-100", "optimizer": "Adam",
                                            "learning_rate": 0.001, "batch_size": 128}).json()
    assert close["verdict"] == "similar_exists"
    assert any(d["field"] == "learning_rate" for c in close["similar_models"] for d in c["differences"])
    telugu = client.post("/api/check", json={"text": "indicbert on telugu-reviews, adamw lr 3e-5, batch 32, 4 epochs"}).json()
    assert telugu["verdict"] == "already_trained"
    new = client.post("/api/check", json={"text": "train a unet on kitti"}).json()
    assert new["verdict"] == "new" and new["exact"] == []
    st = client.get("/api/stats").json()
    assert st["duplicates_caught"] == 2 and st["gpu_hours_saved"] == 0.54 and st["documents"] == 7
    assert {(d["run_id"], d["duplicate_of"]) for d in st["past_duplicates"]} == {("run-035", "run-017"), ("run-038", "run-022")}
    assert client.post("/api/checks/9999/reuse", json={"run_id": "run-017"}).status_code == 404


def test_documentation_graph_and_related_docs(client):
    client.post("/api/seed", json={"reset": True})
    docs = {d["title"]: d["doc_id"] for d in client.get("/api/documents").json()}
    card = client.get(f"/api/documents/{docs['ResNet18 CIFAR-100 baseline — model card']}").json()
    assert [m["run_id"] for m in card["models"]] == ["run-006"]
    assert {m["run_id"] for m in card["mentioned"]} >= {"run-001", "run-009"}
    related = {r["title"]: r["reason"] for r in card["related"]}
    assert "Q4 vision experiments summary" in related and "run-006" in related["Q4 vision experiments summary"]
    labels = {(e["label"]) for e in card["graph"]["edges"]}
    assert {"documents", "mentions", "written by"} <= labels
    model = client.get("/api/runs/run-006").json()
    kinds = {n["kind"] for n in model["graph"]["nodes"]}
    assert kinds == {"model", "doc", "dataset", "person"}
    person = client.get("/api/graph", params={"node": "person:Rohan"}).json()
    assert person["center"]["label"] == "Rohan" and len(person["nodes"]) > 3
    assert client.get("/api/graph", params={"node": "person:Nobody"}).status_code == 404


def test_ask_returns_document_sources(client):
    client.post("/api/seed", json={"reset": True})
    r = client.post("/api/ask", json={"question": "Do we have a sentiment model for Telugu reviews?"}).json()
    assert r["sources"][0]["kind"] == "doc" and "Telugu" in r["sources"][0]["title"]


def test_hindsight_receives_documents(monkeypatch):
    from app import ingest, memory
    fake = FakeHindsight()
    monkeypatch.setattr(memory, "_backend", memory.HindsightMemory(client=fake))
    res = ingest.ingest("fraud.md", CARD.encode(), "Priya")
    docs = [kw for name, kw in fake.calls if name == "retain" and kw["document_id"] == res["document"]["doc_id"]]
    assert docs and "Fraud detector v1" in docs[0]["content"] and docs[0]["metadata"]["kind"] == "model card"
    runs = [kw for name, kw in fake.calls if name == "retain" and kw["document_id"] == res["created"][0]]
    assert runs and "s3://acme-ml/fraud/v1/model.json" in runs[0]["content"]


# ================= round 3: setup check, redaction, imports, learned, agents, auth =================
def test_redaction_removes_secrets_but_keeps_code(client):
    from app.redact import redact
    code = ('openai.api_key = "sk-proj-abcdefghijklmnopqrstuvwx"\nHS = Hindsight(api_key=os.environ["HINDSIGHT_API_KEY"])\n'
            'wandb.login(key="0123456789abcdef0123456789abcdef01234567")\nlr = 3e-4\ndb="postgres://u:hunter22@h/x"')
    out, n = redact(code)
    assert n == 3 and "sk-proj" not in out and "hunter22" not in out and 'os.environ["HINDSIGHT_API_KEY"]' in out and "lr = 3e-4" in out
    r = client.post("/api/runs/auto", json={"author": "A", "code": "token = 'ghp_ABCDEFGHIJKLMNOPQRSTUVWXYZ1234'\nopt = torch.optim.Adam(m.parameters(), lr=1e-3)",
                                            "log_text": "Epoch 1/2 - loss: 1.0\nEpoch 2/2 - loss: 0.5"}).json()
    assert "ghp_" not in r["run"]["code"] and r["run"]["learning_rate"] == 0.001
    doc = client.post("/api/documents/text", json={"title": "Notes", "text": "Model: resnet18\nHF token: hf_abcdefghijklmnopqrstuvwxyz"}).json()
    assert doc["document"]["secrets_removed"] == 1


def test_setup_check_without_keys(client):
    r = client.get("/api/health").json()
    assert r["ok"] is False and any("HINDSIGHT_API_KEY is empty" in s["detail"] for s in r["steps"])


def test_reuse_code_versions_better_model_and_memory_off(client):
    client.post("/api/seed", json={"reset": True})
    r = client.post("/api/check", json={"model": "resnet18", "dataset": "cifar-100", "optimizer": "Adam",
                                        "learning_rate": 0.0003, "batch_size": 128, "epochs": 30}).json()
    m = r["exact"][0]
    assert "torchvision.models.resnet18(num_classes=100)" in m["reuse_code"] and "download_file('acme-ml'" in m["reuse_code"]
    assert m["better"]["run_id"] == "run-034"  # ViT is better on CIFAR-100
    v2 = client.post("/api/check", json={"model": "resnet18", "dataset": "cifar-100", "dataset_version": "v2",
                                         "optimizer": "Adam", "learning_rate": 0.0003, "batch_size": 128}).json()
    assert v2["verdict"] == "already_trained"  # run-006 has no recorded version, so it can't conflict
    off = client.post("/api/check", json={"text": "distilbert on sst-2", "use_memory": False}).json()
    assert off["memory_off"] is True and off["exact"] == [] and off["without_memory"]
    from app.registry import differences
    assert differences({"dataset_version": "v2"}, {"dataset_version": "v1"})[0]["label"] == "data version"


def test_experts_language_and_exact_facts(client):
    client.post("/api/seed", json={"reset": True})
    assert client.get("/api/experts", params={"q": "ViT on T4 memory"}).json()[0]["person"] == "Meera"
    a = client.post("/api/ask", json={"question": "Who knows about telugu sentiment?"}).json()
    assert a["experts"][0]["person"] == "Rohan"
    best = client.post("/api/ask", json={"question": "What is our best CIFAR-100 model?"}).json()
    assert best["answer"].startswith("Best model on cifar-100: ViT-B/16")
    te = client.post("/api/ask", json={"question": "తెలుగు రివ్యూల మోడల్ ఉందా?"}).json()
    assert te["language"] == "te"


def test_learned_pages_and_beliefs_local(client):
    client.post("/api/seed", json={"reset": True})
    L = client.get("/api/learned").json()
    assert L["source"] == "local" and len(L["pages"]) == 4
    assert "run-034" in L["pages"][0]["markdown"] and "Fix:" in L["pages"][0]["markdown"]
    top = L["beliefs"][0]
    assert "ResNet models on cifar-100" in top["text"] and top["evidence_count"] >= 5 and top["history"]


def test_learned_uses_hindsight_pages_and_observations(monkeypatch):
    from app import learned, memory

    class FakeHS(FakeHindsight):
        def __init__(self):
            super().__init__()
            self.pages = {}

        def get_page_tree(self, **kw):
            return SimpleNamespace(roots=[SimpleNamespace(kind="page", id=i, name=n, children=[], is_stale=False, timestamp="t")
                                          for i, n in self.pages.items()])

        def create_page(self, **kw):
            pid = f"p{len(self.pages)}"
            self.pages[pid] = kw["name"]
            self.calls.append(("create_page", kw))
            return SimpleNamespace(page_id=pid)

        def get_page(self, **kw):
            return SimpleNamespace(markdown=f"# {self.pages[kw['page_id']]}\nWritten by Hindsight")

        def list_memories(self, **kw):
            assert kw["type"] == "observation"
            return SimpleNamespace(items=[SimpleNamespace(text="Adam lr 1e-3 diverges on ResNet18", source_memory_ids=["a", "b", "c"],
                                                          history=[], consolidated_at="2026-12-01")])
    fake = FakeHS()
    monkeypatch.setattr(memory, "_backend", memory.HindsightMemory(client=fake))
    first = learned.learned()
    assert first["source"] == "hindsight" and len([c for c in fake.calls if c[0] == "create_page"]) == 4
    assert "local preview" in first["pages"][0]["markdown"]
    second = learned.learned()
    assert second["pages"][0]["markdown"].endswith("Written by Hindsight") and second["beliefs"][0]["evidence_count"] == 3


def test_importers_mlflow_wandb_huggingface_github(client):
    import httpx
    from app import importers

    def mlflow(req):
        if req.url.path.endswith("experiments/search"):
            return httpx.Response(200, json={"experiments": [{"experiment_id": "1", "name": "cifar"}]})
        return httpx.Response(200, json={"runs": [{"info": {"run_id": "abc123def456", "status": "FINISHED", "start_time": 1764000000000,
                                                            "end_time": 1764007200000, "user_id": "arjun", "artifact_uri": "s3://mlruns/1/abc/artifacts"},
                                                   "data": {"params": [{"key": "lr", "value": "0.001"}, {"key": "model_name", "value": "resnet50"},
                                                                       {"key": "dataset", "value": "CIFAR-100"}, {"key": "batch_size", "value": "64"}],
                                                            "metrics": [{"key": "val_accuracy", "value": 0.781}],
                                                            "tags": [{"key": "mlflow.runName", "value": "r50-baseline"}]}}]})
    res = importers.import_mlflow("http://mlflow", client=httpx.Client(transport=httpx.MockTransport(mlflow)))
    r = client.get(f"/api/runs/{res['run_ids'][0]}").json()["run"]
    assert (r["model"], r["dataset"], r["learning_rate"], r["batch_size"], r["metrics"]["val_acc"], r["gpu_hours"]) == \
        ("resnet50", "cifar-100", 0.001, 64, 0.781, 2.0) and r["source"] == "mlflow"
    again = importers.import_mlflow("http://mlflow", client=httpx.Client(transport=httpx.MockTransport(mlflow)))
    assert again["run_ids"] == res["run_ids"]  # re-import updates, never duplicates
    wb_run = SimpleNamespace(id="xyz789", name="vit-run", state="crashed", config={"learning_rate": 0.003, "architecture": "vit-b16", "dataset": "cifar-10"},
                             summary={"_runtime": 1800, "val_acc": 0.12}, user=SimpleNamespace(username="meera"), created_at="2026-12-01T10:00:00", url="u")
    wb = importers.import_wandb("acme/p", api=SimpleNamespace(runs=lambda path: [wb_run]))
    w = client.get(f"/api/runs/{wb['run_ids'][0]}").json()["run"]
    assert w["status"] == "failed" and w["model"] == "vit-b16" and w["gpu_hours"] == 0.5 and w["author"] == "meera"

    def hf(req):
        if "/api/models/" in req.url.path:
            return httpx.Response(200, json={"pipeline_tag": "text-classification", "cardData": {"datasets": ["imdb"], "base_model": "bert-base-uncased"}})
        return httpx.Response(200, text="---\nlicense: mit\n---\n# My IMDB model\nAccuracy: 92.1%")
    doc = importers.import_huggingface("acme/bert-imdb", client=httpx.Client(transport=httpx.MockTransport(hf)))
    m = client.get(f"/api/runs/{doc['created'][0]}").json()["run"]
    assert m["checkpoint"] == "hf://acme/bert-imdb" and m["dataset"] == "imdb" and m["parent_model"] == "bert-base-uncased"

    def gh(req):
        if req.url.host == "api.github.com":
            return httpx.Response(200, json=[{"type": "file", "name": "README.md", "path": "README.md"},
                                             {"type": "file", "name": "train.py", "path": "train.py"}]) if req.url.path.endswith("contents/") else httpx.Response(404)
        return httpx.Response(200, text="# Churn model\nModel: xgboost\nDataset: churn\nPR AUC: 0.66\nCheckpoint: s3://x/m.json")
    g = importers.import_github("https://github.com/acme/churn", client=httpx.Client(transport=httpx.MockTransport(gh)))
    assert [f["file"] for f in g["files"]] == ["README.md"] and g["files"][0]["created"]


def test_ocr_reads_scanned_pdf_with_vision(monkeypatch, client):
    from PIL import Image
    import io as _io
    from app import llm
    buf = _io.BytesIO()
    Image.new("RGB", (400, 200), "white").save(buf, "PDF")  # a PDF with no text layer
    monkeypatch.setattr(llm, "transcribe_images", lambda imgs, mt="image/png": "Model: mobilenet\nDataset: CIFAR-10\nVal accuracy: 91%\nCheckpoint: s3://x/best. pt")
    r = client.post("/api/documents", files=[("files", ("scan.pdf", buf.getvalue(), "application/pdf"))]).json()["results"][0]
    assert r["document"]["ocr"] == "claude-vision" and r["created"]
    run = client.get(f"/api/runs/{r['created'][0]}").json()["run"]
    assert run["model"] == "mobilenet" and run["checkpoint"] == "s3://x/best.pt"


def test_mcp_tools_and_slack_bot(client):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from integrations.mcp import runmemory_mcp as mcp_mod
    from integrations.slack.runmemory_slack import handle
    client.post("/api/seed", json={"reset": True})
    mcp_mod._client = client  # TestClient is an httpx.Client
    out = mcp_mod.check_before_training("fine-tune distilbert on sst-2 with adamw lr 5e-5 batch 32 3 epochs")
    assert out.startswith("ALREADY TRAINED: DistilBERT SST-2 sentiment (run-017)") and "from_pretrained('distilbert-base-uncased'" in out
    assert "NEW" in mcp_mod.check_before_training("unet on kitti")
    saved = mcp_mod.log_training_run("Epoch 1/3 - loss: nan", code="opt = torch.optim.Adam(m.parameters(), lr=0.5)", author="agent")
    assert "diverged_nan" in saved
    assert "Rohan" in handle("<@U1> who knows about telugu sentiment")
    assert handle("check distilbert on sst-2").startswith("ALREADY TRAINED")
    mcp_mod._client = None


def test_logins_and_private_models(monkeypatch, tmp_path):
    from fastapi.testclient import TestClient
    monkeypatch.setenv("AUTH", "on")
    from app.main import app
    a, b, c = TestClient(app), TestClient(app), TestClient(app)
    assert a.get("/api/runs").status_code == 401 and a.get("/api/status").status_code == 200
    a.post("/api/auth/register", json={"username": "priya", "password": "password123", "team": "vision"})
    b.post("/api/auth/register", json={"username": "rohan", "password": "password123", "team": "nlp"})
    c.post("/api/auth/register", json={"username": "meera", "password": "password123", "team": "vision"})
    for vis in ("private", "team", "org"):
        a.post("/api/runs", json={"model": "resnet18", "dataset": "cifar-100", "status": "success",
                                  "metrics": {"val_acc": 0.7}, "checkpoint": f"s3://x/{vis}.pt", "visibility": vis})
    assert sorted(r["visibility"] for r in c.get("/api/runs").json()) == ["org", "team"]
    assert [r["visibility"] for r in b.get("/api/runs").json()] == ["org"]
    assert [x["checkpoint"] for x in b.post("/api/check", json={"model": "resnet18", "dataset": "cifar-100"}).json()["exact"]] == ["s3://x/org.pt"]
    rid = [r for r in a.get("/api/runs").json() if r["visibility"] == "private"][0]["run_id"]
    assert b.get(f"/api/runs/{rid}").status_code == 404
    assert b.post(f"/api/runs/{rid}/visibility", json={"visibility": "org"}).status_code == 404
    tok = c.post("/api/tokens").json()["token"]
    assert TestClient(app).get("/api/runs", headers={"Authorization": f"Bearer {tok}"}).status_code == 200
    assert TestClient(app).post("/api/auth/login", json={"username": "meera", "password": "wrong"}).status_code == 401
    from app import auth
    assert auth.memory_tags({"visibility": "team", "team": "vision"}) == ["team:vision"]
