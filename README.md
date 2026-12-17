# RunMemory

**Check before you train.** RunMemory is an organization's memory of every machine-learning model it has
trained. Before anyone spends GPU time, it answers three questions: *Does this model already exist? If it does,
where is it and what did it score? If it doesn't, what went wrong for others on similar setups?*

It is built on [Hindsight](https://hindsight.vectorize.io/) (Vectorize), which provides the long-term memory:
every run, document, failure and fix is retained in one shared memory bank, and every question is answered by
recalling from and reasoning over that bank. Built for Hack with Hyderabad 4.0.

> *"fine-tune distilbert on sst-2, adamw, lr 5e-5, batch 32, 3 epochs"*
> → **Already trained** by Arjun (run-017, 90.5% validation accuracy), saved at
> `s3://acme-ml/checkpoints/run-017/best.pt`, described in *Sentiment models: what we have and which to use*.
> Reusing it saves 0.54 GPU-hours.

![RunMemory answering a check-before-training request](docs/screenshots/01-already-trained.png)

---

## Contents
1. [The problem](#the-problem)
2. [What RunMemory does](#what-runmemory-does)
3. [How Hindsight memory is used](#how-hindsight-memory-is-used)
4. [Architecture](#architecture)
5. [Quick start](#quick-start)
6. [Configuration](#configuration)
7. [Ways to use it](#ways-to-use-it)
8. [HTTP API](#http-api)
9. [Project layout](#project-layout)
10. [Tests](#tests)

---

## The problem

Teams retrain models that already exist. The first model was real, but the knowledge about it lives in one
person's notebook, a chat thread and a model card nobody can find. Experiment trackers record runs, but you must
already know what to search for, and they don't read the PDF report or Word document where the team explained
what worked. The result is wasted GPU time, repeated failures, and models that nobody can locate.

## What RunMemory does

**Check before training.** Describe a plan in plain words or fill in the fields. RunMemory answers with one of
three verdicts:

| Verdict | What you get |
|---|---|
| **Already trained** | Who trained it, when, the result, the GPU-hours and rupees saved by reusing it, where the checkpoint is saved, the document that describes it, copy-paste code to load it, and one click to record the reuse. |
| **Similar exists** | The closest models with the differences listed side by side (optimizer, learning rate, data version...), and whether a better model exists on the same dataset. |
| **New** | Warnings from similar runs that failed (diverged, out of memory, data leakage...), with the fix that worked. |

![A plan with no exact match: close models, risks and fixes from similar runs](docs/screenshots/02-risky-plan-warning.png)

**Learns without forms.** Developers do not type log entries:

- **Training runs** are captured from a notebook with one line (`%%runlog`). Settings are read from the code,
  failures from the log, and when a failed run is fixed, the fix is learned by comparing the two attempts.
- **Documents** (PDF, Word, Markdown, notebooks, scanned pages and photos) are read automatically. Every model
  they describe is found, linked to existing runs, and related documents are connected with the reason.
- **Existing tools** can be imported from MLflow, Weights & Biases, Hugging Face and GitHub.
- **Secrets are never stored.** API keys, tokens and passwords in pasted code, logs and documents are masked
  before anything is saved, and again inside the notebook helper before anything is sent.

**Ask the organization.** Plain-English questions are answered with clickable sources. "Who knows about ViT on
T4?" lists the right people. Questions in Telugu, Hindi, Tamil or Kannada are answered in the same language.
Exact questions ("best CIFAR-100 model", "what was trained twice") are answered from the registry so the
numbers are always correct.

**See how it connects.** Every document lists the models it documents, the runs it mentions and related
documents, with a link graph. The Map shows the whole organization at once.

| Documents and the models they describe | How a document connects to models, datasets and people |
|---|---|
| ![Documents](docs/screenshots/05-documents.png) | ![Document links](docs/screenshots/06-document-links.png) |

![The organization map](docs/screenshots/07-map.png)

**Dashboard.** Models trained, documents, duplicate trainings caught, GPU-hours saved by reuse, models that
were trained twice, how the memory's knowledge grows with every run, and the most common failures.

![Dashboard](docs/screenshots/08-dashboard.png)

**Memory switch.** A toggle in the header turns memory off to show the same question answered without it:
no match, no warning, no reuse.

**Logins and private models** (optional, `AUTH=on`). Every run and document is visible to everyone, a team, or
only its owner. The same limits are applied to Hindsight recall and reflect, so a private model never appears
in someone else's answer.

---

## How Hindsight memory is used

Hindsight is the memory layer. RunMemory keeps one **memory bank per organization** (`runmemory-team` by
default), and every feature either writes to that bank or reads from it. The integration is in
[`app/memory.py`](app/memory.py), [`app/learned.py`](app/learned.py) and [`app/auth.py`](app/auth.py).

![Live Hindsight verification: bank creation, retain, recall, reflect and the team bank](docs/screenshots/09-hindsight-live-check.png)

*The Setup check (Dashboard) running against Hindsight Cloud: it creates a temporary bank, retains a memory,
recalls it, reflects over it, deletes the bank, and counts the memories in the real team bank.*

### One bank with a mission

On first use RunMemory calls `create_bank` with a mission that tells Hindsight what this memory is for:

> Remember every ML model this organization has trained and every document about them: the setup (model, dataset,
> optimizer, learning rate, batch size, GPU), results, cost in GPU-hours, where the trained model is saved, who
> owns it, whether it failed, the root cause and the fix that worked. Use it to stop people retraining models
> that already exist and to warn them before they repeat a past mistake.

### Writing to memory: `retain`

| What is retained | When | How |
|---|---|---|
| **A training run** | Logged from a notebook, the web form, an import, or created from a document | Written as plain sentences (below). `document_id` is the run id, so a later update (a learned fix, a corrected metric) **replaces** the memory instead of duplicating it. `timestamp` is the run's real date. `metadata` carries run id, author, status, failure type, model and dataset. |
| **A document** | Every upload | The full text of the model card, report, notebook or scan, with `document_id` set to the document id. Sent with `retain_async=True` because documents can be long. Hindsight extracts the facts and **links the same model, dataset and person across documents and runs**. That entity linking is what lets one question draw on a model card, a PDF report and a training log together. |
| **A learned fix** | When the next attempt succeeds | The failed run is retained again under the same `document_id`, now including the root cause and the fix. |

A run is retained as a sentence-level description, which gives Hindsight clean facts to extract:

```text
Training run run-017 (DistilBERT SST-2 sentiment) by Arjun on 2026-11-15. Task: sentiment classification.
Setup: model distilbert, dataset sst-2, optimizer AdamW, learning rate 5e-05, batch size 32, 3 epochs, GPU T4.
Outcome: the run succeeded. Training cost: 0.54 GPU-hours. Trained model saved at: s3://acme-ml/checkpoints/run-017/best.pt.
Documented in: doc-b483e4. Metrics: val_acc=0.905, final_val_loss=0.29.
```

### Reading from memory: `recall` and `reflect`

| Feature | Hindsight call | What it does |
|---|---|---|
| **Check before training** | `recall` then `reflect` | `recall` finds related runs and document passages (by meaning, keywords, entity links and time); they are shown as clickable sources. `reflect` is asked: *has anyone already trained this model with the same settings; if so who, when, the results, cost, where it is saved and which document describes it; then, from past runs, which similar setups failed, what fixed them, and what to change.* |
| **Ask** | `recall` then `reflect` | The question is recalled and reflected over, and the answer names the documents and runs it relies on. Exact facts from the registry (best model on a dataset, models trained twice) are passed to `reflect` as `context`, so Hindsight reasons over correct numbers. |
| **Learned tab** | `create_page`, `get_page`, `list_memories` | See below. |
| **Memory switch** | none | With memory off, no Hindsight call is made, which shows the baseline. |

### What the memory learns by itself: pages and observations

Hindsight consolidates retained facts into higher-level knowledge. The **Learned** tab surfaces two kinds:

- **Pages.** RunMemory creates four living playbooks with `create_page`, each from a question: a CIFAR-100
  playbook, a T4-GPU playbook, a sentiment and language models playbook, and a most-common-failures playbook.
  Hindsight writes and **refreshes them automatically after consolidation**; RunMemory reads them back with
  `get_page` (markdown) and `get_page_tree` (staleness and timestamps).
- **Beliefs.** `list_memories(type="observation")` returns what Hindsight has concluded from many facts, for
  example *"ResNet models on CIFAR-100 tend to diverge at lr 1e-3; the fix is lr 3e-4 with gradient clipping"*,
  with the number of memories behind it and how it changed over time.

Nobody writes these; they improve as runs and documents arrive.

### Keeping memory private: tags

When logins are on, every `retain` carries tags: `vis:org`, `team:<name>` or `owner:<name>`. `recall` and
`reflect` pass the signed-in user's allowed tags with `tags_match="any"`, so private and team-only models are
filtered out of memory itself, not just out of the screen.

### Why a ledger as well

A small SQLite registry sits beside Hindsight for what a database does better: the exact duplicate check (same
model, same dataset, every given setting equal), costs and counts, and the link graph. Hindsight holds meaning,
entity connections and what the organization has learned. The two are complementary: the ledger decides *whether*
a model exists, Hindsight explains *what the organization knows about it*.

### Verifying the connection

```bash
python -m scripts.check_setup            # or Dashboard > Check setup
```

The check creates a throwaway bank, runs `retain`, `recall` and `reflect`, deletes it, confirms the real team
bank, and pings the language model. Any failure is explained in plain words.

![Memory connected to Hindsight](docs/screenshots/10-hindsight-connected-header.png)

---

## Architecture

```mermaid
flowchart LR
    subgraph Sources[What teams already do]
        A[Notebook runs<br/>code and logs]
        B[Model cards, PDFs,<br/>Word files, scans]
        C[MLflow, W&B,<br/>Hugging Face, GitHub]
    end
    subgraph Server[RunMemory server - FastAPI]
        D[Mask secrets]
        E[Parse code, logs<br/>and documents]
        F[(Registry<br/>SQLite)]
        G[Duplicate check<br/>and link graph]
    end
    H[(Hindsight<br/>memory bank)]
    subgraph Ask[Where people ask]
        I[Web app]
        J[Slack]
        K[Coding agents<br/>MCP and BAND]
    end
    A --> D
    B --> D
    C --> D
    D --> E
    E --> F
    E -- retain --> H
    F --> G
    I --> G
    J --> G
    K --> G
    G -- recall + reflect --> H
```

- **Backend:** FastAPI, SQLite, `hindsight-client`.
- **Frontend:** a single-page app in vanilla JavaScript, HTML and CSS (no build step).
- **Language model (optional):** Claude (Anthropic API) or Groq, used to read unusual document wording, read
  scanned pages with vision, and write the "without memory" baseline. Hindsight's own reflection produces the
  main advice.

---

## Quick start

Requires Python 3.10+.

```bash
git clone https://github.com/Joshit-innit/DevathonProject.git
cd DevathonProject
cp .env.example .env          # add your HINDSIGHT_API_KEY
bash run.sh                   # creates a venv, installs, loads demo data, starts the server
```

Open http://localhost:8000. `run.sh` loads a demo organization on first start: 39 runs by four teammates and
seven documents (Markdown, Word and PDF). Without a Hindsight key the app runs on a local fallback so every
screen still works.

Manual steps:

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m seed.loader --reset
python -m uvicorn app.main:app --reload
```

## Configuration

All settings live in `.env` (never committed). See [`.env.example`](.env.example).

| Variable | Purpose |
|---|---|
| `HINDSIGHT_API_KEY` | Hindsight Cloud key (Connect > Create API Key). Enables the real memory layer. |
| `HINDSIGHT_BASE_URL` | Defaults to `https://api.hindsight.vectorize.io`. |
| `HINDSIGHT_BANK_ID` | Name of the organization's memory bank. Defaults to `runmemory-team`. |
| `ANTHROPIC_API_KEY`, `ANTHROPIC_MODEL` | Optional. Claude reads unusual document wording and scanned pages. |
| `GROQ_API_KEY`, `GROQ_MODEL` | Optional alternative to Claude. |
| `GPU_RATES` | Optional. Rupee cost per GPU-hour used for savings, e.g. `T4=35,A100=300`. |
| `AUTH` | `on` enables logins, teams and private models. |
| `DB_PATH` | Location of the SQLite ledger. Defaults to `data/ledger.db`. |

---

## Ways to use it

**Web app.** Check before training, Ask, Learned, Models, Documents, Map, Log a run, Dashboard.

**Notebook (Colab or Jupyter).** Two lines per notebook, then nothing to type:

```python
import runlog
runlog.setup(SERVER, author="Priya")

%%runlog
model = torchvision.models.resnet18(num_classes=100).cuda()
...
```

Before the cell runs it prints `★ ALREADY TRAINED by Arjun, saved at s3://...` if the model exists. See
[`colab/README.md`](colab/README.md).

**Coding agents (MCP).** [`integrations/mcp/`](integrations/mcp/README.md) exposes `check_before_training`,
`ask_memory`, `find_experts`, `get_model`, `log_training_run` and `add_document` to Claude Code, Claude Desktop
and Cursor, so an agent checks the memory before it writes training code.

**BAND.** [`integrations/band/`](integrations/band/README.md) runs a RunMemory agent that answers inside BAND rooms.

**Slack.** [`integrations/slack/`](integrations/slack/README.md) adds `/runmemory check ...`,
`/runmemory ask ...` and `@RunMemory` mentions, over Socket Mode.

## HTTP API

Interactive documentation is served at `/docs`. The main endpoints:

| Endpoint | Purpose |
|---|---|
| `POST /api/check` | Check a plan: already trained, similar exists, or new |
| `POST /api/ask` | Ask the organization's memory |
| `GET /api/experts?q=` | Find the right people for a topic |
| `POST /api/runs/auto` | Log a run from code and log text (settings and failure are parsed) |
| `POST /api/documents` | Upload documents (multipart) |
| `GET /api/graph?node=` | Link graph around a model or document |
| `GET /api/learned` | Playbooks and beliefs |
| `POST /api/import` | Import from MLflow, Weights & Biases, Hugging Face or GitHub |
| `GET /api/health?full=true` | Live Hindsight and language-model check |
| `GET /api/stats` | Dashboard numbers |

## Project layout

```
app/            FastAPI backend and the web UI (static/)
  memory.py       Hindsight client: bank, retain, recall, reflect, tags
  learned.py      Hindsight pages and observations
  preflight.py    Check before training, Ask
  registry.py     Duplicate check, savings, reuse code
  documents.py    Document reading (PDF, Word, notebooks, scans)
  graph.py        Link graph between models, documents, datasets and people
  autolesson.py   Learns fixes by comparing consecutive attempts
  redact.py       Masks secrets before anything is stored
  auth.py         Logins, teams, private models
colab/          Notebook helper (runlog.py)
integrations/   mcp/, band/, slack/
scripts/        check_setup.py
seed/           Demo organization (39 runs, 7 documents)
templates/      Model card template
tests/          pytest suite
docs/           README screenshots
```

## Tests

```bash
pip install -r requirements.txt
python -m pytest -q          # 44 tests
```

The suite covers the parsers, similarity and duplicate check, documents and OCR, the link graph, redaction,
logins and private models, the importers, the MCP and Slack tools, and the Hindsight calls (retain with tags
and document ids, recall and reflect with filters, pages and observations) against a recording client.
