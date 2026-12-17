# RunMemory: build plan (v1, kept for reference; see README for v2: check before you train)

**One line:** a shared memory for a team that trains ML models. It remembers every run, every failure and every fix, and warns you *before* you repeat a mistake.

## What we are building
| Piece | What it does | Who uses it |
|---|---|---|
| Web app (`app/`) | Log a run, pre-flight check a plan, ask the team memory, see the learning curve | Everyone |
| Log helper (`colab/runlog.py`) | 5 lines in a Colab notebook capture settings, logs, errors and metrics automatically, then ask "what fixed it?" | Developers running experiments |
| Memory layer | Hindsight Cloud (retain / recall / reflect). Falls back to a local store if no key is set | The agent |
| Seed history (`seed/`) | about 40 realistic runs by 4 teammates, with planted repeat-mistake patterns | Demo |

## Flow
1. **Log:** developer runs a model in Colab. The helper (or the web form) sends the log. A parser finds settings, metrics and the failure type. The developer adds one line: what fixed it.
2. **Remember:** the run is saved in a small local ledger (structured facts and stats) and *retained* in the Hindsight bank (long-term memory; Hindsight extracts facts and links them).
3. **Pre-flight:** before a new run, the developer describes the plan. The app
   - finds similar past runs (structured similarity: model, dataset, optimizer, learning rate, batch size, GPU),
   - *recalls* related memories from Hindsight,
   - asks Hindsight to *reflect* (reason over memory) for advice,
   - shows a generic "no memory" answer next to it for the before/after.
4. **Learn:** every logged run and lesson makes later answers more specific. The Dashboard shows this as a learning curve.

## Design choices
- **Works with only a Hindsight key.** Advice comes from Hindsight `reflect`. A Groq key is optional (better log parsing, real "no memory" baseline).
- **Never breaks the demo.** If Hindsight or the LLM is unreachable, the app still answers from the local ledger and says so.
- **Two layers on purpose.** Hindsight = long-term semantic memory. Ledger = exact numbers ("3 of 4 similar runs diverged"), which LLMs get wrong.
- **Failure taxonomy:** diverged_nan, oom, no_learning, overfitting, data_leakage, label_mismatch, shape_mismatch, class_imbalance, other.

## API
`GET /api/status` · `POST /api/parse-log` · `POST /api/runs` · `POST /api/runs/auto` (used by the Colab helper) · `GET /api/runs` · `POST /api/runs/{id}/lesson` · `POST /api/preflight` · `POST /api/ask` · `GET /api/stats` · `GET /api/learning-curve`

## Demo script (2 min)
1. "Priya's team has 40 runs of history." Open Dashboard.
2. Pre-flight: ResNet18 / CIFAR-100 / Adam / lr 0.003. Left: generic tips. Right: "3 of 4 similar runs diverged; fix was lr 3e-4 + clipping + warmup" with the cited runs.
3. Log a fresh failing Colab run, paste the log, add the fix. Re-run pre-flight: the new lesson is now cited.
4. Learning-curve tab: evidence grows from 0 runs to 40.

## Hackathon checklist
GitHub repo (README) · demo video · live demo · "How Hindsight is used" (README section) · article, post and video from the content guide (ask organizers for the guide).
