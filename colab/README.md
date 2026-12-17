# Using RunMemory from Google Colab

Two lines, then nothing to type. Every run is logged by itself, risky setups are flagged before they run,
and when a failed run is fixed, RunMemory compares the attempts and records what fixed it.

## 1. Give your server a public address
Colab runs on Google's servers, so it can't reach `localhost` on your laptop.
```bash
ngrok http 8000                         # copy the https://....ngrok-free.app URL
# or: cloudflared tunnel --url http://localhost:8000
```

## 2. Once per notebook
```python
SERVER = "https://YOUR-SERVER-URL"
!wget -q {SERVER}/runlog.py
import runlog
runlog.setup(SERVER, author="Priya")
```

## 3. First line of any training cell
```python
%%runlog
model = torchvision.models.resnet18(num_classes=100).cuda()
opt = torch.optim.Adam(model.parameters(), lr=3e-3)
for epoch in range(30):
    ...
    print(f"Epoch {epoch+1}/30 - loss: {loss:.4f} - val_loss: {vl:.4f} - val_acc: {va:.3f}")
```

**What happens:**
- **Before the cell runs:** a warning if your team has failed with this setup before, plus the fix that worked.
- **While it runs:** your output shows as normal, and RunMemory keeps a copy.
- **After it runs:** the run is saved with the code, the settings (read from the code and from the live optimizer, model, data loader and GPU) and the outcome (NaN, out of memory, overfitting, crash...).
- **If it failed:** fix it and run again. RunMemory prints `Learned: run-x was fixed by: learning rate 0.003 → 0.0003; added gradient clipping` and saves the lesson for the team.

**Tips**
- Change one thing per attempt and lessons come out "high confidence".
- Print loss lines like `Epoch 3/30 - loss: 1.23 - val_loss: 1.40 - val_acc: 0.61`, or call `runlog.log(epoch=3, loss=..., val_acc=...)`.
- Override anything on the magic line: `%%runlog model=resnet18 experiment=baseline-v2`.
- In a plain script, use `with runlog.track(): train()` instead of the magic.
- A lesson looks wrong? Fix it in the web app (Team runs, Edit), or call `runlog.lesson("run-abc", "what really fixed it")`.

## No tunnel?
Copy the output (and the code) into the web app's **Log a run** tab. Log your next attempt the same way and the lesson is still learned automatically.

## Failure lab
`failure_lab.ipynb` runs small experiments that fail on purpose, then their fixes, so the demo shows lessons being learned live.
