# Put RunMemory online

A public URL lets Colab notebooks log runs without ngrok, and lets judges try the app.
**A public URL is reachable by anyone**, so logins are on (`AUTH=on`) in every option below.

## Render (simplest)
1. Push this folder to a GitHub repo. `.env` is ignored, so keys never leave your laptop.
2. On render.com: **New > Blueprint**, then pick the repo. It reads `render.yaml`.
3. Fill in `HINDSIGHT_API_KEY`, `ANTHROPIC_API_KEY` (optional) and `DEMO_PASSWORD` (the judges' login: user `judge`).
4. Deploy. Your URL looks like `https://runmemory.onrender.com`. Use it as `SERVER` in Colab.

The paid "starter" plan keeps a 1 GB disk for the ledger and uploaded files. On the free plan, data resets on
every deploy, but Hindsight still keeps the memories.

## Railway
New Project > Deploy from GitHub repo (it reads `railway.json` and the `Dockerfile`), add a Volume mounted at
`/data`, and set the same variables as above.

## Any server with Docker
```bash
docker build -t runmemory .
docker run -d -p 8000:8000 --env-file .env -e AUTH=on -v runmemory-data:/data runmemory
```

## After deploying
- Sign in, click **API token** (top right), and use it in Colab: `runlog.setup(SERVER, "Priya", token=...)`.
  Store it as a Colab secret, never in the notebook.
- MCP / BAND: set `RUNMEMORY_URL=https://...` and `RUNMEMORY_TOKEN=...`.
