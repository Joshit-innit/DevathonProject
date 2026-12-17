#!/bin/bash
# Container start: create the data folder, load the demo on first boot if asked, create the demo login if asked.
set -e
mkdir -p "$(dirname "${DB_PATH:-/data/ledger.db}")"
if [ "${SEED_DEMO:-0}" = "1" ] && [ ! -f "${DB_PATH:-/data/ledger.db}" ]; then
  python -m seed.loader --reset
fi
if [ -n "$DEMO_USER" ] && [ -n "$DEMO_PASSWORD" ]; then
  python - <<'PY'
import os
from app import auth
try:
    auth.register(os.environ["DEMO_USER"], os.environ["DEMO_PASSWORD"], os.environ.get("DEMO_TEAM", "demo"))
    print("Created the demo login", os.environ["DEMO_USER"])
except ValueError:
    pass  # already exists
PY
fi
exec python -m uvicorn app.main:app --host 0.0.0.0 --port "${PORT:-8000}"
