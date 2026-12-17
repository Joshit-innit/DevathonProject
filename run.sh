#!/bin/bash
# Start RunMemory on a Mac or Linux machine:   bash run.sh
# First run creates a virtual environment, installs packages and loads the demo history.
set -e
cd "$(dirname "$0")"

# Find a Python that is 3.10 or newer (the Hindsight client needs it).
PY=""
for c in python3.13 python3.12 python3.11 python3.10 python3 \
         /opt/homebrew/bin/python3 /usr/local/bin/python3 \
         "$HOME/anaconda3/bin/python" /opt/anaconda3/bin/python "$HOME/miniconda3/bin/python" /opt/miniconda3/bin/python; do
  if command -v "$c" >/dev/null 2>&1 && "$c" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)' 2>/dev/null; then
    PY="$c"; break
  fi
done
if [ -z "$PY" ]; then
  echo "Need Python 3.10 or newer. Install it from https://www.python.org/downloads/ and run this again."
  exit 1
fi

if [ ! -f .env ]; then cp .env.example .env; echo "Created .env. Add your HINDSIGHT_API_KEY to it, then run this again."; exit 1; fi

if [ ! -x .venv/bin/python ]; then
  echo "First run: setting up with $("$PY" --version)..."
  "$PY" -m venv .venv
fi
source .venv/bin/activate
python -m pip install -q --upgrade pip >/dev/null 2>&1 || true
python -m pip install -q -r requirements.txt

if [ ! -f data/ledger.db ]; then
  echo "Loading the demo team history and documents into memory..."
  python -m seed.loader --reset
elif [ "$(python -c 'from app import ledger; print(len(ledger.list_documents()))' 2>/dev/null)" = "0" ]; then
  echo "Adding the demo documents (your own runs are kept)..."
  python -m seed.loader
fi

PORT="${PORT:-8000}"
echo ""
echo "RunMemory is running at http://localhost:$PORT   (press Ctrl+C to stop)"
( sleep 3; command -v open >/dev/null && open "http://localhost:$PORT" ) &
python -m uvicorn app.main:app --port "$PORT"
