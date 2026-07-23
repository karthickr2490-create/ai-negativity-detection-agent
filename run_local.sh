#!/usr/bin/env sh
set -eu

python3 -m venv .venv
. .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e .

if [ ! -f .env ]; then
  cp .env.example .env
fi

exec python -m uvicorn app.main:app   --host 0.0.0.0   --port 8000   --reload
