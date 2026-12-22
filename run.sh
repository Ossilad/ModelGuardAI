#!/usr/bin/env bash
# ModelGuard AI – one-click start (macOS / Linux)
set -e
cd "$(dirname "$0")"
if [ ! -d ".venv" ]; then
  echo "Creating virtual environment…"
  python3 -m venv .venv
  ./.venv/bin/pip install --upgrade pip -q
  ./.venv/bin/pip install -r requirements.txt
fi
./.venv/bin/python frontend/server.py
