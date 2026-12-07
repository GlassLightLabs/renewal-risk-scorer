#!/usr/bin/env bash
# Start the renewal risk app on this computer (Mac or Linux). It opens in your browser at http://localhost:8501
# and only this computer can reach it. The first run sets up a private Python environment in .venv (about a
# minute); after that it starts in seconds. Stop it with Ctrl+C. Extra options go to `renewal-risk app`.
set -euo pipefail
cd "$(dirname "$0")"

PY=""
for c in python3.13 python3.12 python3.11 python3.10 python3 python; do
  if command -v "$c" >/dev/null 2>&1 && "$c" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)'; then
    PY="$c"
    break
  fi
done
if [ -z "$PY" ]; then
  echo "This needs Python 3.10 or newer. Get it from https://www.python.org/downloads/ and run this again."
  exit 1
fi

MARK=.venv/.renewal-risk-installed
if [ ! -x .venv/bin/renewal-risk ] || [ ! -f "$MARK" ] || [ pyproject.toml -nt "$MARK" ]; then
  echo "Setting up a private Python environment in .venv (about a minute the first time)..."
  [ -d .venv ] || "$PY" -m venv .venv
  .venv/bin/python -m pip install --quiet --upgrade pip
  .venv/bin/python -m pip install --quiet -e ".[app]"
  touch "$MARK"
fi

exec .venv/bin/renewal-risk app "$@"
