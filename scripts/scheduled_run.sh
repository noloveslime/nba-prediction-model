#!/usr/bin/env bash
# Usage: scripts/scheduled_run.sh morning|pregame   (run from repo root)
set -euo pipefail
MODE="${1:-morning}"
BRANCH=claude/confident-davinci-hywfau
git fetch -q origin "$BRANCH" && git checkout -q "$BRANCH" && git pull -q --ff-only origin "$BRANCH"
pip install -q -r requirements.txt
python -m nbapred daily --mode "$MODE"
python -m pytest -q tests/test_quality_e2e.py -k "quality or append_only or name_keys" -p no:warnings
