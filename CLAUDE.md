# CLAUDE.md — NBA prediction engine (nbapred)

Python CLI only (no frontend). Independent from the NCAA project (`noloveslime/basketball-prediction-model`):
never modify that repo or its scheduled task ("NCAA daily pre-game recording").

## Hard rules
- Model inputs: only information published before the prediction timestamp. Never same-game starters,
  minutes, box scores or season-final stats. Features for date D use only games with game_date < D.
- Never feed external forecasts or sportsbook odds into our model. External data = benchmarks only.
- Logs under `logs/` are append-only. Never edit/delete prior lines. Never log a game after tip.
- Holdout 2025-26 was evaluated once (`experiments/HOLDOUT_LOCK.json`). Do not re-run it for selection.
- Production model is frozen (`models/production.pkl/json`). Challengers need ≥600 common unseen settled
  games with date-blocked paired log-loss CI < 0, then owner approval, before promotion.
- Do not repeat experiments already in `experiments/EXPERIMENT_LOG.md` without new data/method.
- No paid subscriptions without approval; never fabricate data or results.
- Commit attribution lines per environment; push only to `claude/confident-davinci-hywfau`.

## Layout
- `nbapred/ingest/` hoopR parquet, ESPN, official injury PDFs, external providers, archives
- `nbapred/build.py` standardized tables + quality report; `pipeline.py` daily refresh + ESPN gap-fill
- `nbapred/features.py` THE pregame feature function (shared by backtest and live)
- `nbapred/dataset.py` historical feature matrices (`data/processed/features_{pregame,morning,none}.parquet`)
- `nbapred/models.py`, `metrics.py`, `experiments.py`, `freeze.py`, `predict.py`, `settle.py`, `daily.py`, `cli.py`
- `data/injuries/` parsed official injury snapshots (committed; avoids re-downloading ~3.4k PDFs)
- `tests/` leakage, train/serve consistency, data quality, end-to-end

## Commands
See README section in RESUME.md. Tests: `python -m pytest -q`.
