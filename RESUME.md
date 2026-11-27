# RESUME — how to pick this up

## Setup (fresh container)
```bash
pip install -r requirements.txt
python -m nbapred update          # hoopR + ESPN gap-fill + recent injury snapshots (~1-2 min)
```
Rebuilding historical feature matrices (only for research; ~7 min each):
`python -c "from nbapred import dataset as D; D.build('pregame')"` (also `'morning'`, `'none'`).

## CLI
| Command | Purpose |
|---|---|
| `python -m nbapred update [--days N]` | refresh data |
| `python -m nbapred slate [--date YYYY-MM-DD] [--no-log] [--no-color] [--no-external]` | daily slate, ranked by win prob, colors: green ≥80, blue 65–79.9, yellow 50–64.9, red <50, gray n/a |
| `python -m nbapred game BOS [--date]` | one game (team abbr or ESPN game id) |
| `python -m nbapred capture-external [--date]` | snapshot external provider forecasts |
| `python -m nbapred settle` | score settled games; write `logs/leaderboards/LEADERBOARD.md` (daily/weekly/monthly/season) |
| `python -m nbapred evaluate --start D --end D [--refit]` | backtest a historical range (refuses holdout range unless `--allow-holdout`) |
| `python -m nbapred compare [--start] [--end] [--horizon latest|morning]` | providers vs our model on identical games |
| `python -m nbapred daily --mode morning|pregame` | what the scheduled tasks run |

## Automation (scheduled tasks, America/New_York)
Scheduled tasks fire into a persistent runner session ("NBA scheduled runner", session_015A8voXVywx8kweWiHRW79L)
that has this repo attached with push access. Fresh scheduled sessions cannot clone this private repo unless it is
added under Repositories in the cloud environment's settings (6:13 PM ET run on 2026-11-27 failed for that reason).
- 07:43 daily — `daily --mode morning` (update, injuries, external capture, predictions, settle, leaderboards)
- :13 at 12, 15, 18, 19, 20, 21 and :43 at 18, 19, 20, 21 — `daily --mode pregame`. Each run exits ("SKIP") unless a game
  tips within 100 minutes, so every evening tip gets a refresh 30–60 minutes before (new injury report, Rotowire
  lineups, external forecasts; re-predicts untipped games with v1 + all challengers). Every run rebuilds stints.
Each run commits `logs/`, `reports/daily/`, `data/injuries/` and pushes to `claude/confident-davinci-hywfau`.

## Current state
See PROGRESS.md (top entry) and experiments/EXPERIMENT_LOG.md.
