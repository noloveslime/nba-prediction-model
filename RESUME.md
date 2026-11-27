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
- 07:43 daily — `daily --mode morning` (update, injuries, external capture, predictions, settle, leaderboards)
- 12:13 and 18:13 daily, 20:43 daily — `daily --mode pregame` (new injury report / availability, re-predict untipped games)
Each run commits `logs/`, `reports/daily/`, `data/injuries/` and pushes to `claude/confident-davinci-hywfau`.

## Current state
See PROGRESS.md (top entry) and experiments/EXPERIMENT_LOG.md.
