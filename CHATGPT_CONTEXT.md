# Project context for ChatGPT

This file brings another assistant (for example ChatGPT) up to speed on this repository without reading the whole
codebase. It summarises `CLAUDE.md`, `RESUME.md`, `PROGRESS.md`, `SOURCE_REGISTRY.md`, `docs/` and
`experiments/EXPERIMENT_LOG.md` as of **2026-11-27**. Those files are the source of truth for details.

## What this is

A personal NBA game-prediction engine: a Python command-line tool only (no web app or dashboard). For each game it
predicts win probability, projected team scores, combined total, margin, 90% intervals and an overtime likelihood.
It logs predictions before tip-off (append-only), captures external forecasts as benchmarks, and scores everything
against results.

- Repository: `noloveslime/nba-prediction-model` (private); working branch `claude/confident-davinci-hywfau`
- Separate from the NCAA project `noloveslime/basketball-prediction-model`; never modify that repo or its scheduled task
- Language: Python (pandas, numpy, scikit-learn, scipy, LightGBM for research only, pdfplumber)
- Season naming: "season 2027" = 2026-27. 2023 (2022-23) is warm-up history only, never scored.

## Rules that must not be broken

1. **Strictly pregame features.** Features for date D use only games with `game_date < D` plus the official injury
   report published before the prediction time. Never same-game starters, minutes, box scores or season-final stats.
   The same function (`nbapred/features.py: features_for_slate`) builds historical and live features.
2. **Splits.** Dev 2023-24, validation 2024-25 (monthly walk-forward), holdout 2025-26 **already evaluated once**
   (`experiments/HOLDOUT_LOCK.json`): never tune or select against it. 2026-27 games up to Nov 25 are exploratory;
   later games are prospective.
3. **Independence.** External forecasts and sportsbook odds are benchmarks only, never model inputs.
4. **Append-only logs.** `logs/` lines are never edited or deleted; games are never logged after tip.
5. **Frozen production.** A challenger is promoted only after ≥600 common unseen settled games with a date-blocked
   paired log-loss 95% CI below zero, plus owner approval.
6. **No invented numbers.** Every prediction or statistic must come from running the CLI or code. No paid
   subscriptions without approval.

## How the model works (production v1)

- Version: `ridge_pars_a1000@v1-train2023_24-2025_26-ea0ef00f` (`models/production.json`)
- Ridge regression (alpha 1000) for margin and for total; win probability = Normal CDF of predicted margin over the
  residual sigma (inflated by availability uncertainty). Team scores = (total ± margin) / 2.
- Feature groups used: Elo (MOV, date-batched), opponent-adjusted offense/defense/pace (time-decayed ridge),
  shrunk season-to-date four factors, rest/travel/time-zone/schedule congestion, **player availability**,
  strength of schedule, context (playoffs, play-in, NBA Cup, season stage).
- Player availability: player ratings from decayed Game Score per minute; expected minutes from the last 10 team
  games (coach's-decision DNPs reduce role); official injury status → play probability
  (Out 0, Doubtful .15, Questionable .5, Probable .92, Available 1, unlisted .98); 300 Monte-Carlo availability
  scenarios per team give expected rotation strength, its spread, missing strength, projected starters, lineup
  continuity, bench strength, returning and new players.
- Challengers logged daily: `ridge_all_a1000` (all groups) and **v2** `ridge_pars_rapm30_a1000` (v1 + game-level
  offensive/defensive RAPM, λ=30), which passed the retention rule on 2023-24 and 2024-25.

## Results (actual, from `experiments/experiments.jsonl`)

| Evaluation | n | Acc | Brier | Log loss | Team MAE | Total MAE | Margin MAE |
|---|---|---|---|---|---|---|---|
| Validation 2024-25, walk-forward | 1,321 | 67.8% | .2054 | .5960 | 9.17 | 14.55 | 10.93 |
| Holdout 2025-26, original run* | 1,322 | 66.6% | .2052 | .5963 | 9.71 | 15.55 | 11.41 |
| Holdout 2025-26, corrected re-score (same frozen config) | 1,322 | 67.6% | .2029 | .5905 | 9.48 | 14.98 | 11.28 |
| Exploratory 2026-27 (to Nov 25), frozen v1 | 270 | 68.1% | .2058 | .5960 | 9.62 | 14.97 | 11.17 |
| ESPN BPI, same 270 games (retrospective archive) | 270 | 68.5% | .1967 | .5757 | 9.59 | 14.99 | 10.98 |

\* After the holdout run, a bug was found: one missing team-turnover value nulled opponent-adjusted ratings for 77% of
2025-26 games. It is fixed; the frozen config is unchanged. The owner-authorized corrected re-score is the official figure; both are kept.

## Research already done (do not repeat without new data or a materially different method)

- Injury reports help: paired dLL −.0060 [−.0114, −.0005].
- Only the `players` group is individually significant (removing it +.0104 [+.0042, +.0167]); rest, season,
  style, rolling, venue, SOS, consistency are not significant alone.
- LightGBM worse than ridge; ensembles (ridge+logit, +Elo, +LGBM) no gain; win-prob sigma by MLE no gain.
- Blend research (2024-25 vs BPI archive): 50/50 near-optimal (best weight on ours 0.55). Optimized blend stays
  disabled until ≥600 prospective common games.
- Largest errors: games with projected margin < 3 (51.5% accuracy) and playoffs (57.6%).

## External providers (benchmarks only; `SOURCE_REGISTRY.md`)

- Independent (counted in consensus): ESPN BPI, The Forecast Card, PodiumOracle.
- Also independent: Dunks & Threes (EPM; live values often hidden until near tip).
- Undisclosed methodology (tracked, not in consensus): DRatings, Dimers, StatVector.
- No NBA game forecasts found: Probable Stats, The Margin Analytics, The Lab Analytics, TipoffStatus.
- Output categories: our model, external independent consensus, fixed 50/50 blend, optimized blend (disabled).
- Realistic benchmark: favourites/sportsbooks win ~66–69% straight-up; 70–75% is a stretch target.

## Data

- History: sportsdataverse hoopR-nba-data (ESPN-derived) schedules, team box, player box; ESPN gap-fill for recent games.
- Injuries: official NBA injury report PDFs, 3,404 parsed snapshots committed in `data/injuries/`.
- Blocked from the cloud: stats.nba.com, cdn.nba.com, PBP Stats. Basketball Reference not used (scraping terms).
- Missing: minutes restrictions, confirmed pregame lineups, play-by-play clutch/RAPM (pbp available, not ingested).

## Daily operation (scheduled tasks, Eastern Time)

- 07:43 `scripts/scheduled_run.sh morning`: update data and injuries, capture external forecasts, predict, settle,
  leaderboards (daily/weekly/monthly/season), challenger promotion status.
- 12:13, 18:13, 20:43 `scripts/scheduled_run.sh pregame`: refresh injuries/external, re-predict untipped games.
- Each run checks the branch and frozen model version, then commits `logs/`, `reports/daily/`, `data/injuries/`.

## Main commands

```bash
pip install -r requirements.txt
python -m nbapred update
python -m nbapred slate --date 2026-11-27
python -m nbapred game BOS
python -m nbapred settle
python -m nbapred compare --horizon latest
python -m nbapred evaluate --start 2024-11-01 --end 2025-04-13 --refit
python -m pytest -q
```

Display: games ranked by win probability; colors green ≥80%, blue 65–79.9%, yellow 50–64.9%, red <50%, gray unavailable.

## What's next

1. Let prospective results accumulate (first settlement 2026-11-28 morning run).
2. Stint-level RAPM from 2025-26/2026-27 play-by-play (evaluate prospectively only); clutch splits.
3. Research limits: new data only for 2025-26 and 2026-27; no tuning on the 2025-26 holdout or examined 2026-27 games.
4. Optimized blend only after ≥600 verified pregame common games.

## Where to look

`CLAUDE.md` rules · `RESUME.md` setup/CLI · `PROGRESS.md` log · `SOURCE_REGISTRY.md` sources and providers ·
`experiments/EXPERIMENT_LOG.md` experiments · `docs/DATA_QUALITY.md` · `docs/BENCHMARKS.md` ·
`logs/leaderboards/LEADERBOARD.md` · `reports/daily/`
