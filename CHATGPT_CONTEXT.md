# Project context for ChatGPT

This file brings another assistant (for example ChatGPT) up to speed on this repository without reading the whole
codebase. It summarises `CLAUDE.md`, `RESUME.md`, `PROGRESS.md`, `SOURCE_REGISTRY.md`, `docs/` and
`experiments/EXPERIMENT_LOG.md` as of **2026-11-27 (after the v2 research round)**. Those files are the source of truth.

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
2. **Splits.** Dev 2023-24, validation 2024-25 (monthly walk-forward). Holdout 2025-26 is **spent**: evaluated once,
   then re-scored once with corrected features at the owner's request (both in `experiments/HOLDOUT_LOCK.json`).
   Never tune or select against 2025-26 or against already-examined 2026-27 games (to Nov 25). New candidates are
   developed on 2023-24/2024-25 or evaluated prospectively.
3. **Data scope.** New research/data collection only for 2025-26 and 2026-27. Do not download more 2023-24 or
   2024-25 data. Preserve existing datasets and models.
4. **Independence.** External forecasts and sportsbook odds are benchmarks only, never model inputs.
5. **Append-only logs.** `logs/` lines are never edited or deleted; games are never logged after tip.
6. **Frozen production.** v1 stays in production. A challenger is promoted only after ≥600 common unseen settled
   games with a date-blocked paired log-loss 95% CI below zero, plus owner approval.
7. **No invented numbers.** Every prediction or statistic must come from running the CLI or code. No paid
   subscriptions without approval. Do not repeat failed experiments without new data or a different method.

## Models

**Production v1** — `ridge_pars_a1000@v1-train2023_24-2025_26-ea0ef00f` (`models/production.json`)
- Ridge regression (alpha 1000) for margin and for total; win probability = Normal CDF of predicted margin over the
  residual sigma. Team scores = (total ± margin) / 2.
- Feature groups: Elo (MOV, date-batched), opponent-adjusted offense/defense/pace (time-decayed ridge), shrunk
  season-to-date four factors, rest/travel/time-zone/congestion, **player availability**, strength of schedule,
  context (playoffs, play-in, NBA Cup, season stage).
- Player availability: player ratings from decayed Game Score per minute; expected minutes from the last 10 team
  games (coach's-decision DNPs reduce role); official injury status → play probability (Out 0, Doubtful .15,
  Questionable .5, Probable .92, Available 1, unlisted .98); 300 Monte-Carlo availability scenarios per team give
  expected rotation strength, its spread, missing strength, projected starters, continuity, bench, returning/new players.

**Challengers (logged daily beside v1, prospective 600-game test)**
- **v2** `ridge_pars_rapm30_a1000@challenger-v2-train2023_24-2025_26-23450077`: v1 + game-level offensive/defensive
  RAPM (ridge on minutes shares, λ=30, 180-day half-life), aggregated through the same availability scenarios, plus
  starters RAPM, bench RAPM and top-2 RAPM player availability.
- **v3** `ridge_pars_v3_a1000@challenger-v3-train2025_26-2026_27-a5ec5e97` (newest): v2 + stint-level O/D RAPM from
  2025-26/2026-27 play-by-play (λ=3000, possession-weighted) + improved expected minutes (decayed recent minutes,
  return-from-injury factors 0.87/0.81/0.75) + live Rotowire confirmed starters / 0%-to-play as Out. Pre-specified,
  fit on 2025-26 + 2026-27 to Nov 25; no outcome evaluation possible — prospective only. Slates rank by v3.
- `ridge_all_a1000`: all feature groups.

## Results (actual, from `experiments/experiments.jsonl`)

| Evaluation | n | Acc | Brier | Log loss | Team MAE | Total MAE | Margin MAE |
|---|---|---|---|---|---|---|---|
| v1 validation 2024-25, walk-forward | 1,321 | 67.8% | .2054 | .5960 | 9.17 | 14.55 | 10.93 |
| v2 validation 2024-25, walk-forward | 1,321 | 68.2% | .2045 | .5939 | — | 14.55 | 10.88 |
| v1 holdout 2025-26, original run (bug-affected) | 1,322 | 66.6% | .2052 | .5963 | 9.71 | 15.55 | 11.41 |
| **v1 holdout 2025-26, corrected re-score (official)** | 1,322 | **67.6%** | .2029 | .5905 | 9.48 | 14.98 | 11.28 |
| v1 exploratory 2026-27 (to Nov 25) | 270 | 68.1% | .2058 | .5960 | 9.62 | 14.97 | 11.17 |

Bug (fixed): one missing team-turnover value nulled opponent-adjusted ratings for 77% of 2025-26 games.
Corrected holdout: calibration error .023; 90% interval coverage 88.1% margin / 88.0% total; vs Elo dLL −.0131
[−.0225, −.0036]; vs Elo+efficiency ridge −.0107 [−.0191, −.0027].

**Accuracy by confidence threshold (corrected holdout 2025-26)**

| Threshold | ≥60% | ≥65% | ≥70% | ≥75% | ≥80% | ≥85% | ≥90% |
|---|---|---|---|---|---|---|---|
| Games | 855 | 671 | 482 | 324 | 178 | 88 | 25 |
| Accuracy | 75.3% | 78.4% | 82.4% | 84.3% | 88.2% | 93.2% | 96.0% |

**Provider benchmark on identical games (provider values = retrospective archives, reporting only)**

| Source | 2025-26 acc / log loss (n 1,322) | 2026-27 acc / log loss (n 270) |
|---|---|---|
| Our v1 | 67.6% / .5905 | 68.1% / .5960 |
| ESPN BPI | 68.6% / .5901 | 68.5% / .5757 |
| Dunks & Threes | 68.8% / .5873 | 71.5% / .5714 |
| BPI + D&T consensus | 69.0% / .5861 | 70.4% / .5699 |
| 50/50 blend (v1 + consensus) | 67.9% / .5860 (sig. better than v1) | 69.3% / .5805 |

Targets (70–75% accuracy, total MAE < 14, margin MAE < 10) were **not reached**. Residual margin SD is ~14 points
and ~25% of games finish within 5; the best public models also sit at 68–69% / ~11.1 margin MAE / ~14.9 total MAE.

## Research already done (do not repeat without new data or a materially different method)

- Injury reports help: paired dLL −.0060 [−.0114, −.0005]. Only the `players` group is individually significant.
- LightGBM worse than ridge; ensembles no gain; win-prob sigma by MLE no gain.
- v2 round (retention rule: improve log loss on 2023-24 AND 2024-25, 2024-25 CI < 0):
  - RAPM λ=30: −.0030 [−.0051, −.0010] / −.0021 [−.0038, −.0002] → **kept (v2 challenger)**.
  - RAPM λ=10 and λ=100: not significant on 2024-25 → dropped.
  - Matchup features (3PT, paint, transition, turnover interactions, possession-level expected margin): failed 2024-25.
  - RAPM replacing box-score player ratings: significantly worse.
  - Totals with possession-level expected points / RAPM / matchup inputs: ≤0.1 pt MAE gain, n.s. → stopped.
- Blend research: 50/50 near-optimal (best weight on ours 0.55). Optimized blend disabled until ≥600 prospective games.
- Root cause of misses (2024-25): close games (final ≤5) 56.9% vs 72.0%; playoffs 59.5%; unreported absences
  (≥20-min player sat, not on the injury report) 66.2% vs 69.1% and present in 32% of confident upsets;
  60–70% band slightly overconfident (62.3% hit vs 64.8% mean). Pregame refreshes are the practical fix.

- v3 round: expected-minutes MAE 7.19 → 6.87 (returning players 13.00 → 11.37), both significant; clutch net rating
  split-half r 0.41 and top-lineup offense r −0.04 → not modelled; no free minutes-restriction source.

## External providers (benchmarks only; `SOURCE_REGISTRY.md`)

- Independent (consensus): ESPN BPI, The Forecast Card, PodiumOracle, Dunks & Threes (EPM; live values often hidden until near tip).
- Undisclosed methodology (tracked, not in consensus): DRatings, Dimers, StatVector, TeamRankings (not parsed).
- Market-assisted: inpredictable. Blocked by Cloudflare: Massey Ratings, The Prediction Tracker. DARKO unreachable.
- No NBA game forecasts found: Probable Stats, The Margin Analytics, The Lab Analytics, TipoffStatus.
- Output categories: our model, external independent consensus, fixed 50/50 blend, optimized blend (disabled).

## Data

- History: sportsdataverse hoopR-nba-data (ESPN-derived) schedules, team box, player box; ESPN gap-fill for recent games.
- Injuries: official NBA injury report PDFs, 3,404 parsed snapshots committed in `data/injuries/`.
- Feature files: `data/processed/features_pregame.parquet` (v1) and `features_pregame_v2.parquet` (v1 + RAPM/matchup).
- Blocked from the cloud: stats.nba.com, cdn.nba.com, PBP Stats. Basketball Reference not used (scraping terms).
- Stints from 2025-26/2026-27 play-by-play (older seasons not downloaded by rule); Rotowire lineups live only.
- Missing: minutes restrictions (no free source; proxied by return-from-injury factors); historical confirmed lineups.

## Daily operation (scheduled tasks, Eastern Time)

- 07:43 `scripts/scheduled_run.sh morning`: update data and injuries, capture external forecasts, predict (v1 +
  challengers), settle, leaderboards (daily/weekly/monthly/season), challenger promotion status.
- Pregame refresh at :13 (12, 15, 18–21 ET) and :43 (18–21 ET); each run skips unless a game tips within 100 minutes,
  so every evening tip gets a refresh 30–60 minutes before. Rotowire lineup snapshots logged in `logs/lineups/`.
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

1. Let prospective results accumulate (v1 vs v2 vs ridge_all; first settlement 2026-11-28 morning run).
2. Track v1 vs v2 vs v3 prospectively (600 common settled games before any promotion).
3. Optimized blend only after ≥600 verified pregame common games.

## Where to look

`CLAUDE.md` rules · `RESUME.md` setup/CLI · `PROGRESS.md` log · `SOURCE_REGISTRY.md` sources and providers ·
`experiments/EXPERIMENT_LOG.md` experiments · `experiments/HOLDOUT_LOCK.json` · `docs/DATA_QUALITY.md` ·
`docs/BENCHMARKS.md` · `logs/leaderboards/LEADERBOARD.md` · `reports/daily/`
