# EXPERIMENT_LOG

Machine-readable record of every run: `experiments/experiments.jsonl`. Splits: dev 2023-24, validation
2024-25 (monthly expanding-window walk-forward), protected holdout 2025-26 (single run, `HOLDOUT_LOCK.json`),
2026-27 = exploratory (games to 2026-11-25) then prospective. Paired comparisons: bootstrap of per-game
log-loss differences (date-blocked from E5 on). "Significant" = 95% CI excludes 0.
Lessons carried over from the NCAA project (read-only review): LightGBM did not beat ridge on the same
features; ensembles did not beat their best member; retain a feature group only with a CI below zero.

| ID | Question | Result (validation 2024-25 unless noted) | Decision |
|---|---|---|---|
| E1 | Baselines, static fit on 2023-24 | Elo 65.6% / LL .6157; adj-eff ridge .6127; ridge all-features α=10 .6237 (overfit); LGBM .6502 | regularize |
| E2 | Regularization, walk-forward | ridge-all α=1000: 67.8%, LL .6041, dLL vs Elo −.0118 [−.0212, −.0023] | α=1000 |
| E3/E4 | Value of official injury reports | same model with pregame injury snapshot: LL .5981 vs .6041; paired dLL −.0060 [−.0114, −.0005] | keep injuries |
| E5 | Leave-one-group-out | only `players` significant: removing it +.0104 [+.0042, +.0167]; rest +.0019 (n.s.); style −.0017 (n.s.) | — |
| E6 | Add-one-group to Elo+eff | `players` −.0145 [−.0214, −.0074] (only significant); rest −.0026, season −.0025 (n.s.) | — |
| E7 | Candidate architectures | parsimonious ridge (elo,eff,season,rest,players,sos,context) α=1000: 67.8%, LL .5960, Brier .2054; ensembles ridge+logit/+Elo/+LGBM no gain; LGBM worse | **select parsimonious ridge** (tied best LL, fewest groups) |
| E8 | Win-prob sigma: residual vs MLE vs no availability variance | differences ≤.0015, n.s. | keep residual sigma |
| HOLDOUT | 2025-26 single run (fit 2023-24+2024-25) | selected 66.6%, LL .5963, Brier .2052, ECE .042, team MAE 9.71, total MAE 15.55, margin MAE 11.41, 90% PI coverage margin 87.9% / total 86.6%; Elo 68.3% / LL .6036; dLL vs Elo −.0073 [−.0180, +.0046] n.s.; vs Elo+eff ridge −.0362 [−.0466, −.0263] | **caveat below** |
| E9 | Exploratory 2026-27 (270 games), frozen v1 (fit 2023-24..2025-26) vs ESPN BPI retrospective archive | v1 68.1%, LL .5960, Brier .2058, margin MAE 11.17, total MAE 14.97; BPI 68.5%, LL .5757; v1−BPI dLL +.0203 [−.0012, +.0407] (n.s.); challenger ridge-all .6010; Elo .6166 | BPI is the benchmark to beat |
| E10 | Blend weight research (2024-25, ours vs BPI archive) | ours LL .5960, BPI .5985, 50/50 .5918, best w(ours)=0.55 → .5915 | 50/50 ≈ optimal; optimized blend NOT deployed until ≥600 prospective common games |

| HOLDOUT-corrected | 2025-26 re-score, owner-authorized, original frozen config, corrected features (original kept in lock) | 67.6%, LL .5905, Brier .2029, ECE .023, team MAE 9.48, total MAE 14.98, margin MAE 11.28, PI cov 88.1/88.0%; vs Elo dLL −.0131 [−.0225, −.0036]; vs Elo+eff −.0107 [−.0191, −.0027]. Thresholds ≥60: 75.3% (n 855), ≥65: 78.4% (671), ≥70: 82.4% (482), ≥75: 84.3% (324), ≥80: 88.2% (178), ≥85: 93.2% (88), ≥90: 96.0% (25) | official corrected figure |

## v2 research (2026-11-27, development data only: dev 2023-24 = A, validation 2024-25 = B; no new 2023-24/2024-25 downloads)
Retention rule (pre-registered, from the NCAA project): keep a group only if log loss improves on A and B and B's
date-blocked 95% CI is entirely below 0.

| ID | Question | A (2023-24) dLL vs v1 | B (2024-25) dLL vs v1 | Decision |
|---|---|---|---|---|
| V2-E1 | + game-level O/D RAPM (λ=30; rotation-strength via same availability scenarios, starters/bench RAPM, top-2 availability) | −.0030 [−.0051, −.0010] | −.0021 [−.0038, −.0002]; acc 68.2%, margin MAE 10.88 | **kept → challenger v2** |
| V2-E1 | RAPM λ=10 / λ=100 | −.0013 / −.0017 | −.0012 (CI to +.0001) / −.0007 (n.s.) | dropped |
| V2-E1 | + matchup (3PT/paint/transition/turnover interactions, possession-level expected margin) | −.0011 [−.0021, −.0001] | +.0007 (n.s.) | dropped |
| V2-E1 | RAPM replacing box-score player ratings | +.0059 (n.s.) | +.0062 [+.0006, +.0118] | rejected |
| V2-E2 | Totals with possession-level expected points / RAPM / matchup inputs | best −0.11 pts MAE (n.s.) | best −0.03 pts (n.s.) | stopped: no meaningful benefit |
| V2-E3 | Root cause of misses (B, v1+RAPM walk-forward) | — | close games (final ≤5) 56.9% (n 332) vs 72.0%; playoffs 59.5%; unreported absences (≥20-min player sat, not on report) 66.2% vs 69.1%, present in 32% of confident (≥65%) upsets; 60–70% band hits 62.3% vs mean p 64.8%; residual margin SD 14.0 | late-scratch info is the actionable gap → pregame refreshes |
| V2-E4 | Providers vs v1 on identical games (retrospective archives, reporting only) | 2025-26 (n 1322): v1 LL .5905 / 67.6%; BPI .5901 / 68.6%; Dunks&Threes .5873 / 68.8%; consensus .5861; 50/50 blend .5860 (−.0044 [−.0079, −.0006] vs v1) | 2026-27 (n 270): v1 .5960; BPI .5757; D&T .5714 / 71.5%; consensus .5699 | blending helps; our model ≈ best public models on 2025-26 |

Targets: 70–75% accuracy, total MAE < 14, margin MAE < 10 were **not reached** by any candidate. With a residual
margin SD of ~14 points and ~25% of games decided by ≤5, the best public models (BPI, D&T) also sit at 68–69%
over a full season and ~11.1 margin MAE / ~14.9 total MAE on 2025-26.

**Holdout caveat (important, superseded by the corrected re-score above).** After the single holdout run, a data bug was found: one missing team-turnover
value (ESPN game 401810169, 2025-26) made opponent-adjusted ratings NaN (median-imputed) for 77% of 2025-26
games, so the holdout figure above understates the model with correct features. The bug is fixed
(`build.repair`, finite-row filter in `adjusted_ratings`); the frozen configuration was not changed. A corrected
re-score of the holdout was **not** run (the tool's safety check blocked re-evaluating the protected holdout);
running it is an owner decision.

Holdout breakdown (selected model, bug-affected features): projected margin 0–3: 51.5% (n 441), 3–7: 66.7%,
7–12: 78.9%, 12+: 91.7%; playoffs 57.6% (n 85); games 16–41 of season weakest (62.4%); home favourite 67.8% vs
away favourite 64.8%. Largest error source: near-coin-flip games (|proj margin|<3) and the playoffs.

Not yet tested (data supports it, deferred for cost): RAPM from hoopR play-by-play stints; clutch splits from
pbp; XGBoost/CatBoost (low prior given LGBM result); Bayesian ratings; shot-location (rim) data.

## v3 round (2026-11-27). New data: 2025-26 + 2026-27 play-by-play only. No outcome tuning (holdout spent; 2026-27 to Nov 25 examined)

| ID | Item | Result | Decision |
|---|---|---|---|
| V3-E0 | Stint reconstruction from hoopR pbp | 103,242 stints, 1,591 games; 98.3% clean 5-v-5 lineups; stint points match final team points in 99.8% of team-games | used |
| V3-E1 | Expected minutes: decayed recent minutes × role × return-from-injury factor (factors = 2025-26 medians: first game back 0.87/0.81/0.75 after 3-5/6-10/11+ missed) vs v1 | player-minute MAE on 2026-27 rotation players (n 7,207): 7.19 → 6.87, diff −0.32 [−0.36, −0.29]; returning players (n 1,094): 13.00 → 11.37, −1.63 [−1.78, −1.49] | **kept (v3)** — target is minutes, not game outcomes |
| V3-E2 | Clutch & lineup-specific efficiency stability (2025-26 split-half) | clutch net r = 0.41 (≈245 clutch poss/team) vs overall net 0.85; top-lineup offensive rating r = −0.04 | not modelled (noise); consistent with earlier close-game result |
| V3-RAPM | Stint-level O/D RAPM, λ=3000 possession-weighted, 180-day half-life (pre-specified) | sanity: top net Wembanyama, Caruso, Towns, SGA; top O Doncic, Jokic, SGA; top D Wembanyama, Gobert, Caruso | **kept (v3)** |
| V3-FREEZE | v3 = v2 groups + stint RAPM + v3 minutes/availability scenarios, ridge α=1000, fit on 2025-26 + 2026-27 to Nov 25 (1,592 games) | **no outcome-based evaluation possible without touching spent data**; prospective 600-game test vs v1 started 2026-11-27 | challenger |
| — | Minutes restrictions | no free structured source (ESPN injury details, official report, Rotowire lineups have none) | proxy = return-from-injury factor |
| — | Confirmed lineups | Rotowire lineups page (expected/confirmed starters, play %) parsed live and logged (`logs/lineups/`); no archive → live-only adjustment in v3 (confirmed starter minutes floor 28, Rotowire 0% = Out) | live only, not a trained feature |
| — | Refresh frequency | pregame runs at :13 (12,15,18-21 ET) and :43 (18-21 ET); each skips unless a game tips within 100 min → every evening tip gets a run 30–60 min before | done |

Score/total/margin: no new measurable gain could be established under the rules (v2 totals work was already null);
v3 totals run ~5–7 points higher than v1 because it is fit on the higher-scoring 2025-26+ environment — tracked prospectively.
