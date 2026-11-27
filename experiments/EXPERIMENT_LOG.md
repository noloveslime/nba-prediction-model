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

**Holdout caveat (important).** After the single holdout run, a data bug was found: one missing team-turnover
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
