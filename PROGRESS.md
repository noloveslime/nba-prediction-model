# PROGRESS (append newest at top)

## 2026-11-27 (verification)
- Verified live: stint RAPM (649 players), v3 expected minutes / return factors, Rotowire lineups all reach v3 features.
- Fixed: Rotowire omits name suffixes (Jr./III), so 11 players were unmatched; suffix-free matching added (+test).
- Docs reconciled (schedule, holdout status, data scope).

## 2026-11-27 (v3 round)
- Stint-level RAPM (2025-26/2026-27 pbp), v3 expected minutes with return-from-injury factors, Rotowire live lineups.
- v3 frozen: `ridge_pars_v3_a1000@challenger-v3-train2025_26-2026_27-a5ec5e97`. v1 production and v2 unchanged.
- Pregame refresh window (30–60 min before each evening tip); leaderboards now include challengers.
- Clutch/lineup-specific efficiency investigated: unstable, not modelled.

## 2026-11-27 (v2 round)
- Corrected 2025-26 holdout re-score (owner-authorized): 67.6% / LL .5905; original run preserved in HOLDOUT_LOCK.json.
- Game-level O/D RAPM + matchup + possession-level features added (additive; v1 inputs verified unchanged by test).
- v2 challenger frozen: `ridge_pars_rapm30_a1000@challenger-v2-train2023_24-2025_26-23450077` (prospective 600-game test).
- Matchup and totals experiments stopped (no meaningful benefit). Root-cause analysis logged (V2-E3).
- New provider: Dunks & Threes (independent, EPM). Massey/Prediction Tracker blocked by Cloudflare.
- Next: stint-level RAPM from 2025-26/2026-27 play-by-play (prospective-only evaluation).

## 2026-11-27 (later)
- Injury backfill complete (3,404 snapshots). Feature matrices rebuilt after NaN-turnover fix.
- Model selected on 2024-25 (parsimonious ridge), holdout 2025-26 run once (see EXPERIMENT_LOG caveat).
- Production frozen: `ridge_pars_a1000@v1-train2023_24-2025_26-ea0ef00f`; challenger `ridge_all_a1000` logged daily.
- External capture for 6 providers working; ESPN BPI archive 2024-25..2026-27 stored (retrospective).
- 2026-11-27 slate (11 games) predicted and logged pre-tip (v0 provisional at ~4:30 PM ET, v1 at ~4:47 PM ET).
- Scheduled tasks created: 07:43 ET morning; 12:13, 18:13, 20:43 ET pregame refreshes.
- (superseded: stint RAPM, clutch study and refresh schedule completed in the v3 round below/above.)

## 2026-11-27
- Repo scaffolded; sources verified (see SOURCE_REGISTRY.md).
- Data: hoopR-nba-data (ESPN) schedules/team box/player box 2022-23 (warm-up) .. 2026-27; quality checks pass.
- Official injury PDF backfill running (pregame = latest report <= tip-60m; morning = <= 07:43 ET).
- Features v1 built (no-injury variant). E1/E2 run (see experiments/EXPERIMENT_LOG.md).
