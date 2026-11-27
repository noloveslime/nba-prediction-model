# PROGRESS (append newest at top)

## 2026-11-27 (later)
- Injury backfill complete (3,404 snapshots). Feature matrices rebuilt after NaN-turnover fix.
- Model selected on 2024-25 (parsimonious ridge), holdout 2025-26 run once (see EXPERIMENT_LOG caveat).
- Production frozen: `ridge_pars_a1000@v1-train2023_24-2025_26-ea0ef00f`; challenger `ridge_all_a1000` logged daily.
- External capture for 6 providers working; ESPN BPI archive 2024-25..2026-27 stored (retrospective).
- 2026-11-27 slate (11 games) predicted and logged pre-tip (v0 provisional at ~4:30 PM ET, v1 at ~4:47 PM ET).
- Scheduled tasks created: 07:43 ET morning; 12:13, 18:13, 20:43 ET pregame refreshes.
- Next: RAPM from pbp stints; clutch from pbp; settle Nov 27 results (automatic tomorrow morning).

## 2026-11-27
- Repo scaffolded; sources verified (see SOURCE_REGISTRY.md).
- Data: hoopR-nba-data (ESPN) schedules/team box/player box 2022-23 (warm-up) .. 2026-27; quality checks pass.
- Official injury PDF backfill running (pregame = latest report <= tip-60m; morning = <= 07:43 ET).
- Features v1 built (no-injury variant). E1/E2 run (see experiments/EXPERIMENT_LOG.md).
