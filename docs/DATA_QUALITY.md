# DATA_QUALITY & missing fields (as of 2026-11-27)

Quality report (`build.quality_report`, enforced by tests): 5,552 final games 2022-23..2026-27; 0 games missing
team or player box; 0 team-score mismatches; 0 team games without exactly 5 starters; 0 core-stat NaNs after
repair; 7 team-games where player points do not sum to the team total (ESPN box glitches, tolerated).
Repairs: missing team turnovers filled from player-box sums (1 row: game 401810169).
Injury reports: 3,404 snapshot targets for 2023-24..2026-27; a matching snapshot exists for ~98% of team-games.

| Requested field | Status |
|---|---|
| Results, schedules, team box, player box, starters, DNP reasons | complete (hoopR/ESPN) |
| Timestamped injury reports (incl. suspensions, G-League) | complete from official PDFs; publication time = later of filename slot and PDF header |
| Minutes restrictions | **missing** — no free structured source found (official report, ESPN injuries, Rotowire lineups); proxied by return-from-injury minute factors (v3) |
| Starting lineups pregame | Rotowire expected/confirmed lineups captured live from 2026-11-27 (`logs/lineups/`); historical: projected from recent starts |
| Trades/roster changes | inferred from a player's most recent team appearance; a newly traded player counts for his new team only after his first game there (limitation) |
| Substitutions / stints / clutch / lineups | stints built from 2025-26 + 2026-27 pbp (98.3% clean lineups); older seasons intentionally not downloaded; clutch/lineup splits found unstable |
| NBA.com advanced/tracking/lineups, PBP Stats | **unavailable** from cloud (blocked) |
| Rim scoring | proxied by points in paint per 100; shot-location data not ingested |
| Transition | fast-break points per 100 |
| Player names matching injury PDFs | normalized-name key; unmatched names are ignored (treated as available at 0.98) |
