# SOURCE_REGISTRY

Verified from this cloud container on 2026-11-27. "Works" = HTTP 200 with parseable content.
No paid subscriptions are used. Terms: all sources below are free public pages/APIs; data is cached
locally for personal research use, not redistributed. Re-check terms before any commercial use.

## Data sources (model inputs)

| Source | What | Status | Coverage / rate limits | Licensing / notes |
|---|---|---|---|---|
| sportsdataverse **hoopR-nba-data** (GitHub raw, `raw.githubusercontent.com/sportsdataverse/hoopR-nba-data/main/nba/...`) | schedules, team box, player box (starters, minutes, DNP reason), game rosters, crosswalk ESPN↔NBA.com ids, pbp, shots | **Works** (primary history) | 2002–present; 2022-23..2026-27 used. Current season updated ~daily (lag ≤1–2 days). No rate limit observed; files cached (current season TTL 3 h) | MIT-licensed tooling; data derived from ESPN public endpoints |
| ESPN site API `site.api.espn.com/.../nba/scoreboard`, `/summary` | live schedule, tip times, status, records, box scores (gap-fill), ESPN injuries | **Works** | Undocumented public API; polite use (cached 5–30 min) | ESPN terms; undocumented, can change without notice |
| ESPN core API `sports.core.api.espn.com/.../predictor` | ESPN BPI win prob + expected points | **Works** | Live and historical (historical = retrospective archive, `lastModified` not a reliable publish time) | **Benchmark only, never a model input** |
| Official NBA injury report PDFs `ak-static.cms.nba.com/referee/injury/Injury-Report_<date>_<time>.pdf` | timestamped player status (Out/Doubtful/Questionable/Probable/Available, reason incl. suspension, G-League) | **Works** | 2023-24..now. Filename format changed during 2025-26 from `_05PM` to `_05_00PM` (15-min cadence); both handled. PDF header time used as publication time | Public NBA document |
| official.nba.com injury index page | list of reports | 301 redirect; not needed (URLs are constructed) | | |
| **stats.nba.com** (NBA API / `nba_api`) | advanced stats, lineups, tracking, clutch | **Blocked**: connection times out from cloud IPs (Akamai) even after host allow-listing | — | Could work from a residential machine; not used |
| **cdn.nba.com** static/live JSON | schedule, live boxscores | **Blocked**: 403 Access Denied (Akamai) | — | |
| **PBP Stats** `api.pbpstats.com` | possession data, lineups, RAPM inputs | **Blocked**: timeout | — | |
| **Basketball Reference** | game logs, advanced | Works (HTTP 200) but **not used**: sports-reference ToS restricts automated scraping (≤20 req/min, no bulk); hoopR covers needed fields | — | |
| hoopR pbp parquet (2025-26, 2026-27 only) | stints for RAPM / clutch | **Used** (22 MB + 4 MB) | older seasons not downloaded by rule | |
| Rotowire NBA lineups page | expected/confirmed starters, play likelihood | **Works** (live only, no archive) | logged each run | free page; personal research use |

## External forecast providers (benchmarks only — never model inputs)

Classification rule: *independent* only when the provider publicly states a statistical method that
does not take betting markets as input. Unknown ⇒ *undisclosed* (never counted as independent).

| Provider | NBA coverage | Win prob | Proj. scores | Historical record | Class | Evidence |
|---|---|---|---|---|---|---|
| ESPN BPI (`espn_bpi`) | yes, all games | yes | yes (expected pts) | archive via API (retrospective) | independent | BPI is ESPN's efficiency/injury-adjusted power index |
| The Forecast Card (`forecastcard`) | yes | yes | yes | "Model record" page | independent | /about: team pace/ORtg/DRtg from all games, official injury report, B2B; market shown only as comparison |
| PodiumOracle (`podiumoracle`) | yes | yes | no | "Track record" page | independent | states rating model fit only on past results; market only as comparison |
| Dunks & Threes (`dunksandthrees`) | yes | yes | yes | archive by date (retrospective; `update_dt` can be at/after tip) | independent | EPM player-impact model using game-day availability (stated on site); live values often hidden until near tip |
| DRatings (`dratings`) | yes | yes | yes | not verified | undisclosed | Donchess Inference Index; market use not verified |
| Dimers (`dimers`) | yes | yes | not on schedule page | not verified | undisclosed | betting product; methodology not published |
| StatVector (`statvector`) | yes | yes | model line + total (scores derived) | claims error stats on page | undisclosed | methodology page 404 |
| Massey Ratings, The Prediction Tracker | yes (computer ratings, tracked records) | — | — | yes (Prediction Tracker) | independent (computer ratings) | **Blocked**: Cloudflare JS challenge from the container |
| TeamRankings | yes | yes | — | — | undisclosed | predictions page reachable, method not disclosed; not parsed |
| inpredictable | pregame "Precap" | — | — | — | market_assisted | built from betting markets |
| DARKO (darko.app) | player projections | — | — | — | n/a | host unreachable (timeout) |
| PropSims | yes (games/props) | not parsed | — | — | undisclosed | not yet parsed |
| Probable Stats, The Margin Analytics, The Lab Analytics, TipoffStatus | **no NBA game forecasts found** on site (2026-11-27) | — | — | — | n/a | |
| FiveThirtyEight NBA | discontinued (2023) | — | — | — | n/a | |

Capture rules: `logs/external/*.jsonl` append-only; a record is written only when a provider's numbers
change (hash dedupe per provider-game); `verified_pregame = capture_ts < tip`. Archives fetched after the
fact live in `logs/external_archive/` and are reported separately.
