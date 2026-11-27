"""Data update: hoopR refresh + ESPN gap-fill for games newer than the hoopR release."""
import datetime as dt
import pandas as pd
from .config import PROC, ET
from . import build
from .ingest import espn


def update(days_back=7, verbose=True):
    g, tb, pb = build.build_all(refresh=True)
    today = dt.datetime.now(ET).date()
    have = set(tb.game_id)
    new_t, new_p, sb_all = [], [], []
    for i in range(days_back, 0, -1):
        d = (today - dt.timedelta(days=i)).isoformat()
        sb = espn.scoreboard(d, ttl=1800)
        if sb.empty:
            continue
        sb_all.append(sb)
        for r in sb[sb.status.eq("STATUS_FINAL")].itertuples():
            if r.game_id not in have:
                try:
                    t, p = espn.box_from_summary(r.game_id)
                    if len(t) == 2:
                        new_t.append(t); new_p.append(p)
                except Exception as e:
                    print("gap-fill failed", r.game_id, e)
    if sb_all:   # refresh status/scores of recent games from ESPN
        sb = pd.concat(sb_all)
        fin = sb[sb.status.eq("STATUS_FINAL")].set_index("game_id")
        m = g.game_id.isin(fin.index)
        g.loc[m, "home_score"] = g.loc[m, "game_id"].map(fin.home_score)
        g.loc[m, "away_score"] = g.loc[m, "game_id"].map(fin.away_score)
        g.loc[m, "periods"] = g.loc[m, "game_id"].map(fin.periods)
        g.loc[m, "status"] = "STATUS_FINAL"; g.loc[m, "final"] = True
    if new_t:
        tb = pd.concat([tb] + new_t, ignore_index=True).drop_duplicates(["game_id", "team_id"], keep="first")
        pb = pd.concat([pb] + new_p, ignore_index=True).drop_duplicates(["game_id", "athlete_id"], keep="first")
    tb = build.repair(tb, pb)
    g.to_parquet(PROC / "games.parquet"); tb.to_parquet(PROC / "team_box.parquet"); pb.to_parquet(PROC / "player_box.parquet")
    q = build.quality_report(g, tb, pb)
    if verbose:
        print(f"update: {len(g)} games, {int(g.final.sum())} final, gap-filled {len(new_t)}; quality: "
              f"missing_team_box={q['final_games_missing_team_box']} score_mismatch={q['team_box_score_mismatch']}")
    return q
