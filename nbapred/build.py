"""Standardized tables. Canonical IDs: ESPN game_id / team_id / athlete_id (int).
NBA.com ids are attached via the hoopR crosswalk where available."""
import pandas as pd, numpy as np
from .config import SEASONS, PROC, SPLIT
from .ingest.hoopr import load

# ESPN abbreviations are canonical. Map official-injury-report / NBA.com variants.
ABBR_FIX = {"GS": "GSW", "NY": "NYK", "SA": "SAS", "NO": "NOP", "UTAH": "UTA", "WSH": "WAS", "PHX": "PHX", "BKN": "BKN"}


def std_abbr(a):
    return ABBR_FIX.get(a, a)


def games(seasons=SEASONS, refresh=False) -> pd.DataFrame:
    out = []
    for s in seasons:
        d = load("schedule", s, refresh=refresh)
        d = d[d.type_abbreviation != "ALLSTAR"]
        g = pd.DataFrame({
            "game_id": d.game_id.astype(int), "season": s,
            "season_type": d.season_type.astype(int),  # 2 reg, 3 playoffs, 5 play-in
            "tip": pd.to_datetime(d.date, utc=True),
            "home_id": d.home_id.astype(int), "away_id": d.away_id.astype(int),
            "home": d.home_abbreviation.map(std_abbr), "away": d.away_abbreviation.map(std_abbr),
            "home_name": d.home_display_name, "away_name": d.away_display_name,
            "home_score": pd.to_numeric(d.home_score, errors="coerce"),
            "away_score": pd.to_numeric(d.away_score, errors="coerce"),
            "status": d.status_type_name, "neutral": d.neutral_site.fillna(False).astype(bool),
            "notes": d.notes_headline.fillna(""), "venue_city": d.venue_address_city,
            "periods": pd.to_numeric(d.status_period, errors="coerce"),
        })
        out.append(g)
    g = pd.concat(out, ignore_index=True)
    g["game_date"] = g.tip.dt.tz_convert("America/New_York").dt.date.astype(str)
    g["final"] = g.status.eq("STATUS_FINAL") & g.home_score.notna()
    g.loc[~g.final, ["home_score", "away_score"]] = np.nan
    g["nba_cup"] = g.notes.str.contains("NBA Cup|In-Season Tournament", case=False)
    g["split"] = g.season.map(SPLIT)
    g = g[~g.status.isin(["STATUS_POSTPONED", "STATUS_CANCELED"])]
    return g.drop_duplicates("game_id").sort_values(["tip", "game_id"]).reset_index(drop=True)


def team_box(seasons=SEASONS, refresh=False) -> pd.DataFrame:
    cols = ["game_id", "team_id", "team_score", "opponent_team_score", "field_goals_made", "field_goals_attempted",
            "three_point_field_goals_made", "three_point_field_goals_attempted", "free_throws_made",
            "free_throws_attempted", "offensive_rebounds", "defensive_rebounds", "assists", "steals", "blocks",
            "total_turnovers", "fouls", "points_in_paint", "fast_break_points", "turnover_points"]
    t = pd.concat([load("team_box", s, refresh=refresh)[cols] for s in seasons], ignore_index=True)
    t = t.rename(columns={"field_goals_made": "fgm", "field_goals_attempted": "fga", "three_point_field_goals_made": "fg3m",
                          "three_point_field_goals_attempted": "fg3a", "free_throws_made": "ftm", "free_throws_attempted": "fta",
                          "offensive_rebounds": "oreb", "defensive_rebounds": "dreb", "assists": "ast", "steals": "stl",
                          "blocks": "blk", "total_turnovers": "tov", "points_in_paint": "paint", "fast_break_points": "fastbreak",
                          "turnover_points": "pts_off_tov", "team_score": "pts", "opponent_team_score": "opp_pts"})
    t["game_id"] = t.game_id.astype(int); t["team_id"] = t.team_id.astype(int)
    for c in t.columns[2:]:
        t[c] = pd.to_numeric(t[c], errors="coerce")
    return t.drop_duplicates(["game_id", "team_id"])


def player_box(seasons=SEASONS, refresh=False) -> pd.DataFrame:
    cols = ["game_id", "athlete_id", "athlete_display_name", "team_id", "minutes", "points", "field_goals_made",
            "field_goals_attempted", "three_point_field_goals_made", "three_point_field_goals_attempted",
            "free_throws_made", "free_throws_attempted", "offensive_rebounds", "defensive_rebounds", "assists",
            "steals", "blocks", "turnovers", "fouls", "plus_minus", "starter", "did_not_play", "reason", "active"]
    p = pd.concat([load("player_box", s, refresh=refresh)[cols] for s in seasons], ignore_index=True)
    p = p.rename(columns={"athlete_display_name": "name", "points": "pts", "field_goals_made": "fgm",
                          "field_goals_attempted": "fga", "three_point_field_goals_made": "fg3m",
                          "three_point_field_goals_attempted": "fg3a", "free_throws_made": "ftm",
                          "free_throws_attempted": "fta", "offensive_rebounds": "oreb", "defensive_rebounds": "dreb",
                          "assists": "ast", "steals": "stl", "blocks": "blk", "turnovers": "tov", "fouls": "pf",
                          "plus_minus": "pm", "minutes": "min"})
    p = p.dropna(subset=["athlete_id"])
    p["athlete_id"] = p.athlete_id.astype(int); p["game_id"] = p.game_id.astype(int); p["team_id"] = p.team_id.astype(int)
    for c in ["min", "pts", "fgm", "fga", "fg3m", "fg3a", "ftm", "fta", "oreb", "dreb", "ast", "stl", "blk", "tov", "pf", "pm"]:
        p[c] = pd.to_numeric(p[c], errors="coerce").fillna(0.0)
    p["starter"] = p.starter.fillna(False).astype(bool)
    return p.drop_duplicates(["game_id", "athlete_id"])


def repair(t, p):
    """Fill missing team turnovers from player box sums (documented in DATA_QUALITY.md)."""
    miss = t.tov.isna()
    if miss.any():
        s = p.groupby(["game_id", "team_id"]).tov.sum()
        t.loc[miss, "tov"] = [s.get((gi, ti), np.nan) for gi, ti in zip(t.game_id[miss], t.team_id[miss])]
    return t


def build_all(refresh=False):
    g, t, p = games(refresh=refresh), team_box(refresh=refresh), player_box(refresh=refresh)
    t = repair(t, p)
    g.to_parquet(PROC / "games.parquet"); t.to_parquet(PROC / "team_box.parquet"); p.to_parquet(PROC / "player_box.parquet")
    return g, t, p


def quality_report(g, t, p) -> dict:
    """Data-quality checks; returns dict of issues (documented in docs/DATA_QUALITY.md)."""
    fin = g[g.final]
    r = {"games_total": len(g), "games_final": len(fin)}
    tb_games = t.groupby("game_id").size()
    r["final_games_missing_team_box"] = int((~fin.game_id.isin(tb_games.index)).sum())
    r["team_box_not_2_rows"] = int((tb_games != 2).sum())
    r["team_box_core_nan"] = int(t[["fga", "fgm", "fta", "oreb", "dreb", "tov", "pts"]].isna().any(axis=1).sum())
    pb_games = p.game_id.unique()
    r["final_games_missing_player_box"] = int((~fin.game_id.isin(pb_games)).sum())
    m = t.merge(g[["game_id", "home_id", "home_score", "away_score"]], on="game_id")
    exp = np.where(m.team_id == m.home_id, m.home_score, m.away_score)
    r["team_box_score_mismatch"] = int((m.pts.values != exp).sum())
    ps = p.groupby(["game_id", "team_id"]).pts.sum().rename("ps").reset_index().merge(t[["game_id", "team_id", "pts"]])
    r["player_pts_sum_mismatch"] = int((ps.ps != ps.pts).sum())
    st = p[p.starter].groupby(["game_id", "team_id"]).size()
    r["team_games_starters_ne_5"] = int((st != 5).sum())
    r["by_season_final"] = fin.groupby("season").size().to_dict()
    r["by_season_type"] = {f"{a}-{b}": int(n) for (a, b), n in fin.groupby(["season", "season_type"]).size().items()}
    return r
