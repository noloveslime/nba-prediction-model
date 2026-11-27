"""ESPN public site/core APIs (undocumented, free, no key). Used for: live schedule/status/records,
gap-filling box scores newer than the hoopR release, and ESPN BPI (external benchmark only)."""
import pandas as pd
from ..http import get_json

SITE = "https://site.api.espn.com/apis/site/v2/sports/basketball/nba"
CORE = "https://sports.core.api.espn.com/v2/sports/basketball/leagues/nba"
from ..build import std_abbr


def scoreboard(date: str, ttl=600):
    d = get_json(f"{SITE}/scoreboard?dates={date.replace('-', '')}&limit=40", sub="espn_sb", ttl=ttl)
    rows = []
    for e in d.get("events", []):
        c = e["competitions"][0]
        side = {x["homeAway"]: x for x in c["competitors"]}
        h, a = side["home"], side["away"]
        rec = lambda x: (x.get("records") or [{}])[0].get("summary", "")
        rows.append({
            "game_id": int(e["id"]), "tip": pd.Timestamp(e["date"]), "status": c["status"]["type"]["name"],
            "home_id": int(h["team"]["id"]), "away_id": int(a["team"]["id"]),
            "home": std_abbr(h["team"]["abbreviation"]), "away": std_abbr(a["team"]["abbreviation"]),
            "home_name": h["team"]["displayName"], "away_name": a["team"]["displayName"],
            "home_record": rec(h), "away_record": rec(a),
            "home_score": pd.to_numeric(h.get("score"), errors="coerce"), "away_score": pd.to_numeric(a.get("score"), errors="coerce"),
            "neutral": bool(c.get("neutralSite", False)), "venue_city": c.get("venue", {}).get("address", {}).get("city"),
            "notes": " ".join(n.get("headline", "") for n in c.get("notes", [])),
            "season_type": int(e.get("season", {}).get("type", 2)), "season": int(e.get("season", {}).get("year", 0)),
            "periods": c["status"].get("period"),
        })
    return pd.DataFrame(rows)


def summary(game_id: int, ttl=None):
    return get_json(f"{SITE}/summary?event={game_id}", sub="espn_sum", ttl=ttl)


def box_from_summary(game_id: int):
    """Convert ESPN summary into team_box / player_box rows (same columns as build.team_box/player_box)."""
    d = summary(game_id)
    teams, players = [], []
    ts = {}
    for t in d["boxscore"]["teams"]:
        st = {s["name"]: s["displayValue"] for s in t["statistics"]}
        sp = lambda k: [float(x) for x in st[k].split("-")]
        fgm, fga = sp("fieldGoalsMade-fieldGoalsAttempted"); f3m, f3a = sp("threePointFieldGoalsMade-threePointFieldGoalsAttempted")
        ftm, fta = sp("freeThrowsMade-freeThrowsAttempted")
        ts[int(t["team"]["id"])] = dict(game_id=game_id, team_id=int(t["team"]["id"]), fgm=fgm, fga=fga, fg3m=f3m, fg3a=f3a,
                                        ftm=ftm, fta=fta, oreb=float(st["offensiveRebounds"]), dreb=float(st["defensiveRebounds"]),
                                        ast=float(st["assists"]), stl=float(st["steals"]), blk=float(st["blocks"]),
                                        tov=float(st["totalTurnovers"]), fouls=float(st["fouls"]), paint=float(st.get("pointsInPaint", 0)),
                                        fastbreak=float(st.get("fastBreakPoints", 0)), pts_off_tov=float(st.get("turnoverPoints", 0)))
    comp = d["header"]["competitions"][0]["competitors"]
    sc = {int(c["id"]): float(c["score"]) for c in comp}
    for tid, r in ts.items():
        other = [x for x in sc if x != tid][0]
        r["pts"], r["opp_pts"] = sc[tid], sc[other]
        teams.append(r)
    for p in d["boxscore"]["players"]:
        tid = int(p["team"]["id"]); s = p["statistics"][0]; names = s.get("names") or s.get("labels")
        for a in s["athletes"]:
            v = dict(zip(names, a.get("stats", [])))
            sp2 = lambda k: [float(x) for x in v.get(k, "0-0").split("-")]
            fgm, fga = sp2("FG"); f3m, f3a = sp2("3PT"); ftm, fta = sp2("FT")
            num = lambda k: float(str(v.get(k, 0)).replace("+", "") or 0)
            players.append(dict(game_id=game_id, athlete_id=int(a["athlete"]["id"]), name=a["athlete"]["displayName"], team_id=tid,
                                min=num("MIN"), pts=num("PTS"), fgm=fgm, fga=fga, fg3m=f3m, fg3a=f3a, ftm=ftm, fta=fta,
                                oreb=num("OREB"), dreb=num("DREB"), ast=num("AST"), stl=num("STL"), blk=num("BLK"),
                                tov=num("TO"), pf=num("PF"), pm=num("+/-"), starter=bool(a.get("starter")),
                                did_not_play=bool(a.get("didNotPlay")), reason=a.get("reason", ""), active=a.get("active")))
    return pd.DataFrame(teams), pd.DataFrame(players)


def bpi_predictor(game_id: int, ttl=900):
    """ESPN BPI matchup predictor. Returns dict or None. External benchmark ONLY (never a model input)."""
    try:
        d = get_json(f"{CORE}/events/{game_id}/competitions/{game_id}/predictor", sub="espn_bpi", ttl=ttl, allow_404=True, miss_ttl=ttl)
    except RuntimeError:
        return None
    if not d:
        return None
    st = {s["name"]: s.get("value") for s in (d.get("awayTeam", {}).get("statistics") or [])}
    sth = {s["name"]: s.get("value") for s in (d.get("homeTeam", {}).get("statistics") or [])}
    if "gameProjection" in st:     # away-perspective
        return dict(p_home=1 - st["gameProjection"] / 100, home_pts=st.get("oppExpectedPts"), away_pts=st.get("teamExpectedPts"),
                    last_modified=d.get("lastModified"))
    if "gameProjection" in sth:
        return dict(p_home=sth["gameProjection"] / 100, home_pts=sth.get("teamExpectedPts"), away_pts=sth.get("oppExpectedPts"),
                    last_modified=d.get("lastModified"))
    return None
