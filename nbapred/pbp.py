"""Play-by-play -> on-court stints (2025-26 and 2026-27 only, per data-scope rule).
Period-1 lineups = box-score starters. Later periods: players who act or are subbed out before being subbed in,
topped up from the previous period's closing five. Stint points from scoring plays; possessions estimated from the
team-game possession count prorated by stint duration."""
import io
import numpy as np, pandas as pd
from .config import HOOPR_RAW, PROC
from .http import get

PBP_SEASONS = (2026, 2027)


def load_pbp(seasons=PBP_SEASONS):
    out = []
    for s in seasons:
        b = get(f"{HOOPR_RAW}/pbp/parquet/play_by_play_{s}.parquet", sub="hoopr", ext=".parquet", ttl=None if s < 2027 else 3 * 3600)
        d = pd.read_parquet(io.BytesIO(b), columns=["game_id", "sequence_number", "period_number", "start_quarter_seconds_remaining",
                                                    "type_text", "scoring_play", "score_value", "team_id", "athlete_id_1",
                                                    "athlete_id_2", "athlete_id_3", "home_score", "away_score"])
        out.append(d)
    d = pd.concat(out, ignore_index=True)
    d["sequence_number"] = pd.to_numeric(d.sequence_number, errors="coerce")
    p = d.period_number
    d["t"] = np.where(p <= 4, (p - 1) * 720 + 720 - d.start_quarter_seconds_remaining,
                      2880 + (p - 5) * 300 + 300 - d.start_quarter_seconds_remaining)
    return d.sort_values(["game_id", "period_number", "sequence_number"])


def stints_for_game(ev, box_team, starters, home_id):
    """ev: events of one game. box_team: athlete->team. starters: team->list of 5. Returns list of stint dicts."""
    teams = list(starters)
    on = {t: list(starters[t]) for t in teams}
    rows = []
    for per, pe in ev.groupby("period_number", sort=True):
        if per > 1:
            for t in teams:   # infer period-start lineup
                seen, subbed_in = [], set()
                for r in pe.itertuples(index=False):
                    if r.type_text == "Substitution" and box_team.get(r.athlete_id_1) == t:
                        subbed_in.add(r.athlete_id_1)
                        if r.athlete_id_2 not in subbed_in and r.athlete_id_2 not in seen:
                            seen.append(r.athlete_id_2)
                    elif r.type_text != "Substitution":
                        for a in (r.athlete_id_1, r.athlete_id_2, r.athlete_id_3):
                            if a == a and box_team.get(a) == t and a not in subbed_in and a not in seen:
                                seen.append(a)
                    if len(seen) >= 5:
                        break
                for a in on[t]:
                    if len(seen) >= 5: break
                    if a not in seen and a not in subbed_in: seen.append(a)
                on[t] = seen[:5]
        t0 = 720 * (per - 1) if per <= 4 else 2880 + 300 * (per - 5)
        pts = {t: 0 for t in teams}; last_t = t0
        hs0 = None
        for r in pe.itertuples(index=False):
            if r.type_text == "Substitution":
                if r.t > last_t:
                    rows.append(dict(start=last_t, end=r.t, **{f"l{t}": tuple(on[t]) for t in teams}, **{f"p{t}": pts[t] for t in teams}))
                    pts = {t: 0 for t in teams}; last_t = r.t
                t = box_team.get(r.athlete_id_1)
                if t in on and r.athlete_id_2 in on[t]:
                    on[t] = [r.athlete_id_1 if a == r.athlete_id_2 else a for a in on[t]]
            elif r.scoring_play and r.score_value:
                tt = int(r.team_id) if r.team_id == r.team_id else None
                if tt in pts:
                    pts[tt] += int(r.score_value)
        tend = 720 * per if per <= 4 else 2880 + 300 * (per - 4)
        if tend > last_t:
            rows.append(dict(start=last_t, end=tend, **{f"l{t}": tuple(on[t]) for t in teams}, **{f"p{t}": pts[t] for t in teams}))
    return rows


def build_stints(pb, tg, seasons=PBP_SEASONS):
    d = load_pbp(seasons)
    box_team = dict(zip(zip(pb.game_id, pb.athlete_id), pb.team_id))
    st = pb[pb.starter].groupby(["game_id", "team_id"]).athlete_id.apply(list)
    poss = tg.set_index(["game_id", "team_id"]).poss
    mins = tg.set_index(["game_id", "team_id"]).reg_periods
    out = []
    for gid, ev in d.groupby("game_id", sort=False):
        gid = int(gid)
        try:
            teams = [t for t in st.loc[gid].index] if gid in st.index.get_level_values(0) else []
        except KeyError:
            teams = []
        if len(teams) != 2 or (gid, teams[0]) not in poss.index:
            continue
        bt = {a: t for (g, a), t in box_team.items() if g == gid} if False else None
        sub = pb[pb.game_id == gid]
        bt = dict(zip(sub.athlete_id.astype(float), sub.team_id))
        starters = {t: [float(a) for a in st.loc[(gid, t)]] for t in teams}
        if any(len(v) != 5 for v in starters.values()):
            continue
        rows = stints_for_game(ev, bt, starters, None)
        gp = poss.loc[(gid, teams[0])]
        glen = 2880 + 300 * max(0, mins.loc[(gid, teams[0])] - 4)
        for r in rows:
            dur = r["end"] - r["start"]
            if dur <= 0: continue
            pp = gp * dur / glen
            for t, o in ((teams[0], teams[1]), (teams[1], teams[0])):
                out.append((gid, t, o, r["start"], dur, pp, r[f"p{t}"], r[f"l{t}"], r[f"l{o}"]))
    s = pd.DataFrame(out, columns=["game_id", "off_team", "def_team", "start", "dur", "poss", "pts", "off_l", "def_l"])
    return s


def lineup_quality(s):
    """Share of stint rows with exactly 5 distinct players on each side."""
    ok = s.off_l.map(lambda x: len(set(x)) == 5) & s.def_l.map(lambda x: len(set(x)) == 5)
    return float(ok.mean())
