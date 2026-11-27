"""Strictly-pregame features.

Contract: features for games on date D are a pure function of
  (a) final games with game_date < D (box scores of PAST games only),
  (b) the schedule of D (teams, tip times, venue),
  (c) the injury snapshot published before the prediction timestamp.
The SAME function `features_for_slate` is used in backtests and live, which is how
train/serve consistency is guaranteed (tests/test_leakage.py checks it).
Never used: same-game starters, same-game minutes, season-final stats.
"""
import numpy as np, pandas as pd
from .geo import ARENA, location, km
from .ingest.injuries import STATUS_P, espn_name_key

HL_DAYS = 45.0      # half-life for opponent-adjusted ratings
REPL = -0.5         # replacement-level player rating (GmSc/min centred units)
NSIM = 300          # availability scenarios per team


# ------------------------------------------------------------------ team-game table
def team_games(g: pd.DataFrame, tb: pd.DataFrame, pb: pd.DataFrame) -> pd.DataFrame:
    fin = g[g.final]
    t = tb.merge(fin[["game_id", "season", "season_type", "tip", "game_date", "home_id", "away_id", "home", "away",
                      "neutral", "venue_city", "periods", "nba_cup"]], on="game_id")
    o = tb.rename(columns={c: "o_" + c for c in tb.columns if c not in ("game_id",)})
    t = t.merge(o, on="game_id")
    t = t[t.team_id != t.o_team_id].copy()
    t["is_home"] = (t.team_id == t.home_id).astype(int)
    t["abbr"] = np.where(t.is_home == 1, t.home, t.away)
    t["opp_abbr"] = np.where(t.is_home == 1, t.away, t.home)
    t["opp_id"] = t.o_team_id
    poss = lambda f, fa, ore, to, fta: fa - ore + to + 0.44 * fta
    t["poss"] = 0.5 * (poss(0, t.fga, t.oreb, t.tov, t.fta) + poss(0, t.o_fga, t.o_oreb, t.o_tov, t.o_fta))
    mins = 48 + 5 * (t.periods.fillna(4) - 4).clip(lower=0)
    t["pace"] = t.poss * 48 / mins
    t["ortg"] = 100 * t.pts / t.poss
    t["drtg"] = 100 * t.opp_pts / t.poss
    t["net"] = t.ortg - t.drtg
    t["margin"] = t.pts - t.opp_pts
    t["win"] = (t.margin > 0).astype(int)
    for p, s in (("", ""), ("o_", "opp_")):
        t[s + "efg"] = (t[p + "fgm"] + 0.5 * t[p + "fg3m"]) / t[p + "fga"]
        t[s + "ts"] = t[p + "pts" if p == "" else "opp_pts"] / (2 * (t[p + "fga"] + 0.44 * t[p + "fta"]))
        t[s + "tov_pct"] = t[p + "tov"] / t.poss
        t[s + "ftr"] = t[p + "fta"] / t[p + "fga"]
        t[s + "fg3a_rate"] = t[p + "fg3a"] / t[p + "fga"]
        t[s + "fg3_pct"] = t[p + "fg3m"] / t[p + "fg3a"].clip(lower=1)
        t[s + "paint100"] = 100 * t[p + "paint"] / t.poss
        t[s + "fb100"] = 100 * t[p + "fastbreak"] / t.poss
    t["orb_pct"] = t.oreb / (t.oreb + t.o_dreb)
    t["drb_pct"] = t.dreb / (t.dreb + t.o_oreb)
    t["reg_periods"] = t.periods.fillna(4)
    bench = pb[~pb.starter].groupby(["game_id", "team_id"]).pts.sum().rename("bench_pts")
    t = t.merge(bench, left_on=["game_id", "team_id"], right_index=True, how="left")
    lat = []
    for r in t[["home", "neutral", "venue_city"]].itertuples(index=False):
        lat.append(location(r.home, r.neutral, r.venue_city))
    t["lat"], t["lon"], t["tz"] = zip(*lat)
    return t.sort_values(["tip", "game_id"]).reset_index(drop=True)


# ------------------------------------------------------------------ Elo (sequential, reused live)
def elo_history(g: pd.DataFrame, k=20.0, hca=70.0, carry=0.75):
    """Returns dict game_id -> (home_elo_pre, away_elo_pre) and final ratings. MOV multiplier (538-style)."""
    R, pre, season = {}, {}, None
    gs = g.sort_values("tip")
    for date, day in gs.groupby("game_date", sort=True):   # date batches: same-day results never leak
        if day.season.iloc[0] != season:
            R = {t: 1505 + carry * (v - 1505) for t, v in R.items()}
            season = day.season.iloc[0]
        upd = []
        for r in day.itertuples(index=False):
            h, a = R.get(r.home_id, 1505.0), R.get(r.away_id, 1505.0)
            pre[r.game_id] = (h, a)
            if not r.final:
                continue
            adv = 0 if r.neutral else hca
            e = 1 / (1 + 10 ** (-(h + adv - a) / 400))
            m = r.home_score - r.away_score
            s = 1.0 if m > 0 else 0.0
            mult = ((abs(m) + 3) ** 0.8) / (7.5 + 0.006 * (h + adv - a if m > 0 else a - h - adv))
            upd.append((r.home_id, r.away_id, k * mult * (s - e)))
        for hid, aid, dlt in upd:
            R[hid] = R.get(hid, 1505.0) + dlt
            R[aid] = R.get(aid, 1505.0) - dlt
    return pre, R


# ------------------------------------------------------------------ opponent-adjusted ratings
def adjusted_ratings(hist: pd.DataFrame, asof: pd.Timestamp, lam=8.0, days=400):
    """Weighted ridge: ortg_ij = mu + hca*home + o_i - d_j (one row per team-game).
    Exponential time decay. Returns DataFrame team_id -> adj_o, adj_d, adj_net, adj_pace."""
    h = hist[hist.tip > asof - pd.Timedelta(days=days)]
    h = h[np.isfinite(h.ortg) & np.isfinite(h.pace)]   # one bad box row must not poison the solve
    if len(h) < 60:
        return pd.DataFrame(columns=["adj_o", "adj_d", "adj_net", "adj_pace"])
    teams = np.unique(np.r_[h.team_id.values, h.opp_id.values])
    ix = {t: i for i, t in enumerate(teams)}
    n, T = len(h), len(teams)
    w = 0.5 ** ((asof - h.tip).dt.total_seconds().values / 86400 / HL_DAYS)
    ti = h.team_id.map(ix).values; oi = h.opp_id.map(ix).values
    home = np.where(h.neutral.values, 0, np.where(h.is_home.values == 1, 1, -1)).astype(float)
    X = np.zeros((n, 2 * T + 1)); X[np.arange(n), ti] = 1; X[np.arange(n), T + oi] = -1; X[:, -1] = home
    out = {}
    for col in ("ortg", "pace"):
        y = h[col].values; mu = np.average(y, weights=w)
        A = X.T @ (X * w[:, None]) + lam * np.eye(2 * T + 1); A[-1, -1] -= lam - 1e-3
        beta = np.linalg.solve(A, X.T @ (w * (y - mu)))
        out[col] = (beta[:T], beta[T:2 * T], mu)
    o, d, mu_o = out["ortg"]
    po, pd_, mu_p = out["pace"]
    return pd.DataFrame({"adj_o": o, "adj_d": d, "adj_net": o + d, "adj_pace": po - pd_, "mu_o": mu_o, "mu_pace": mu_p}, index=teams)
    # note: adj_d positive = good defense (allows fewer points)


# ------------------------------------------------------------------ RAPM (v2, game-level)
RAPM_LAMBDAS = (10.0, 30.0, 100.0)
RAPM_HL = 180.0       # days half-life
RAPM_REPL = -2.0      # replacement level, points per 100 (applied to unfilled minutes)


def rapm(pt_hist: pd.DataFrame, tg_hist: pd.DataFrame, asof: pd.Timestamp, days=500, lambdas=RAPM_LAMBDAS):
    """Regularized adjusted plus-minus from game-level minutes shares.
    Row = one team's offensive game: y = 100*pts/poss - mean; offense players +share in O columns,
    defense players +share in D columns (D coef > 0 = better defense, i.e. lowers y). Ridge, time-decayed.
    Returns DataFrame athlete_id -> {o_<lam>, d_<lam>} in points per 100 possessions."""
    from scipy import sparse
    tg = tg_hist[(tg_hist.tip > asof - pd.Timedelta(days=days)) & np.isfinite(tg_hist.ortg)]
    if len(tg) < 200:
        return pd.DataFrame()
    gids = set(tg.game_id)
    pl = pt_hist[pt_hist.game_id.isin(gids) & pt_hist.played & (pt_hist["min"] > 0)][["game_id", "team_id", "athlete_id", "min"]]
    tot = pl.groupby(["game_id", "team_id"])["min"].transform("sum")
    pl = pl.assign(share=5 * pl["min"] / tot)
    players = np.sort(pl.athlete_id.unique()); P = len(players)
    pidx = pd.Series(np.arange(P), index=players)
    tg = tg.reset_index(drop=True)
    row = pd.Series(np.arange(len(tg)), index=pd.MultiIndex.from_arrays([tg.game_id, tg.team_id]))
    # offense entries: player's own team row; defense entries: opponent's row
    r_off = row.reindex(pd.MultiIndex.from_arrays([pl.game_id, pl.team_id])).values
    opp = tg.set_index(["game_id", "team_id"]).opp_id
    oppid = opp.reindex(pd.MultiIndex.from_arrays([pl.game_id, pl.team_id])).values
    r_def = row.reindex(pd.MultiIndex.from_arrays([pl.game_id, oppid])).values
    ok_o, ok_d = ~np.isnan(r_off), ~np.isnan(r_def)
    pi = pidx[pl.athlete_id].values
    home = np.where(tg.neutral.values, 0.0, np.where(tg.is_home.values == 1, 1.0, -1.0))
    X = sparse.vstack([sparse.csr_matrix((np.r_[pl.share.values[ok_o]], (r_off[ok_o].astype(int), pi[ok_o])), shape=(len(tg), P)).T,
                       sparse.csr_matrix((np.r_[-pl.share.values[ok_d]], (r_def[ok_d].astype(int), pi[ok_d])), shape=(len(tg), P)).T]).T.tocsr()
    X = sparse.hstack([X, sparse.csr_matrix(home[:, None])]).tocsr()
    w = 0.5 ** ((asof - tg.tip).dt.total_seconds().values / 86400 / RAPM_HL)
    y = tg.ortg.values - np.average(tg.ortg.values, weights=w)
    XtW = X.T.multiply(w).tocsr()
    A = (XtW @ X).toarray(); b = XtW @ y
    out = {}
    for lam in lambdas:
        R = lam * np.eye(A.shape[0]); R[-1, -1] = 1e-3
        beta = np.linalg.solve(A + R, b)
        out[f"o_{int(lam)}"] = beta[:P]; out[f"d_{int(lam)}"] = beta[P:2 * P]
    return pd.DataFrame(out, index=players)


# ------------------------------------------------------------------ v3: stint-level RAPM (2025-26+ pbp only)
SRAPM_LAMBDA = 3000.0   # pre-specified (possession-weighted ridge, literature range); not tuned on outcomes
SRAPM_HL = 180.0
_SCACHE = {}


def _stint_matrix(stints):
    key = id(stints)
    if key in _SCACHE:
        return _SCACHE[key]
    from scipy import sparse
    s = stints[stints.off_l.map(lambda x: len(set(x)) == 5) & stints.def_l.map(lambda x: len(set(x)) == 5) & (stints.poss > 0.05)]
    s = s.reset_index(drop=True)
    players = np.unique(np.concatenate([np.concatenate(s.off_l.values), np.concatenate(s.def_l.values)]))
    pidx = {p: i for i, p in enumerate(players)}
    P, n = len(players), len(s)
    ro = np.repeat(np.arange(n), 5)
    co = np.array([pidx[a] for l in s.off_l for a in l]); cd = np.array([pidx[a] for l in s.def_l for a in l]) + P
    X = sparse.csr_matrix((np.r_[np.ones(5 * n), -np.ones(5 * n)], (np.r_[ro, ro], np.r_[co, cd])), shape=(n, 2 * P))
    _SCACHE[key] = (s, X, players.astype(int))
    return _SCACHE[key]


def rapm_stint(stints, games_tip: pd.Series, asof: pd.Timestamp, days=500):
    """O/D RAPM from stints (pts per 100 possessions), possession-weighted, time-decayed. -> athlete_id: so, sd."""
    if stints is None or len(stints) == 0:
        return pd.DataFrame()
    s, X, players = _stint_matrix(stints)
    tip = s.game_id.map(games_tip)
    m = ((tip < asof) & (tip > asof - pd.Timedelta(days=days))).values
    if m.sum() < 2000:
        return pd.DataFrame()
    Xm = X[m]; ss = s[m]
    w = ss.poss.values * 0.5 ** ((asof - tip[m]).dt.total_seconds().values / 86400 / SRAPM_HL)
    y = 100 * ss.pts.values / ss.poss.values
    y = y - np.average(y, weights=w)
    XtW = Xm.T.multiply(w).tocsr()
    A = (XtW @ Xm).toarray() + SRAPM_LAMBDA * np.eye(Xm.shape[1])
    beta = np.linalg.solve(A, XtW @ y)
    P = len(players)
    used = np.asarray(abs(Xm).sum(0)).ravel()
    keep = (used[:P] + used[P:]) > 0
    return pd.DataFrame({"so": beta[:P], "sd": beta[P:]}, index=players)[keep]


# ------------------------------------------------------------------ player ratings / rotation
def player_table(pb: pd.DataFrame, g: pd.DataFrame) -> pd.DataFrame:
    p = pb.merge(g[["game_id", "tip", "season", "game_date"]], on="game_id")
    p["played"] = (~p.did_not_play.fillna(False).astype(bool)) & (p["min"] > 0)
    p["coach_dnp"] = p.did_not_play.fillna(False).astype(bool) & p.reason.fillna("").str.upper().str.contains("COACH")
    gs = (p.pts + 0.4 * p.fgm - 0.7 * p.fga - 0.4 * (p.fta - p.ftm) + 0.7 * p.oreb + 0.3 * p.dreb + p.stl
          + 0.7 * p.ast + 0.7 * p.blk - 0.4 * p.pf - p.tov)
    p["gmsc"] = gs
    p["usg_num"] = p.fga + 0.44 * p.fta + p.tov
    p["name_key"] = p.name.map(espn_name_key)
    return p.sort_values("tip").reset_index(drop=True)


def player_ratings(pt_hist: pd.DataFrame, asof: pd.Timestamp, k_min=250.0):
    """Decayed GmSc/min and +/- per min, shrunk toward replacement. One row per athlete with current team."""
    h = pt_hist[pt_hist.played & (pt_hist.tip > asof - pd.Timedelta(days=500))]
    if h.empty:
        return pd.DataFrame()
    w = 0.5 ** ((asof - h.tip).dt.total_seconds().values / 86400 / 60.0)
    h = h.assign(w=w, wm=w * h["min"], wg=w * h.gmsc, wpm=w * h.pm, wu=w * h.usg_num)
    a = h.groupby("athlete_id")[["wm", "wg", "wpm", "wu"]].sum()
    gsm = a.wg / a.wm.clip(lower=1e-6)
    mean_gsm = (a.wg.sum() / a.wm.sum())
    shrink = a.wm / (a.wm + k_min)
    a["rating"] = shrink * (gsm - mean_gsm) * 36 + (1 - shrink) * REPL * 1.0  # per-36 GmSc above average
    a["pm36"] = (a.wpm / (a.wm + k_min)) * 36
    a["usg"] = a.wu / a.wm.clip(lower=1e-6)
    last = h.groupby("athlete_id").tail(1).set_index("athlete_id")
    a["team_id"] = last.team_id; a["name_key"] = last.name_key; a["name"] = last.name; a["last_tip"] = last.tip
    return a[["rating", "pm36", "usg", "team_id", "name_key", "name", "last_tip"]]


# median minutes ratio vs pre-absence average, by games missed (2025-26 player logs; first/second/third game back)
RETURN_FACTOR = [{"3-5": .874, "6-10": .811, "11+": .75}, {"3-5": .921, "6-10": .874, "11+": .85}, {"3-5": .933, "6-10": .949, "11+": .88}]


def _gb(k):
    return "3-5" if k <= 5 else "6-10" if k <= 10 else "11+"


def rotation(pt_hist: pd.DataFrame, team_id: int, team_tips: list, ratings: pd.DataFrame, rp: pd.DataFrame = None):
    """Expected-minutes table for a team from its last 10 games (past only)."""
    last10 = team_tips[-10:]
    h = pt_hist[(pt_hist.team_id == team_id) & pt_hist.tip.isin(last10)]
    if h.empty:
        return pd.DataFrame()
    cur = ratings[ratings.team_id == team_id].index  # players whose latest team is this team
    h = h[h.athlete_id.isin(cur)]
    grp = h.groupby("athlete_id")
    played = grp.played.sum(); cdnp = grp.coach_dnp.sum()
    mp = h[h.played].groupby("athlete_id")["min"].apply(lambda s: s.tail(5).mean())
    starts = h[h.played].groupby("athlete_id").starter.mean()
    last_game = team_tips[-1]
    in_last = h[(h.tip == last_game)].set_index("athlete_id")
    r = pd.DataFrame({"played": played, "coach_dnp": cdnp}).join(mp.rename("min_when_played")).fillna(0)
    r["role"] = r.played / (r.played + r.coach_dnp).clip(lower=1)
    r["exp_min"] = r.min_when_played * r.role
    r["start_rate"] = starts.reindex(r.index).fillna(0)
    r["started_last"] = in_last.starter.reindex(r.index).fillna(False).astype(bool) if len(in_last) else False
    r["played_last"] = in_last.played.reindex(r.index).fillna(False).astype(bool) if len(in_last) else False
    r["missed_recent"] = 5 - h[h.tip.isin(team_tips[-5:]) & h.played].groupby("athlete_id").size().reindex(r.index).fillna(0)
    # v3 expected minutes: decayed recent minutes x role x return-from-injury factor (2025-26 descriptive estimates)
    wm = h[h.played].sort_values("tip").groupby("athlete_id")["min"].apply(
        lambda x: float(np.average(x.tail(5).values, weights=0.7 ** np.arange(min(5, len(x)))[::-1])))
    r["exp_min2"] = wm.reindex(r.index).fillna(0) * r.role
    pos = {t: i for i, t in enumerate(last10)}
    nT = len(last10)
    fac = {}
    for aid, x in h[h.played].groupby("athlete_id"):
        idx = sorted(pos[t] for t in x.tip if t in pos)
        k_missing = nT - 1 - idx[-1]                       # consecutive team games missed right now
        j, gap = 0, 0
        for a_, b_ in zip(idx[:-1][::-1], idx[1:][::-1]):  # most recent gap >= 3 within window
            j += 1
            if b_ - a_ - 1 >= 3:
                gap = b_ - a_ - 1; break
        f = 1.0
        if k_missing >= 3:      # would be first game back
            f = RETURN_FACTOR[0][_gb(k_missing)]
        elif gap >= 3 and j <= 2:
            f = RETURN_FACTOR[j][_gb(gap)]
        fac[aid] = f
    r["return_factor"] = pd.Series(fac).reindex(r.index).fillna(1.0)
    r["exp_min2"] = r.exp_min2 * r.return_factor
    r = r.join(ratings[["rating", "usg", "name_key", "name", "last_tip"]])
    r["new_to_team"] = r.played < 10  # proxy for recent acquisition / call-up (within window)
    if rp is not None and len(rp):
        for c in rp.columns:
            r["rp_" + c] = rp[c].reindex(r.index)
    return r[r.exp_min > 2].sort_values("exp_min", ascending=False)


def availability(rot: pd.DataFrame, inj: pd.DataFrame) -> pd.Series:
    """Probability each rotation player plays, from injury snapshot (team-filtered). Not listed -> 0.98."""
    p = pd.Series(0.98, index=rot.index)
    if inj is not None and len(inj):
        st = dict(zip(inj.name_key, inj.status))
        for aid, nk in rot.name_key.items():
            s = st.get(nk)
            if s in STATUS_P:
                p[aid] = STATUS_P[s]
    return p


def strength_scenarios(rot: pd.DataFrame, p: pd.Series, rng, nsim=NSIM):
    """Monte-Carlo availability scenarios -> distribution of rotation strength (minutes-weighted rating,
    minutes renormalised to 240 with replacement-level fill)."""
    if rot.empty:
        return dict(str_full=np.nan, str_exp=np.nan, str_sd=np.nan, str_missing=np.nan)
    m = rot.exp_min.values; r = rot.rating.values; pv = p.reindex(rot.index).values

    def strength(mask):
        mm = m * mask
        tot = mm.sum(axis=-1, keepdims=True)
        scale = np.minimum(240.0 / np.clip(tot, 1, None), 1.6)  # others absorb minutes, capped
        mm = mm * scale
        fill = np.clip(240.0 - mm.sum(axis=-1), 0, None)
        return ((mm * r).sum(axis=-1) + fill * REPL) / 240.0

    full = float(strength(np.ones((1, len(m))))[0])
    mask = (rng.random((nsim, len(m))) < pv).astype(float)
    sims = strength(mask)
    out = dict(str_full=full, str_exp=float(sims.mean()), str_sd=float(sims.std()), str_missing=full - float(sims.mean()))
    # v2: RAPM-based rotation strength on the SAME scenario draws (does not alter v1 outputs)
    for col in [c for c in rot.columns if c.startswith("rp_") and c[3:5] in ("o_", "d_")]:
        rr = rot[col].fillna(0.0).values

        def st2(mk):
            mm = m * mk
            tot = mm.sum(axis=-1, keepdims=True)
            mm = mm * np.minimum(240.0 / np.clip(tot, 1, None), 1.6)
            fill = np.clip(240.0 - mm.sum(axis=-1), 0, None)
            return ((mm * rr).sum(axis=-1) + fill * RAPM_REPL / 2) / 48.0   # team pts/100 contribution (5 slots)
        f_ = float(st2(np.ones((1, len(m))))[0]); sm = st2(mask)
        out[f"{col}_full"] = f_; out[f"{col}_exp"] = float(sm.mean()); out[f"{col}_sd"] = float(sm.std())
    return out


# ------------------------------------------------------------------ main entry
ROLL_COLS = ["net", "ortg", "drtg", "pace", "efg", "opp_efg", "ts", "tov_pct", "opp_tov_pct", "orb_pct", "drb_pct",
             "ftr", "opp_ftr", "fg3a_rate", "fg3_pct", "opp_fg3_pct", "opp_fg3a_rate", "paint100", "opp_paint100",
             "fb100", "opp_fb100", "margin", "bench_pts", "pts", "opp_pts"]


def v3_scenarios(rot, p, lineup=None, nsim=NSIM):
    """v3 rotation strength: exp_min2 (+ live confirmed-starter / Rotowire-out adjustments), separate RNG stream."""
    m2 = rot.exp_min2.values.copy(); pv = p.reindex(rot.index).values.copy()
    if lineup:
        from .ingest.injuries import base_name_key
        for i, nm in enumerate(rot.name.values):
            st = lineup.get(base_name_key(nm))
            if st is None:
                continue
            if st.get("pct") == 0:
                pv[i] = 0.0
            if st.get("starter") and st.get("confirmed"):
                m2[i] = max(m2[i], 28.0); pv[i] = max(pv[i], 0.97)
    rng = np.random.default_rng(int(abs(hash(tuple(rot.index))) % 2**31))
    mask = (rng.random((nsim, len(m2))) < pv).astype(float)
    out = {}
    cols = {"v3_str": ("rating", REPL, 240.0), "v3_rgo": ("rp_o_30", RAPM_REPL / 2, 48.0), "v3_rgd": ("rp_d_30", RAPM_REPL / 2, 48.0),
            "v3_rso": ("rp_so", RAPM_REPL / 2, 48.0), "v3_rsd": ("rp_sd", RAPM_REPL / 2, 48.0)}
    for k, (col, repl, den) in cols.items():
        if col not in rot:
            continue
        rr = rot[col].fillna(0.0).values

        def st(mk):
            mm = m2 * mk
            tot = mm.sum(axis=-1, keepdims=True)
            mm = mm * np.minimum(240.0 / np.clip(tot, 1, None), 1.6)
            fill = np.clip(240.0 - mm.sum(axis=-1), 0, None)
            return ((mm * rr).sum(axis=-1) + fill * repl) / den
        sm = st(mask); full = float(st(np.ones((1, len(m2))))[0])
        out[f"{k}_exp"] = float(sm.mean()); out[f"{k}_sd"] = float(sm.std()); out[f"{k}_missing"] = full - float(sm.mean())
    out["v3_return_min"] = float(((rot.return_factor < 1) * rot.exp_min2 * p.reindex(rot.index)).sum())
    return out


def _team_block(tid, abbr, game, tgh, adj, ratings, pt_hist, inj_team, rng, elo, rp=None, lineup=None):
    th = tgh[tgh.team_id == tid]
    cs = th[th.season == game.season]
    f = {}
    f["elo"] = elo
    a = adj.loc[tid] if tid in adj.index else pd.Series({"adj_o": 0, "adj_d": 0, "adj_net": 0, "adj_pace": 0})
    f.update({k: float(a[k]) for k in ("adj_o", "adj_d", "adj_net", "adj_pace")})
    n = len(cs)
    f["gp"] = n
    f["ppg"] = float(cs.pts.mean()) if n else np.nan   # display only (raw season-to-date PPG)
    f["win_pct"] = (cs.win.sum() + 2) / (n + 4)
    prev = th[th.season == game.season - 1]
    for c in ROLL_COLS:
        prior = prev[c].mean() if len(prev) else tgh[c].mean()
        f[f"szn_{c}"] = (cs[c].sum() + 8 * prior) / (n + 8) if n else prior   # shrunk season-to-date
        for w in (5, 10, 20):
            if c in ("net", "ortg", "drtg", "pace", "efg", "opp_efg", "margin", "tov_pct", "orb_pct", "fg3_pct"):
                f[f"r{w}_{c}"] = th[c].tail(w).mean() if len(th) else np.nan
    side = "is_home"
    venue = cs[cs[side] == (1 if abbr == game.home else 0)]
    f["venue_net"] = (venue.net.sum() + 5 * f["szn_net"]) / (len(venue) + 5)
    # schedule strength
    f["sos"] = float(adj.reindex(cs.opp_id).adj_net.mean()) if n and len(adj) else 0.0
    f["sos_r10"] = float(adj.reindex(th.opp_id.tail(10)).adj_net.mean()) if len(th) and len(adj) else 0.0
    f["margin_sd20"] = th.margin.tail(20).std() if len(th) > 3 else np.nan
    close = cs[cs.margin.abs() <= 5]
    f["close_win_pct"] = (close.win.sum() + 1) / (len(close) + 2)
    f["ot_rate"] = (th.reg_periods.tail(40) > 4).mean() if len(th) else 0.06
    # rest / travel
    loc = location(game.home, game.neutral, game.venue_city)
    if len(th):
        last = th.iloc[-1]
        days = (game.tip.tz_convert("America/New_York").normalize() - last.tip.tz_convert("America/New_York").normalize()).days
        f["rest_days"] = min(days - 1, 7)
        f["b2b"] = int(days == 1)
        f["travel_km"] = km((last.lat, last.lon), loc)
        f["tz_change"] = loc[2] - last.tz
        t7 = th[th.tip > game.tip - pd.Timedelta(days=7)]
        f["games_last7"] = len(t7)
        f["games_last4"] = len(th[th.tip > game.tip - pd.Timedelta(days=4)])
        f["km_last7"] = 0.0
        road = 0
        for v in th.is_home.values[::-1]:
            if v == 1: break
            road += 1
        f["road_streak"] = road
    else:
        f.update(rest_days=7, b2b=0, travel_km=0.0, tz_change=0, games_last7=0, games_last4=0, km_last7=0.0, road_streak=0)
    # players / availability
    tips = list(th.tip.values)
    rot = rotation(pt_hist, tid, [pd.Timestamp(x, tz="UTC") if not isinstance(x, pd.Timestamp) else x for x in tips], ratings, rp) if tips else pd.DataFrame()
    if len(rot):
        p = availability(rot, inj_team)
        f.update(strength_scenarios(rot, p, rng))
        f.update(v3_scenarios(rot, p, lineup))
        top = rot.sort_values("rating", ascending=False).head(3)
        f["star_avail"] = float(p.reindex(top.index[:1]).iloc[0])
        f["top3_avail"] = float(p.reindex(top.index).mean())
        f["rot_min_out"] = float(((1 - p) * rot.exp_min).sum())
        f["n_questionable"] = int(((p > 0.2) & (p < 0.95)).sum())
        f["n_out"] = int((p <= 0.2).sum())
        st = rot.assign(p=p).query("p >= 0.5").head(5)
        f["starters_rating"] = float(st.rating.mean())
        if "rp_o_30" in rot:
            net = (rot.rp_o_30.fillna(0) + rot.rp_d_30.fillna(0))
            f["starters_rapm"] = float(net.reindex(st.index).sum())
            bn = rot.assign(p=p, net=net).query("p >= 0.5").iloc[5:]
            f["bench_rapm"] = float((bn.net * bn.exp_min).sum() / max(bn.exp_min.sum(), 1)) if len(bn) else RAPM_REPL
            top = net.sort_values(ascending=False).index[:2]
            f["rapm_top2_avail"] = float(p.reindex(top).mean())
        f["lineup_continuity"] = float(st.started_last.mean())
        bench = rot.assign(p=p).query("p >= 0.5").iloc[5:]
        f["bench_rating"] = float((bench.rating * bench.exp_min).sum() / max(bench.exp_min.sum(), 1)) if len(bench) else REPL
        f["returning_min"] = float((rot.exp_min * p * (rot.missed_recent >= 3)).sum())
        f["new_player_min"] = float((rot.exp_min * p * rot.new_to_team).sum())
        f["top_usg_avail"] = float(p.reindex(rot.sort_values("usg", ascending=False).index[:1]).iloc[0])
        f["inj_report_listed"] = int(inj_team is not None and len(inj_team) > 0)
        f["_injuries"] = [(rot.name[i], (inj_team.set_index("name_key").status.get(rot.name_key[i], "")) if inj_team is not None and len(inj_team) else "", round(float(rot.exp_min[i]), 1), round(float(rot.rating[i]), 2))
                          for i in rot.index if p[i] < 0.95]
    else:
        f.update(str_full=np.nan, str_exp=np.nan, str_sd=np.nan, str_missing=np.nan, star_avail=np.nan, top3_avail=np.nan,
                 rot_min_out=np.nan, n_questionable=0, n_out=0, starters_rating=np.nan, lineup_continuity=np.nan,
                 bench_rating=np.nan, returning_min=0.0, new_player_min=0.0, top_usg_avail=np.nan, inj_report_listed=0, _injuries=[])
    return f


def features_for_slate(slate: pd.DataFrame, tg: pd.DataFrame, pt: pd.DataFrame, elo_pre: dict,
                       inj: pd.DataFrame, cutoff_date: str, seed=0, with_rapm=True, stints=None, lineups=None) -> pd.DataFrame:
    """slate: games of a single date. Uses only rows with game_date < cutoff_date."""
    tgh = tg[tg.game_date < cutoff_date]
    pth = pt[pt.game_date < cutoff_date]
    asof = pd.Timestamp(cutoff_date, tz="America/New_York").tz_convert("UTC")
    adj = adjusted_ratings(tgh, asof)
    ratings = player_ratings(pth, asof)
    rp = rapm(pth, tgh, asof) if with_rapm else None
    if with_rapm and stints is not None:
        sr = rapm_stint(stints, tg.drop_duplicates("game_id").set_index("game_id").tip, asof)
        if len(sr):
            rp = rp.join(sr, how="outer") if rp is not None and len(rp) else sr
    rows = []
    for gm in slate.itertuples(index=False):
        rng = np.random.default_rng(seed + int(gm.game_id) % 100000)
        row = {"game_id": gm.game_id}
        for side, tid, abbr, name in (("h", gm.home_id, gm.home, gm.home_name), ("a", gm.away_id, gm.away, gm.away_name)):
            it = None
            ij = inj.get(gm.game_id) if isinstance(inj, dict) else inj
            if ij is not None and len(ij):
                inj_ = ij
                key = "".join(ch for ch in str(name).lower() if ch.isalnum())
                it = inj_[inj_.team_key == key]
            e = elo_pre.get(gm.game_id, (1505, 1505))[0 if side == "h" else 1]
            lu = (lineups or {}).get(abbr)
            fb = _team_block(tid, abbr, gm, tgh, adj, ratings, pth, it, rng, e, rp, lu)
            row.update({f"{side}_{k}": v for k, v in fb.items()})
        rows.append(row)
    f = pd.DataFrame(rows)
    if f.empty:
        return f
    # context
    s = slate.set_index("game_id").loc[f.game_id]
    f["neutral"] = s.neutral.values.astype(int)
    f["playoffs"] = (s.season_type.values == 3).astype(int)
    f["playin"] = (s.season_type.values == 5).astype(int)
    f["nba_cup"] = s.nba_cup.values.astype(int)
    f["season_stage"] = (f.h_gp + f.a_gp) / 2
    # v2 matchup + possession-level expected scoring (additive columns)
    mu_o = float(adj.mu_o.iloc[0]) if len(adj) else 113.0
    mu_p = float(adj.mu_pace.iloc[0]) if len(adj) else 99.0
    f["exp_pace"] = mu_p + (f.h_adj_pace + f.a_adj_pace) / 2
    hca = np.where(f.neutral == 1, 0.0, 1.0)
    f["h_exp_ortg"] = mu_o + f.h_adj_o - f.a_adj_d + hca
    f["a_exp_ortg"] = mu_o + f.a_adj_o - f.h_adj_d - hca
    for sd in ("h", "a"):
        if f"{sd}_rp_o_30_exp" in f:
            o = "a" if sd == "h" else "h"
            f[f"{sd}_exp_ortg_rapm"] = f[f"{sd}_exp_ortg"] + f[f"{sd}_rp_o_30_exp"] - f[f"{o}_rp_d_30_exp"]
    f["h_exp_pts"] = f.exp_pace * f.h_exp_ortg / 100; f["a_exp_pts"] = f.exp_pace * f.a_exp_ortg / 100
    f["exp_margin_poss"] = f.h_exp_pts - f.a_exp_pts; f["exp_total_poss"] = f.h_exp_pts + f.a_exp_pts
    f["h_m3"] = f.h_szn_fg3a_rate * (f.h_szn_fg3_pct + f.a_szn_opp_fg3_pct) / 2
    f["a_m3"] = f.a_szn_fg3a_rate * (f.a_szn_fg3_pct + f.h_szn_opp_fg3_pct) / 2
    f["h_mpaint"] = (f.h_szn_paint100 + f.a_szn_opp_paint100) / 2; f["a_mpaint"] = (f.a_szn_paint100 + f.h_szn_opp_paint100) / 2
    f["h_mfb"] = (f.h_szn_fb100 + f.a_szn_opp_fb100) / 2; f["a_mfb"] = (f.a_szn_fb100 + f.h_szn_opp_fb100) / 2
    f["h_mtov"] = (f.h_szn_tov_pct + f.a_szn_opp_tov_pct) / 2; f["a_mtov"] = (f.a_szn_tov_pct + f.h_szn_opp_tov_pct) / 2
    # differentials (home minus away)
    dc = {f"d_{c}": f[f"h_{c}"] - f[f"a_{c}"] for c in [c[2:] for c in f.columns if c.startswith("h_") and not c.startswith("h__")
          and f"a_{c[2:]}" in f.columns] if f[f"h_{c}"].dtype.kind in "fiub"}
    return pd.concat([f, pd.DataFrame(dc, index=f.index)], axis=1)
