"""Settle logged predictions against final scores; leaderboards per provider and period."""
import json
import numpy as np, pandas as pd
from .config import PROC, LOGS
from .ingest import external as X
from .predict import PRED_DIR

BOARD = LOGS / "leaderboards"; BOARD.mkdir(parents=True, exist_ok=True)


def _preds():
    rows = [json.loads(l) for f in sorted(PRED_DIR.glob("*.jsonl")) for l in open(f)]
    d = pd.DataFrame(rows)
    if d.empty:
        return d
    d["pred_ts"] = pd.to_datetime(d.pred_ts, utc=True); d["tip"] = pd.to_datetime(d.tip, utc=True)
    return d[d.pred_ts < d.tip]


def entries(horizon="latest"):
    """One row per (source, game): our model, ext consensus, blends, and each provider.
    horizon='latest' = last pregame forecast; 'morning' = first forecast of the day."""
    g = pd.read_parquet(PROC / "games.parquet")
    fin = g[g.final].set_index("game_id")[["home_score", "away_score"]]
    p = _preds()
    out = []
    if len(p):
        p = p.sort_values("pred_ts").groupby("game_id").tail(1) if horizon == "latest" else p.sort_values("pred_ts").groupby("game_id").head(1)
        for src, col, hp, ap in (("our_model", "p_home", "home_pts", "away_pts"), ("ext_consensus", "ext_p_home", "ext_home_pts", "ext_away_pts"),
                                 ("blend_50_50", "blend_p_home", None, None), ("blend_optimized", "opt_p_home", None, None)):
            x = p[["game_id", "date", col] + ([hp, ap] if hp else [])].rename(columns={col: "p_home", hp: "home_pts", ap: "away_pts"} if hp else {col: "p_home"})
            x = x.dropna(subset=["p_home"]); x["source"] = src; x["cls"] = "ours" if src == "our_model" else "derived"
            out.append(x)
    chp = LOGS / "challengers"
    crow = [json.loads(l) for f in sorted(chp.glob("*.jsonl")) for l in open(f)] if chp.exists() else []
    if crow:
        c = pd.DataFrame(crow)
        c["pred_ts"] = pd.to_datetime(c.pred_ts, utc=True); c["tip"] = pd.to_datetime(c.tip, utc=True)
        c = c[c.pred_ts < c.tip].sort_values("pred_ts")
        c = c.groupby(["model_version", "game_id"]).tail(1) if horizon == "latest" else c.groupby(["model_version", "game_id"]).head(1)
        c["home_pts"] = (c.total + c.margin) / 2; c["away_pts"] = (c.total - c.margin) / 2
        c["source"] = "challenger:" + c.model_version.str.split("@").str[0]; c["cls"] = "ours"
        out.append(c[["game_id", "date", "p_home", "home_pts", "away_pts", "source", "cls"]])
    e = X.load_external()
    if len(e):
        e = e.assign(source=e.provider)[["game_id", "date", "p_home", "home_pts", "away_pts", "source", "cls"]]
        out.append(e)
    if not out:
        return pd.DataFrame()
    d = pd.concat(out, ignore_index=True).join(fin, on="game_id", how="inner")
    d["home_win"] = (d.home_score > d.away_score).astype(int)
    return d


def leaderboard(d, common=True):
    if d.empty:
        return d
    d = d.copy(); d["games_basis"] = "own"
    if common:   # identical games for every high-coverage source; sparse providers scored on their own games (n shown)
        cov = d.groupby("source").game_id.nunique()
        core = cov[cov >= 0.8 * cov.max()].index
        ok = d[d.source.isin(core)].groupby("game_id").source.nunique()
        games = ok[ok == len(core)].index
        keep = ~d.source.isin(core) | d.game_id.isin(games)
        d = d[keep]; d.loc[d.source.isin(core), "games_basis"] = "common"
    p = d.p_home.clip(1e-6, 1 - 1e-6)
    d = d.assign(correct=((p > .5) == d.home_win).astype(int), brier=(p - d.home_win) ** 2,
                 ll=-(d.home_win * np.log(p) + (1 - d.home_win) * np.log(1 - p)),
                 margin_ae=((d.home_pts - d.away_pts) - (d.home_score - d.away_score)).abs(),
                 total_ae=((d.home_pts + d.away_pts) - (d.home_score + d.away_score)).abs())
    b = d.groupby("source").agg(basis=("games_basis", "first"), n=("correct", "size"), acc=("correct", "mean"), brier=("brier", "mean"), logloss=("ll", "mean"),
                                margin_mae=("margin_ae", "mean"), total_mae=("total_ae", "mean"))
    return b.sort_values("logloss")


def write_boards():
    d = entries()
    if d.empty:
        print("no settled forecasts yet"); return {}
    d["dt"] = pd.to_datetime(d.date)
    res = {}
    last = d.dt.max()
    periods = {"daily": d[d.dt == last], "weekly": d[d.dt > last - pd.Timedelta(days=7)],
               "monthly": d[d.dt.dt.to_period("M") == last.to_period("M")], "season": d}
    md = []
    for k, x in periods.items():
        b = leaderboard(x)
        res[k] = b
        md.append(f"## {k} (through {last.date()}, common games)\n\n" + b.round(4).to_markdown() + "\n")
    (BOARD / "LEADERBOARD.md").write_text("# Leaderboards (auto-generated; settled pregame forecasts only)\n\n" + "\n".join(md))
    return res
