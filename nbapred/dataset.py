"""Historical feature matrix = repeated application of the live feature function, date by date."""
import time
import numpy as np, pandas as pd
from .config import PROC, ET
from . import features as F
from .ingest import injury_backfill as IB


def load_tables():
    g = pd.read_parquet(PROC / "games.parquet")
    tb = pd.read_parquet(PROC / "team_box.parquet")
    pb = pd.read_parquet(PROC / "player_box.parquet")
    return g, tb, pb


def injury_lookup(kind="pregame"):
    """(game_date, target HHMM) -> snapshot df. Only report_ts strictly before tip is admissible."""
    d = IB.load_all()
    if d.empty:
        return {}
    d = d[d.kind == kind]
    return {f: x for f, x in d.groupby("file")}


def inj_for_game(lk, gm, kind):
    if kind == "none" or not lk:
        return None
    tip = gm.tip.tz_convert(ET)
    if kind == "pregame":
        tgt = (tip - pd.Timedelta(minutes=60)).strftime("%H%M")
        x = lk.get(f"{gm.game_date}_pregame_{tgt}")
    else:
        x = lk.get(f"{gm.game_date}_morning_0743")
    if x is None or x.empty:
        return None
    ts = pd.Timestamp(x.report_ts.iloc[0])
    assert ts < gm.tip, f"injury snapshot after tip {gm.game_id}"
    return x


def build(kind="pregame", seasons=None, verbose=True, tag="", stints=None):
    g, tb, pb = load_tables()
    tg = F.team_games(g, tb, pb)
    pt = F.player_table(pb, g)
    elo_pre, _ = F.elo_history(g)
    lk = injury_lookup(kind) if kind != "none" else {}
    target = g[(g.season_type != 1) & g.final & (g.season >= 2024)]
    if seasons:
        target = target[target.season.isin(seasons)]
    out, t0 = [], time.time()
    for date, slate in target.groupby("game_date"):
        inj = {gm.game_id: inj_for_game(lk, gm, kind) for gm in slate.itertuples(index=False)}
        out.append(F.features_for_slate(slate, tg, pt, elo_pre, inj, date, stints=stints))
    f = pd.concat(out, ignore_index=True)
    lab = g.set_index("game_id")[["season", "season_type", "game_date", "tip", "home", "away", "home_score",
                                   "away_score", "split", "periods"]]
    f = f.join(lab, on="game_id")
    f["margin"] = f.home_score - f.away_score
    f["total"] = f.home_score + f.away_score
    f["home_win"] = (f.margin > 0).astype(int)
    f["ot"] = (f.periods > 4).astype(int)
    f["inj_kind"] = kind
    f = f.copy()
    if verbose:
        print(f"built {len(f)} rows in {time.time()-t0:.0f}s")
    keep = [c for c in f.columns if not c.endswith("__injuries")]
    f[keep].to_parquet(PROC / f"features_{kind}{tag}.parquet")
    return f[keep]
