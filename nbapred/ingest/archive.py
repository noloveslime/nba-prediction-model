"""Retrospective provider-attested archives (NOT verified pregame captures). Reported separately."""
import json
from concurrent.futures import ThreadPoolExecutor
import pandas as pd
from ..config import LOGS
from . import espn

ARCH = LOGS / "external_archive"; ARCH.mkdir(parents=True, exist_ok=True)


def espn_bpi_archive(game_ids):
    path = ARCH / "espn_bpi.jsonl"
    done = {json.loads(l)["game_id"] for l in open(path)} if path.exists() else set()
    todo = [g for g in game_ids if g not in done]
    with ThreadPoolExecutor(8) as ex:
        res = list(ex.map(lambda g: (g, espn.bpi_predictor(g, ttl=None)), todo))
    with open(path, "a") as fh:
        for g, b in res:
            fh.write(json.dumps({"game_id": int(g), "provider": "espn_bpi", "archive": True, "verified_pregame": False,
                                 **(b or {"p_home": None})}) + "\n")
    return len(todo)


def load(provider="espn_bpi"):
    p = ARCH / f"{provider}.jsonl"
    return pd.DataFrame([json.loads(l) for l in open(p)]) if p.exists() else pd.DataFrame()


def dunksandthrees_archive(dates, games):
    """Retrospective D&T values for past dates (update_dt may be at/after tip -> never 'verified')."""
    from .external import dt_games
    from ..build import std_abbr
    path = ARCH / "dunksandthrees.jsonl"
    done = {json.loads(l)["date"] for l in open(path)} if path.exists() else set()
    n = 0
    with open(path, "a") as fh:
        for d in [x for x in dates if x not in done]:
            day = games[games.game_date == d]
            try:
                rows = dt_games(d)
            except Exception as e:
                print("dt archive fail", d, e); continue
            for r in rows:
                m = day[(day.home == std_abbr(r["home_alias"])) & (day.away == std_abbr(r["away_alias"]))]
                if len(m) and r.get("win_prob") not in (None, "null"):
                    fh.write(json.dumps({"game_id": int(m.game_id.iloc[0]), "date": d, "provider": "dunksandthrees", "archive": True,
                                         "verified_pregame": False, "p_home": float(r["win_prob"]),
                                         "home_pts": float(r["p_home_score"]), "away_pts": float(r["p_away_score"]),
                                         "update_dt": r.get("update_dt")}) + "\n"); n += 1
            fh.write("") 
    return n
