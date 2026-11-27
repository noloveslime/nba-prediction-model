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
