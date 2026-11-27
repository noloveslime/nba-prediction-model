"""Freeze a production model: config + fitted params + training window, versioned by content hash."""
import datetime as dt, hashlib, json, pickle
import pandas as pd
from .config import MODELS
from . import models as M

SELECTED = {"name": "ridge_pars_a1000", "kind": "ridge", "alpha": 1000.0,
            "groups": ["elo", "eff", "season", "rest", "players", "sos", "context"]}


def make(cfg=SELECTED):
    return M.MarginTotalModel(cfg["groups"], kind=cfg["kind"], alpha=cfg["alpha"], name=cfg["name"])


def freeze(train: pd.DataFrame, label: str, cfg=SELECTED, opt_blend_w=None, path=None):
    m = make(cfg).fit(train)
    meta = {"config": cfg, "label": label, "train_seasons": sorted(map(int, train.season.unique())),
            "train_n": int(len(train)), "train_last_date": str(train.game_date.max()),
            "frozen_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"), "opt_blend_w": opt_blend_w}
    h = hashlib.sha1(json.dumps(meta, sort_keys=True).encode()).hexdigest()[:8]
    meta["version"] = f"{cfg['name']}@{label}-{h}"
    path = path or MODELS / "production.pkl"
    with open(path, "wb") as fh:
        pickle.dump({"model": m, **meta}, fh)
    (MODELS / (path.stem + ".json")).write_text(json.dumps(meta, indent=1))
    return meta
