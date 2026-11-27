"""Chronological experiments. dev=2023-24 train, valid=2024-25 score. Holdout 2025-26 is
guarded: evaluate_holdout() refuses to run twice (experiments/HOLDOUT_LOCK.json)."""
import json, datetime as dt
import numpy as np, pandas as pd
from .config import PROC, ROOT
from . import models as M
from .metrics import score, per_game_logloss, paired_bootstrap, breakdown

LOG = ROOT / "experiments" / "experiments.jsonl"
LOCK = ROOT / "experiments" / "HOLDOUT_LOCK.json"


def load(kind="pregame"):
    f = pd.read_parquet(PROC / f"features_{kind}.parquet")
    return f.sort_values("tip").reset_index(drop=True)


def log(rec):
    rec = {"ts": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"), **rec}
    with open(LOG, "a") as fh:
        fh.write(json.dumps(rec, default=float) + "\n")


def fit_score(model, train, test):
    model.fit(train)
    pred = model.predict(test)
    return score(test, pred), pred


def compare(models, train, test, ref=0, tag="", kind=""):
    res, preds = [], []
    for m in models:
        s, p = fit_score(m, train, test)
        preds.append(p); s["model"] = m.name; res.append(s)
    base = per_game_logloss(test, preds[ref])
    for s, p in zip(res, preds):
        d, lo, hi = paired_bootstrap(per_game_logloss(test, p), base, blocks=test.game_date.values)
        s.update(dll_vs_ref=d, dll_lo=lo, dll_hi=hi, ref=models[ref].name)
        log({"exp": tag, "features": kind, **{k: v for k, v in s.items()}})
    return pd.DataFrame(res), preds


def evaluate_holdout(model, df, note):
    if LOCK.exists():
        raise RuntimeError(f"Holdout already evaluated: {LOCK.read_text()}")
    train = df[df.season.isin([2024, 2025])]; test = df[df.season == 2026]
    s, pred = fit_score(model, train, test)
    LOCK.write_text(json.dumps({"ts": dt.datetime.now(dt.timezone.utc).isoformat(), "model": model.name, "note": note, "result": s}, default=float, indent=1))
    log({"exp": "HOLDOUT", "model": model.name, **s})
    return s, pred, test


def walk_forward(model_fn, df, test_season, refit="MS"):
    """Expanding-window: for each month of test_season, fit on every game before that month."""
    te = df[df.season == test_season]
    out = []
    for _, chunk in te.groupby(te.tip.dt.tz_convert("America/New_York").dt.to_period("M")):
        train = df[(df.tip < chunk.tip.min()) & (df.season >= 2024)]
        if len(train) < 250:      # dev season: skip months without enough prior games
            continue
        m = model_fn().fit(train)
        out.append(m.predict(chunk))
    pr = pd.concat(out)
    return te.loc[pr.index], pr


def compare_wf(model_fns, df, test_season, tag, kind, ref=0):
    res, preds = [], []
    for name, fn in model_fns:
        te, p = walk_forward(fn, df, test_season)
        s = score(te, p); s["model"] = name; res.append(s); preds.append(p)
    base = per_game_logloss(te, preds[ref])
    for s, p in zip(res, preds):
        d, lo, hi = paired_bootstrap(per_game_logloss(te, p), base, blocks=te.game_date.values)
        s.update(dll_vs_ref=d, dll_lo=lo, dll_hi=hi, ref=model_fns[ref][0])
        log({"exp": tag, "features": kind, "protocol": f"walk_forward_monthly:{test_season}", **s})
    return pd.DataFrame(res), preds, te
