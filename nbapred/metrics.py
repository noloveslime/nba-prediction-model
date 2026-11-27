import numpy as np, pandas as pd
from scipy.stats import norm


def score(df, pred, z=1.645):
    """df has actual margin,total,home_score,away_score,home_win. pred has margin,total,p_home,sig_m,sig_t."""
    y = df.home_win.values; p = np.clip(pred.p_home.values, 1e-6, 1 - 1e-6)
    hs = (pred.total + pred.margin) / 2; as_ = (pred.total - pred.margin) / 2
    conf = np.maximum(p, 1 - p)
    bins = np.clip(((conf - 0.5) // 0.1).astype(int), 0, 4)
    ece = 0.0
    for b in range(10):
        m = (np.floor(p * 10) == b)
        if m.any():
            ece += m.mean() * abs(p[m].mean() - y[m].mean())
    out = {
        "n": len(df),
        "acc": float(((p > 0.5) == y).mean()),
        "brier": float(((p - y) ** 2).mean()),
        "logloss": float(-(y * np.log(p) + (1 - y) * np.log(1 - p)).mean()),
        "ece": float(ece),
        "team_mae": float(np.r_[np.abs(hs - df.home_score), np.abs(as_ - df.away_score)].mean()),
        "total_mae": float(np.abs(pred.total - df.total).mean()),
        "margin_mae": float(np.abs(pred.margin - df.margin).mean()),
        "margin_cov90": float((np.abs(df.margin - pred.margin) <= z * pred.sig_m).mean()),
        "total_cov90": float((np.abs(df.total - pred.total) <= z * pred.sig_t).mean()),
    }
    for b, lab in enumerate(["50-60", "60-70", "70-80", "80-90", "90+"]):
        m = bins == b
        out[f"acc_{lab}"] = float(((p[m] > 0.5) == y[m]).mean()) if m.any() else np.nan
        out[f"n_{lab}"] = int(m.sum())
    return out


def per_game_logloss(df, pred):
    y = df.home_win.values; p = np.clip(pred.p_home.values, 1e-6, 1 - 1e-6)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def paired_bootstrap(a, b, n=2000, seed=0, blocks=None):
    """Mean difference a-b with 95% CI (a,b per-game losses). Negative = a better.
    blocks: optional per-game block ids (e.g. game date) for a block bootstrap (same-day games are correlated)."""
    rng = np.random.default_rng(seed)
    d = np.asarray(a) - np.asarray(b)
    if blocks is None:
        bs = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(n)])
    else:
        codes, uniq = pd.factorize(np.asarray(blocks))
        sums = np.bincount(codes, weights=d); cnts = np.bincount(codes)
        k = len(cnts)
        idx = rng.integers(0, k, (n, k))
        bs = sums[idx].sum(1) / cnts[idx].sum(1)
    return float(d.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def breakdown(df, pred, by):
    rows = []
    for k, idx in df.groupby(by).groups.items():
        s = score(df.loc[idx], pred.loc[idx]); s["group"] = k; rows.append(s)
    return pd.DataFrame(rows)
