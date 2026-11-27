"""Scheduled operation. mode=morning: update data, settle, predict, leaderboards.
mode=pregame: refresh data/injuries/external, predict remaining (untipped) games.
Every run appends; nothing is overwritten. Challengers are logged beside production."""
import datetime as dt, json, pickle, subprocess, sys
import numpy as np, pandas as pd
from .config import ROOT, ET, MODELS, LOGS
from . import pipeline, predict, settle
from .ingest import external as X, injury_backfill as IB

BRANCH = "claude/confident-davinci-hywfau"
CH_DIR = LOGS / "challengers"; CH_DIR.mkdir(parents=True, exist_ok=True)
REPORTS = ROOT / "reports" / "daily"; REPORTS.mkdir(parents=True, exist_ok=True)


def preflight():
    br = subprocess.run(["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    meta = json.loads((MODELS / "production.json").read_text())
    prod = predict.load_production()
    ok = (br == BRANCH) and (prod["version"] == meta["version"])
    print(f"preflight: branch={br} (expected {BRANCH}) production={prod['version']} ok={ok}")
    if not ok:
        sys.exit("preflight failed: wrong branch or production model mismatch")
    return prod


def log_challengers(date, feats_out):
    for f in sorted((MODELS / "challengers").glob("*.pkl")):
        ch = pickle.load(open(f, "rb"))
        _, feats, inj_ts = predict.features_live(date)
        pr = ch["model"].predict(feats)
        now = pd.Timestamp.now(tz="UTC")
        with open(CH_DIR / f"{date[:7]}.jsonl", "a") as fh:
            for gid, tip, p, m, t in zip(feats.game_id, feats.tip, pr.p_home, pr.margin, pr.total):
                if tip > now:
                    fh.write(json.dumps(dict(model_version=ch["version"], game_id=int(gid), date=date, tip=tip.isoformat(),
                                             pred_ts=now.isoformat(timespec="seconds"), p_home=float(p), margin=float(m),
                                             total=float(t), inj_report_ts=inj_ts.isoformat() if inj_ts else None)) + "\n")


def promotion_status():
    """Production vs each challenger on common settled, unseen games (latest pregame forecast each).
    Promotion requires n >= 600 and the date-blocked 95% CI of the log-loss difference entirely < 0."""
    from .metrics import paired_bootstrap
    g = pd.read_parquet(ROOT / "data/processed/games.parquet").set_index("game_id")
    rows = [json.loads(l) for f in sorted(CH_DIR.glob("*.jsonl")) for l in open(f)]
    pr = settle._preds()
    if not rows or pr.empty:
        return "Prospective challenger test: no settled games yet."
    ch = pd.DataFrame(rows); out = []
    prod = pr.sort_values("pred_ts").groupby("game_id").tail(1).set_index("game_id")
    for v, c in ch.groupby("model_version"):
        c = c.sort_values("pred_ts").groupby("game_id").tail(1).set_index("game_id")
        ids = [i for i in c.index if i in prod.index and i in g.index and g.final.get(i, False)]
        if not ids:
            out.append(f"{v}: 0/600 common settled games"); continue
        y = (g.loc[ids, "home_score"] > g.loc[ids, "away_score"]).astype(int).values
        ll = lambda p: -(y * np.log(np.clip(p, 1e-6, 1)) + (1 - y) * np.log(np.clip(1 - p, 1e-6, 1)))
        d, lo, hi = paired_bootstrap(ll(c.loc[ids, "p_home"].values), ll(prod.loc[ids, "p_home"].values), blocks=g.loc[ids, "game_date"].values)
        ready = len(ids) >= 600 and hi < 0
        out.append(f"{v}: {len(ids)}/600 common settled games; dLL vs production {d:+.4f} [{lo:+.4f},{hi:+.4f}] -> {'PROMOTION ELIGIBLE (needs owner approval)' if ready else 'not eligible'}")
    return "Prospective challenger test: " + " | ".join(out)


def run(mode="morning"):
    preflight()
    now = dt.datetime.now(ET)
    date = now.date().isoformat()
    pipeline.update(days_back=4 if mode == "morning" else 2)
    if mode == "morning":
        g = pd.read_parquet(ROOT / "data/processed/games.parquet")
        print("injury snapshots (recent):", IB.run(g[g.final & (g.game_date >= (now.date() - dt.timedelta(days=3)).isoformat())], workers=4))
    sb = predict._slate(date)
    if len(sb):
        print("external capture:", {k: v[:3:2] for k, v in X.capture(sb, date).items()})
    out = predict.predict_date(date, run_label=mode)
    if len(out):
        log_challengers(date, out)
        txt = predict.render(out, use_color=False)
        hdr = f"# NBA predictions {date} ({mode} run {now.strftime('%H:%M ET')})\n\nModel `{out.model_version.iloc[0]}`; official injury report {out.inj_report_ts.iloc[0]}. Ranked by win probability.\n\n```\n"
        (REPORTS / f"{date}_{mode}_{now.strftime('%H%M')}.md").write_text(hdr + txt + "\n```\n")
        print(predict.render(out, use_color=False))
        print(f"logged {int((out.tip > pd.Timestamp.now(tz='UTC')).sum())} pre-game predictions")
    else:
        print(f"No NBA games on {date}.")
    boards = settle.write_boards()
    if "season" in boards:
        print(boards["season"].round(4).to_string())
    print(promotion_status())
