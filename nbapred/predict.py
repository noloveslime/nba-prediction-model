"""Live/daily predictions with append-only logging."""
import datetime as dt, hashlib, json, pickle
import numpy as np, pandas as pd
from scipy.stats import norm
from .config import PROC, LOGS, MODELS, ET
from . import features as F, build
from .ingest import espn, injuries as I, external as X

PRED_DIR = LOGS / "predictions"; PRED_DIR.mkdir(parents=True, exist_ok=True)
PROD = MODELS / "production.pkl"


def load_production():
    with open(PROD, "rb") as fh:
        return pickle.load(fh)


def _slate(date):
    sb = espn.scoreboard(date, ttl=300)
    if sb.empty:
        return sb
    sb["game_date"] = date
    sb["final"] = sb.status.eq("STATUS_FINAL")
    sb["nba_cup"] = sb.notes.str.contains("NBA Cup|In-Season", case=False)
    sb["season"] = sb.season.where(sb.season > 0, int(date[:4]) + (1 if int(date[5:7]) >= 8 else 0))
    return sb


def live_injuries(now_et):
    ts, df = I.snapshot(now_et, live=True, back_hours=30)
    return ts, df


def features_live(date, now_utc=None):
    """Exactly the historical feature function, with the latest official injury snapshot <= now."""
    now_utc = now_utc or pd.Timestamp.now(tz="UTC")
    g = pd.read_parquet(PROC / "games.parquet"); tb = pd.read_parquet(PROC / "team_box.parquet")
    pb = pd.read_parquet(PROC / "player_box.parquet")
    slate = _slate(date)
    if slate.empty:
        return slate, pd.DataFrame(), None
    # make sure slate games exist in schedule for Elo sequencing
    add = slate[~slate.game_id.isin(g.game_id)]
    if len(add):
        g = pd.concat([g, add[[c for c in g.columns if c in add]]], ignore_index=True)
    tg = F.team_games(g, tb, pb); pt = F.player_table(pb, g)
    elo_pre, _ = F.elo_history(g[g.game_date <= date])
    ts, inj = live_injuries(now_utc.tz_convert(ET).to_pydatetime())
    feats = F.features_for_slate(slate, tg, pt, elo_pre, inj, date)
    feats = feats.join(slate.set_index("game_id")[["season", "season_type", "tip", "home", "away"]], on="game_id")
    return slate, feats, ts


def predict_date(date, run_label="manual", log=True, now_utc=None):
    now_utc = now_utc or pd.Timestamp.now(tz="UTC")
    slate, feats, inj_ts = features_live(date, now_utc)
    if slate.empty:
        return pd.DataFrame()
    prod = load_production()
    pr = prod["model"].predict(feats).reset_index(drop=True)
    out = slate.set_index("game_id").loc[feats.game_id].reset_index()
    out["p_home"] = pr.p_home.values; out["margin_pred"] = pr.margin.values; out["total_pred"] = pr.total.values
    out["sig_m"] = pr.sig_m.values; out["sig_t"] = pr.sig_t.values
    out["home_pts_pred"] = (out.total_pred + out.margin_pred) / 2; out["away_pts_pred"] = (out.total_pred - out.margin_pred) / 2
    out["p_ot"] = norm.pdf(out.margin_pred / out.sig_m) / out.sig_m   # ~P(regulation tie)
    out["home_ppg"] = feats.h_ppg.values; out["away_ppg"] = feats.a_ppg.values
    out["home_inj"] = feats.h__injuries.values; out["away_inj"] = feats.a__injuries.values
    out["h_str_sd"] = feats.h_str_sd.values; out["a_str_sd"] = feats.a_str_sd.values
    ext = X.load_external(as_of=now_utc)
    cons = X.consensus(ext) if len(ext) else pd.DataFrame()
    out = out.join(cons.add_prefix("ext_"), on="game_id") if len(cons) else out.assign(ext_p_home=np.nan, ext_home_pts=np.nan, ext_away_pts=np.nan, ext_n_providers=0, ext_providers="")
    out["blend_p_home"] = np.where(out.ext_p_home.notna(), 0.5 * out.p_home + 0.5 * out.ext_p_home, np.nan)
    w = prod.get("opt_blend_w")
    out["opt_p_home"] = np.where(out.ext_p_home.notna() & (w is not None), (w or 0) * out.p_home + (1 - (w or 0)) * out.ext_p_home, np.nan)
    out["pred_ts"] = now_utc.isoformat(timespec="seconds"); out["run"] = run_label
    out["model_version"] = prod["version"]; out["inj_report_ts"] = inj_ts.isoformat() if inj_ts else None
    if log:
        _append(out, now_utc)
    return out


def _append(out, now_utc):
    """Append-only. Only games that have not tipped are logged."""
    path = PRED_DIR / f"{out.game_date.iloc[0][:7]}.jsonl"
    keep = out[out.tip > now_utc]
    with open(path, "a") as fh:
        for r in keep.itertuples():
            rec = dict(game_id=int(r.game_id), date=r.game_date, tip=r.tip.isoformat(), pred_ts=r.pred_ts, run=r.run,
                       model_version=r.model_version, inj_report_ts=r.inj_report_ts, home=r.home, away=r.away,
                       p_home=float(r.p_home), margin=float(r.margin_pred), total=float(r.total_pred),
                       home_pts=float(r.home_pts_pred), away_pts=float(r.away_pts_pred), sig_m=float(r.sig_m), sig_t=float(r.sig_t),
                       p_ot=float(r.p_ot), ext_p_home=None if pd.isna(r.ext_p_home) else float(r.ext_p_home),
                       ext_home_pts=None if pd.isna(r.ext_home_pts) else float(r.ext_home_pts),
                       ext_away_pts=None if pd.isna(r.ext_away_pts) else float(r.ext_away_pts),
                       ext_providers=r.ext_providers if isinstance(r.ext_providers, str) else "",
                       blend_p_home=None if pd.isna(r.blend_p_home) else float(r.blend_p_home),
                       opt_p_home=None if pd.isna(r.opt_p_home) else float(r.opt_p_home),
                       injuries={"home": r.home_inj, "away": r.away_inj})
            rec["hash"] = hashlib.sha1(json.dumps(rec, sort_keys=True, default=str).encode()).hexdigest()[:12]
            fh.write(json.dumps(rec, default=str) + "\n")


# ---------------------------------------------------------------- display
C = {"green": "\033[92m", "blue": "\033[94m", "yellow": "\033[93m", "red": "\033[91m", "gray": "\033[90m", "end": "\033[0m", "bold": "\033[1m"}


def color(p):
    if p is None or (isinstance(p, float) and np.isnan(p)):
        return "gray"
    return "green" if p >= .80 else "blue" if p >= .65 else "yellow" if p >= .50 else "red"


def fmt_inj(lst):
    return "; ".join(f"{n} ({s or 'avail?'})" for n, s, m, r in lst[:4] if m >= 10) or "none significant"


def render(out, use_color=True):
    c = (lambda k: C[k]) if use_color else (lambda k: "")
    rows = []
    for r in out.itertuples():
        fav_home = r.p_home >= 0.5
        pw = r.p_home if fav_home else 1 - r.p_home
        rows.append((pw, r, fav_home))
    rows.sort(key=lambda x: -x[0])
    lines = []
    for pw, r, fav_home in rows:
        winner = r.home_name if fav_home else r.away_name
        tip = r.tip.tz_convert(ET).strftime("%a %b %d %I:%M %p ET")
        lines.append(f"{c('bold')}{r.away_name} ({r.away_record}) @ {r.home_name} ({r.home_record}){c('end')}  {tip}")
        lines.append(f"  PPG: {r.away_ppg:.1f} / {r.home_ppg:.1f}")
        lines.append(f"  Model: {c(color(pw))}{winner} {pw*100:.1f}%{c('end')} | score {r.away_name.split()[-1]} {r.away_pts_pred:.1f} - "
                     f"{r.home_pts_pred:.1f} {r.home_name.split()[-1]} | total {r.total_pred:.1f} | margin {('home' if fav_home else 'away')} "
                     f"{abs(r.margin_pred):.1f} (90% PI ±{1.645*r.sig_m:.1f})")
        if not pd.isna(r.ext_p_home):
            ew = r.ext_p_home if fav_home else 1 - r.ext_p_home
            bw = r.blend_p_home if fav_home else 1 - r.blend_p_home
            sc = "" if pd.isna(r.ext_home_pts) else f" | ext score {r.ext_away_pts:.1f}-{r.ext_home_pts:.1f}"
            lines.append(f"  External independent consensus ({r.ext_providers}): {c(color(ew))}{winner} {ew*100:.1f}%{c('end')}{sc}")
            lines.append(f"  Blend 50/50: {c(color(bw))}{winner} {bw*100:.1f}%{c('end')}"
                         + ("" if pd.isna(r.opt_p_home) else f" | optimized blend {(r.opt_p_home if fav_home else 1-r.opt_p_home)*100:.1f}%"))
        else:
            lines.append(f"  External consensus: {c('gray')}unavailable{c('end')}")
        lines.append(f"  Availability: {r.away}: {fmt_inj(r.away_inj)} | {r.home}: {fmt_inj(r.home_inj)}")
        lines.append("")
    return "\n".join(lines)
