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


def features_live(date, now_utc=None, log_lineups=True):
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
    stp = PROC / "stints.parquet"
    stints = pd.read_parquet(stp) if stp.exists() else None
    from .ingest import lineups as LU
    lus = LU.snapshot(date) if log_lineups else {}
    feats = F.features_for_slate(slate, tg, pt, elo_pre, inj, date, stints=stints, lineups=lus)
    feats = feats.join(slate.set_index("game_id")[["season", "season_type", "tip", "home", "away"]], on="game_id")
    return slate, feats, ts


def predict_date(date, run_label="manual", log=True, now_utc=None):
    now_utc = now_utc or pd.Timestamp.now(tz="UTC")
    slate, feats, inj_ts = features_live(date, now_utc)
    if slate.empty:
        return pd.DataFrame()
    prod = load_production()
    pr = prod["model"].predict(feats).reset_index(drop=True)
    import pickle
    chal = {}
    for f in sorted((MODELS / "challengers").glob("*.pkl")):
        ch = pickle.load(open(f, "rb"))
        chal[ch["version"]] = ch["model"].predict(feats).reset_index(drop=True)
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
    for v, c in chal.items():
        out[f"chal::{v}::p"] = c.p_home.values; out[f"chal::{v}::m"] = c.margin.values; out[f"chal::{v}::t"] = c.total.values
    ext_all = ext[ext.game_id.isin(out.game_id)] if len(ext) else ext
    for prov in ("espn_bpi", "dunksandthrees"):
        e = ext_all[ext_all.provider == prov].set_index("game_id") if len(ext_all) else pd.DataFrame()
        out[f"{prov}_p"] = out.game_id.map(e.p_home) if len(e) else np.nan
        out[f"{prov}_hp"] = out.game_id.map(e.home_pts) if len(e) else np.nan
        out[f"{prov}_ap"] = out.game_id.map(e.away_pts) if len(e) else np.nan
    out["feats"] = [r for r in feats.to_dict("records")]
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


def render_compare(out, newest=None):
    """Plain-text table comparing all internal models and external sources; ranked by the newest model's winner prob."""
    chs = sorted({c.split("::")[1] for c in out.columns if c.startswith("chal::")})
    newest = newest or next((c for c in chs if "v3" in c), chs[-1] if chs else None)
    key = f"chal::{newest}::p" if newest else "p_home"
    o = out.assign(_rank=np.maximum(out[key], 1 - out[key])).sort_values("_rank", ascending=False)
    short = lambda v: v.split("@")[0].replace("ridge_pars_rapm30_a1000", "v2").replace("ridge_all_a1000", "all-groups").replace("ridge_pars_v3_a1000", "v3")
    lines = []
    for r in o.itertuples(index=False):
        d = r._asdict() if hasattr(r, "_asdict") else dict(zip(o.columns, r))
        d = dict(zip(o.columns, r))
        pn = d[key]; home_w = pn >= 0.5
        win = d["home_name"] if home_w else d["away_name"]
        pw = lambda p: (p if home_w else 1 - p) * 100 if p == p and p is not None else float("nan")
        tip = d["tip"].tz_convert(ET).strftime("%I:%M %p ET")
        lines.append(f"{d['away_name']} ({d['away_record']}, {d['away_ppg']:.1f} PPG) @ {d['home_name']} ({d['home_record']}, {d['home_ppg']:.1f} PPG) - {tip}")
        lines.append(f"  Projected winner (newest model {short(newest) if newest else 'v1'}): {win}")
        rows = [("v1 (production)", d["p_home"], d["home_pts_pred"], d["away_pts_pred"])]
        for c in chs:
            m, t = d[f"chal::{c}::m"], d[f"chal::{c}::t"]
            rows.append((short(c), d[f"chal::{c}::p"], (t + m) / 2, (t - m) / 2))
        rows.append(("ESPN BPI", d.get("espn_bpi_p"), d.get("espn_bpi_hp"), d.get("espn_bpi_ap")))
        rows.append(("Dunks & Threes", d.get("dunksandthrees_p"), d.get("dunksandthrees_hp"), d.get("dunksandthrees_ap")))
        rows.append(("Indep. consensus", d.get("ext_p_home"), d.get("ext_home_pts"), d.get("ext_away_pts")))
        if d.get("ext_p_home") == d.get("ext_p_home") and d.get("ext_p_home") is not None:
            rows.append(("50/50 v1+consensus", 0.5 * d["p_home"] + 0.5 * d["ext_p_home"], None, None))
            if newest:
                rows.append((f"50/50 {short(newest)}+consensus", 0.5 * pn + 0.5 * d["ext_p_home"], None, None))
        for name, p, hp, ap in rows:
            if p is None or p != p:
                lines.append(f"    {name:<24} {'n/a':>7}"); continue
            sc = "" if hp is None or hp != hp else f"  {d['away']} {ap:5.1f} - {hp:5.1f} {d['home']}  total {hp + ap:5.1f}  margin {d['home'] if hp >= ap else d['away']} {abs(hp - ap):4.1f}"
            lines.append(f"    {name:<24} {pw(p):6.1f}%{sc}")
        lines.append(f"  Availability: {d['away']}: {fmt_inj(d['away_inj'])} | {d['home']}: {fmt_inj(d['home_inj'])}")
        lines.append("")
    return "\n".join(lines)
