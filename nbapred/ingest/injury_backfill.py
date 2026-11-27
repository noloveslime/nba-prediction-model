"""Fetch + parse official injury snapshots for each game slot. Stored per (date, kind) in data/injuries.
kind 'pregame' = latest report <= tip-60min of each distinct tip slot; 'morning' = latest <= 07:43 ET."""
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
import pandas as pd
from ..config import INJ, ET
from . import injuries as I


def _job(args):
    date, kind, target = args
    out = INJ / f"{date}_{kind}_{target.strftime('%H%M')}.parquet"
    if out.exists():
        return 0
    try:
        ts, df = I.snapshot(target) if kind == "pregame" else _morning(target)
    except Exception as e:  # corrupt pdf etc: record empty, keep going
        print("ERR", date, kind, e, file=sys.stderr)
        ts, df = None, pd.DataFrame()
    if ts is None:
        df = pd.DataFrame({"report_ts": [None]})
    df["target_ts"] = target.isoformat()
    df.attrs = {}
    df.astype(str).to_parquet(out)
    return 1


def _morning(target):
    ts, b = I.find_report(target, back_hours=14)
    if b is None:
        return None, pd.DataFrame()
    return I.snapshot(ts + timedelta(minutes=1))


def jobs_for(games: pd.DataFrame, morning=True):
    jobs = set()
    for _, r in games.iterrows():
        tip = r.tip.tz_convert(ET).to_pydatetime()
        tgt = (tip - timedelta(minutes=60)).replace(second=0, microsecond=0)
        jobs.add((r.game_date, "pregame", tgt))
        if morning:
            jobs.add((r.game_date, "morning", datetime.fromisoformat(r.game_date).replace(hour=7, minute=43, tzinfo=ET)))
    return sorted(jobs, key=lambda x: x[2])


def run(games, workers=6, morning=True):
    js = jobs_for(games, morning)
    with ThreadPoolExecutor(workers) as ex:
        n = sum(ex.map(_job, js))
    return len(js), n


def load_all() -> pd.DataFrame:
    fs = sorted(INJ.glob("*.parquet"))
    if not fs:
        return pd.DataFrame()
    d = pd.concat([pd.read_parquet(f).assign(file=f.stem) for f in fs], ignore_index=True)
    d = d[d.report_ts.notna() & (d.report_ts != "None")]
    d["kind"] = d.file.str.split("_").str[1]
    return d
