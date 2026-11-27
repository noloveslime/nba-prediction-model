"""External NBA forecasts -- BENCHMARKS ONLY. Never used as model inputs.

Capture is prospective: each record carries capture_ts (UTC) and is admissible as a
'verified pregame' forecast only if capture_ts < tip. Provider-hosted archives fetched
after the fact are stored with archive=True and reported separately.
Classification (see SOURCE_REGISTRY.md): independent | market_assisted | undisclosed.
"""
import datetime as dt, hashlib, html, json, re
import pandas as pd
from ..config import LOGS
from ..http import get
from . import espn

PROVIDERS = {
    "espn_bpi":     {"class": "independent", "scores": True,  "note": "ESPN BPI matchup predictor; team-efficiency power index, no betting-line input described"},
    "forecastcard": {"class": "independent", "scores": True,  "note": "States team pace/ORtg/DRtg ratings from games + official injury report + B2B; market shown separately"},
    "podiumoracle": {"class": "independent", "scores": False, "note": "States rating model fit only on past results; market used only as comparison"},
    "dratings":     {"class": "undisclosed", "scores": True,  "note": "Donchess Inference Index; inputs (incl. market) not verified"},
    "dimers":       {"class": "undisclosed", "scores": False, "note": "Simulation model, betting-oriented; methodology not published"},
    "dunksandthrees": {"class": "independent", "scores": True, "note": "EPM player-impact model with game-day availability (stated on site); values often hidden until near tip"},
    "statvector":   {"class": "undisclosed", "scores": True,  "note": "Model line/total shown beside market; methodology page not found"},
}
EXT_DIR = LOGS / "external"; EXT_DIR.mkdir(parents=True, exist_ok=True)
UA_HTML = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/120 Safari/537.36"


def _txt(b):
    t = b.decode("utf-8", "ignore")
    t = re.sub(r"<script.*?</script>|<style.*?</style>", "", t, flags=re.S)
    return re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", t)))


def _page(url):
    import requests
    r = requests.get(url, headers={"User-Agent": UA_HTML}, timeout=40)
    r.raise_for_status()
    return r.content


def _nick(full):
    full = full.replace("LA Clippers", "Los Angeles Clippers")
    for k in ("Trail Blazers", "76ers"):
        if full.endswith(k):
            return k
    return full.split()[-1]


def _match(slate, away_txt, home_txt):
    for r in slate.itertuples():
        if _nick(r.away_name).lower() in away_txt.lower() and _nick(r.home_name).lower() in home_txt.lower():
            return r.game_id
    return None


# ---------------------------------------------------------------- parsers -> list of dict(game_id, p_home, home_pts, away_pts)
def p_espn_bpi(slate, date):
    out = []
    for r in slate.itertuples():
        b = espn.bpi_predictor(r.game_id)
        if b and b.get("p_home") is not None:
            out.append(dict(game_id=r.game_id, p_home=b["p_home"], home_pts=b["home_pts"], away_pts=b["away_pts"],
                            provider_ts=b.get("last_modified")))
    return out


def p_forecastcard(slate, date):
    t = _page("https://theforecastcard.com/nba").decode("utf-8", "ignore")
    out = []
    for card in re.split(r'<div class="game-card', t)[1:]:
        ab = re.findall(r'team-logo-fallback[^>]*>([A-Z]{2,4})<', card)
        wp = re.findall(r'team-winprob[^>]*>([\d.]+)%<', card)
        sc = re.findall(r'team-score[^>]*>([\d.]+)<', card)
        if len(ab) >= 2 and len(wp) >= 2:
            from ..build import std_abbr
            a, h = std_abbr(ab[0]), std_abbr(ab[1])
            m = slate[(slate.away == a) & (slate.home == h)]
            if len(m):
                out.append(dict(game_id=int(m.game_id.iloc[0]), p_home=float(wp[1]) / 100,
                                home_pts=float(sc[1]) if len(sc) > 1 else None, away_pts=float(sc[0]) if sc else None))
    return out


def p_podiumoracle(slate, date):
    t = _txt(_page("https://podiumoracle.com/nba"))
    out = []
    for m in re.finditer(r"([A-Z][\w.' ]+?) at ([A-Z][\w.' ]+?) (\d{1,3})% (\d{1,3})%", t):
        gid = _match(slate, m.group(1)[-25:], m.group(2))
        if gid:
            out.append(dict(game_id=gid, p_home=float(m.group(4)) / 100, home_pts=None, away_pts=None))
    return out


def p_dratings(slate, date):
    t = _txt(_page("https://www.dratings.com/predictor/nba-basketball-predictions/"))
    out = []
    pat = r"([A-Z][\w.' ]+?) \((\d+-\d+)\) ([A-Z][\w.' ]+?) \((\d+-\d+)\) ([\d.]+)% ([\d.]+)%(.{0,260}?) (\d{2,3}\.\d) (\d{2,3}\.\d) (\d{3}\.\d)"
    for m in re.finditer(pat, t):
        gid = _match(slate, m.group(1)[-25:], m.group(3))
        if gid:
            out.append(dict(game_id=gid, p_home=float(m.group(6)) / 100, away_pts=float(m.group(8)), home_pts=float(m.group(9))))
    return out


def p_dimers(slate, date):
    t = _txt(_page("https://www.dimers.com/bet-hub/nba/schedule"))
    out = []
    for m in re.finditer(r"(\d{1,2}:\d\d [AP]M ET) ([A-Z][\w ]+?) ([\d.]+)% ([A-Z][\w ]+?) ([\d.]+)% NBA", t):
        gid = _match(slate, m.group(2), m.group(4))
        if gid:
            out.append(dict(game_id=gid, p_home=float(m.group(5)) / 100, home_pts=None, away_pts=None))
    return out


def p_statvector(slate, date):
    t = _txt(_page(f"https://statvector.app/nba/predictions?date={date}"))
    out = []
    pat = r"([A-Z][\w.' ]+?) (\d{1,3})% \S+ [\d.]+ ([+−-][\d.]+) [+−-]?[\d.]+ @ ([A-Z][\w.' ]+?) (\d{1,3})% \S+ [\d.]+ ([+−-][\d.]+) .{0,30}?Model total ([\d.]+)"
    for m in re.finditer(pat, t):
        gid = _match(slate, m.group(1)[-25:], m.group(4))
        if gid:
            line = float(m.group(6).replace("−", "-")); tot = float(m.group(7)); marg = -line
            out.append(dict(game_id=gid, p_home=float(m.group(5)) / 100, home_pts=(tot + marg) / 2, away_pts=(tot - marg) / 2))
    return out


def dt_games(date):
    """Dunks & Threes embedded game data for a date -> list of dicts (home win_prob, projected scores)."""
    t = _page(f"https://dunksandthrees.com/games?date={date}").decode("utf-8", "ignore")
    out = []
    for g in re.findall(r"\{game_id:\d+,win_prob:[^}]*\}", t):
        d = {k: v.strip('"') for k, v in re.findall(r'(\w+):("[^"]*"|[^,{}]+)', g)}
        out.append(d)
    return out


def p_dunksandthrees(slate, date):
    from ..build import std_abbr
    out = []
    for d in dt_games(date):
        if d.get("win_prob") in (None, "null"):
            continue
        m = slate[(slate.home == std_abbr(d["home_alias"])) & (slate.away == std_abbr(d["away_alias"]))]
        if len(m):
            f = lambda k: None if d.get(k) in (None, "null") else float(d[k])
            out.append(dict(game_id=int(m.game_id.iloc[0]), p_home=f("win_prob"), home_pts=f("p_home_score"),
                            away_pts=f("p_away_score"), provider_ts=d.get("update_dt")))
    return out


PARSERS = {"espn_bpi": p_espn_bpi, "forecastcard": p_forecastcard, "podiumoracle": p_podiumoracle,
           "dratings": p_dratings, "dimers": p_dimers, "statvector": p_statvector,
           "dunksandthrees": p_dunksandthrees}


def _last_hashes():
    last = {}
    for f in sorted(EXT_DIR.glob("*.jsonl")):
        for line in open(f):
            r = json.loads(line)
            last[(r["provider"], r["game_id"])] = r["hash"]
    return last


def capture(slate: pd.DataFrame, date: str):
    """Append new/changed pregame forecasts. Skips games already tipped. Returns per-provider counts."""
    now = dt.datetime.now(dt.timezone.utc)
    pending = slate[slate.tip > pd.Timestamp(now)]
    last = _last_hashes()
    counts = {}
    path = EXT_DIR / f"{date[:7]}.jsonl"
    with open(path, "a") as fh:
        for prov, fn in PARSERS.items():
            try:
                recs = fn(pending, date) if len(pending) else []
                status = "ok"
            except Exception as e:
                recs, status = [], f"error: {type(e).__name__}: {str(e)[:120]}"
            n = 0
            for r in recs:
                if r["game_id"] not in set(pending.game_id):
                    continue
                payload = {k: r.get(k) for k in ("p_home", "home_pts", "away_pts")}
                h = hashlib.sha1(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:12]
                if last.get((prov, r["game_id"])) == h:
                    continue   # unchanged -> no duplicate record
                tip = pending.set_index("game_id").tip[r["game_id"]]
                rec = dict(provider=prov, cls=PROVIDERS[prov]["class"], game_id=int(r["game_id"]), date=date,
                           capture_ts=now.isoformat(timespec="seconds"), tip=tip.isoformat(), verified_pregame=bool(now < tip),
                           archive=False, hash=h, provider_ts=r.get("provider_ts"), **payload)
                fh.write(json.dumps(rec) + "\n"); n += 1
            counts[prov] = (status, len(recs), n)
    return counts


def load_external(as_of=None) -> pd.DataFrame:
    rows = [json.loads(l) for f in sorted(EXT_DIR.glob("*.jsonl")) for l in open(f)]
    d = pd.DataFrame(rows)
    if d.empty:
        return d
    d["capture_ts"] = pd.to_datetime(d.capture_ts, utc=True); d["tip"] = pd.to_datetime(d.tip, utc=True)
    d = d[d.capture_ts < d.tip]   # only pregame
    if as_of is not None:
        d = d[d.capture_ts <= pd.Timestamp(as_of)]
    return d.sort_values("capture_ts").groupby(["provider", "game_id"]).tail(1)   # latest pregame per provider-game


def consensus(ext: pd.DataFrame, cls="independent") -> pd.DataFrame:
    e = ext[ext.cls == cls]
    if e.empty:
        return pd.DataFrame(columns=["p_home", "home_pts", "away_pts", "n_providers", "providers"])
    g = e.groupby("game_id")
    return pd.DataFrame({"p_home": g.p_home.mean(), "home_pts": g.home_pts.mean(), "away_pts": g.away_pts.mean(),
                         "n_providers": g.size(), "providers": g.provider.agg(lambda s: ",".join(sorted(s)))})
