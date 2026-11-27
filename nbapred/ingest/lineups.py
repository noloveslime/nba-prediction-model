"""Rotowire NBA lineups (free page): expected/confirmed starters and play likelihood. LIVE ONLY.
No historical archive exists, so it is never a trained feature: v3 uses it only to (a) mark confirmed starters
(minutes floor) and (b) treat a Rotowire 0%-to-play player as Out. Snapshots are logged append-only for future use."""
import datetime as dt, json, re, html
import requests
from ..config import LOGS
from ..build import std_abbr
from .injuries import base_name_key as espn_name_key  # suffix-free key (Rotowire drops Jr./III)

URL = "https://www.rotowire.com/basketball/nba-lineups.php"
LDIR = LOGS / "lineups"; LDIR.mkdir(parents=True, exist_ok=True)


def fetch():
    t = requests.get(URL, headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) Chrome/120"}, timeout=40).text
    out = {}
    for block in t.split('class="lineup is-nba"')[1:]:
        abbrs = re.findall(r'class="lineup__abbr">(\w+)<', block)[:2]
        lists = re.split(r'<ul class="lineup__list is-(?:visit|home)">', block)[1:3]
        for ab, ul in zip(abbrs, lists):
            confirmed = "is-confirmed" in ul.split("</li>")[0]
            team = {}
            main, _, mayn = ul.partition("MAY NOT PLAY")
            for i, m in enumerate(re.finditer(r'lineup__player is-pct-play-(\d+)[^"]*"[^>]*>.*?<a title="([^"]+)"', main, flags=re.S)):
                team[espn_name_key(html.unescape(m.group(2)))] = {"starter": i < 5, "confirmed": confirmed, "pct": int(m.group(1)), "name": html.unescape(m.group(2))}
            for m in re.finditer(r'lineup__player is-pct-play-(\d+)[^"]*"[^>]*>.*?<a title="([^"]+)"', mayn, flags=re.S):
                k = espn_name_key(html.unescape(m.group(2)))
                team.setdefault(k, {"starter": False, "confirmed": confirmed, "pct": int(m.group(1)), "name": html.unescape(m.group(2))})
                team[k]["pct"] = min(team[k]["pct"], int(m.group(1)))
            out[std_abbr(ab)] = team
    return out


def snapshot(date):
    try:
        lu = fetch()
    except Exception as e:
        print("rotowire lineups unavailable:", e)
        return {}
    with open(LDIR / f"{date[:7]}.jsonl", "a") as fh:
        fh.write(json.dumps({"date": date, "ts": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"), "lineups": lu}) + "\n")
    return lu
