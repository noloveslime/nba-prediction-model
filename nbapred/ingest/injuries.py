"""Official NBA injury report PDFs (ak-static.cms.nba.com), timestamped snapshots.

URL formats observed (verified 2026-11-27):
  old: Injury-Report_YYYY-MM-DD_HHAM.pdf  (2023-24 .. early 2025-26, hourly)
  new: Injury-Report_YYYY-MM-DD_HH_MMPM.pdf (later 2025-26 onward, 15-minute)
Each snapshot is parsed and stored with its publication timestamp so features can be
built 'as of' any prediction time without look-ahead.
"""
import io, re
from datetime import datetime, timedelta
import pandas as pd
from ..config import ET
from ..http import get

BASE = "https://ak-static.cms.nba.com/referee/injury/Injury-Report_"
STATUS_P = {"Out": 0.0, "Doubtful": 0.15, "Questionable": 0.5, "Probable": 0.92, "Available": 1.0}


def _urls(t: datetime):
    d = t.strftime("%Y-%m-%d")
    h12 = t.strftime("%I%p")
    yield t, f"{BASE}{d}_{t.strftime('%I_%M%p')}.pdf"
    if t.minute == 0:
        yield t, f"{BASE}{d}_{h12}.pdf"


def find_report(target: datetime, back_hours: float = 4.0, live: bool = False):
    """Latest snapshot published at or before `target` (ET). Returns (ts, bytes) or (None, None)."""
    t = target.replace(minute=(target.minute // 15) * 15, second=0, microsecond=0)
    stop = target - timedelta(hours=back_hours)
    while t >= stop:
        for ts, u in _urls(t):
            b = get(u, sub="injury", ext=".pdf", allow_404=True, retries=3, timeout=30, miss_ttl=(600 if live else None))
            if b:
                return ts, b
        t -= timedelta(minutes=15)
    return None, None


COLS = [("date", 110), ("time", 195), ("matchup", 260), ("team", 420), ("player", 580), ("status", 660), ("reason", 9999)]


def parse_pdf(b: bytes) -> pd.DataFrame:
    import pdfplumber
    rows, cur = [], {"date": None, "time": None, "matchup": None, "team": None}
    header_ts = None
    with pdfplumber.open(io.BytesIO(b)) as pdf:
        m = re.search(r"Injury Report: (\d\d/\d\d/\d\d) (\d\d:\d\d) ?(AM|PM)", pdf.pages[0].extract_text() or "")
        if m:
            header_ts = datetime.strptime(" ".join(m.groups()), "%m/%d/%y %I:%M %p").replace(tzinfo=ET)
        for page in pdf.pages:
            words = page.extract_words(keep_blank_chars=False)
            lines = {}
            for w in words:
                lines.setdefault(round(w["top"] / 3), []).append(w)
            for _, ws in sorted(lines.items()):
                cells = {}
                for w in sorted(ws, key=lambda w: w["x0"]):
                    for c, lim in COLS:
                        if w["x0"] < lim:
                            cells[c] = (cells.get(c, "") + " " + w["text"]).strip()
                            break
                if "player" in cells and cells["player"] == "PlayerName":
                    continue
                for c in ("date", "time", "matchup", "team"):
                    if c in cells:
                        cur[c] = cells[c]
                        if c == "matchup":
                            cur["team"] = cells.get("team", cur["team"])
                if "player" in cells and "," in cells["player"] and "status" in cells:
                    rows.append({**cur, "player": cells["player"], "status": cells["status"].split()[0],
                                 "reason": cells.get("reason", "")})
                elif "team" in cells and "NOTYETSUBMITTED" in cells.get("player", "").replace(" ", "").upper():
                    rows.append({**cur, "player": None, "status": "NOT_SUBMITTED", "reason": ""})
    df = pd.DataFrame(rows)
    df.attrs["header_ts"] = header_ts
    if len(df):
        df["status"] = df["status"].where(df["status"].isin(list(STATUS_P) + ["NOT_SUBMITTED"]), "Unknown")
    return df


def pdf_name_key(name: str) -> str:
    """'SmithJr.,Jabari' -> 'jabarismithjr' (matches espn_name_key)."""
    if not name or "," not in name:
        return ""
    last, first = name.split(",", 1)
    return re.sub(r"[^a-z]", "", (first + last).lower())


def espn_name_key(name: str) -> str:
    return re.sub(r"[^a-z]", "", str(name).lower())


def base_name_key(name: str) -> str:
    """Name key without generational suffixes (Jr., Sr., II, III, IV) -- Rotowire omits them."""
    n = re.sub(r"(?i)[\s,]+(jr|sr|ii|iii|iv|v)\.?$", "", str(name).strip())
    return espn_name_key(n)


TEAM_KEY = {}  # filled lazily: squashed full team name -> espn abbreviation


def snapshot(target: datetime, live: bool = False, back_hours: float = 4.0):
    ts, b = find_report(target, back_hours=back_hours, live=live)
    if b is None:
        return None, pd.DataFrame()
    df = parse_pdf(b)
    # publication time = later of filename slot and the PDF header time (conservative vs leakage)
    hts = df.attrs.get("header_ts")
    ts = max(ts, hts) if hts else ts
    if len(df) == 0:
        df = pd.DataFrame(columns=["date", "time", "matchup", "team", "player", "status", "reason"])
    df["report_ts"] = ts.isoformat()
    df["name_key"] = df["player"].map(pdf_name_key)
    df["team_key"] = df["team"].fillna("").str.replace(r"[^A-Za-z0-9]", "", regex=True).str.lower()
    return ts, df
