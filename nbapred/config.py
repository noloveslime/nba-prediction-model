from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
RAW = DATA / "raw"            # http cache (gitignored)
PROC = DATA / "processed"     # rebuilt tables (gitignored)
INJ = DATA / "injuries"       # parsed injury snapshots (committed, append-only per date)
LOGS = ROOT / "logs"          # append-only prediction/external logs (committed)
MODELS = ROOT / "models"      # frozen model configs/params (committed)
for p in (RAW, PROC, INJ, LOGS, MODELS):
    p.mkdir(parents=True, exist_ok=True)

ET = ZoneInfo("America/New_York")
# hoopR season label = ending year (2024 == 2023-24)
SEASONS = [2023, 2024, 2025, 2026, 2027]   # 2023 (2022-23) = warm-up history only, never scored
SPLIT = {2023: "warmup", 2024: "dev", 2025: "valid", 2026: "holdout", 2027: "exploratory"}
HOOPR_RAW = "https://raw.githubusercontent.com/sportsdataverse/hoopR-nba-data/main/nba"
USER_AGENT = "Mozilla/5.0 (X11; Linux x86_64) nbapred-research/0.1"
