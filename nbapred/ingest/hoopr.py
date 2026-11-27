"""sportsdataverse hoopR-nba-data parquet files (ESPN-derived), cached locally."""
import io
import pandas as pd
from ..config import HOOPR_RAW
from ..http import get

DATASETS = {
    "schedule": "schedules/parquet/nba_schedule_{s}.parquet",
    "team_box": "team_box/parquet/team_box_{s}.parquet",
    "player_box": "player_box/parquet/player_box_{s}.parquet",
    "xwalk_sched": "crosswalk/parquet/nba_schedule_crosswalk_{s}.parquet",
}


def load(name: str, season: int, refresh: bool = False) -> pd.DataFrame:
    url = f"{HOOPR_RAW}/{DATASETS[name].format(s=season)}"
    # current season refreshed at most every 3h; completed seasons cached forever
    ttl = 3 * 3600 if (refresh or season >= 2027) else None
    return pd.read_parquet(io.BytesIO(get(url, sub="hoopr", ext=".parquet", ttl=ttl)))
