import json, subprocess, sys, pathlib
import pandas as pd
from nbapred import build, dataset as D
from nbapred.ingest import injuries as I

ROOT = pathlib.Path(__file__).resolve().parent.parent


def test_data_quality():
    g, tb, pb = D.load_tables()
    q = build.quality_report(g, tb, pb)
    assert q["final_games_missing_team_box"] == 0
    assert q["team_box_not_2_rows"] == 0
    assert q["team_box_score_mismatch"] == 0
    assert q["team_box_core_nan"] == 0
    assert q["team_games_starters_ne_5"] == 0
    assert q["player_pts_sum_mismatch"] <= 20      # known ESPN box glitches (documented)
    for s in (2024, 2025, 2026):
        assert q["by_season_final"][s] >= 1300


def test_name_keys_match():
    assert I.pdf_name_key("SmithJr.,Jabari") == I.espn_name_key("Jabari Smith Jr.")
    assert I.pdf_name_key("Antetokounmpo,Giannis") == I.espn_name_key("Giannis Antetokounmpo")


def test_cli_end_to_end_slate():
    r = subprocess.run([sys.executable, "-m", "nbapred", "slate", "--no-log", "--no-external", "--no-color"],
                       cwd=ROOT, capture_output=True, text=True, timeout=900)
    assert r.returncode == 0, r.stderr[-2000:]
    assert "NBA predictions" in r.stdout or "No NBA games" in r.stdout


def test_prediction_log_append_only_and_pregame():
    for f in (ROOT / "logs" / "predictions").glob("*.jsonl"):
        for line in open(f):
            r = json.loads(line)
            assert pd.Timestamp(r["pred_ts"]) < pd.Timestamp(r["tip"])
            assert 0 < r["p_home"] < 1


def test_holdout_lock_respected():
    from nbapred import experiments as E
    import pytest
    if E.LOCK.exists():
        with pytest.raises(RuntimeError):
            E.evaluate_holdout(None, None, "should refuse")


def test_rotowire_suffix_matching():
    from nbapred.ingest.injuries import base_name_key
    assert base_name_key("Kelly Oubre Jr.") == base_name_key("Kelly Oubre")
    assert base_name_key("Trey Murphy III") == base_name_key("Trey Murphy")
    assert base_name_key("Jaren Jackson Jr.") == "jarenjackson"
