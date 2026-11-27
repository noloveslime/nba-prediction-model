"""Leakage + train/serve consistency tests."""
import numpy as np, pandas as pd, pytest
from nbapred import features as F, dataset as D
from nbapred.ingest import espn

DATE = "2025-02-03"


@pytest.fixture(scope="module")
def tables():
    return D.load_tables()


def _feats(g, tb, pb, date, inj=None):
    tg = F.team_games(g, tb, pb); pt = F.player_table(pb, g); elo, _ = F.elo_history(g)
    slate = g[g.game_date == date]
    return F.features_for_slate(slate, tg, pt, elo, inj, date).set_index("game_id").drop(columns=["h__injuries", "a__injuries"])


def test_future_data_cannot_change_features(tables):
    """Features for DATE computed with all data == computed with every game on/after DATE removed
    (scores of DATE's own games blanked)."""
    g, tb, pb = tables
    full = _feats(g, tb, pb, DATE)
    past_ids = set(g[g.game_date < DATE].game_id)
    g2 = g[g.game_date <= DATE].copy()
    m = g2.game_date == DATE
    g2.loc[m, ["home_score", "away_score"]] = np.nan; g2.loc[m, "final"] = False
    trunc = _feats(g2, tb[tb.game_id.isin(past_ids)], pb[pb.game_id.isin(past_ids)], DATE)
    num = full.select_dtypes("number").columns
    pd.testing.assert_frame_equal(full[num].sort_index(), trunc[num].sort_index(), check_dtype=False)


def test_injury_snapshots_precede_tip():
    lk = D.injury_lookup("pregame")
    g = D.load_tables()[0]
    g = g[g.final & (g.season >= 2024)].sample(300, random_state=0)
    for gm in g.itertuples(index=False):
        x = D.inj_for_game(lk, gm, "pregame")   # asserts report_ts < tip internally
        if x is not None:
            assert pd.Timestamp(x.report_ts.iloc[0]) < gm.tip


def test_train_serve_consistency(tables):
    """Live path (ESPN scoreboard slate) and historical path (hoopR schedule slate) give identical features."""
    g, tb, pb = tables
    tg = F.team_games(g, tb, pb); pt = F.player_table(pb, g); elo, _ = F.elo_history(g)
    hist = g[g.game_date == DATE]
    live = espn.scoreboard(DATE, ttl=None)
    live["game_date"] = DATE; live["nba_cup"] = live.notes.str.contains("NBA Cup|In-Season", case=False)
    live["season"] = hist.season.iloc[0]
    a = F.features_for_slate(hist, tg, pt, elo, None, DATE).set_index("game_id").sort_index()
    b = F.features_for_slate(live, tg, pt, elo, None, DATE).set_index("game_id").sort_index()
    num = [c for c in a.select_dtypes("number").columns]
    pd.testing.assert_frame_equal(a[num], b.loc[a.index, num], check_dtype=False)


def test_no_postgame_columns_in_model_inputs():
    from nbapred import models as M
    banned = ("home_score", "away_score", "margin", "total", "home_win", "periods", "ot")
    for c in M.cols_for(list(M.GROUPS)) + M.TOTAL_COLS:
        assert c not in banned


def test_v2_additions_do_not_change_v1_features(tables):
    """Frozen v1 must see identical inputs whether or not RAPM/matchup (v2) features are computed."""
    from nbapred import models as M
    g, tb, pb = tables
    tg = F.team_games(g, tb, pb); pt = F.player_table(pb, g); elo, _ = F.elo_history(g)
    slate = g[g.game_date == DATE]
    a = F.features_for_slate(slate, tg, pt, elo, None, DATE, with_rapm=False).set_index("game_id")
    b = F.features_for_slate(slate, tg, pt, elo, None, DATE, with_rapm=True).set_index("game_id")
    cols = [c for c in M.cols_for(["elo", "eff", "season", "rest", "players", "sos", "context"]) + M.TOTAL_COLS if c in a]
    pd.testing.assert_frame_equal(a[cols], b[cols], check_dtype=False)
