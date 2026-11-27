"""Model zoo. Every model maps a feature frame -> (margin_mu, total_mu, p_home).
Win probability from margin models uses a Normal with sigma fitted on training residuals,
inflated by availability-scenario variance (sigma^2 + b^2 * (h_str_sd^2 + a_str_sd^2))."""
import json
import numpy as np, pandas as pd
from scipy.stats import norm
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer

GROUPS = {
    "elo": ["d_elo"],
    "eff": ["d_adj_net", "d_adj_o", "d_adj_d", "h_adj_pace", "a_adj_pace"],
    "season": ["d_szn_net", "d_win_pct", "d_szn_ortg", "d_szn_drtg", "d_szn_efg", "d_szn_opp_efg", "d_szn_tov_pct",
               "d_szn_opp_tov_pct", "d_szn_orb_pct", "d_szn_drb_pct", "d_szn_ftr", "d_szn_opp_ftr", "d_szn_ts"],
    "rolling": [f"d_r{w}_{c}" for w in (5, 10, 20) for c in ("net", "margin", "ortg", "drtg", "efg")],
    "venue": ["h_venue_net", "a_venue_net"],
    "sos": ["d_sos", "d_sos_r10"],
    "rest": ["d_rest_days", "h_b2b", "a_b2b", "h_travel_km", "a_travel_km", "h_tz_change", "a_tz_change",
             "d_games_last7", "d_games_last4", "a_road_streak"],
    "players": ["d_str_exp", "d_str_full", "d_str_missing", "h_str_sd", "a_str_sd", "d_star_avail", "d_top3_avail",
                "d_rot_min_out", "d_n_out", "d_n_questionable", "d_starters_rating", "d_lineup_continuity",
                "d_bench_rating", "d_returning_min", "d_new_player_min", "d_top_usg_avail"],
    "style": ["d_szn_fg3a_rate", "d_szn_fg3_pct", "d_szn_opp_fg3_pct", "d_szn_paint100", "d_szn_opp_paint100",
              "d_szn_fb100", "d_szn_opp_fb100", "d_szn_bench_pts"],
    "context": ["neutral", "playoffs", "playin", "nba_cup", "season_stage"],
    "consistency": ["d_margin_sd20", "d_close_win_pct", "h_ot_rate", "a_ot_rate"],
    # v2 groups
    "rapm10": ["d_rp_o_10_exp", "d_rp_d_10_exp", "h_rp_o_10_sd", "a_rp_o_10_sd"],
    "rapm30": ["d_rp_o_30_exp", "d_rp_d_30_exp", "d_starters_rapm", "d_bench_rapm", "d_rapm_top2_avail"],
    "rapm100": ["d_rp_o_100_exp", "d_rp_d_100_exp"],
    "rapm_missing": ["d_rp_o_30_full", "d_rp_d_30_full"],
    "matchup": ["d_m3", "d_mpaint", "d_mfb", "d_mtov", "exp_margin_poss"],
}
GROUPS["v3"] = ["d_v3_str_exp", "d_v3_str_missing", "d_v3_rgo_exp", "d_v3_rgd_exp", "d_v3_rso_exp", "d_v3_rsd_exp",
                 "h_v3_rso_sd", "a_v3_rso_sd", "d_v3_return_min"]
TOTAL_COLS_V2 = ["exp_total_poss", "h_exp_pts", "a_exp_pts", "exp_pace", "h_exp_ortg_rapm", "a_exp_ortg_rapm",
                 "h_m3", "a_m3", "h_mpaint", "a_mpaint", "h_mfb", "a_mfb", "h_mtov", "a_mtov",
                 "h_rp_o_30_exp", "a_rp_o_30_exp", "h_rp_d_30_exp", "a_rp_d_30_exp"]
TOTAL_COLS = ["h_adj_pace", "a_adj_pace", "h_adj_o", "a_adj_o", "h_adj_d", "a_adj_d", "h_szn_pace", "a_szn_pace",
              "h_r10_pace", "a_r10_pace", "h_szn_pts", "a_szn_pts", "h_szn_opp_pts", "a_szn_opp_pts",
              "h_r10_ortg", "a_r10_ortg", "h_r10_drtg", "a_r10_drtg", "h_str_exp", "a_str_exp", "season_stage",
              "playoffs", "h_b2b", "a_b2b"]


def cols_for(groups):
    return [c for g in groups for c in GROUPS[g]]


def _lin(alpha=10.0):
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), Ridge(alpha=alpha))


class MarginTotalModel:
    """Ridge (or LightGBM) for margin and total; Normal for win prob."""

    def __init__(self, groups, kind="ridge", alpha=10.0, name=None, var_from_avail=True, sigma_mode="resid",
                 total_cols=None, total_alpha=10.0):
        self.groups, self.kind, self.alpha, self.sigma_mode = list(groups), kind, alpha, sigma_mode
        self.total_cols, self.total_alpha = total_cols, total_alpha
        self.name = name or f"{kind}:{'+'.join(groups)}"
        self.var_from_avail = var_from_avail

    def _est(self):
        if self.kind == "ridge":
            return _lin(self.alpha)
        import lightgbm as lgb
        return lgb.LGBMRegressor(n_estimators=400, learning_rate=0.02, num_leaves=15, min_child_samples=40,
                                 subsample=0.8, subsample_freq=1, colsample_bytree=0.7, reg_lambda=5.0, verbose=-1)

    def fit(self, df):
        self.cols = [c for c in cols_for(self.groups) if c in df]
        self.tcols = [c for c in (getattr(self, "total_cols", None) or TOTAL_COLS) if c in df]
        self.m = self._est().fit(df[self.cols], df.margin)
        self.t = _lin(getattr(self, "total_alpha", 10.0)).fit(df[self.tcols], df.total)
        rm = df.margin - self.m.predict(df[self.cols]); rt = df.total - self.t.predict(df[self.tcols])
        if self.kind != "ridge":  # in-sample residuals of trees are optimistic: inflate
            rm = rm * 1.15
        self.sig_m, self.sig_t = float(rm.std()), float(rt.std())
        self.rho = float(np.corrcoef(rm, rt)[0, 1])
        if self.sigma_mode == "mle":   # sigma maximizing win/loss likelihood of in-sample margins
            mu = self.m.predict(df[self.cols]); y = df.home_win.values
            grid = np.linspace(8, 20, 49)
            ll = [np.mean(y * np.log(norm.cdf(mu / s_)) + (1 - y) * np.log(1 - norm.cdf(mu / s_))) for s_ in grid]
            self.sig_win = float(grid[int(np.argmax(ll))])
        else:
            self.sig_win = self.sig_m
        if "d_str_exp" in df and df.d_str_exp.notna().sum() > 100:
            ok = df.d_str_exp.notna()
            self.b_str = float(np.polyfit(df.d_str_exp[ok], df.margin[ok], 1)[0])
        else:
            self.b_str = 0.0
        return self

    def predict(self, df):
        mu = self.m.predict(df[self.cols]); tot = self.t.predict(df[self.tcols])
        sig = np.full(len(df), getattr(self, "sig_win", self.sig_m))
        if self.var_from_avail and "h_str_sd" in df:
            # margin points per unit of rotation strength (fitted in fit()) times scenario SD
            extra = (df.h_str_sd.fillna(0) ** 2 + df.a_str_sd.fillna(0) ** 2).values * self.b_str ** 2
            sig = np.sqrt(sig ** 2 + extra)
        p = norm.cdf(mu / sig)
        sig_pi = np.sqrt(self.sig_m ** 2 + (sig ** 2 - getattr(self, "sig_win", self.sig_m) ** 2))  # interval width uses residual sigma
        return pd.DataFrame({"margin": mu, "total": tot, "p_home": p, "sig_m": sig_pi, "sig_t": self.sig_t}, index=df.index)


class EloModel:
    name = "elo"

    def fit(self, df):
        x = (df.h_elo - df.a_elo + 70 * (1 - df.neutral)).values
        self.b = float(np.polyfit(x, df.margin, 1)[0])
        self.t = _lin().fit(df[[c for c in TOTAL_COLS if c in df]], df.total)
        self.tcols = [c for c in TOTAL_COLS if c in df]
        self.sig_m = float((df.margin - self.b * x).std()); self.sig_t = 18.0
        return self

    def predict(self, df):
        x = (df.h_elo - df.a_elo + 70 * (1 - df.neutral)).values
        p = 1 / (1 + 10 ** (-x / 400))
        return pd.DataFrame({"margin": self.b * x, "total": self.t.predict(df[self.tcols]), "p_home": p,
                             "sig_m": self.sig_m, "sig_t": self.sig_t}, index=df.index)


class LogitModel:
    def __init__(self, groups, C=0.05, name=None):
        self.groups, self.C = list(groups), C
        self.name = name or f"logit:{'+'.join(groups)}"

    def fit(self, df):
        self.cols = [c for c in cols_for(self.groups) if c in df]
        self.clf = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                                 LogisticRegression(C=self.C, max_iter=2000)).fit(df[self.cols], df.home_win)
        self.mt = MarginTotalModel(self.groups).fit(df)
        return self

    def predict(self, df):
        o = self.mt.predict(df)
        o["p_home"] = self.clf.predict_proba(df[self.cols])[:, 1]
        return o


class Ensemble:
    def __init__(self, members, weights=None, name="ensemble"):
        self.members, self.name = members, name
        self.w = np.array(weights if weights is not None else [1 / len(members)] * len(members))

    def fit(self, df):
        for m in self.members:
            m.fit(df)
        return self

    def predict(self, df):
        ps = [m.predict(df) for m in self.members]
        lg = sum(w * np.log(np.clip(p.p_home, 1e-6, 1 - 1e-6) / (1 - np.clip(p.p_home, 1e-6, 1 - 1e-6))) for w, p in zip(self.w, ps))
        out = ps[0].copy()
        out["margin"] = sum(w * p.margin for w, p in zip(self.w, ps))
        out["total"] = sum(w * p.total for w, p in zip(self.w, ps))
        out["p_home"] = 1 / (1 + np.exp(-lg))
        return out
