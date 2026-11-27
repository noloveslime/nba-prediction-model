"""nbapred CLI.  python -m nbapred <command>"""
import argparse, datetime as dt, json, sys
import pandas as pd
from .config import ET


def _today():
    return dt.datetime.now(ET).date().isoformat()


def cmd_update(a):
    from . import pipeline
    from .ingest import injury_backfill as IB
    q = pipeline.update(days_back=a.days)
    g = pd.read_parquet("data/processed/games.parquet")
    recent = g[g.final & (g.game_date >= (dt.date.fromisoformat(_today()) - dt.timedelta(days=a.days)).isoformat())]
    print("injury snapshots:", IB.run(recent, workers=4))


def cmd_slate(a):
    from . import predict
    from .ingest import external as X, espn
    date = a.date or _today()
    if not a.no_external:
        sb = predict._slate(date)
        if len(sb):
            print("external capture:", {k: v[2] for k, v in X.capture(sb, date).items()}, file=sys.stderr)
    out = predict.predict_date(date, run_label=a.run, log=not a.no_log)
    if out.empty:
        print(f"No NBA games on {date}."); return
    print(f"NBA predictions for {date}  (model {out.model_version.iloc[0]}, injury report {out.inj_report_ts.iloc[0]})\n")
    print(predict.render(out, use_color=not a.no_color))


def cmd_game(a):
    from . import predict
    date = a.date or _today()
    out = predict.predict_date(date, run_label="single", log=not a.no_log)
    m = out[(out.home == a.team.upper()) | (out.away == a.team.upper()) | (out.game_id.astype(str) == a.team)]
    print(predict.render(m, use_color=not a.no_color) if len(m) else "game not found")


def cmd_capture(a):
    from . import predict
    from .ingest import external as X
    date = a.date or _today()
    print(X.capture(predict._slate(date), date))


def cmd_settle(a):
    from . import settle
    b = settle.write_boards()
    for k, v in b.items():
        print(f"== {k}\n{v.round(4).to_string()}\n")


def cmd_evaluate(a):
    from . import experiments as E, metrics as Mt
    from .predict import load_production
    prod = load_production()
    df = E.load(a.features)
    te = df[(df.game_date >= a.start) & (df.game_date <= a.end)]
    if (te.season == 2026).any() and not a.allow_holdout:
        sys.exit("Range touches the protected 2025-26 holdout; pass --allow-holdout only for post-selection reporting.")
    train = df[df.tip < te.tip.min()] if a.refit else None
    m = prod["model"]
    if a.refit:
        m.fit(train)
    print(json.dumps(Mt.score(te, m.predict(te)), indent=1))


def cmd_compare(a):
    from . import settle
    d = settle.entries(horizon=a.horizon)
    if a.start:
        d = d[d.date >= a.start]
    if a.end:
        d = d[d.date <= a.end]
    print(settle.leaderboard(d, common=not a.all_games).round(4).to_string())


def cmd_daily(a):
    from . import daily
    daily.run(a.mode)


def main(argv=None):
    p = argparse.ArgumentParser(prog="nbapred")
    s = p.add_subparsers(dest="cmd", required=True)
    u = s.add_parser("update", help="refresh data (hoopR + ESPN gap-fill + injury snapshots)"); u.add_argument("--days", type=int, default=7); u.set_defaults(f=cmd_update)
    for name, fn in (("slate", cmd_slate), ("game", cmd_game)):
        x = s.add_parser(name); x.add_argument("--date"); x.add_argument("--no-color", action="store_true"); x.add_argument("--no-log", action="store_true")
        x.set_defaults(f=fn)
        if name == "slate":
            x.add_argument("--run", default="manual"); x.add_argument("--no-external", action="store_true")
        else:
            x.add_argument("team", help="team abbreviation (e.g. BOS) or ESPN game id")
    c = s.add_parser("capture-external"); c.add_argument("--date"); c.set_defaults(f=cmd_capture)
    st = s.add_parser("settle", help="score settled games, write leaderboards"); st.set_defaults(f=cmd_settle)
    e = s.add_parser("evaluate", help="historical backtest over a date range")
    e.add_argument("--start", required=True); e.add_argument("--end", required=True); e.add_argument("--features", default="pregame")
    e.add_argument("--refit", action="store_true"); e.add_argument("--allow-holdout", action="store_true"); e.set_defaults(f=cmd_evaluate)
    cp = s.add_parser("compare", help="compare our model vs providers on common settled games")
    cp.add_argument("--start"); cp.add_argument("--end"); cp.add_argument("--horizon", default="latest", choices=["latest", "morning"])
    cp.add_argument("--all-games", action="store_true"); cp.set_defaults(f=cmd_compare)
    dy = s.add_parser("daily", help="scheduled run (morning|pregame)"); dy.add_argument("--mode", default="morning", choices=["morning", "pregame"]); dy.set_defaults(f=cmd_daily)
    a = p.parse_args(argv)
    a.f(a)


if __name__ == "__main__":
    main()
