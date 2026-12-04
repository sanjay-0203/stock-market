"""AI Stock Ranking service, built on Microsoft Qlib (MIT, github.com/microsoft/qlib).

What it does, in order:
1. Copies the daily prices market-lab downloaded into Qlib's own file format (data/qlib in this folder).
2. Computes Qlib's 158 standard factors for every stock every day (momentum, volatility, volume ...).
3. Trains a LightGBM model on the older years to guess each stock's return over the next week.
4. Checks the model on the most recent year it was NOT trained on: how well its scores lined up with
   what really happened (IC), and how a "hold the top 20, rebalance weekly" basket did against simply
   holding every stock equally. Costs of 0.2% per trade are charged.
5. Scores every stock on the latest day: the ranking you see in the tab.
Training takes a few minutes on a laptop CPU. Educational use only: a ranking is a statistical tilt,
not a sure thing.
    python server.py --port 8814"""
import argparse
import json
import os
import shutil
import sys
import threading
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import common as C          # noqa: E402

QDIR = HERE / "data" / "qlib"
OUT = HERE / "data" / "ranking.json"
HORIZON = 5                  # trading days ahead the model scores
TOPK = 20
os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")   # Qlib logs training runs with mlflow
COST = 0.002                 # per unit of turnover (buy + sell), roughly brokerage + STT + slippage
INDEXES = {"NIFTY", "BANKNIFTY", "SENSEX", "FINNIFTY", "MIDCPNIFTY", "INDIAVIX"}
S = {"state": "idle", "step": "", "progress": 0, "started": None, "error": None}
LOCK = threading.Lock()


def log(step, progress=None):
    S["step"] = step
    if progress is not None:
        S["progress"] = progress
    print(f"[ranking] {step}", flush=True)


def qname(sym):
    # Qlib keeps symbols in lower case on disk; characters like & and - are fine on every OS
    return sym.lower()


def export(min_days=500):
    """Write market-lab's daily candles in Qlib's binary layout (the same layout Qlib's dump_bin script makes)."""
    syms = [s for s in C.symbols("1d") if s not in INDEXES and not s.startswith("NIFTY")]
    frames = {}
    for i, s in enumerate(syms):
        try:
            df = C.candles(s, "1d")
        except Exception:
            continue
        df.index = df.index.tz_localize(None).normalize()
        df = df[~df.index.duplicated(keep="last")]
        if len(df) >= min_days and df["close"].iloc[-1] > 0:
            frames[s] = df
        if i % 50 == 0:
            log(f"reading prices {i}/{len(syms)}", 5 + int(20 * i / max(1, len(syms))))
    if len(frames) < 30:
        raise ValueError(f"Only {len(frames)} stocks have two years of daily history. Run the installer's data step first.")
    cal = sorted(set().union(*[f.index for f in frames.values()]))
    pos = {d: i for i, d in enumerate(cal)}
    if QDIR.exists():
        shutil.rmtree(QDIR)
    (QDIR / "calendars").mkdir(parents=True)
    (QDIR / "instruments").mkdir()
    (QDIR / "calendars" / "day.txt").write_text("\n".join(d.strftime("%Y-%m-%d") for d in cal))
    lines = []
    for s, df in frames.items():
        df = df.reindex(pd.DatetimeIndex(cal[pos[df.index[0]]: pos[df.index[-1]] + 1]))
        df["vwap"] = (df["high"] + df["low"] + df["close"]) / 3
        df["factor"] = 1.0
        df["change"] = df["close"].pct_change()
        d = QDIR / "features" / qname(s)
        d.mkdir(parents=True)
        for f in ("open", "high", "low", "close", "volume", "vwap", "factor", "change"):
            np.hstack([[pos[df.index[0]]], df[f].values]).astype("<f4").tofile(d / f"{f}.day.bin")
        lines.append(f"{qname(s).upper()}\t{df.index[0]:%Y-%m-%d}\t{df.index[-1]:%Y-%m-%d}")
    (QDIR / "instruments" / "all.txt").write_text("\n".join(lines))
    return cal, list(frames)


def evaluate(pred, label):
    """IC per day, and a weekly top-K basket vs the equal-weight universe, both on the test year."""
    df = pd.concat([pred.rename("score"), label.rename("ret")], axis=1).dropna()
    ic = df.groupby(level="datetime").apply(lambda g: g["score"].corr(g["ret"], method="spearman")).dropna()
    days = sorted(df.index.get_level_values("datetime").unique())[::HORIZON]
    top_curve, all_curve, held, top_v, all_v, wins = [], [], set(), 100.0, 100.0, 0
    for d in days:
        g = df.xs(d, level="datetime")
        pick = set(g["score"].nlargest(TOPK).index)
        turnover = len(pick - held) / TOPK if held else 1.0
        held = pick
        r_top = g.loc[list(pick), "ret"].mean() - COST * turnover
        r_all = g["ret"].mean()
        wins += r_top > r_all
        top_v *= 1 + r_top
        all_v *= 1 + r_all
        t = C.unix(pd.Timestamp(d).tz_localize(C.IST))
        top_curve.append({"time": t, "value": C.r(top_v)})
        all_curve.append({"time": t, "value": C.r(all_v)})
    n = len(days)
    return {"ic_mean": C.r(ic.mean(), 3), "ic_positive_days_pct": C.r((ic > 0).mean() * 100, 1),
            "icir": C.r(ic.mean() / ic.std(), 2) if ic.std() else None,
            "top_return_pct": C.r(top_v - 100, 1), "all_return_pct": C.r(all_v - 100, 1),
            "weeks": n, "weeks_beat_pct": C.r(wins / n * 100, 1) if n else None,
            "curve_top": top_curve, "curve_all": all_curve}


def train():
    import qlib
    from qlib.constant import REG_US
    from qlib.contrib.data.handler import Alpha158
    from qlib.contrib.model.gbdt import LGBModel
    from qlib.data.dataset import DatasetH
    from qlib.data.dataset.handler import DataHandlerLP

    S.update(state="running", started=time.time(), error=None, progress=0)
    try:
        log("copying prices into Qlib format", 2)
        cal, syms = export()
        runs = HERE / "data" / "mlruns"
        runs.mkdir(parents=True, exist_ok=True)
        qlib.init(provider_uri=str(QDIR), region=REG_US, kernels=1,
                  exp_manager={"class": "MLflowExpManager", "module_path": "qlib.workflow.expm",
                               "kwargs": {"uri": runs.as_uri(), "default_exp_name": "ranking"}})
        end = cal[-1]
        test_start = end - pd.DateOffset(years=1)
        valid_start = test_start - pd.DateOffset(months=6)
        fit_end = valid_start - pd.Timedelta(days=1)
        start = cal[0]
        log(f"computing 158 factors for {len(syms)} stocks", 30)
        h = Alpha158(instruments="all", start_time=start, end_time=end, fit_start_time=start, fit_end_time=fit_end,
                     label=([f"Ref($close, -{HORIZON + 1})/Ref($close, -1) - 1"], ["LABEL0"]))
        ds = DatasetH(h, segments={"train": (start, fit_end), "valid": (valid_start, test_start - pd.Timedelta(days=1)),
                                   "test": (test_start, end)})
        log("training the LightGBM model", 60)
        m = LGBModel(loss="mse", learning_rate=0.05, num_leaves=64, max_depth=8, subsample=0.8, colsample_bytree=0.8,
                     lambda_l1=200, lambda_l2=500, num_threads=4, early_stopping_rounds=50, num_boost_round=600)
        m.fit(ds)
        log("checking it on the last year it never saw", 85)
        pred = m.predict(ds, segment="test")
        label = ds.prepare("test", col_set="label", data_key=DataHandlerLP.DK_R)["LABEL0"]
        ev = evaluate(pred, label)
        last = pred.index.get_level_values("datetime").max()
        today = pred.xs(last, level="datetime").sort_values(ascending=False)
        rank = [{"rank": i + 1, "sym": s.upper(), "score": C.r(v * 100, 3)} for i, (s, v) in enumerate(today.items())]
        imp = m.get_feature_importance()
        names = list(ds.prepare("test", col_set="feature", data_key=DataHandlerLP.DK_I).columns)
        nice = lambda k: names[int(str(k).split("_")[-1])] if str(k).startswith("Column_") else str(k)
        top_f = [{"factor": nice(k), "importance": C.r(v, 0)} for k, v in imp.head(15).items()]
        out = {"as_of": f"{last:%Y-%m-%d}", "trained": time.strftime("%Y-%m-%d %H:%M"), "stocks": len(rank),
               "horizon_days": HORIZON, "topk": TOPK, "cost_pct": COST * 100,
               "train": f"{start:%Y-%m-%d} to {fit_end:%Y-%m-%d}", "test": f"{test_start:%Y-%m-%d} to {end:%Y-%m-%d}",
               "ranking": rank, "evaluation": ev, "factors": top_f}
        OUT.write_text(json.dumps(out))
        S.update(state="done", progress=100)
        log(f"done: {len(rank)} stocks ranked for {last:%Y-%m-%d}", 100)
    except Exception as e:
        traceback.print_exc()
        S.update(state="error", error=str(e))


def start(q):
    with LOCK:
        if S["state"] == "running":
            return {"started": False, "status": S}
        S["state"] = "running"
    threading.Thread(target=train, daemon=True).start()
    return {"started": True}


def result(q):
    out = json.loads(OUT.read_text()) if OUT.exists() else None
    return {"status": S, "result": out}


def status(q):
    return {"ok": True, **S, "has_result": OUT.exists()}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8814)
    a = ap.parse_args()
    C.serve("ranking", a.port, {"/status": status, "/train": start, "/result": result})
