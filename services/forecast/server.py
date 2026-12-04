"""Forecast service: two AI models read a stock's recent history and draw what may come next.

- Kronos (MIT, github.com/shiyu-coder/Kronos) reads whole candles (open, high, low, close, volume) and
  writes the next candles. Run several times, its paths give a range.
- TimesFM 2.5 (Apache-2.0, github.com/google-research/timesfm) is Google's general time-series model.
  It reads the closing prices and gives a forecast line with a 10%-90% range.

Both download their weights once from Hugging Face and then run on the CPU. Educational use only:
a forecast is a guess from past prices, not a prediction you can trade on blindly.
    python server.py --port 8811"""
import argparse
import json
import os
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
import common as C          # noqa: E402

KRONOS_MODEL = os.environ.get("KRONOS_MODEL", "NeoQuasar/Kronos-small")
KRONOS_TOKENIZER = os.environ.get("KRONOS_TOKENIZER", "NeoQuasar/Kronos-Tokenizer-base")
TIMESFM_MODEL = os.environ.get("TIMESFM_MODEL", "google/timesfm-2.5-200m-pytorch")
KRONOS_LOOKBACK = 400        # Kronos-small and -base read at most 512 candles
TIMESFM_CONTEXT = 1024
MAX_HORIZON = 60

NIGHTLY = HERE / "data" / "nightly" / "forecasts"   # written by deploy/kaggle/push.py fetch
LOCK = threading.Lock()      # one model call at a time: keeps memory and CPU use sane on a laptop
M = {"kronos": None, "timesfm": None, "errors": {}}


def kronos():
    if M["kronos"] is None:
        import torch
        from kronos_model import Kronos, KronosPredictor, KronosTokenizer
        torch.set_grad_enabled(False)
        tok = KronosTokenizer.from_pretrained(KRONOS_TOKENIZER)
        model = Kronos.from_pretrained(KRONOS_MODEL)
        tok.eval(); model.eval()
        M["kronos"] = KronosPredictor(model, tok, device="cpu", max_context=512)
    return M["kronos"]


def timesfm():
    if M["timesfm"] is None:
        import torch
        import timesfm as T
        torch.set_grad_enabled(False)
        # torch_compile=False: compiling needs a C++ toolchain that most Windows PCs do not have
        m = T.TimesFM_2p5_200M_torch.from_pretrained(TIMESFM_MODEL, torch_compile=False)
        m.compile(T.ForecastConfig(max_context=TIMESFM_CONTEXT, max_horizon=128, normalize_inputs=True,
                                   use_continuous_quantile_head=True, force_flip_invariance=True,
                                   infer_is_positive=True, fix_quantile_crossing=True))
        M["timesfm"] = m
    return M["timesfm"]


def run_kronos(df, tf, horizon, paths=5):
    """Mean of `paths` sampled futures, plus the lowest and highest close among them at each step."""
    x = df.iloc[-KRONOS_LOOKBACK:]
    future = C.next_times(x.index[-1], tf, horizon)
    xt, yt = pd.Series(x.index), pd.Series(future)
    p = kronos()
    with LOCK:
        outs = p.predict_batch([x.copy() for _ in range(paths)], [xt] * paths, [yt] * paths,
                               pred_len=horizon, T=1.0, top_p=0.9, sample_count=1, verbose=False)
    closes = np.stack([o["close"].values for o in outs])
    mean = sum(o[["open", "high", "low", "close"]].values for o in outs) / paths
    candles = [{"time": C.unix(t), "open": C.r(o), "high": C.r(max(o, h, l, c)), "low": C.r(min(o, h, l, c)), "close": C.r(c)}
               for t, (o, h, l, c) in zip(future, mean)]
    return {"candles": candles,
            "lo": [{"time": C.unix(t), "value": C.r(v)} for t, v in zip(future, closes.min(0))],
            "hi": [{"time": C.unix(t), "value": C.r(v)} for t, v in zip(future, closes.max(0))],
            "end": C.r(mean[-1][3]), "paths": paths}


def run_timesfm(df, tf, horizon):
    future = C.next_times(df.index[-1], tf, horizon)
    m = timesfm()
    with LOCK:
        point, q = m.forecast(horizon=horizon, inputs=[df["close"].values[-TIMESFM_CONTEXT:].astype(np.float32)])
    point, q = point[0][:horizon], q[0][:horizon]     # q columns: mean, then the 10th ... 90th percentiles
    return {"line": [{"time": C.unix(t), "value": C.r(v)} for t, v in zip(future, point)],
            "lo": [{"time": C.unix(t), "value": C.r(v)} for t, v in zip(future, q[:, 1])],
            "hi": [{"time": C.unix(t), "value": C.r(v)} for t, v in zip(future, q[:, 9])],
            "end": C.r(point[-1])}


def safe(name, fn):
    try:
        out = fn()
        M["errors"].pop(name, None)
        return out
    except Exception as e:
        import traceback
        traceback.print_exc()
        M["errors"][name] = str(e)
        return {"error": f"{name}: {e}"}


def nightly(sym, tf, horizon, df):
    """The Kaggle GPU run's forecast for this stock, if it is fresh and still starts from the latest candle."""
    p = NIGHTLY / tf / f"{sym}.json"
    if not p.exists():
        return None
    d = json.loads(p.read_text())
    if d.get("horizon", 0) < horizon or d.get("last_time") != C.unix(df.index[-1]):
        return None                     # a newer candle arrived since the GPU run: forecast live instead
    last = d["last"]
    for k in ("kronos", "timesfm"):
        m = d.get(k) or {}
        for part in ("candles", "line", "lo", "hi"):
            if part in m:
                m[part] = m[part][:horizon]
        end = (m.get("candles") or [{}])[-1].get("close") if k == "kronos" else (m.get("line") or [{}])[-1].get("value")
        m["end"], m["pct"] = end, C.r((end / last - 1) * 100) if end else None
    d["horizon"] = horizon
    return d


def forecast(q):
    sym, tf = q.get("sym", "NIFTY").upper(), q.get("tf", "1d")
    horizon = max(1, min(int(q.get("horizon", 20)), MAX_HORIZON))
    which = q.get("model", "both")
    df = C.candles(sym, tf)
    if q.get("live") != "1" and which == "both":
        n = nightly(sym, tf, horizon, df)
        if n:
            n["history"] = [{"time": C.unix(t), "open": C.r(r.open), "high": C.r(r.high), "low": C.r(r.low), "close": C.r(r.close)}
                            for t, r in df.iloc[-150:].iterrows()]
            n["seconds"] = 0
            return n
    last = float(df["close"].iloc[-1])
    out = {"sym": sym, "tf": tf, "horizon": horizon, "last": C.r(last), "last_time": C.unix(df.index[-1]), "source": "live-cpu",
           "history": [{"time": C.unix(t), "open": C.r(r.open), "high": C.r(r.high), "low": C.r(r.low), "close": C.r(r.close)}
                       for t, r in df.iloc[-150:].iterrows()]}
    t0 = time.time()
    if which in ("both", "kronos"):
        out["kronos"] = safe("kronos", lambda: run_kronos(df, tf, horizon, int(q.get("paths", 5))))
    if which in ("both", "timesfm"):
        out["timesfm"] = safe("timesfm", lambda: run_timesfm(df, tf, horizon))
    for k in ("kronos", "timesfm"):
        if isinstance(out.get(k), dict) and out[k].get("end") is not None:
            out[k]["pct"] = C.r((out[k]["end"] / last - 1) * 100)
    out["seconds"] = C.r(time.time() - t0, 1)
    return out


ACC = C.Cache(6 * 3600)


def accuracy(q):
    """Walk back through history: at each of `points` past dates, forecast `horizon` bars ahead using only
    the data up to that date, then compare with what really happened."""
    sym, tf = q.get("sym", "NIFTY").upper(), q.get("tf", "1d")
    horizon = max(1, min(int(q.get("horizon", 5)), 20))
    points = max(5, min(int(q.get("points", 20)), 60))

    def work():
        df = C.candles(sym, tf)
        need = KRONOS_LOOKBACK + horizon * points
        if len(df) < need:
            points_ok = max(0, (len(df) - KRONOS_LOOKBACK) // horizon)
        else:
            points_ok = points
        res = {}
        for name in ("kronos", "timesfm"):
            hits, errs, flat = 0, [], 0
            for i in range(points_ok, 0, -1):
                cut = len(df) - i * horizon
                past, real = df.iloc[:cut], df["close"].iloc[cut + horizon - 1]
                base = float(past["close"].iloc[-1])
                try:
                    f = run_kronos(past, tf, horizon, paths=3) if name == "kronos" else run_timesfm(past, tf, horizon)
                except Exception as e:
                    res[name] = {"error": str(e)}
                    break
                guess = f["end"]
                if guess is None:
                    continue
                if np.sign(guess - base) == np.sign(real - base):
                    hits += 1
                if real == base:
                    flat += 1
                errs.append(abs(guess - real) / real * 100)
            else:
                n = len(errs)
                res[name] = {"tests": n, "direction_hit_pct": C.r(hits / n * 100, 1) if n else None,
                             "avg_error_pct": C.r(float(np.mean(errs)), 2) if n else None}
        return {"sym": sym, "tf": tf, "horizon": horizon, **res,
                "note": "Hit rate is how often the forecast got the direction right over the next "
                        f"{horizon} bars; 50% is a coin flip."}
    return ACC.get((sym, tf, horizon, points), work)


def status(q):
    man = NIGHTLY / "manifest.json"
    return {"ok": True, "nightly": json.loads(man.read_text()) if man.exists() else None, "kronos_loaded": M["kronos"] is not None, "timesfm_loaded": M["timesfm"] is not None,
            "kronos_model": KRONOS_MODEL, "timesfm_model": TIMESFM_MODEL, "errors": M["errors"]}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8811)
    a = ap.parse_args()
    C.serve("forecast", a.port, {"/status": status, "/forecast": forecast, "/accuracy": accuracy})
