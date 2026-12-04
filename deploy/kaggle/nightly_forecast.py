"""Nightly GPU forecast on Kaggle (free tier): Kronos + TimesFM for every stock in the universe.

Runs as a Kaggle "script" kernel with a GPU and internet switched on. It
1. reads the stock list (universe.txt) and the Kronos code from the attached Kaggle dataset
   "<you>/trading-hub-code" (deploy/kaggle/push.py uploads both from the dashboard machine),
2. downloads ~3 years of daily NSE prices from Yahoo Finance (SYMBOL.NS),
3. forecasts the next HORIZON trading days with Kronos (several sampled paths -> mean + range)
   and TimesFM 2.5 (median + 10%-90% range),
4. replays both models on past dates to measure how often they called the direction right,
5. writes /kaggle/working/forecasts/1d/<SYMBOL>.json plus manifest.json.
The dashboard machine downloads that output (deploy/kaggle/push.py fetch) and the Forecast tab shows it
instantly instead of running the models on its CPU.

A run over ~500 stocks takes roughly 30-60 minutes of GPU time, so five runs a week use well under the
free weekly GPU allowance."""
import json
import os
import sys
import time
import urllib.parse
import urllib.request
from datetime import timedelta
from pathlib import Path

import subprocess
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "timesfm[torch]>=3.0,<4", "einops", "safetensors"], check=False)

import numpy as np          # noqa: E402
import pandas as pd         # noqa: E402
import torch                # noqa: E402

def find_inputs(base=Path("/kaggle/input"), work=Path("/kaggle/working/code")):
    """Where Kaggle mounted the trading-hub-code dataset. Kaggle may mount it under /kaggle/input/<slug>/ or
    deeper, and may keep the kronos_model folder as a zip; handle all of these."""
    if not base.exists():
        return Path(__file__).resolve().parent
    uni = next(base.rglob("universe.txt"), None)
    if uni is None:
        raise SystemExit("universe.txt not found under /kaggle/input: attach the trading-hub-code dataset.")
    root = uni.parent
    if (root / "kronos_model" / "__init__.py").exists():
        return root
    z = next(root.rglob("kronos_model*.zip"), None)
    if z is None:
        raise SystemExit("kronos_model not found in the trading-hub-code dataset.")
    import shutil
    import zipfile

    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True)
    with zipfile.ZipFile(z) as f:
        f.extractall(work / ("" if any(n.startswith("kronos_model/") for n in f.namelist()) else "kronos_model"))
    for name in ("universe.txt", "config.json"):
        if (root / name).exists():
            shutil.copy(root / name, work / name)
    return work


IN = find_inputs()
OUT = Path("/kaggle/working/forecasts/1d")
OUT.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(IN))
CFG = json.loads((IN / "config.json").read_text()) if (IN / "config.json").exists() else {}
HORIZON = CFG.get("horizon", 20)
PATHS = CFG.get("paths", 8)
LOOKBACK = 400
KRONOS_MODEL = CFG.get("kronos_model", "NeoQuasar/Kronos-base")      # the GPU can afford the bigger model
KRONOS_TOKENIZER = CFG.get("kronos_tokenizer", "NeoQuasar/Kronos-Tokenizer-base")
TIMESFM_MODEL = CFG.get("timesfm_model", "google/timesfm-2.5-200m-pytorch")
ACC_POINTS, ACC_H = CFG.get("accuracy_points", 12), CFG.get("accuracy_horizon", 5)
HOLIDAYS = set(CFG.get("holidays", []))
IST = "Asia/Kolkata"
DEV = "cuda:0" if torch.cuda.is_available() else "cpu"
UA = {"User-Agent": "Mozilla/5.0"}


def yahoo(sym):
    y = {"NIFTY": "^NSEI", "BANKNIFTY": "^NSEBANK", "SENSEX": "^BSESN"}.get(sym, sym + ".NS")
    url = f"https://query1.finance.yahoo.com/v8/finance/chart/{urllib.parse.quote(y)}?interval=1d&range=3y"
    with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=30) as r:
        d = json.loads(r.read())["chart"]["result"][0]
    q = d["indicators"]["quote"][0]
    df = pd.DataFrame({k: q[k] for k in ("open", "high", "low", "close", "volume")},
                      index=pd.to_datetime(d["timestamp"], unit="s", utc=True).tz_convert(IST)).dropna(subset=["close"])
    df["volume"] = df["volume"].fillna(0)
    return df[~df.index.normalize().duplicated(keep="last")]


def next_days(last, n):
    out, t = [], last
    while len(out) < n:
        t = t + timedelta(days=1)
        if t.weekday() < 5 and t.date().isoformat() not in HOLIDAYS:
            out.append(t)
    return pd.DatetimeIndex(out)


def kronos_batch(pred, frames, horizon, paths):
    """frames: list of DataFrames with exactly LOOKBACK rows. Returns per frame (mean OHLC array, close paths)."""
    dfs, xts, yts = [], [], []
    for df in frames:
        fut = pd.Series(next_days(df.index[-1], horizon))
        for _ in range(paths):
            dfs.append(df[["open", "high", "low", "close", "volume"]].copy()); xts.append(pd.Series(df.index)); yts.append(fut)
    outs = pred.predict_batch(dfs, xts, yts, pred_len=horizon, T=1.0, top_p=0.9, sample_count=1, verbose=False)
    res = []
    for i in range(len(frames)):
        group = outs[i * paths:(i + 1) * paths]
        res.append((sum(o[["open", "high", "low", "close"]].values for o in group) / paths,
                    np.stack([o["close"].values for o in group])))
    return res


def main():
    t0 = time.time()
    syms = [s.strip() for s in (IN / "universe.txt").read_text().split() if s.strip()]
    print(f"{len(syms)} symbols on {DEV}", flush=True)
    data = {}
    for i, s in enumerate(syms):
        try:
            df = yahoo(s)
            if len(df) >= LOOKBACK + ACC_POINTS * ACC_H:
                data[s] = df
        except Exception as e:
            print(f"skip {s}: {str(e)[:60]}", flush=True)
        time.sleep(0.25)
        if i % 100 == 0:
            print(f"prices {i}/{len(syms)}", flush=True)

    from kronos_model import Kronos, KronosPredictor, KronosTokenizer
    import timesfm as T
    torch.set_grad_enabled(False)
    kp = KronosPredictor(Kronos.from_pretrained(KRONOS_MODEL).eval(), KronosTokenizer.from_pretrained(KRONOS_TOKENIZER).eval(),
                         device=DEV, max_context=512)
    tf = T.TimesFM_2p5_200M_torch.from_pretrained(TIMESFM_MODEL, torch_compile=False)
    tf.compile(T.ForecastConfig(max_context=1024, max_horizon=128, normalize_inputs=True, per_core_batch_size=64,
                                use_continuous_quantile_head=True, force_flip_invariance=True, infer_is_positive=True,
                                fix_quantile_crossing=True))
    names = list(data)
    unix = lambda t: int(t.timestamp())
    r = lambda x: None if x is None or x != x else round(float(x), 2)

    # TimesFM: all stocks in one batched call, now and at each past test date
    def tfm(cut_back, h):
        ins = [data[s]["close"].values[:len(data[s]) - cut_back][-1024:].astype(np.float32) for s in names]
        return tf.forecast(horizon=h, inputs=ins)
    tf_point, tf_q = tfm(0, HORIZON)

    # accuracy: replay both models on ACC_POINTS past dates, ACC_H days ahead
    hits = {s: {"kronos": [0, 0], "timesfm": [0, 0]} for s in names}
    for k in range(ACC_POINTS, 0, -1):
        back = k * ACC_H
        p, _ = tfm(back, ACC_H)
        for i, s in enumerate(names):
            c = data[s]["close"].values
            base, real = c[-back - 1], c[-back - 1 + ACC_H]
            hits[s]["timesfm"][0] += np.sign(p[i][ACC_H - 1] - base) == np.sign(real - base)
            hits[s]["timesfm"][1] += 1
        for j in range(0, len(names), 16):
            chunk = names[j:j + 16]
            res = kronos_batch(kp, [data[s].iloc[-back - LOOKBACK:-back] for s in chunk], ACC_H, 3)
            for s, (mean, _) in zip(chunk, res):
                c = data[s]["close"].values
                base, real = c[-back - 1], c[-back - 1 + ACC_H]
                hits[s]["kronos"][0] += np.sign(mean[-1][3] - base) == np.sign(real - base)
                hits[s]["kronos"][1] += 1
        print(f"accuracy pass {ACC_POINTS - k + 1}/{ACC_POINTS} ({round(time.time() - t0)}s)", flush=True)

    # the forecasts themselves
    done = 0
    for j in range(0, len(names), 16):
        chunk = names[j:j + 16]
        res = kronos_batch(kp, [data[s].iloc[-LOOKBACK:] for s in chunk], HORIZON, PATHS)
        for s, (mean, closes) in zip(chunk, res):
            i = names.index(s)
            df = data[s]
            last = float(df["close"].iloc[-1])
            fut = next_days(df.index[-1], HORIZON)
            kr_end, tf_end = float(mean[-1][3]), float(tf_point[i][HORIZON - 1])
            acc = {m: {"tests": int(v[1]), "direction_hit_pct": round(v[0] / v[1] * 100, 1) if v[1] else None}
                   for m, v in hits[s].items()}
            out = {"sym": s, "tf": "1d", "horizon": HORIZON, "last": r(last), "last_time": unix(df.index[-1]),
                   "source": "kaggle-gpu", "generated": time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime()),
                   "models": {"kronos": KRONOS_MODEL, "timesfm": TIMESFM_MODEL},
                   "kronos": {"candles": [{"time": unix(t), "open": r(o), "high": r(max(o, h, l, c)), "low": r(min(o, h, l, c)), "close": r(c)}
                                          for t, (o, h, l, c) in zip(fut, mean)],
                              "lo": [{"time": unix(t), "value": r(v)} for t, v in zip(fut, closes.min(0))],
                              "hi": [{"time": unix(t), "value": r(v)} for t, v in zip(fut, closes.max(0))],
                              "end": r(kr_end), "pct": r((kr_end / last - 1) * 100), "paths": PATHS},
                   "timesfm": {"line": [{"time": unix(t), "value": r(v)} for t, v in zip(fut, tf_point[i][:HORIZON])],
                               "lo": [{"time": unix(t), "value": r(v)} for t, v in zip(fut, tf_q[i][:HORIZON, 1])],
                               "hi": [{"time": unix(t), "value": r(v)} for t, v in zip(fut, tf_q[i][:HORIZON, 9])],
                               "end": r(tf_end), "pct": r((tf_end / last - 1) * 100)},
                   "accuracy": {**acc, "horizon": ACC_H}}
            (OUT / f"{s}.json").write_text(json.dumps(out))
            done += 1
        print(f"forecast {done}/{len(names)} ({round(time.time() - t0)}s)", flush=True)

    (OUT.parent / "manifest.json").write_text(json.dumps({
        "generated": time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime()), "stocks": done, "horizon": HORIZON,
        "device": DEV, "seconds": round(time.time() - t0)}))
    print(f"done: {done} stocks in {round((time.time() - t0) / 60)} min", flush=True)


if __name__ == "__main__":
    main()
