"""Shared helpers for the add-on services (Forecast, Portfolio, AI Ranking).

Each service runs in its own Python environment and its own process, so their libraries never clash.
They get prices from the main dashboard (the same data market-lab downloads), over plain HTTP on
127.0.0.1, and answer the dashboard with JSON. Nothing listens beyond this computer."""
import json
import os
import threading
import time
import traceback
import urllib.parse
import urllib.request
from datetime import timedelta
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HUB = os.environ.get("HUB_URL", "http://127.0.0.1:8810")
IST = "Asia/Kolkata"


def hub_json(path, **params):
    url = HUB + path + ("?" + urllib.parse.urlencode(params) if params else "")
    with urllib.request.urlopen(url, timeout=60) as r:
        return json.loads(r.read())


def candles(sym, tf="1d", n=0):
    """OHLCV for one symbol as a DataFrame indexed by IST timestamps (oldest first)."""
    import pandas as pd
    d = hub_json("/api/hub/candles", sym=sym, tf=tf, n=n)
    if d.get("error"):
        raise ValueError(d["error"])
    df = pd.DataFrame(d["candles"])
    if df.empty:
        raise ValueError(f"No {tf} price history for {sym} yet. Run the installer (or python -m lab.setup) to download it.")
    df.index = pd.DatetimeIndex(pd.to_datetime(df.pop("time"), unit="s", utc=True)).tz_convert(IST)
    return df[["open", "high", "low", "close", "volume"]].astype(float)


def symbols(tf="1d"):
    return hub_json("/api/hub/symbols", tf=tf)["symbols"]


_HOL = {"t": 0, "days": set()}


def holidays():
    """NSE trading holidays (from NSE's own list, via the dashboard), refreshed every 6 hours."""
    if time.time() - _HOL["t"] > 6 * 3600:
        try:
            _HOL["days"] = set(hub_json("/api/hub/holidays")["days"])
            _HOL["t"] = time.time()
        except Exception:
            pass
    return _HOL["days"]


def trading_day(t):
    return t.weekday() < 5 and t.date().isoformat() not in holidays()


def next_times(last, tf, n):
    """The next n bar times after `last` on NSE's clock: trading days only (weekends and NSE holidays
    skipped), 09:15-15:30 IST for intraday bars."""
    import pandas as pd
    out, t = [], last
    if tf == "1d":
        while len(out) < n:
            t = t + timedelta(days=1)
            if trading_day(t):
                out.append(t)
        return pd.DatetimeIndex(out)
    step = {"5m": 5, "15m": 15, "60m": 60}[tf]
    while len(out) < n:
        t = t + timedelta(minutes=step)
        m = t.hour * 60 + t.minute
        if not trading_day(t) or m >= 930 or m < 555:   # outside the session: jump to next 09:15
            nxt = t if m < 555 else t + timedelta(days=1)
            t = nxt.replace(hour=9, minute=15) - timedelta(minutes=step)
            continue
        out.append(t)
    return pd.DatetimeIndex(out)


def unix(ts):
    return int(ts.timestamp())


def r(x, n=2):
    try:
        x = float(x)
        return None if x != x else round(x, n)
    except (TypeError, ValueError):
        return None


class Cache:
    def __init__(self, secs):
        self.secs, self.d, self.lock = secs, {}, threading.Lock()

    def get(self, key, fn):
        with self.lock:
            hit = self.d.get(key)
        if hit and time.time() - hit[0] < self.secs:
            return hit[1]
        v = fn()
        with self.lock:
            self.d[key] = (time.time(), v)
        return v


def serve(name, port, routes):
    """A tiny JSON server: routes maps a path like "/forecast" to fn(query_dict) -> dict."""
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_GET(self):
            u = urllib.parse.urlparse(self.path)
            q = {k: v[0] for k, v in urllib.parse.parse_qs(u.query).items()}
            fn = routes.get(u.path)
            code, obj = 200, None
            if fn is None:
                code, obj = 404, {"error": f"unknown path {u.path}"}
            else:
                try:
                    obj = fn(q)
                except Exception as e:
                    traceback.print_exc()
                    code, obj = 500, {"error": str(e)}
            body = json.dumps(obj, default=str).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    print(f"{name} service on http://127.0.0.1:{port}", flush=True)
    ThreadingHTTPServer(("127.0.0.1", port), H).serve_forever()
