"""Portfolio service: how much to put in each stock, built with skfolio (BSD-3, github.com/skfolio/skfolio).

Give it a list of NSE symbols and a method. It answers with suggested weights, the portfolio's risk
numbers, how the stocks move together, and a walk-forward test: the weights are refitted every quarter
on the past only, then held for the next quarter, so the curve shows how the method would have done on
data it had not seen. Nifty and an equal-weight basket are shown alongside for comparison.
    python server.py --port 8813"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import common as C          # noqa: E402

from skfolio import RiskMeasure                                                        # noqa: E402
from skfolio.model_selection import WalkForward, cross_val_predict                     # noqa: E402
from skfolio.optimization import (EqualWeighted, HierarchicalRiskParity, MeanRisk,     # noqa: E402
                                  ObjectiveFunction,
                                  RiskBudgeting)
from skfolio.preprocessing import prices_to_returns                                    # noqa: E402

# Sharpe ratios measure return above what a risk-free Indian T-bill pays (about 6.5% a year; change it here)
RF_ANNUAL = 0.065
RF = RF_ANNUAL / 252
PP = {"risk_free_rate": RF}

METHODS = {
    "minvar": "Lowest risk (minimum variance)",
    "maxsharpe": "Best return for the risk (maximum Sharpe)",
    "riskparity": "Equal risk from each stock (risk parity)",
    "hrp": "Clustered risk parity (HRP)",
    "equal": "Equal weights",
}


def model(method, max_w):
    if method == "minvar":
        return MeanRisk(objective_function=ObjectiveFunction.MINIMIZE_RISK, risk_measure=RiskMeasure.VARIANCE, max_weights=max_w,
                        portfolio_params=PP)
    if method == "maxsharpe":
        # when no mix beats cash the ratio has no solution: fall back to the lowest-risk mix
        return MeanRisk(objective_function=ObjectiveFunction.MAXIMIZE_RATIO, risk_measure=RiskMeasure.VARIANCE, max_weights=max_w,
                        risk_free_rate=RF, portfolio_params=PP,
                        fallback=MeanRisk(objective_function=ObjectiveFunction.MINIMIZE_RISK, risk_measure=RiskMeasure.VARIANCE,
                                          max_weights=max_w, portfolio_params=PP))
    if method == "riskparity":
        return RiskBudgeting(risk_measure=RiskMeasure.VARIANCE, portfolio_params=PP)
    if method == "hrp":
        return HierarchicalRiskParity(risk_measure=RiskMeasure.VARIANCE, portfolio_params=PP)
    return EqualWeighted(portfolio_params=PP)


def prices(syms, years):
    cols, skipped = {}, []
    for s in syms:
        try:
            cols[s] = C.candles(s, "1d")["close"]
        except Exception as e:
            skipped.append(f"{s}: {e}")
    if not cols:
        raise ValueError("No price history for any of these symbols. " + "; ".join(skipped))
    df = pd.DataFrame(cols)
    df.index = df.index.normalize()
    df = df[~df.index.duplicated(keep="last")].sort_index()
    df = df[df.index >= df.index[-1] - pd.DateOffset(years=years)]
    # a stock listed recently would shrink the window for everyone: drop it with a note
    keep = [c for c in df if df[c].notna().mean() > 0.9]
    skipped += [f"{c}: less than {years} years of history" for c in df if c not in keep]
    return df[keep].ffill().dropna(), skipped


def stats(p):
    return {"annual_return_pct": C.r(p.annualized_mean * 100), "volatility_pct": C.r(p.annualized_standard_deviation * 100),
            "sharpe": C.r(p.annualized_sharpe_ratio), "max_drawdown_pct": C.r(-p.max_drawdown * 100), "cvar95_daily_pct": C.r(-p.cvar * 100)}


def curve(cum):
    s = pd.Series(np.asarray(cum, dtype=float), index=cum.index)
    return [{"time": C.unix(pd.Timestamp(t).tz_localize(C.IST) if pd.Timestamp(t).tzinfo is None else pd.Timestamp(t)),
             "value": C.r((1 + v) * 100)} for t, v in s.items()]


def optimize(q):
    syms = [s.strip().upper() for s in q.get("syms", "").replace(" ", ",").split(",") if s.strip()]
    syms = list(dict.fromkeys(syms))
    if len(syms) < 2:
        raise ValueError("Enter at least two symbols, separated by commas.")
    method = q.get("method", "minvar")
    years = max(2, min(int(q.get("years", 4)), 5))
    max_w = max(0.05, min(float(q.get("max_weight", 0.3)), 1.0))
    px, skipped = prices(syms, years)
    if px.shape[1] < 2:
        raise ValueError("Fewer than two symbols have enough history. " + "; ".join(skipped))
    X = prices_to_returns(px)
    max_w = max(max_w, 1.0 / X.shape[1] + 0.01)      # the caps must still add up to 100%

    fitted = model(method, max_w).fit(X)
    p = fitted.predict(X)
    if getattr(fitted, "fallback_", None) is not None:
        skipped.append("No mix beat cash over this period, so the maximum-Sharpe method fell back to lowest risk.")
    weights = sorted(({"sym": s, "weight_pct": C.r(w * 100, 1)} for s, w in zip(X.columns, p.weights) if w > 1e-4),
                     key=lambda d: -d["weight_pct"])
    contrib = p.contribution(measure=RiskMeasure.STANDARD_DEVIATION)
    tot = float(np.sum(contrib)) or 1.0
    risk_share = {s: C.r(c / tot * 100, 1) for s, c in zip(X.columns, contrib)}
    for w in weights:
        w["risk_share_pct"] = risk_share.get(w["sym"])

    # walk-forward: one year to fit, one quarter to hold, repeated
    cv = WalkForward(train_size=252, test_size=63)
    out_of_sample, test = None, {}
    if len(X) >= 252 + 63:
        mp = cross_val_predict(model(method, max_w), X, cv=cv)
        eq = cross_val_predict(EqualWeighted(portfolio_params=PP), X, cv=cv)
        start = mp.returns_df.index[0]
        test = {"method": stats(mp), "equal": stats(eq), "start": str(pd.Timestamp(start).date())}
        out_of_sample = {"method": curve(mp.cumulative_returns_df), "equal": curve(eq.cumulative_returns_df)}
        try:
            n = C.candles("NIFTY", "1d")["close"]
            n.index = n.index.normalize()
            n = n[~n.index.duplicated(keep="last")]
            n = n[n.index >= start]
            out_of_sample["nifty"] = [{"time": C.unix(t), "value": C.r(v / n.iloc[0] * 100)} for t, v in n.items()]
            nr = n.pct_change().dropna()
            test["nifty"] = {"annual_return_pct": C.r(nr.mean() * 252 * 100), "volatility_pct": C.r(nr.std() * np.sqrt(252) * 100),
                             "sharpe": C.r((nr.mean() - RF) / nr.std() * np.sqrt(252)),
                             "max_drawdown_pct": C.r(((n / n.cummax()) - 1).min() * 100)}
        except Exception as e:
            skipped.append(f"NIFTY benchmark: {e}")

    corr = X.corr()
    return {"method": method, "method_name": METHODS.get(method, method), "years": years, "max_weight_pct": C.r(max_w * 100),
            "from": str(X.index[0].date()), "to": str(X.index[-1].date()), "days": len(X),
            "weights": weights, "fitted": stats(p), "test": test, "curves": out_of_sample,
            "corr": {"syms": list(corr.columns), "matrix": [[C.r(v) for v in row] for row in corr.values]},
            "skipped": skipped,
            "risk_free_pct": RF_ANNUAL * 100,
            "note": "Sharpe is return above a 6.5% T-bill rate per unit of risk. Fitted numbers use all the history (they flatter the method). The test numbers and curves "
                    "come from refitting every quarter on the past only, a fairer guide."}


def methods(q):
    return {"methods": METHODS}


def status(q):
    return {"ok": True}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8813)
    a = ap.parse_args()
    C.serve("portfolio", a.port, {"/status": status, "/optimize": optimize, "/methods": methods})
