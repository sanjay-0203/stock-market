# Roadmap

All tools are tuned for NSE (Indian stocks) and must run on free tiers. Each phase is usable on its own.

## Phase 1: core (done, free, no keys)
- **Market** (market-lab): Smart Money, Sector Map, charts with smart-money layers, research notes,
  Swing Lab backtest of 23 strategies on 5 years of NSE data.
- **Forecast** (Kronos + TimesFM 2.5): both models on one chart, a running check of how often each
  called the direction right on that stock, nightly bulk run on Kaggle's GPU with CPU fallback.
- **Portfolio** (skfolio): suggested weights (lowest risk, max Sharpe, risk parity, HRP), risk share,
  correlation map, quarterly walk-forward test against Nifty 50 and equal weights. Sharpe is measured
  above a 6.5% Indian T-bill rate.
- **AI Ranking** (Qlib + LightGBM): 158 factors per stock, model trained on older years, tested on the
  last year it never saw (IC, weekly top-20 basket after 0.2% costs), ranking for the next 5 days.
- India specifics: NSE trading hours (09:15-15:30 IST) and NSE holidays in every future date, Nifty 500
  plus F&O universe, Indian costs and risk-free rate, prices in ₹.

## Phase 2: Trade Planner and AI Research
- **Trade Planner** (ideas from day-trader-skill, rebuilt for NSE): stop and target from the setup,
  position size from your maximum loss per trade, risk checks (daily loss limit, trades per day,
  reward/risk), and the "Time Machine": replay the rest of the session thousands of times from the
  stock's own recent bars to estimate honest odds. Indian costs (STT, exchange fees, GST, stamp duty).
- **AI Research** (Vibe-Trading): ask questions and get backtests in plain English. Free route: a local
  model through Ollama (slow on CPU) or a free API tier; paid keys optional. Read-only broker links for
  Zerodha, Dhan or Shoonya, paper trading only.

## Phase 3: optional
- **RL Lab** (FinRL): reinforcement-learning allocation agents, trained on Kaggle's GPU, always tested
  on unseen data next to skfolio and buy-and-hold.
- **Pro Backtest** (nautilus_trader): detailed event-driven backtests for strategies you code yourself.
  Needs Python 3.13+, so it gets its own environment like the other add-ons.

## Archived only
FinRobot and TradingAgents overlap with Vibe-Trading; they are kept in `vendor/` for reference.

## Ideas for later
- Telegram alerts when both forecast models and the ranking agree on a stock.
- Fine-tune Kronos on NSE candles with Kaggle GPU hours (Kronos ships fine-tuning scripts).
- Combine signals: rank by Qlib, confirm with Kronos/TimesFM direction, size with the Trade Planner,
  hold with skfolio weights.
