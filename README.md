# Trading Hub: Indian stock market tools under one roof

One dashboard for NSE stocks that brings together the best open-source trading tools, set up to run
on **free tiers only**: your own PC, Kaggle's free GPUs and Oracle Cloud's Always Free server.

> **Educational software, not investment advice.** Forecasts, rankings and backtests come from fixed
> rules and models run on public data. They can be wrong. You are responsible for every trade you take.

## What's inside

| Tab | Built on | What it gives you |
|---|---|---|
| **Market** | [market-lab](https://github.com/heysanjeevv/market-lab) | Smart Money (every F&O stock since the open, order blocks, fair-value gaps, sweeps), Sector Map, charts, plain-language research notes, Swing Lab backtest of 23 strategies |
| **Forecast** | [Kronos](https://github.com/shiyu-coder/Kronos) + [TimesFM 2.5](https://github.com/google-research/timesfm) | Kronos reads candles, TimesFM reads the price series; both forecasts on one chart, with ranges and each model's past hit rate on that stock |
| **Portfolio** | [skfolio](https://github.com/skfolio/skfolio) | How much to hold of each stock (lowest risk, best Sharpe, risk parity, HRP), where the risk comes from, correlation map, fair walk-forward test against Nifty 50 |
| **AI Ranking** | [Qlib](https://github.com/microsoft/qlib) + LightGBM | Scores every stock for the next 5 trading days from 158 factors, after proving itself on the last year it never saw |

Coming next (see [docs/ROADMAP.md](docs/ROADMAP.md)): a Trade Planner for NSE (stop, target, position
size, risk checks, "time machine" odds), AI Research with Vibe-Trading, and optional RL Lab (FinRL) and
Pro Backtest (nautilus_trader).

## Quick start on your PC

You need **Python 3.11 or 3.12** ([python.org](https://www.python.org/downloads/); on Windows
tick "Add python.exe to PATH"). skfolio needs 3.11 or newer and Qlib supports up to 3.12.

- **Windows:** double-click `install.bat` (first time 20-40 minutes and a few GB), then `run.bat`.
- **Mac / Linux:** `./install.sh`, then `./run.sh`.

The dashboard opens at http://localhost:8810. One window starts everything; closing it stops everything.
Install one part again with `install.bat forecast` (or `main`, `portfolio`, `ranking`).

The first forecast downloads the two models from Hugging Face (a few hundred MB). Everything runs on the
CPU; a GPU is used automatically if PyTorch finds one.

## Run it for free in the cloud

Kaggle's free GPU runs the forecast models for every stock each evening; an Oracle Cloud Always Free VM
serves the dashboard all day and fetches the results. Full plan, limits and step-by-step setup:
**[docs/DEPLOYMENT.md](docs/DEPLOYMENT.md)**.

## Repository layout

```
app.py, lab/, sm/, sx/, web/   market-lab dashboard (the base) plus the new tabs in web/
hub.py                         installer and launcher: one environment per add-on, one start button
services/
  common.py                    shared helpers: prices from the dashboard, NSE clock and holidays
  forecast/                    Kronos (code in kronos_model/) + TimesFM service, port 8811
  portfolio/                   skfolio service, port 8813
  ranking/                     Qlib + LightGBM service, port 8814
deploy/
  kaggle/                      nightly GPU job and the script that sends it and fetches results
  oracle/                      VM setup script, systemd service, cron schedule
docs/                          deployment plan, roadmap, original market-lab guide
vendor/                        unchanged archived copies of all 11 source projects (see SOURCES.md)
third_party_licenses/          licenses of the code the running toolkit uses
```

## Keeping everything safe

- **Code:** `vendor/` holds a full snapshot of every source project with its license and the exact
  commit it came from ([vendor/SOURCES.md](vendor/SOURCES.md)), so nothing is lost if an original
  repository disappears.
- **Model weights:** too large for GitHub; `python deploy/kaggle/push.py backup` copies them into a
  private dataset in your Kaggle account.

## Licenses

This repository combines projects under MIT, Apache-2.0, BSD-3-Clause and LGPL-3.0 licenses. Each keeps
its own license: see `third_party_licenses/` and the LICENSE file in each `vendor/` folder. The
market-lab base is MIT ([LICENSE](LICENSE)). TimesFM 3.0 weights are non-commercial; this toolkit uses
TimesFM 2.5, whose weights are Apache-2.0.

## Data sources

NSE's public website, Yahoo Finance, Google News RSS and Wikipedia, fetched politely from your own
machine for your own use. Check each source's terms before using the data for anything else.
