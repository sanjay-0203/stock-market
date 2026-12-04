# Running Trading Hub for free: Kaggle GPU + Oracle Always Free

This is the plan for running the whole toolkit on free tiers only, tuned for the Indian market (NSE).
Nothing in it needs a paid account. Two of the services ask for a card or phone number to verify you
(noted below); you create those accounts yourself, and no secret ever goes into this repository.

## The picture

```
                 ┌──────────────────────── Oracle Cloud Always Free VM ────────────────────────┐
  NSE website ──►│  market-lab dashboard (port 8810, localhost only)                           │
  Yahoo prices ─►│   ├─ Market tab: Smart Money, Sector Map, Charts, Swing Lab                 │
                 │   ├─ Forecast tab ◄── reads tonight's GPU forecasts (falls back to CPU)     │
                 │   ├─ Portfolio tab: skfolio (CPU, seconds)                                  │
                 │   └─ AI Ranking tab: Qlib + LightGBM (CPU, a few minutes, weekly)           │
                 │  cron: 17:00 IST refresh prices · 18:00 send GPU job · 20:00/22:00 fetch     │
                 └───────────────┬─────────────────────────────────────▲───────────────────────┘
                                 │ kaggle datasets version              │ kaggle kernels output
                                 │ kaggle kernels push                  │ (forecasts/*.json)
                                 ▼                                      │
                 ┌──────────────────────────── Kaggle (free GPU) ─────────────────────────────┐
                 │  trading-hub-nightly script: downloads NSE prices, runs Kronos-base and     │
                 │  TimesFM 2.5 on every stock, measures their past hit rate, writes JSON      │
                 └─────────────────────────────────────────────────────────────────────────────┘
   You ──► Tailscale (free) ──► the dashboard, from your laptop or phone
```

Why split it this way:
- **Kaggle is not a server.** Its notebooks are batch jobs: they start, run for up to 12 hours, and stop.
  They cannot answer clicks from a dashboard. So the GPU does the heavy work once a day, in bulk, and
  leaves files behind.
- **Oracle is a server but has no GPU.** Its free VM stays on all day, serves the dashboard, runs the
  light work (portfolio maths, the ranking model, data refresh) and shows the GPU results.
- **Every tab still works if Kaggle is unavailable**: the Forecast tab runs Kronos-small and TimesFM on
  the VM's CPU when there is no fresh GPU result (slower: about 10-60 seconds per stock).

## What the free tiers give you (checked December 2026)

| | What you get | Limits that matter here |
|---|---|---|
| **Kaggle** notebooks | NVIDIA T4 or P100 GPU, about 30 GPU hours a week (Kaggle shows your quota in settings; it can change) | 12 hours per session; GPU and internet need a phone-verified account; jobs are batch only |
| **Oracle Cloud Always Free** | Ampere A1 Arm VM: **2 OCPUs and 12 GB RAM** in total (halved from 4/24 on 15 June 2026), 200 GB disk, 10 TB/month traffic | Signing up needs a credit/debit card for identity (not charged on the free tier); A1 capacity is often "out of host capacity" in Mumbai/Hyderabad, so retry or pick another region; Oracle may reclaim a free VM that is idle (CPU, network and memory all under 20% for 7 days) |
| **Tailscale** | Private network between your devices and the VM, free for personal use | none for this use |
| **GitHub** | This repository | files over 100 MB are refused, so model weights live on Kaggle instead |
| **Hugging Face** | Model downloads (Kronos, TimesFM) | none; weights are also backed up to your Kaggle account |

Sources: Oracle's [Always Free resources](https://docs.oracle.com/en-us/iaas/Content/FreeTier/resourceref.htm),
the June 2026 change reported by [InfoQ](https://infoq.com/news/2026/07/oracle-cloud-free-tier-limits/),
Kaggle limits as summarised by [gpuperhour.com](https://gpuperhour.com/blog/free-cloud-gpus-and-credits).

### Will it fit?

- **GPU time:** one nightly run over ~500 NSE stocks (Kronos-base with 8 paths, TimesFM, plus a 12-date
  accuracy replay) is estimated at 30-60 minutes on a T4. Five runs a week is about 3-5 hours of a
  ~30-hour allowance. Measure the first real run and adjust `CONFIG` in `deploy/kaggle/push.py`.
- **VM memory (12 GB):** dashboard ~1 GB, Portfolio ~0.5 GB, Ranking while training ~3-4 GB,
  Forecast CPU fallback ~2 GB with both models loaded. That fits, with 4 GB swap as a cushion.
- **Idle reclaim:** the daily refresh, the nightly sync and the weekly ranking retrain keep the VM busy
  every day, which should keep it above Oracle's idle threshold. Check the VM's metrics after the
  first week.

## Honest risks

1. **NSE may block cloud servers.** market-lab's live Smart Money and Sector Map read nseindia.com,
   which often refuses requests from data-centre IP addresses. If that happens on Oracle, those live
   panels stay empty while everything built on Yahoo prices (charts, Swing Lab, Forecast, Portfolio,
   Ranking) still works. The fallback is to run the dashboard on your own PC during market hours and use
   Oracle for the after-hours jobs.
2. **Free tiers change without notice** (Oracle halved its free VM in 2026). The design avoids
   depending on any one of them: everything also runs on a Windows PC with `install.bat` / `run.bat`.
3. **Arm processors:** the Oracle VM is Arm (aarch64). PyTorch, LightGBM, skfolio and TimesFM ship Arm
   wheels. Qlib may compile from source on Arm, which `setup.sh` prepares for (build-essential, cmake),
   but it is the part most likely to need attention on first install.
4. **Yahoo Finance is an unofficial source.** It can rate-limit or change. The scripts download politely
   (one stock at a time) and the dashboard keeps everything it already downloaded.
5. **These are research tools.** No forecast or ranking here is investment advice. Each tab shows how the
   model did on data it had not seen; check it before giving any signal weight.

## Step by step

### 1. Kaggle (about 10 minutes)
1. Create a free account at kaggle.com and **verify your phone** (Settings > Phone verification).
   Without it, notebooks get no GPU and no internet.
2. Settings > API > **Create New Token**. Depending on the token type Kaggle gives you, either save the
   downloaded `kaggle.json` as `~/.kaggle/kaggle.json`, or save the token text as `~/.kaggle/access_token`
   and add `export KAGGLE_USERNAME=<your user name>` to `~/.bashrc`. Keep it private: it is a password.

### 2. Oracle Cloud (about 30 minutes)
1. Sign up at oracle.com/cloud/free. Pick a **home region** close to you (Mumbai or Hyderabad); it
   cannot be changed later. The card is for identity checks; stay on the free tier and do not upgrade
   unless you mean to.
2. Create a compute instance: shape **VM.Standard.A1.Flex, 2 OCPUs, 12 GB**, image **Ubuntu 24.04**,
   boot volume 100 GB, and add your SSH key. If you get "Out of host capacity", retry later or try
   another availability domain.
3. Leave the firewall closed. Only SSH (port 22) needs to be open; the dashboard is never exposed
   directly because it has no login.

### 3. Install on the VM
```bash
ssh ubuntu@<vm-ip>
git clone https://github.com/sanjay-0203/stock-market.git
cd stock-market
bash deploy/oracle/setup.sh            # 30-60 minutes: Python, libraries, 5 years of NSE prices, backtest
mkdir -p ~/.kaggle && nano ~/.kaggle/kaggle.json && chmod 600 ~/.kaggle/kaggle.json   # or access_token, see step 1
crontab -e                             # paste deploy/oracle/crontab.txt (fix the REPO path)
.venv/bin/python deploy/kaggle/push.py run      # first GPU run, by hand
```

### 4. Open it from your devices
Install Tailscale on the VM (`curl -fsSL https://tailscale.com/install.sh | sh && sudo tailscale up`)
and on your laptop/phone, then on the VM run `sudo tailscale serve --bg 8810`. The dashboard is then at
`https://<vm-name>.<your-tailnet>.ts.net`, visible only to your own devices.
Quick alternative without Tailscale: `ssh -L 8810:127.0.0.1:8810 ubuntu@<vm-ip>` and open
http://localhost:8810.

### 5. Back up the model weights (once)
```bash
.venv/bin/python deploy/kaggle/push.py backup
```
This copies Kronos (small, base, tokenizer) and TimesFM 2.5 into a **private** Kaggle dataset
`trading-hub-weights`, so the models survive even if their Hugging Face pages are removed. The code of
every project is already archived in `vendor/` in this repository.

## Daily rhythm (all times IST, Monday-Friday)

| Time | Where | What |
|---|---|---|
| 09:15-15:30 | Oracle | Live dashboard (Smart Money, Sector Map) if NSE allows the VM |
| 17:00 | Oracle | Download the day's prices, rerun the swing backtest |
| 18:00 | Oracle → Kaggle | Upload the stock list and holidays, start the GPU job |
| ~18:30-19:00 | Kaggle | Kronos + TimesFM forecasts for every stock, with hit rates |
| 20:00 (retry 22:00) | Kaggle → Oracle | Download forecasts; the Forecast tab shows them instantly |
| Saturday 09:00 | Oracle | Retrain the AI ranking on the week's data |

## Running on your own PC instead

Everything above is optional. On Windows: install Python 3.12, double-click `install.bat`, then
`run.bat`. The Forecast tab then runs the models on your PC's CPU (or GPU if PyTorch finds one), and you
can still use Kaggle for the nightly bulk run by running `push.py run` / `push.py fetch` yourself.
