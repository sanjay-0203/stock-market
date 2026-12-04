#!/bin/bash
# Sets up Trading Hub on an Oracle Cloud Always Free VM (Ampere A1, Ubuntu 22.04/24.04, ARM64).
# Run as the default "ubuntu" user, from the cloned repo:   bash deploy/oracle/setup.sh
# What it does: installs Python 3.12 and build tools, adds 4 GB of swap (the free VM has 12 GB RAM),
# runs the normal installer, installs the Kaggle CLI, and registers the dashboard as a service that
# starts on boot. The dashboard listens on 127.0.0.1 only: reach it through Tailscale or an SSH tunnel
# (see docs/DEPLOYMENT.md), never by opening port 8810 to the internet, because it has no login.
set -e
cd "$(dirname "$0")/../.."
REPO=$(pwd)
sudo apt-get update -y
sudo apt-get install -y software-properties-common git curl build-essential cmake libgomp1
# Ubuntu 24.04 ships Python 3.12 but not its venv module; 22.04 needs the deadsnakes archive for 3.12
if ! sudo apt-get install -y python3.12 python3.12-venv python3.12-dev; then
  sudo add-apt-repository -y ppa:deadsnakes/ppa && sudo apt-get update -y
  sudo apt-get install -y python3.12 python3.12-venv python3.12-dev
fi
if [ ! -f /swapfile ]; then
  sudo fallocate -l 4G /swapfile && sudo chmod 600 /swapfile && sudo mkswap /swapfile && sudo swapon /swapfile
  echo '/swapfile none swap sw 0 0' | sudo tee -a /etc/fstab
fi
python3.12 hub.py install
.venv/bin/pip install -q kaggle huggingface_hub
sed "s#__REPO__#$REPO#g; s#__USER__#$USER#g" deploy/oracle/trading-hub.service | sudo tee /etc/systemd/system/trading-hub.service >/dev/null
sudo systemctl daemon-reload && sudo systemctl enable --now trading-hub
echo
echo "Running. Next: (1) put your Kaggle token in ~/.kaggle/kaggle.json (chmod 600),"
echo "(2) add the jobs in deploy/oracle/crontab.txt with: crontab -e,"
echo "(3) install Tailscale to open the dashboard from your phone or laptop (docs/DEPLOYMENT.md)."
