#!/bin/bash
# One-time install on Mac / Linux: the dashboard, the three AI add-ons (each in its own environment),
# then your own price data and backtest. 20-40 minutes and a few GB the first time. Nothing is sent anywhere.
# Install one part only:  ./install.sh forecast   (main, forecast, portfolio or ranking)
set -e
cd "$(dirname "$0")"
PY=""
for c in python3.12 python3.11 python3.10 python3; do
  if command -v "$c" >/dev/null && "$c" -c 'import sys; assert (3,10) <= sys.version_info[:2] <= (3,12)' 2>/dev/null; then PY=$c; break; fi
done
if [ -z "$PY" ]; then echo "Python 3.10, 3.11 or 3.12 is needed: https://www.python.org/downloads/"; exit 1; fi
exec "$PY" hub.py install "$@"
