#!/bin/bash
# Starts the dashboard and its add-ons, then opens http://localhost:8810. If it is already running, just opens it.
cd "$(dirname "$0")"
[ -x .venv/bin/python ] || { echo "Run ./install.sh first."; exit 1; }
exec .venv/bin/python hub.py run
