@echo off
rem One-time install on Windows: the dashboard, the three AI add-ons (each in its own environment),
rem then your own price data and backtest. 20-40 minutes and a few GB the first time. Nothing is sent anywhere.
rem Install one part only:  install.bat forecast   (main, forecast, portfolio or ranking)
cd /d "%~dp0"
set PYTHONUTF8=1
set PY=
for %%V in (3.12 3.11 3.10) do if not defined PY (py -%%V -c "import sys" >nul 2>nul && set PY=py -%%V)
if not defined PY (python -c "import sys; assert (3,10) <= sys.version_info[:2] <= (3,12)" >nul 2>nul && set PY=python)
if not defined PY (echo Python 3.10, 3.11 or 3.12 is needed: https://www.python.org/downloads/ ^(tick "Add python.exe to PATH"^) & pause & exit /b 1)
%PY% hub.py install %*
pause
