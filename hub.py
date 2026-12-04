"""Trading Hub launcher: installs and starts the dashboard and its add-on services.

    python hub.py install            # everything (first time: 20-40 minutes, a few GB)
    python hub.py install forecast   # only one part: main, forecast, portfolio or ranking
    python hub.py run                # start everything; the dashboard opens at http://localhost:8810
    python hub.py run --server       # same, without opening a browser (for the Oracle server)

Each add-on lives in services/<name>/ with its own Python environment (.venv) so their libraries
never clash with each other or with the dashboard. Only the Python standard library is used here."""
import os
import platform
import subprocess
import sys
import time
import urllib.request
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parent
WIN = os.name == "nt"
PORT = 8810
SERVICES = {
    "forecast": {"port": 8811, "title": "Forecast (Kronos + TimesFM)", "torch": True},
    "portfolio": {"port": 8813, "title": "Portfolio (skfolio)"},
    "ranking": {"port": 8814, "title": "AI Stock Ranking (Qlib)"},
}


def venv_python(folder):
    return folder / ".venv" / ("Scripts/python.exe" if WIN else "bin/python")


def sh(cmd, **kw):
    print("  $ " + " ".join(str(c) for c in cmd), flush=True)
    subprocess.check_call([str(c) for c in cmd], **kw)


def make_venv(folder):
    py = venv_python(folder)
    if not py.exists():
        sh([sys.executable, "-m", "venv", folder / ".venv"])
    sh([py, "-m", "pip", "install", "-q", "--upgrade", "pip"])
    return py


def install_main():
    print("\n== Dashboard (market-lab) ==", flush=True)
    py = make_venv(ROOT)
    sh([py, "-m", "pip", "install", "-q", "-r", ROOT / "requirements.txt"])
    (ROOT / "data").mkdir(exist_ok=True)
    print("Downloading about 5 years of daily prices and running the swing backtest (10-20 minutes)...", flush=True)
    sh([py, "-m", "lab.setup"], cwd=ROOT)


def install_service(name):
    s, folder = SERVICES[name], ROOT / "services" / name
    print(f"\n== {s['title']} ==", flush=True)
    py = make_venv(folder)
    reqs = folder / "requirements.txt"
    if name == "ranking" and platform.machine().lower() in ("aarch64", "arm64") and sys.platform != "darwin":
        # PyPI has no Arm Linux build of Qlib (e.g. the Oracle Ampere VM): build it from the archived source
        print("  Arm Linux: building Qlib from vendor/qlib (needs build-essential)", flush=True)
        os.environ["SETUPTOOLS_SCM_PRETEND_VERSION"] = "0.9.7"
        sh([py, "-m", "pip", "install", "-q", "cython", "setuptools-scm", "numpy"])
        sh([py, "-m", "pip", "install", "-q", ROOT / "vendor" / "qlib", "lightgbm>=4.0", "pandas>=2.2,<3"])
        return
    if s.get("torch") and sys.platform != "darwin":
        # the CPU-only build of PyTorch is ~200 MB instead of several GB with the graphics-card libraries
        sh([py, "-m", "pip", "install", "-q", "torch", "--index-url", "https://download.pytorch.org/whl/cpu"])
    sh([py, "-m", "pip", "install", "-q", "-r", reqs])


def install(parts):
    v = sys.version_info
    if not ((3, 11) <= v[:2] <= (3, 12)):
        sys.exit(f"Python 3.11 or 3.12 is needed (skfolio needs 3.11+, Qlib supports up to 3.12); this is {v.major}.{v.minor}. "
                 "Install 3.12 from https://www.python.org/downloads/ and run the installer again.")
    parts = parts or ["main", *SERVICES]
    for p in parts:
        if p == "main":
            install_main()
        elif p in SERVICES:
            try:
                install_service(p)
            except subprocess.CalledProcessError as e:
                print(f"!! {p} did not install ({e}). The rest still works; retry with: python hub.py install {p}", flush=True)
        else:
            sys.exit(f"unknown part {p}: use main, " + ", ".join(SERVICES))
    print("\nInstalled. Start it any time with run.bat (Windows) or ./run.sh (Mac / Linux).", flush=True)


def up(url):
    try:
        urllib.request.urlopen(url, timeout=2)
        return True
    except Exception:
        return False


def run(server=False):
    if up(f"http://127.0.0.1:{PORT}/api/status"):
        print(f"Already running: http://localhost:{PORT}")
        if not server:
            webbrowser.open(f"http://localhost:{PORT}")
        return
    py = venv_python(ROOT)
    if not py.exists():
        sys.exit("Run the installer first (install.bat on Windows, ./install.sh on Mac / Linux).")
    logs = ROOT / "data" / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "HUB_URL": f"http://127.0.0.1:{PORT}", "PYTHONUTF8": "1", "PYTHONUNBUFFERED": "1"}
    procs = []
    for name, s in SERVICES.items():
        folder = ROOT / "services" / name
        spy = venv_python(folder)
        if not spy.exists():
            print(f"  {s['title']}: not installed (python hub.py install {name})")
            continue
        log = open(logs / f"{name}.log", "a", encoding="utf-8")
        procs.append(subprocess.Popen([str(spy), "-u", "server.py", "--port", str(s["port"])], cwd=folder, env=env,
                                      stdout=log, stderr=subprocess.STDOUT))
        print(f"  {s['title']}: starting on port {s['port']} (log: data/logs/{name}.log)")
    main = subprocess.Popen([str(py), "-u", "app.py"], cwd=ROOT, env=env)
    for _ in range(40):
        if up(f"http://127.0.0.1:{PORT}/api/status"):
            break
        time.sleep(0.5)
    if not server:
        webbrowser.open(f"http://localhost:{PORT}")
    print(f"Trading Hub: http://localhost:{PORT}  (close this window, or press Ctrl+C, to stop everything)", flush=True)
    try:
        main.wait()
    except KeyboardInterrupt:
        pass
    finally:
        for p in procs + [main]:
            if p.poll() is None:
                p.terminate()


if __name__ == "__main__":
    cmd, *rest = sys.argv[1:] or ["run"]
    if cmd == "install":
        install(rest)
    elif cmd == "run":
        run(server="--server" in rest)
    else:
        sys.exit(__doc__)
