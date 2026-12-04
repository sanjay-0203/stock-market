"""Send the nightly forecast job to Kaggle's free GPUs and bring the results back.

Needs the official Kaggle CLI (pip install kaggle) and your Kaggle API token in ~/.kaggle/kaggle.json
(Kaggle > Settings > API > Create New Token). Your Kaggle account must be phone-verified so the job may
use a GPU and the internet. Nothing here runs without your own token.

    python deploy/kaggle/push.py run      # upload stock list + Kronos code, start the GPU job
    python deploy/kaggle/push.py status   # is it still running?
    python deploy/kaggle/push.py fetch    # download the finished forecasts for the dashboard
    python deploy/kaggle/push.py backup   # one-off: copy the model weights into a private Kaggle dataset

On the Oracle server, cron runs `run` after the market closes and `fetch` two hours later
(see deploy/oracle/crontab.txt)."""
import json
import os
import shutil
import subprocess
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
BUILD = ROOT / "data" / "kaggle_build"
NIGHTLY = ROOT / "services" / "forecast" / "data" / "nightly"
HUB = os.environ.get("HUB_URL", "http://127.0.0.1:8810")
CONFIG = {"horizon": 20, "paths": 8, "accuracy_points": 12, "accuracy_horizon": 5,
          "kronos_model": "NeoQuasar/Kronos-base", "kronos_tokenizer": "NeoQuasar/Kronos-Tokenizer-base",
          "timesfm_model": "google/timesfm-2.5-200m-pytorch"}


def kaggle(*args, check=True):
    exe = shutil.which("kaggle") or str(Path(sys.executable).parent / "kaggle")
    print("$ kaggle " + " ".join(args), flush=True)
    return subprocess.run([exe, *args], check=check, text=True, capture_output=True)


def user():
    if os.environ.get("KAGGLE_USERNAME"):
        return os.environ["KAGGLE_USERNAME"]
    p = Path.home() / ".kaggle" / "kaggle.json"
    if p.exists():
        return json.loads(p.read_text())["username"]
    try:   # newer tokens (KAGGLE_API_TOKEN or ~/.kaggle/access_token) carry no username: ask Kaggle
        from kaggle.api.kaggle_api_extended import KaggleApi
        api = KaggleApi()
        api.authenticate()
        name = api.config_values.get("username")
        if name:
            return name
    except Exception as e:
        print(f"Kaggle sign-in failed: {e}", flush=True)
    sys.exit("No Kaggle token found. Kaggle > Settings > API > Create New Token, then either save kaggle.json in "
             "~/.kaggle/, or save the token in ~/.kaggle/access_token and set KAGGLE_USERNAME to your user name.")


def hub(path):
    with urllib.request.urlopen(HUB + path, timeout=30) as r:
        return json.loads(r.read())


def build(u):
    code, kern = BUILD / "code", BUILD / "kernel"
    shutil.rmtree(BUILD, ignore_errors=True)
    code.mkdir(parents=True)
    kern.mkdir()
    shutil.copytree(ROOT / "services" / "forecast" / "kronos_model", code / "kronos_model",
                    ignore=shutil.ignore_patterns("__pycache__"))
    try:
        syms = [s for s in hub("/api/hub/symbols?tf=1d")["symbols"] if s not in {"INDIAVIX"}]
        hol = hub("/api/hub/holidays")["days"]
    except Exception as e:
        sys.exit(f"The dashboard must be running so the stock list and NSE holidays can be read ({e}).")
    (code / "universe.txt").write_text("\n".join(syms))
    (code / "config.json").write_text(json.dumps({**CONFIG, "holidays": hol}))
    (code / "dataset-metadata.json").write_text(json.dumps(
        {"title": "trading-hub-code", "id": f"{u}/trading-hub-code", "licenses": [{"name": "other"}]}))
    shutil.copy(HERE / "nightly_forecast.py", kern / "nightly_forecast.py")
    (kern / "kernel-metadata.json").write_text(json.dumps({
        "id": f"{u}/trading-hub-nightly", "title": "trading-hub-nightly", "code_file": "nightly_forecast.py",
        "language": "python", "kernel_type": "script", "is_private": True, "enable_gpu": True,
        "enable_internet": True, "dataset_sources": [f"{u}/trading-hub-code"], "competition_sources": [],
        "kernel_sources": []}))
    return code, kern, len(syms)


def run():
    u = user()
    code, kern, n = build(u)
    exists = kaggle("datasets", "status", f"{u}/trading-hub-code", check=False).returncode == 0
    if exists:
        kaggle("datasets", "version", "-p", str(code), "-m", "nightly refresh", "-r", "zip")
    else:
        kaggle("datasets", "create", "-p", str(code), "-r", "zip")       # private by default
    r = kaggle("kernels", "push", "-p", str(kern))
    print(r.stdout.strip())
    print(f"Started the GPU job for {n} stocks: https://www.kaggle.com/code/{u}/trading-hub-nightly")


def status():
    print(kaggle("kernels", "status", f"{user()}/trading-hub-nightly").stdout.strip())


def fetch():
    u = user()
    st = kaggle("kernels", "status", f"{u}/trading-hub-nightly").stdout.lower()
    if "complete" not in st:
        sys.exit(f"Not finished yet: {st.strip()}")
    tmp = BUILD / "out"
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    kaggle("kernels", "output", f"{u}/trading-hub-nightly", "-p", str(tmp))
    src = next(tmp.rglob("manifest.json"), None)
    if not src:
        sys.exit("The job finished but wrote no forecasts; open it on Kaggle to see its log.")
    NIGHTLY.parent.mkdir(parents=True, exist_ok=True)
    old = NIGHTLY.with_name("nightly.old")
    shutil.rmtree(old, ignore_errors=True)
    if NIGHTLY.exists():
        NIGHTLY.rename(old)
    shutil.copytree(src.parent, NIGHTLY / "forecasts")
    shutil.rmtree(old, ignore_errors=True)
    print("Forecasts ready:", (NIGHTLY / "forecasts" / "manifest.json").read_text())


def backup():
    """A private Kaggle dataset holding the exact model weights, so the models survive even if their
    Hugging Face pages disappear. Run once (and again when you change models)."""
    u = user()
    try:
        from huggingface_hub import snapshot_download
    except ImportError:                                     # use the forecast add-on's environment, which has it
        py = ROOT / "services" / "forecast" / ".venv" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
        sys.exit(subprocess.call([str(py), __file__, "backup"]))
    d = BUILD / "weights"
    shutil.rmtree(d, ignore_errors=True)
    for repo in (CONFIG["kronos_model"], "NeoQuasar/Kronos-small", CONFIG["kronos_tokenizer"], CONFIG["timesfm_model"]):
        snapshot_download(repo, local_dir=d / repo.replace("/", "__"))
    (d / "dataset-metadata.json").write_text(json.dumps(
        {"title": "trading-hub-weights", "id": f"{u}/trading-hub-weights", "licenses": [{"name": "other"}]}))
    kaggle("datasets", "create", "-p", str(d), "-r", "zip")
    print(f"Weights saved privately: https://www.kaggle.com/datasets/{u}/trading-hub-weights")


if __name__ == "__main__":
    {"run": run, "status": status, "fetch": fetch, "backup": backup}.get((sys.argv[1:] or ["?"])[0],
                                                                       lambda: sys.exit(__doc__))()
