"""One command for the PS1 demo: replay, offline map, then the local read-only API.

    python run_demo.py --data data/ps1

Needs no internet and no GPU. If the replay fails, the map from the last good run opens instead,
clearly labelled as an earlier run, and the exit code is 1. With --require-trained,
the demo propagates replay failures without showing an earlier map.
"""
import argparse
import json
import os
import socket
import subprocess
import sys
import threading
import time
import urllib.request
import webbrowser
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent
TITLE = "<h1>The Blackout: fire map</h1>"
SCORES = ROOT / "docs/ps1_blackout/synthetic_scores.json"  # measured scores shown on the map
EARLIER = "EARLIER RUN: the latest replay failed, this map is not from the current input"


def replay_and_map(data, out, require_trained=False):
    """Run the replay, then build the map only after a successful replay."""
    replay = [ROOT / "app/ps1/replay.py", "--data", data, "--out", out]
    if require_trained:
        replay.append("--require-trained")
    status = subprocess.run([sys.executable, *map(str, replay)], cwd=ROOT).returncode
    if status:
        return status
    build_map = [ROOT / "app/ui/build_map.py", "--run", out, "--html", out / "map.html", "--data", data,
                 "--scores", SCORES]
    return subprocess.run([sys.executable, *map(str, build_map)], cwd=ROOT).returncode


def models_used(out):
    """One line saying which model made the forecasts, with a loud warning for the fallback."""
    count = Counter(i["model"] for i in json.loads((out / "run_info.json").read_text(encoding="utf-8")))
    line = "Model used: " + ", ".join(f"{m} ({n} checkpoints)" for m, n in count.items())
    return line + ("\nWARNING: physics fallback was used, the trained model did not make every forecast"
                   if count["physics_fallback"] else "")


def earlier_map(out):
    """Labelled copy of the last good map, or None if there is none."""
    good = out / "map.html"
    if not good.exists():
        return None
    html = good.read_text(encoding="utf-8")
    if TITLE not in html:  # never show an old map without its label
        return None
    old = out / "map_earlier_run.html"
    old.write_text(html.replace(TITLE, f'<h1 style="color:#c00">{EARLIER}</h1>'), encoding="utf-8")
    return old


def free_port(first):
    """The first port from `first` that nothing answers on, so an older server is never shown by mistake."""
    for port in range(first, first + 20):
        with socket.socket() as s:
            s.settimeout(0.5)
            if s.connect_ex(("127.0.0.1", port)):
                return port
        print(f"Port {port} is already in use.", flush=True)
    return first


def open_when_ready(link, seconds=60):
    """Open the browser only once the server answers."""
    for _ in range(seconds):
        try:
            urllib.request.urlopen(link, timeout=5).close()
        except OSError:
            time.sleep(1)
        else:
            webbrowser.open(link)
            return True
    return False


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, help="folder with the organizer CSVs")
    ap.add_argument("--out", default="out", help="folder for the results (default: out)")
    ap.add_argument("--port", type=int, default=8000, help="port of the local API")
    ap.add_argument("--no-open", action="store_true", help="do not open the map in a browser")
    ap.add_argument("--no-api", action="store_true", help="stop after the map, do not start the API")
    ap.add_argument("--require-trained", action="store_true", help="fail if any checkpoint uses fallback")
    a = ap.parse_args(argv)
    data, out = Path(a.data).resolve(), Path(a.out).resolve()

    status = replay_and_map(data, out, a.require_trained)
    if status and a.require_trained:
        print("Strict demo verification failed. See replay output and run_info.json for details.", flush=True)
        return status
    ok = status == 0
    page = out / "map.html" if ok else earlier_map(out)
    print(models_used(out) if ok else "REPLAY FAILED, see the error above.", flush=True)
    if page is None:
        print("There is no earlier map to show.")
        return 1
    print(f"Map: {page}" + ("" if ok else f"\n{EARLIER}"), flush=True)
    if not a.no_open and (a.no_api or not ok):
        webbrowser.open(page.as_uri())
    if not ok:
        return 1
    if not a.no_api:
        a.port = free_port(a.port)
        link = f"http://127.0.0.1:{a.port}/"
        print(f"Open {link} for everything: fire, upload and satellite. Keep this window open (Ctrl+C stops it).", flush=True)
        if not a.no_open:
            threading.Thread(target=open_when_ready, args=(link,), daemon=True).start()
        try:
            return subprocess.run([sys.executable, "-m", "uvicorn", "app.api.main:app", "--port", str(a.port)],
                                  cwd=ROOT, env={**os.environ, "PS1_RUN_DIR": str(out)}).returncode
        except KeyboardInterrupt:
            pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
