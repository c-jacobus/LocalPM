"""Accumulating gate ledger `results/ic_gates.json` (FFT_FREE_IC_LPT.md sec 8). One entry per gate
run, keyed by gate name; re-running a gate replaces its entry. Written atomically."""
from hyppm.settings import ENV  # the engine's settings layer (explicit Config settings -> environment -> default)
import json
import os
import subprocess
import time

LEDGER = os.path.join(os.path.dirname(__file__), "..", "..", "results", "ic_gates.json")


def _git_rev():
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"],
                                       cwd=os.path.dirname(__file__), text=True).strip() + "+wt"
    except Exception:
        return "unknown"


def record(gate, entry):
    path = os.path.abspath(LEDGER)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    data = {}
    if os.path.exists(path):
        with open(path) as f:
            data = json.load(f)
    gate = gate + ENV.get("IC_LEDGER_SUFFIX", "")     # e.g. _cascade: a re-run of a gate on a variant keeps the original entry
    entry = dict(entry, gate=gate, time=time.strftime("%Y-%m-%d %H:%M:%S"), code=_git_rev())
    data[gate] = entry
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(data, f, indent=1, default=float)
    os.replace(tmp, path)
    print(json.dumps({gate: entry}, indent=1, default=float)[:4000])
    return entry
