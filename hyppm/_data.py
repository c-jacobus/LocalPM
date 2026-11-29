"""Where the engine finds its small calibration records (2026-11-18; DIFFPM_DESIGN.md section 12).

The engine used to read a few JSON records straight from the repository's `results/` folder, which does not exist next to an INSTALLED
copy. `find(name)` looks, in order, in `HYPPM_DATA_DIR` (if set), in the source checkout's `results/` (so a record regenerated there
wins), and in the packaged `hyppm/data/` (the copies shipped with the wheel). `out_dir()` is where modules may WRITE records: the
checkout's `results/` when it exists, else `HYPPM_OUT_DIR` or the working directory -- never inside the installed package.
`scratch()` is the root for caches and run directories (kernel-fit cache, JAX compilation cache, run outputs): `HYPPM_SCRATCH`, else
`$PSCRATCH` / `$SCRATCH` (on Perlmutter: the paths this project always used), else `~/.cache/hyppm`.
"""
import os
from pathlib import Path

from hyppm.settings import ENV

_PKG = Path(__file__).resolve().parent
_REPO_RESULTS = _PKG.parent / "results"


def find(name):
    cands = ([Path(ENV["HYPPM_DATA_DIR"]) / name] if ENV.get("HYPPM_DATA_DIR") else []) + [_REPO_RESULTS / name, _PKG / "data" / name]
    for c in cands:
        if c.exists():
            return c
    raise FileNotFoundError(f"{name}: not in " + ", ".join(str(c.parent) for c in cands))


def out_dir():
    if _REPO_RESULTS.is_dir():
        return _REPO_RESULTS
    d = Path(ENV.get("HYPPM_OUT_DIR", os.getcwd()))
    d.mkdir(parents=True, exist_ok=True)
    return d


def scratch():
    for k in ("HYPPM_SCRATCH", "PSCRATCH", "SCRATCH"):
        v = ENV.get(k)
        if v:
            return Path(v)
    return Path.home() / ".cache" / "hyppm"
