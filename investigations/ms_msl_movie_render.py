"""Render the six-panel movies of `ms_msl_hmc.py` MSL_MOVIE runs (MULTISCALE_RESULTS.md sec 8).

Compacts each frame's kernel line in meta.json to the form `ms_msl_hmc.py` now writes (runs launched
before that change wrote a longer line that overflows the figure; idempotent), then calls
`anneal_six_panel_render.py` for the last frame (PNG) and the movie (MP4), written to OUT
(default $SCRATCH/hyppm_movies -- movies stay off the home quota).

usage: python ms_msl_movie_render.py NAME [NAME ...]      (NAME = the MSL_MOVIE value)
"""
import json
import os
import re
import subprocess
import sys
from pathlib import Path

RUNS = Path("/pscratch/sd/c/cjacobus/hyppm_runs")
OUT = Path(os.environ.get("SIX_OUT_DIR", "/pscratch/sd/c/cjacobus/hyppm_movies"))
HERE = Path(__file__).resolve().parent


def compact(t):
    if not t:
        return t
    t = t.replace(r";  galaxies shown through it and a $k = 0.6$ display taper", "")
    m = re.match(r"multiscale weights \$w_0\\ldots w_5\$ = ([0-9. ]+?)(;  half weight at \$k\$ = ([0-9.]+))? "
                 r"\$h\\,\{\\rm Mpc\}\^\{-1\}\$$", t)
    if m:
        w, kh = m.group(1).strip(), m.group(3)
        t = ((f"multiscale likelihood, half weight at $k$ = {kh}" + r" $h\,{\rm Mpc}^{-1}$;  "
              if kh else "multiscale likelihood;  ") + r"weights $w_0\ldots w_5$ = " + w)
    return t


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, SIX_OUT_DIR=str(OUT), JAX_PLATFORMS="cpu")
    for name in sys.argv[1:]:
        d = RUNS / f"ms_msl_movie_{name}"
        mj = d / "meta.json"
        meta = json.load(open(mj))
        for fr in meta["meta"]:
            fr["kernel_text"] = compact(fr.get("kernel_text"))
        tmp = mj.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(meta))
        os.replace(tmp, mj)
        for what in (["frame", "-1"], ["movie"]):
            subprocess.run([sys.executable, str(HERE / "anneal_six_panel_render.py"), str(d)] + what,
                           check=True, env=env)
        print(f"  {name}: {len(meta['meta'])} frames -> {OUT}", flush=True)


if __name__ == "__main__":
    main()
