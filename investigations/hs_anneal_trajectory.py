"""Trajectory diagnostic for the collapse-only anneals (sec 56): what the forward model produces
along the way, from each run's own per-snapshot record in meta.json.

For each run and a few snapshots: the forwarded GALAXY field's power relative to the truth's
(`pk_late`, per k-bin, noiseless truth) and the initial field's power relative to the truth's
(`pk_ini`), both at k ~ 0.05 / 0.1 / 0.2, plus the four-shell cos(dphi). A damped initial field
that cannot make halos shows up as galaxy power well below 1 early in the anneal; compensation by
the large scales shows up as initial-field power ABOVE 1 at low k.

usage: python hs_anneal_trajectory.py DIR [DIR ...]
"""
import json
import sys
from pathlib import Path

import numpy as np

R = Path("/pscratch/sd/c/cjacobus/hyppm_runs")
KS = (0.05, 0.1, 0.2)
ITS = (-1, 10, 30, 60, 90, 120, 160, 196)


def main():
    for d in sys.argv[1:]:
        M = json.load(open(R / d / "meta.json"))
        kc = np.asarray(M["kb_cen"])
        idx = [int(np.argmin(np.abs(kc - k0))) for k0 in KS]
        print(f"== {d.replace('hs_collapse_anneal_', '')}")
        print(f"   {'it':>4s} {'s':>5s} {'k_max':>6s} | galaxy P/P_true at k~"
              + "/".join(f"{k:g}" for k in KS) + " | IC P/P_true | cos(dphi) 4 shells")
        for m in M["meta"]:
            if m["it"] not in ITS:
                continue
            g = [m["pk_late"][i] for i in idx]
            p = [m["pk_ini"][i] for i in idx]
            fmt = lambda v: "  -- " if v is None else f"{v:5.2f}"
            print(f"   {m['it']:4d} {m['s']:5.2f} {m['k_max']:6.3f} | " + " ".join(fmt(v) for v in g)
                  + " | " + " ".join(fmt(v) for v in p) + " | "
                  + " ".join(f"{c:+.3f}" for c in m["cos"][:4]))


if __name__ == "__main__":
    main()
