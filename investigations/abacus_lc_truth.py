"""TRUTH for the light-cone accuracy test (2026-11-27; the "external light-cone reference" item, DIFFPM_DESIGN.md 20.5): AbacusSummit base c000
ph000's own light cone, LightCone0 (observer at (-990, -990, -990) Mpc/h in the 2 Gpc/h box, the primary box's octant), as HEALPix count maps.

Each `LightCone0_heal_Step<NNNN>.asdf` holds the NESTED HEALPix pixel (Nside 16384; ordering verified: 98% of the pixels fall in the + octant
as nested, 25% as ring) of every particle that crossed the light cone during that step, i.e. one radial shell between the previous step's
comoving distance and this step's `CoordinateDistanceHMpc`. Maps are degraded to Nside 256 (nested: a right shift by 12 bits) and stored per
step with the shell bounds; nothing is resampled in radius here (the comparison bins steps into wider shells).
    python abacus_lc_truth.py  (LagrangianCA env: abacusutils for the blosc codec) -> /pscratch/.../abacus_lc_truth/
"""
import glob
import json
import os
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

SRC = "/global/cfs/cdirs/desi/public/cosmosim/AbacusSummit/AbacusSummit_base_c000_ph000/lightcones/heal"
OUT = Path("/pscratch/sd/c/cjacobus/hyppm_runs/abacus_lc_truth")
OUT.mkdir(parents=True, exist_ok=True)
NSIDE, SHIFT = 256, 12                                     # 16384 -> 256: 4^6 children per parent in the nested scheme
RMAX = float(os.environ.get("ALT_RMAX", 2000.0))


def one(f):
    import abacusnbody.data.asdf  # noqa: F401  (registers the blosc codec)
    import asdf
    step = int(re.search(r"Step(\d+)", f).group(1))
    out = OUT / f"heal{NSIDE}_step{step:04d}.npy"
    with asdf.open(f) as af:
        h = af["header"]
        r, z = float(h["CoordinateDistanceHMpc"]), float(h["Redshift"])
        if r > RMAX:
            return None
        if not out.exists():
            m = np.zeros(12 * NSIDE ** 2, np.int64)
            pix = af["data"]["heal"]
            for i0 in range(0, pix.shape[0], 1 << 27):
                m += np.bincount(np.asarray(pix[i0:i0 + (1 << 27)]).astype(np.int64) >> SHIFT, minlength=12 * NSIDE ** 2)
            np.save(out, m.astype(np.uint32))
        n = int(np.load(out, mmap_mode="r").sum(dtype=np.int64))
    return dict(step=step, r=r, z=z, a=1.0 / (1.0 + z), n=n, file=out.name)


if __name__ == "__main__":
    files = sorted(glob.glob(f"{SRC}/LightCone0_heal_Step*.asdf"))
    with ProcessPoolExecutor(int(os.environ.get("ALT_NPROC", 16))) as ex:
        rows = [r for r in ex.map(one, files) if r is not None]
    # shell bounds: each step's map covers (the next nearer step's distance, this step's distance]
    rows.sort(key=lambda r: -r["r"])
    for i, r in enumerate(rows):
        r["r_inner"] = rows[i + 1]["r"] if i + 1 < len(rows) else 0.0
    json.dump(dict(nside=NSIDE, nest=True, origin=[-990.0] * 3, box=2000.0, particle_mass=2109081520.453063, rows=rows),
              open(OUT / "index.json", "w"), indent=1)
    print(f"{len(rows)} shells, r {rows[-1]['r']:.0f} .. {rows[0]['r']:.0f} Mpc/h, particles {sum(r['n'] for r in rows):.3e}", flush=True)
