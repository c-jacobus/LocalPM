"""IC kernel fits for tiers FINER than 1024 per Gpc/h (2026-11-21, user: "Continue with the IC treatment and preparation for HR tests";
DIFFPM_DESIGN.md section 16.5). At dx = 0.1953 Mpc/h the coarse fit (rmax capped at 51.2 coarse cells after the 200 Mpc/h ball OOM-killed
the host) read 2.6e-2 / 3.0e-2 / 2.1e-1 (delta / phi / psi_2) against ~2e-4 at the production tiers. This script redoes the fine fits
and the coarse delta / phi fits under variants and prints the direction-averaged relative error per |k| band, to locate the error and
choose the box-following treatment.
    JAX_PLATFORMS=cpu IFT_DX=0.1953125 python ic_fine_tier_fit.py   -> results/ic_fine_tier_fit.json
"""
import json
import os
import time
from pathlib import Path

import numpy as onp

from hyppm.ic import fits_build as FB, gauss_fit as gf, multilevel as ml

dx = float(os.environ.get("IFT_DX", 0.1953125))
L = float(os.environ.get("IFT_BOX", 512 * dx))
pk = gf.load_pk()
s = FB.DX0 / dx
KN = onp.pi / dx
K_HI, K_A, K_TIGHT = 0.65 * KN, 0.25 * s, 0.45 * s
pkf = FB.dewiggle(pk)
fits = {}
for kind, smin in (("delta", 0.4), ("phi", 0.6)):
    fits[kind] = gf.fit_operator(kind, K_A, K_HI, dx, pkf, nonneg=True, sigma_min_h=smin, sigma_max=4 / K_A, kband=K_HI, trunc=5.0,
                                 k_tight=K_TIGHT, w_low=0.1, tol=5e-4, prune=True, n_dir=48)
co = dict(dr=6.0 / s, screen_min=5.0 / s, poles_per_decade=3, corner_weight=0.3, k_max=onp.pi / (4 * dx))
bands = [(1e-3, 2 * onp.pi / L), (2 * onp.pi / L, 0.2), (0.2, 1.0), (1.0, 10.0)]
variants = {"capped (current)": dict(),
            "capped, k_min = 2 pi / L": dict(k_min=2 * onp.pi / L),
            "capped, k_min = 2 pi / L, screen_min = rmax / 2": dict(k_min=2 * onp.pi / L, screen_min=None),
            "rmax 80, k_min = 2 pi / L": dict(k_min=2 * onp.pi / L, rmax=80.0, cap=False)}
rec = dict(dx=dx, box=L, variants={})
for name, v in variants.items():
    kw = dict(co); kw.update({k_: v_ for k_, v_ in v.items() if k_ != "cap"})
    if v.get("cap") is False:
        kw["rmax"], kw["rmax_cells"] = v["rmax"], 1e9
    t0 = time.time()
    row = {}
    for kind in ("delta", "phi"):
        try:
            sp, (kk, prof) = ml.fit_coarse(kind, fits["delta"], fits["phi"], pk, return_profile=True, **kw)
        except MemoryError as e:
            row[kind] = f"MemoryError {e}"; continue
        bmax = {f"{lo:.3g}-{hi:.3g}": (float(onp.abs(prof[(kk >= lo) & (kk < hi)]).max()) if ((kk >= lo) & (kk < hi)).any() else None)
                for lo, hi in bands}
        row[kind] = dict(fit_err=sp.fit_err, rmax=float(sp.rmax), poles=len(sp.poles), by_band=bmax)
    rec["variants"][name] = row
    print(f"[ift] {name} ({time.time() - t0:.0f} s): " + "; ".join(
        f"{k_} err {r_['fit_err']:.1e} rmax {r_['rmax']:.0f} poles {r_['poles']} bands " + " ".join(f"[{b}] {e:.1e}" for b, e in r_["by_band"].items() if e is not None)
        if isinstance(r_, dict) else f"{k_} {r_}" for k_, r_ in row.items()), flush=True)
(Path(__file__).resolve().parents[1] / "results" / "ic_fine_tier_fit.json").write_text(json.dumps(rec, indent=1))
