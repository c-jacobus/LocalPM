"""FoG part A: how much line-of-sight velocity dispersion does each velocity source actually have?

This has to be measured BEFORE any redshift-space accuracy comparison, and it is not a detour:
Fingers of God ARE the intra-halo LOS velocity dispersion, so the amplitude measured here is the
FoG signal itself. Three sources, per halo, binned by mass:

  * the PM's own momentum (`pi_final_*`, converted with `heft_common.pi_to_velocity`) -- what the
    forward model can actually produce at RES_PM=512 / N_P=16;
  * Quijote's own real z=0 particle velocities -- the truth, with genuine virial motions;
  * Evrard et al. (2008)'s virial scaling `sigma_v = sigma_15 (h(z) M / 1e15)^alpha` -- an
    EXTERNAL, absolute, dimensional prediction that neither field can bias.

The third is the point. This project's own standing rule is that an accuracy claim must be
preceded by an absolute check against a known physical value, never a ratio and never one
computed from the same data it is validating -- and a velocity dispersion in km/s against a
published virial scaling is exactly that. If the PM under-produces virial dispersion (a
well-known property of few-step PM at finite mesh, not a defect of this project), then the
surrogate's FoG kernel must be calibrated to the dispersion the MODEL has, and the gap to Evrard
reported as a physical-realism limit -- not silently absorbed.

Env: HS_REAL (realization; unset = legacy), HS_NMIN (minimum members, default 50).
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as onp

from hyppm.inference import heft_common as hc
import hs_seed
from hyppm.tracer import halo_surrogate as hs
from hs_c1_s1 import halo_table

RES = int(os.environ.get("HS_RES", 512))
BOX = hc.BOXSIZE
DX = BOX / RES
N_MIN = int(os.environ.get("HS_NMIN", 50))
REAL = hs_seed.get_real()
SEEDTAG = hs_seed.seed_tag(REAL)
LOS_AXIS = 2
OUT = Path(__file__).resolve().parent.parent / "results"
MASS_EDGES = onp.geomspace(1e13, 3e15, 13)


def log(m):
    print(m, flush=True)


def per_halo_los_dispersion(v_flat, members, offsets):
    """Member LOS velocity dispersion about each halo's OWN mean -- the FoG width, per halo.

    Computed with the two-pass form (subtract the mean, then square) rather than
    `<v^2> - <v>^2`: at these velocities the one-pass form loses several digits to cancellation,
    and the quantity being measured is a difference of similar numbers by construction.
    """
    vz = v_flat[members, LOS_AXIS]
    n = onp.diff(offsets)
    sums = onp.add.reduceat(vz, offsets[:-1])
    mean = sums / n
    resid = vz - onp.repeat(mean, n)
    var = onp.add.reduceat(resid ** 2, offsets[:-1]) / onp.maximum(n - 1, 1)
    return onp.sqrt(onp.maximum(var, 0.0))


def main():
    t0 = time.time()
    log(f"=== FoG part A: LOS velocity dispersion vs halo mass (seed={SEEDTAG}, "
        f"N_min={N_MIN}) ===")
    cosmo = hc.build_cosmo()
    a = hc.A_END
    aH = a * 100.0 * float(cosmo.E(a))
    log(f"[units] a = {a:.4f}, aH = {aH:.4f} km/s per Mpc/h  "
        f"(1 Mpc/h of LOS shift == {aH:.1f} km/s)")

    group_id = hs_seed.load_fof(REAL)
    tbl = halo_table(group_id, N_MIN)
    mem, off = tbl["members"], tbl["offsets"]
    mass = tbl["mass"]
    log(f"[halos] {mass.size} with >= {N_MIN} members, "
        f"M {mass.min():.3e} - {mass.max():.3e} Msun/h")

    sources = {}

    # --- the PM's own momentum ---
    pi_path = (hc.CACHE_DIR / f"pi_final_fiducial_real{REAL}.npy") if REAL is not None else None
    if pi_path is not None and pi_path.exists():
        pi = onp.load(pi_path).astype(onp.float64).reshape(-1, 3)
        v_pm = onp.asarray(hc.pi_to_velocity(pi, a, cosmo))
        del pi
        sources["PM (model)"] = per_halo_los_dispersion(v_pm, mem, off)
        del v_pm
        log(f"[PM] dispersion computed")
    else:
        log(f"[PM] SKIPPED -- no {pi_path}")

    # --- Quijote's own real velocities ---
    vq_path = (Path(f"/pscratch/sd/c/cjacobus/Quijote/Training/fiducial_numpy/{REAL}")
               / "vel_z0.0.npy") if REAL is not None else (hc.QUIJOTE_DIR / "vel_z0.0.npy")
    v_q = onp.load(vq_path).astype(onp.float64).reshape(-1, 3)
    sources["Quijote (truth)"] = per_halo_los_dispersion(v_q, mem, off)
    del v_q
    log(f"[Quijote] dispersion computed from {vq_path}")

    # --- binned comparison, against Evrard's external prediction ---
    idx = onp.digitize(mass, MASS_EDGES) - 1
    rows = []
    log(f"\n  {'M bin':>23s} {'N_halo':>7s} " +
        "".join(f"{s:>18s}" for s in sources) + f"{'Evrard':>10s}" +
        "".join(f"{s.split()[0]+'/Evr':>12s}" for s in sources))
    for b in range(len(MASS_EDGES) - 1):
        sel = idx == b
        n = int(sel.sum())
        if n < 20:
            continue
        m_med = float(onp.median(mass[sel]))
        ev = float(hs.sigma_v_evrard(m_med, a=a, E_a=float(cosmo.E(a))))
        row = dict(m_lo=float(MASS_EDGES[b]), m_hi=float(MASS_EDGES[b + 1]), m_med=m_med,
                   n_halo=n, evrard_kms=ev)
        line = f"  {MASS_EDGES[b]:9.2e}-{MASS_EDGES[b+1]:9.2e} {n:>7d} "
        for s, d in sources.items():
            med = float(onp.median(d[sel]))
            row[f"sigma_{s}"] = med
            row[f"ratio_{s}"] = med / ev
            line += f"{med:>13.1f} km/s"
        line += f"{ev:>10.1f}"
        for s in sources:
            line += f"{row[f'ratio_{s}']:>12.3f}"
        rows.append(row)
        log(line)

    res = dict(rows=rows, meta=dict(seed=SEEDTAG, n_min=N_MIN, a=a, aH=aH, res=RES,
                                    los_axis=LOS_AXIS, wall_seconds=time.time() - t0))
    p = OUT / f"HS_FOG_DISPERSION_res{RES}{'' if REAL is None else '_' + SEEDTAG}.json"
    json.dump(res, open(p, "w"), indent=2, default=float)
    log(f"\n=== done in {time.time()-t0:.1f}s | wrote {p} ===")
    return 0


if __name__ == "__main__":
    sys.exit(main())
