"""Is the residual f_coll deficit the MODEL saturating, or the TRUTH being measured in a different
mass definition?

Section 34.4 concluded the last 15-23% is unreachable by this model class. That conclusion assumed
the truth's mass definition and the model's threshold refer to the same object, and they may not:
`delta_c = 1.686` is the spherical-collapse VIRIALIZATION threshold, while the target is FoF at
`b = 0.2`, which over-links through filaments and returns masses ABOVE virial. If
`M_FoF / M_vir = r`, the truth expressed in virial terms is `f_coll(truth)/r`, and the model would
be low by exactly `r` while being right.

This bounds `r` from THIS DATA rather than from an assumed value, by rebuilding FoF at smaller
linking lengths. `b` and the enclosed overdensity are related by `b ~ Delta^(-1/3)`, so the
standard `b = 0.2 <-> Delta ~ 180 rho_bar` correspondence maps the Bryan-Norman virial overdensity
for this cosmology onto a smaller `b`; scanning between them brackets the offset, with no appeal
to a published fitting formula.

Reported: total mass in groups of `N >= N_MIN` over the box mass, i.e. `f_coll(truth; b)`, at each
linking length, against the SC model's own `f_coll`.

Env: HS_BLINKS (default "0.164,0.180,0.200"), HS_NMIN (default 30).
"""
import json, os, sys, time
from pathlib import Path
import numpy as onp

import collapse_roc as cr
from hyppm.inference import heft_common as hc
import hs_seed
from hs_c1_s1 import halo_table

RES, BOX = hc.RES_PARTICLE, hc.BOXSIZE
DX = BOX / RES
N_MIN = int(os.environ.get("HS_NMIN", 30))
BLINKS = [float(x) for x in os.environ.get("HS_BLINKS", "0.164,0.180,0.200").split(",")]
REAL = int(os.environ.get("HS_REAL", 2))
OUT = Path(__file__).resolve().parent.parent / "results"


def log(m):
    print(m, flush=True)


def main():
    t0 = time.time()
    log(f"=== H0c: does the f_coll residual track the FoF mass definition? (seed {REAL}) ===\n")
    cosmo_om = 0.3175
    # Bryan & Norman virial overdensity wrt MEAN density at z=0 for this Omega_m
    x = cosmo_om - 1.0
    d_vir_c = 18 * onp.pi**2 + 82 * x - 39 * x**2          # wrt CRITICAL
    d_vir_m = d_vir_c / cosmo_om                            # wrt MEAN
    b_vir = 0.2 * (180.0 / d_vir_m) ** (1.0 / 3.0)
    log(f"[definition] Omega_m = {cosmo_om}, Bryan-Norman Delta_vir = {d_vir_c:.1f} rho_crit "
        f"= {d_vir_m:.1f} rho_mean")
    log(f"[definition] b = 0.2 <-> Delta ~ 180 rho_mean, and b ~ Delta^(-1/3), so the")
    log(f"             virial-equivalent linking length is b_vir ~ {b_vir:.3f}\n")

    qdir = Path(f"/pscratch/sd/c/cjacobus/Quijote/Training/fiducial_numpy/{REAL}")
    disp = onp.load(qdir / "disp_z0.0.npy")
    idx = onp.arange(RES) * DX
    qx, qy, qz = onp.meshgrid(idx, idx, idx, indexing="ij")
    pos = ((onp.stack([qx, qy, qz], axis=-1) + disp) % BOX).reshape(-1, 3).astype(onp.float32)
    del disp, qx, qy, qz
    M_BOX = RES ** 3 * cr.M_P

    log(f"  {'b':>6s} {'n_halo':>9s} {'f_coll(truth)':>14s} {'/f(b=0.2)':>11s} "
        f"{'<M> [Msun/h]':>13s}")
    rows = []
    for b in BLINKS:
        cr.B_LINK_FRAC = b
        cr.B_LINK = b * DX
        gid = cr.build_fof_catalog_from_positions(pos, tag=f"fiducial_real{REAL}")
        tbl = halo_table(gid, N_MIN)
        f = float(tbl["mass"].sum()) / M_BOX
        rows.append(dict(b=b, n_halo=int(tbl["n_halo"]), f_coll=f,
                         M_mean=float(tbl["mass"].mean())))
        del gid, tbl
    f02 = [r for r in rows if abs(r["b"] - 0.2) < 1e-9]
    f02 = f02[0]["f_coll"] if f02 else rows[-1]["f_coll"]
    for r in rows:
        r["ratio_to_b02"] = r["f_coll"] / f02
        log(f"  {r['b']:>6.3f} {r['n_halo']:>9d} {r['f_coll']:>14.5f} {r['ratio_to_b02']:>11.3f} "
            f"{r['M_mean']:>13.4e}")

    # the SC model's own f_coll, from H0
    h0 = json.load(open(OUT / "HS_H0_CAL_fit2_eval1.json"))
    f_model = None
    for k, v in h0["fit"].items():
        if k.startswith("SC"):
            f_model = v["f_coll"]
    log(f"\n  SC model f_coll = {f_model:.5f}")
    log(f"\n  {'b':>6s} {'f_model/f_truth(b)':>20s}")
    for r in rows:
        log(f"  {r['b']:>6.3f} {f_model/r['f_coll']:>20.3f}")

    r_needed = rows[-1]["f_coll"] / f_model if f_model else float("nan")
    log(f"\n  For the SC model to be exactly right, the truth would have to be overstated by")
    log(f"  r = M_FoF/M_vir = {r_needed:.3f} relative to the model's virial-threshold definition.")
    interp = onp.interp(b_vir, [r["b"] for r in rows], [r["f_coll"] for r in rows])
    log(f"  Measured f_coll at the virial-equivalent b_vir = {b_vir:.3f}: {interp:.5f}, i.e.")
    log(f"  r_measured = {rows[-1]['f_coll']/interp:.3f}  ->  model/truth would be "
        f"{f_model/interp:.3f}")
    verdict = ("the definition offset ACCOUNTS for the residual" if abs(f_model/interp - 1) < 0.15
               else "the definition offset does NOT account for the residual")
    log(f"\n  VERDICT: {verdict}")

    json.dump(dict(rows=rows, b_vir=float(b_vir), delta_vir_mean=float(d_vir_m),
                   f_model_sc=f_model, f_at_b_vir=float(interp),
                   model_over_truth_at_b_vir=float(f_model/interp) if f_model else None,
                   r_needed=float(r_needed), verdict=verdict,
                   meta=dict(seed=REAL, n_min=N_MIN, blinks=BLINKS,
                             wall_seconds=time.time()-t0)),
              open(OUT / f"HS_H0C_FOF_DEFINITION_real{REAL}.json", "w"), indent=2, default=float)
    log(f"\n=== done in {time.time()-t0:.0f}s ===")
    return 0


if __name__ == "__main__":
    sys.exit(main())
