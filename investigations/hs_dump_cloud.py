"""Dump, for a thin slab of the box, everything the halo-cloud figure needs:

  * the TRUE FoF halo centres in the slab, with their masses;
  * the SURROGATE's own predicted collapse sites -- `x_l(q)` for the sites carrying real
    first-crossing weight, with their level (hence mass) and weight;
  * the HEFT-only and HEFT+collapse composite fields on the same slab, at the S2 fit coefficients.

The point of the figure is a structural one: HEFT produces a FIELD and nothing else, while the
collapse surrogate produces WEIGHTED OBJECTS at predicted positions. Both are plotted from the
same run, on the same slab, so the comparison is like for like.
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as onp
import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from hyppm.tracer import halo_surrogate as hs
from hyppm.inference import heft_common as hc
import heft_operators as hops
from collapse_roc import build_fof_catalog, M_P
import hs_seed
from hs_c1_s1 import halo_table, periodic_mean
from hs_s2_headtohead import collapse_site_iter, CENTROID, PEAKW, STAG

RES = 512
BOX = hc.BOXSIZE
DX = BOX / RES
CORE_LEVELS = tuple(range(4, 14))
FDTYPE = jnp.float32
MOMENT = "exact"
VNORM = bool(int(os.environ.get("HS_VNORM", "0")))
SLAB_LO = float(os.environ.get("HS_SLAB_LO", 0.0))
SLAB_W = float(os.environ.get("HS_SLAB_W", 20.0))      # Mpc/h thickness along z
P_MIN = float(os.environ.get("HS_PMIN", 0.02))          # keep sites above this first-crossing p
OUT = Path("/global/u1/c/cjacobus/LocalPM/results")
CACHE = Path("/pscratch/sd/c/cjacobus/hyppm_runs/halo_surrogate")


def log(m):
    print(m, flush=True)


def main():
    t0 = time.time()
    log(f"=== cloud dump: slab z in [{SLAB_LO}, {SLAB_LO+SLAB_W}] Mpc/h, p > {P_MIN} ===")
    s0 = json.load(open(OUT / "HS_S0_GATES_res128.json"))
    c2 = s0["C2b level variances (statistical)"]["rows"]
    S_l = {int(r["level"]): float(r["S"]) for r in c2}
    S_unres = {int(r["level"]): float(r["S_unres"]) for r in c2}
    masses = {int(r["level"]): float(r["M"]) for r in c2}
    sigma_B = float(json.load(open(OUT / "HS_C1_S1_res512_model_exact.json"))["C1"]["sigma_B"])
    ladder = hs.build_ladder(DX, RES)
    B = {l: float(v) for l, v in zip(sorted(S_l), hs.barrier_config([S_l[l] for l in sorted(S_l)]))}
    tau = {l: float(onp.sqrt(sigma_B ** 2 + S_unres[l])) for l in S_l}

    REAL = hs_seed.get_real()
    delta_L = hs_seed.build_delta_L(REAL)
    psi = hs_seed.load_psi(REAL)
    group_id = hs_seed.load_fof(REAL)
    log(f"[config] centroid={CENTROID}, peak weight={PEAKW or 'none'}, "
        f"tag={STAG or '(legacy default)'}")

    # ---- true FoF halo centres in the slab ----
    tbl = halo_table(group_id, 30)
    mem = tbl["members"]
    qm = onp.stack(onp.unravel_index(mem, (RES, RES, RES)), axis=-1) * DX
    xm = (qm + psi.reshape(-1, 3)[mem]) % BOX
    com = periodic_mean(xm, onp.ones(mem.size), tbl["offsets"], BOX)
    in_slab = (com[:, 2] >= SLAB_LO) & (com[:, 2] < SLAB_LO + SLAB_W)
    halo_xy = com[in_slab][:, :2]
    halo_m = tbl["mass"][in_slab]
    log(f"[true] {in_slab.sum()} FoF haloes in the slab, "
        f"M {halo_m.min():.2e} - {halo_m.max():.2e}")

    # ---- the surrogate's predicted collapse sites in the slab ----
    # `collapse_site_iter` is THE single copy of the position/weight construction (sec 17), the
    # same one `build_collapse_operators` deposits, so the sites drawn here and the field scored
    # in S2 cannot be two different models.
    sites = {"x": [], "y": [], "z": [], "w": [], "level": []}
    for idx, pos, w in collapse_site_iter(delta_L, psi, ladder, B, tau):
        pos = pos.reshape(RES, RES, RES, 3)
        w = w.reshape(RES, RES, RES)
        sel = (w > P_MIN) & (pos[..., 2] >= SLAB_LO) & (pos[..., 2] < SLAB_LO + SLAB_W)
        n = int(sel.sum())
        sites["x"].append(pos[..., 0][sel].astype(onp.float32))
        sites["y"].append(pos[..., 1][sel].astype(onp.float32))
        sites["z"].append(pos[..., 2][sel].astype(onp.float32))
        sites["w"].append(w[sel].astype(onp.float32))
        sites["level"].append(onp.full(n, idx, dtype=onp.int16))
        log(f"    level {idx:>2d} (M={masses[idx]:.2e}): {n} sites above p={P_MIN} in the slab")
        del pos, w, sel

    sites = {k: onp.concatenate(v) for k, v in sites.items()}
    log(f"[surrogate] {sites['x'].size} collapse sites in the slab")

    # ---- the two composite FIELDS on the same slab, at the S2 coefficients ----
    s2 = json.load(open(OUT / f"HS_B0_S2_res512_lam0.5_{MOMENT}{STAG}.json"))
    bH = s2["results"]["T_HEFT"]["configs"]["H"]["b"]
    bHC = s2["results"]["T_HEFT"]["configs"]["H+C"]["b"]
    z = onp.load(CACHE / f"s2_ops_res512_lam0.5_{MOMENT}{STAG}.npz")
    iz0, iz1 = int(SLAB_LO / DX), int((SLAB_LO + SLAB_W) / DX)
    fH = sum(bH[n] * z[f"H_{n}"][:, :, iz0:iz1].mean(axis=2) for n in hops.OPERATOR_NAMES)
    fHC = onp.array(fH) * 0.0
    for n in hops.OPERATOR_NAMES:
        fHC = fHC + bHC[n] * z[f"H_{n}"][:, :, iz0:iz1].mean(axis=2)
    for key in (k for k in z.files if k.startswith("C_")):
        fHC = fHC + bHC[f"C{key.split('_')[1]}"] * z[key][:, :, iz0:iz1].mean(axis=2)
    # the target field on the same slab, same deposit
    from hs_s2_headtohead import deposit, as_contrast
    raw = deposit(com[in_slab], onp.ones(int(in_slab.sum())))
    tgt = onp.asarray(raw)[:, :, iz0:iz1].mean(axis=2)

    out = CACHE / f"cloud_slab_{int(SLAB_LO)}_{int(SLAB_W)}{STAG}.npz"
    onp.savez_compressed(out, halo_xy=halo_xy, halo_m=halo_m,
                         site_x=sites["x"], site_y=sites["y"], site_w=sites["w"],
                         site_level=sites["level"],
                         masses=onp.array([masses[l] for l in CORE_LEVELS]),
                         levels=onp.array(CORE_LEVELS),
                         field_H=fH.astype(onp.float32), field_HC=fHC.astype(onp.float32),
                         field_target=tgt.astype(onp.float32),
                         slab=onp.array([SLAB_LO, SLAB_W]), dx=DX, box=BOX)
    log(f"=== wrote {out} in {time.time()-t0:.1f}s ===")
    return 0


if __name__ == "__main__":
    sys.exit(main())
