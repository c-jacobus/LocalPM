"""REALISTIC_HALO_MODEL.md 7.47: the UNSMOOTHED dark-matter and galaxy density fields of the matched HEFT / S3 snapshot MAPs, at the
model's own resolution (dx = 1.953 Mpc/h, nearest-neighbour display: one image pixel per model node, no interpolation), in the
slab of the Abacus A-subsample particle layer (the cube's central 3.906 Mpc/h in Abacus y = model nodes [128, 130) of the
2x2x2 box, averaged over those two nodes; no in-plane smoothing).
    rows: dark matter rho/rhobar      -- Abacus N-body (particle layer, 1 Mpc/h pixels binned to the model nodes) | MAP S3 | MAP HEFT
          galaxies 1 + delta_g (z-space) -- LRG data (NGP counts / lambda; whole cube, the MAP saw only the dashed footprint) |
                                            MAP S3 | MAP HEFT  (model fields divided by their gbar)
          at the TRUE ICs (the ceiling) -- forward-model DM | S3 galaxies | HEFT galaxies
    SN_OUTP=<2x2x2 prefix> python snapshot_tracer_fields.py TAG_S3 TAG_HEFT TRUE_S3 TRUE_HEFT GBAR_S3 GBAR_HEFT
        -> figures/snapshot_tracer_fields_<TAG_S3>_vs_<TAG_HEFT>.png"""
import json
import os
import sys
from pathlib import Path

import numpy as onp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm

from hyppm.balance_cmaps import balance_blue, balance_red

RUNS = Path("/pscratch/sd/c/cjacobus/hyppm_runs"); RES = Path(__file__).resolve().parents[1] / "results"
FIG = Path(__file__).resolve().parents[1] / "figures"; FIG.mkdir(exist_ok=True)   # figures here, data in results/ (user, 2026-10-23)
ATL = "/pscratch/sd/c/cjacobus/atlas/cg_wiener"
DX = 1000.0 / 512
OUTP = os.environ["SN_OUTP"]
META = json.load(open(OUTP + "_meta.json"))
INK, MUTED = "#0b0b0b", "#52514e"
# ---- format knobs
DM_NORM, GAL_NORM = LogNorm(0.1, 100.0), LogNorm(0.1, 100.0)
CM_DM, CM_GAL = balance_red().reversed().to_mpl(), balance_blue().to_mpl()


def main(ts3, theft, tt3, tth, g3, gh):
    g3, gh = float(g3), float(gh)
    n = META["shape"][0]
    x0, zz0, y0 = META["origin_abacus_shifted"]            # driver (x, y, z) = Abacus (x, z, y)
    P = onp.load(f"{ATL}/nbody_box_rsd/particles_layer497_z0.500.npz")   # its slab position is used for every sample
    ylo = float(P["y_lo"]) + 1000.0                       # Abacus shifted coordinates
    k0 = int(round((ylo - y0) / DX)); k1 = k0 + int(round(float(P["thick"]) / DX))
    assert abs(k0 * DX - (ylo - y0)) < 1e-6, (k0, ylo, y0)
    lay = lambda f: onp.asarray(f[:, :, k0:k1], onp.float64).mean(-1)
    # truth DM: the particle layer (1 Mpc/h pixels, shifted coordinates from 0) binned onto the model nodes (cells centred on i dx)
    img = P["img"].astype(onp.float64); img = img / img.mean()
    ex = x0 + DX * (onp.arange(n + 1) - 0.5); ez = zz0 + DX * (onp.arange(n + 1) - 0.5)
    u = onp.arange(img.shape[0]) + 0.5
    iu, iw = onp.digitize(u, ex) - 1, onp.digitize(u, ez) - 1
    ok_u, ok_w = (iu >= 0) & (iu < n), (iw >= 0) & (iw < n)
    sub = img[onp.ix_(ok_u, ok_w)]
    dmt = onp.zeros((n, n)); cnt = onp.zeros((n, n))
    I, W = onp.meshgrid(iu[ok_u], iw[ok_w], indexing="ij")
    onp.add.at(dmt, (I, W), sub); onp.add.at(cnt, (I, W), 1.0)
    dmt /= onp.maximum(cnt, 1)
    if os.environ.get("TD_TRUTH"):                      # 7.48: abacus_cube_truth.py (CIC on the model nodes, Abacus axes)
        Tt = onp.load(os.environ["TD_TRUTH"])
        dmt = lay(0.5 * (Tt["h1"] + Tt["h2"]).transpose(0, 2, 1).astype(onp.float64)) + 1.0
    # data: the WHOLE cube's LRGs (3x3x3 products, cut to this box), 1 + delta = N / lambda
    src = META.get("cropped_from")
    off = 64 - META.get("cube_node_offset", 64)
    D = onp.load((src or OUTP) + "_data.npy", mmap_mode="r")[off:off + n, off:off + n, off:off + n]
    dat = lay(D)
    F = {t: onp.load(RUNS / f"snapshot_post_{t}" / "final_fields.npz") for t in (ts3, theft)}
    T = {t: onp.load(RUNS / f"snapshot_post_{t}" / "truefwd_fields.npz") for t in (tt3, tth)}
    rho = lambda m: lay(m) / float(m.mean())
    panels = [
        [("Abacus N-body", dmt), ("MAP, S3 collapse", rho(F[ts3]["m"])), ("MAP, HEFT", rho(F[theft]["m"]))],
        [(os.environ.get("TD_DATA_LABEL", "LRG data (whole cube)"), dat), ("MAP, S3 collapse", lay(F[ts3]["g"]) / g3), ("MAP, HEFT", lay(F[theft]["g"]) / gh)],
        [("forward of the TRUE ICs", rho(T[tt3]["m"])), ("S3 collapse at the TRUE ICs", lay(T[tt3]["g"]) / g3),
         ("HEFT at the TRUE ICs", lay(T[tth]["g"]) / gh)]]
    kind = [["dm", "dm", "dm"], ["gal", "gal", "gal"], ["dm", "gal", "gal"]]
    rowlab = ["dark matter", "galaxies (redshift space)", "true-IC ceiling"]
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                         "ytick.color": MUTED, "axes.titlecolor": INK})
    fig, axs = plt.subplots(3, 3, figsize=(13.2, 13.6))
    ext = (-0.5 * DX, (n - 0.5) * DX, -0.5 * DX, (n - 0.5) * DX)
    lo, hi = META.get("footprint_nodes", (0, n))
    q0, q1 = (lo - 0.5) * DX, (hi - 0.5) * DX
    ims = {}
    for r in range(3):
        for c in range(3):
            ax = axs[r, c]; nm, f = panels[r][c]
            k_ = kind[r][c]
            ims[k_] = ax.imshow(onp.clip(f, 1e-3, None).T, origin="lower", extent=ext, interpolation="nearest",
                                cmap=CM_DM if k_ == "dm" else CM_GAL, norm=DM_NORM if k_ == "dm" else GAL_NORM)
            ax.plot([q0, q1, q1, q0, q0], [q0, q0, q1, q1, q0], color="w", lw=0.9, ls="--")
            ax.set_title(nm, fontsize=10)
            ax.set_xticks([0, 125, 250, 375] + ([500] if c == 2 else [])); ax.set_yticks([0, 125, 250, 375] + ([500] if r == 0 else []))
            if c == 0:
                ax.set_ylabel(f"{rowlab[r]}\nAbacus z (LOS) [Mpc/h]")
            else:
                ax.set_yticklabels([])
            if r == 2:
                ax.set_xlabel("Abacus x [Mpc/h]")
    fig.subplots_adjust(left=0.07, right=0.88, bottom=0.05, top=0.93, wspace=0.04, hspace=0.12)
    for k_, y, lab in (("dm", 0.66, r"dark matter $\rho/\bar\rho$"), ("gal", 0.36, r"galaxies $1+\delta_g$")):
        cax = fig.add_axes([0.9, y, 0.015, 0.22]); cb = fig.colorbar(ims[k_], cax=cax); cb.set_label(lab, color=INK)
    fig.suptitle(f"Matched snapshot MAPs ({os.environ.get('TD_SAMPLE', 'LRG z = 0.5')}), S3 collapse vs HEFT: unsmoothed fields at the model resolution (1.953 Mpc/h pixels, "
                 "nearest-neighbour)\nslab = the cube's central 3.9 Mpc/h (2 model cells); dashed = the 250 Mpc/h data footprint "
                 "(outside it the MAPs are a shared prior draw)", fontsize=10.5, x=0.01, ha="left", color=INK)
    out = FIG / f"snapshot_tracer_fields_{ts3}_vs_{theft}.png"
    fig.savefig(out, dpi=200)
    print("->", out, f"(slab nodes {k0}-{k1}; data galaxies in the slab {int(round(dat.sum() * 2 * float(os.environ.get('SN_NBAR', 3.019e-4)) * DX ** 3))})")


if __name__ == "__main__":
    main(*sys.argv[1:7])
