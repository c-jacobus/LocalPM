"""Zoom 3 of the cube figure from the RAMSES galaxy-formation zoom (visualizations/make_ic_galaxy_zoom.py, slurm/vis_galaxy_zoom.sbatch):
the projected mass surface density (dark matter + stars, Msun / kpc^2, physical) inside a 1000-kpc (physical) aperture on the group, seen along z (the
figure shows the circle on zoom 2's top face, a z = const plane).

    python visualizations/make_data_galaxy_zoom_map.py [RUN_DIR] [OUTPUT_NUMBER]     (CPU; default: run_L11, else run_L10; newest output)

1. read the high-resolution particles in a 12 h^-1 Mpc box around the expected group position (the nested 1024-tier group's position
   mapped into the RAMSES crop: x = c_observer + obs_box - CROP0 dx0), find the group by shrinking spheres on the finest DM;
   R_200m from the enclosed mass (M(<R) = 200 rho_m 4/3 pi R^3), the FoF-mass R_200m of the nested run reported next to it.
2. project DM and stars in the slab |dz| < R_200m onto a 1200^2 grid over the aperture (radius 500 physical kpc, the figure's), each particle a Gaussian of width = its k-th neighbour distance / 2 (k = 32 DM, 8 stars; floor 1 physical kpc), in log-h bins.
3. absolute checks: the group mass vs the nested run's FoF mass; the stellar mass of the central galaxy (within 30 kpc) and the stellar-to-
   halo ratio printed against Moster+13 at that mass; contamination by coarse particles within R_200m.
Writes BULK/galaxy_zoom_map.npz (Sigma, extent, metadata) and visualizations/data/galaxy_zoom_map.json.
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.spatial import cKDTree

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "visualizations"))
from ramses_read import read_particles  # noqa: E402

BULK = Path(os.environ.get("VIS_BULK", "/pscratch/sd/c/cjacobus/hyppm_runs/visualizations"))
GZ = Path("/pscratch/sd/c/cjacobus/hyppm_runs/galaxy_zoom")
H, OM = 0.6711, 0.3175
NPX = int(os.environ.get("VIS_GZ_NPX", 1200))


def newest_output(run):
    outs = sorted(p for p in run.glob("output_[0-9]*") if (p / f"info_{p.name[-5:]}.txt").exists())
    return outs[-1] if outs else None


run = Path(sys.argv[1]) if len(sys.argv) > 1 else (GZ / "run_L11" if newest_output(GZ / "run_L11") else GZ / "run_L10")
out = run / f"output_{int(sys.argv[2]):05d}" if len(sys.argv) > 2 else newest_output(run)
ic = json.load(open(GZ / f"ic_{run.name.split('_')[-1]}" / "zoom_ic.json"))
HJ = json.load(open(REPO / "visualizations" / "data" / "lightcone_zoom2_halos.json"))["chosen"]
blk = np.load(BULK / "lightcone_zoom2hr_nested_block.npz")
x_exp = np.array(HJ["c"]) + np.asarray(blk["obs_box"], float) - np.array(ic["crop0"]) * (1000.0 / 1024)
print(f"[gzmap] {out}; expected group position {np.round(x_exp, 2).tolist()} h^-1 Mpc", flush=True)

P, info = read_particles(str(out), fields=("position_x", "position_y", "position_z", "mass", "family"), box=(x_exp - 6, x_exp + 6))
a = info["aexp"]; z = 1 / a - 1
x = np.c_[P["position_x"], P["position_y"], P["position_z"]]
m, fam = P["mass"], P["family"]
dm, st = fam == 1, fam == 2
m_fine = m[dm].min()
print(f"[gzmap] a = {a:.4f} (z = {z:.4f}); {dm.sum()} DM ({(dm & (m < 1.5 * m_fine)).sum()} finest, {m_fine:.3e}), {st.sum()} stars", flush=True)

# 1. the group: shrinking spheres on the finest DM, from the expected position
fine = dm & (m < 1.5 * m_fine)
c = x_exp.copy(); r = 3.0
while r > 0.03:
    s = np.sqrt(((x[fine] - c) ** 2).sum(1)) < r
    if s.sum() < 50:
        break
    c = x[fine][s].mean(0); r *= 0.9
rho_m = 2.775e11 * OM                                       # h^2 Msun / Mpc^3 comoving
d = np.sqrt(((x - c) ** 2).sum(1))
o = np.argsort(d); Mcum = np.cumsum(m[o])
k = np.nonzero(Mcum < 200 * rho_m * 4 / 3 * np.pi * np.maximum(d[o], 1e-6) ** 3)[0]
R200 = float(d[o][k[k > 100][0]]) if np.any(k > 100) else float("nan")
M200 = float(Mcum[np.searchsorted(d[o], R200)])
contam = float(m[(d < R200) & dm & (m > 1.5 * m_fine)].sum() / m[(d < R200)].sum())
ms_c = float(m[st & (d < 0.03 * (1 + z) * H)].sum())            # 30 physical kpc
print(f"[gzmap] group at {np.round(c, 3).tolist()} (offset from expected {np.linalg.norm(c - x_exp):.2f}); M_200m {M200:.3e} h^-1 Msun "
      f"(nested FoF {HJ['M']:.3e}), R_200m {R200:.3f} (nested {HJ['R200']:.3f}); coarse-particle mass fraction in R_200m {contam:.2e}; "
      f"central stellar mass {ms_c / H:.3e} Msun", flush=True)


def moster(Mh):
    xx = Mh / 10 ** 11.59
    return 2 * 0.0351 * Mh / (xx ** -1.376 + xx ** 0.608)


print(f"[gzmap] stellar-to-halo of the central: {ms_c / M200:.4f} (Moster+13 at that mass {moster(M200 / H) / (M200 / H):.4f})", flush=True)

# 2. projection: the figure's aperture (1000 physical kpc across: radius R_AP_KPC), slab |dz| < R_200m
R_AP_KPC = float(os.environ.get("VIS_GZ_RAP_KPC", 500.0))
kpc_per = 1000 / H / (1 + z)                                   # physical kpc per comoving h^-1 Mpc
R = R_AP_KPC / kpc_per
pix = 2 * R / NPX
Sig = np.zeros((NPX, NPX))
for sel, kn in ((dm, 32), (st, 8)):
    xs, ms = x[sel] - c, m[sel] / H                                # Msun
    if len(xs) == 0:
        continue
    hh = cKDTree(xs).query(xs, k=min(kn, len(xs)))[0][:, -1] / 2
    hh = np.maximum(hh, 1.0 / kpc_per)                            # >= 1 physical kpc
    keep = (np.abs(xs[:, 2]) < HJ["R200"]) & (np.abs(xs[:, 0]) < R + 3 * hh) & (np.abs(xs[:, 1]) < R + 3 * hh)
    xs, ms, hh = xs[keep], ms[keep], hh[keep]
    edges = np.geomspace(hh.min(), hh.max() * 1.0001, 25)
    for i in range(len(edges) - 1):
        b = (hh >= edges[i]) & (hh < edges[i + 1])
        if not b.any():
            continue
        g, _, _ = np.histogram2d(xs[b, 1], xs[b, 0], bins=NPX, range=[[-R, R], [-R, R]], weights=ms[b])
        sig_px = np.sqrt(edges[i] * edges[i + 1]) / pix
        Sig += gaussian_filter(g, sig_px, mode="constant") if sig_px > 0.3 else g
Sig /= (pix * kpc_per) ** 2                                        # Msun / kpc^2 physical
print(f"[gzmap] Sigma percentiles 1/50/99/99.99: {np.round(np.log10(np.percentile(Sig[Sig > 0], [1, 50, 99, 99.99])), 2).tolist()}", flush=True)
meta = dict(run=str(run), output=out.name, a=a, z=z, centre=c.tolist(), centre_expected=x_exp.tolist(), M200m=M200, R200m=R200,
            M_fof_nested=HJ["M"], R200_nested=HJ["R200"], contamination=contam, mstar_central_Msun=ms_c / H, R_circle=R,
            R_circle_kpc=R * kpc_per, n_star=int(st.sum()), m_dm_fine=m_fine)
np.savez(BULK / "galaxy_zoom_map.npz", Sigma=Sig.astype(np.float32), meta=json.dumps(meta))
(REPO / "visualizations" / "data" / "galaxy_zoom_map.json").write_text(json.dumps(meta, indent=1))
print(f"[gzmap] wrote {BULK / 'galaxy_zoom_map.npz'}", flush=True)
