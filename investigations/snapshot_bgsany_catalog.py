"""A BGS_ANY-LIKE galaxy sample on AbacusSummit base c000 ph000 at z = 0.2 for the snapshot pipeline (REALISTIC_HALO_MODEL
7.41): DESI DR1 BGS_ANY's median depth (R ~ 570 Mpc/h) and clustering (ATLAS b_real 1.21 / 1.32 at z = 0.15 / 0.25),
with the NFW-satellite generator of the BGS-like sample (bgs_hod_nfw.bgs_galaxies, the 'bgs' HOD shape) on ph000's own
CompaSO haloes. The number density sets the bias: `bias NBAR...` measures b = P_gm / P_mm (k <= 0.05, real space) of
each candidate against the Abacus z = 0.2 matter (512^3, the bench truth) so n can be chosen to match b ~ 1.27.

    python snapshot_bgsany_catalog.py bias 3e-3 5e-3 1e-2     (CPU; prints b(k) per n)
    python snapshot_bgsany_catalog.py make NBAR OUT.npz        (x box-centred, v; for snapshot_halo_map.py data)
Halo files streamed one at a time, N >= 50 only (host memory)."""
import os
import sys
from pathlib import Path

import numpy as onp
from bgs_hod_nfw import bgs_galaxies

ABA = "/global/cfs/cdirs/desi/public/cosmosim/AbacusSummit/AbacusSummit_base_c000_ph000/halos/z0.200"
Z = 0.2
NMIN = int(os.environ.get("BA_NMIN", 50))       # 100 for `make` at n = 4e-3 (log Mmin 12.13: the cut is 3.2 sigma_logM below)
MATTER = "/pscratch/sd/c/cjacobus/hyppm_runs/abacus_chunked_highres/abacus_z0.2_res512.npz"


def haloes():
    from abacusnbody.data.compaso_halo_catalog import CompaSOHaloCatalog
    Ms, xs, vs = [], [], []
    files = sorted(Path(ABA, "halo_info").glob("halo_info_*.asdf"))
    for f in files:
        cat = CompaSOHaloCatalog(str(f), fields=["N", "x_L2com", "v_L2com"], cleaned=False)
        mp = float(cat.header["ParticleMassHMsun"]); box = float(cat.header["BoxSize"])
        h = cat.halos
        N = onp.asarray(h["N"]); k = N >= NMIN
        Ms.append(N[k].astype(onp.float64) * mp)
        xs.append(onp.asarray(h["x_L2com"])[k].astype(onp.float64) + 0.5 * box)
        vs.append(onp.asarray(h["v_L2com"])[k].astype(onp.float64))
        del cat, h
    M, x, v = onp.concatenate(Ms), onp.concatenate(xs), onp.concatenate(vs)
    print(f"CompaSO ph000 z={Z}: {len(M)} haloes with N >= {NMIN} (M >= {NMIN * mp:.2e}), box {box}", flush=True)
    return M, x, v, box


def bias(nbars):
    M, x, v, box = haloes()
    dm = onp.load(MATTER)["delta_deconv"].astype(onp.float64)
    n = dm.shape[0]
    F = onp.fft.rfftn(dm)
    k1 = 2 * onp.pi * onp.fft.fftfreq(n, box / n); k3 = 2 * onp.pi * onp.fft.rfftfreq(n, box / n)
    K = onp.sqrt(k1[:, None, None] ** 2 + k1[None, :, None] ** 2 + k3[None, None, :] ** 2)
    edges = onp.array([0.005, 0.02, 0.035, 0.05, 0.08])
    ib = onp.digitize(K, edges) - 1
    for nb in nbars:
        pos, vel, info = bgs_galaxies(M, x, v, box, nbar=nb, seed=1000, z=Z)
        g = onp.zeros((n, n, n))
        i = onp.floor(pos / (box / n)).astype(int) % n                   # NGP; the window is ~1 at k <= 0.08
        onp.add.at(g, (i[:, 0], i[:, 1], i[:, 2]), 1.0)
        g = g / g.mean() - 1
        G = onp.fft.rfftn(g)
        rows = []
        for j in range(len(edges) - 1):
            m = ib == j
            rows.append(float((G[m] * F[m].conj()).real.sum() / (onp.abs(F[m]) ** 2).sum()))
        print(f"n {nb:.1e}: log Mmin {info.get('log_Mmin', float('nan')):.3f} f_sat {info.get('f_sat', float('nan')):.3f} | b = P_gm/P_mm at k "
              + " ".join(f"{a:.3f}-{b_:.3f}:{r:.3f}" for a, b_, r in zip(edges[:-1], edges[1:], rows)), flush=True)


def make(nb, out):
    M, x, v, box = haloes()
    pos, vel, info = bgs_galaxies(M, x, v, box, nbar=nb, seed=1000, z=Z)
    onp.savez(out, x=(pos - 0.5 * box).astype(onp.float32), v=vel.astype(onp.float32), nbar=nb, z=Z,
              **{k: v_ for k, v_ in info.items()})
    print(info, "->", out, flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "bias":
        bias([float(a) for a in sys.argv[2:]])
    else:
        make(float(sys.argv[2]), sys.argv[3])
