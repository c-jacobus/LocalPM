"""REALISTIC_HALO_MODEL.md 7.48: the Abacus N-body MATTER truth on the ATLAS cluster cube at any snapshot z (the z = 0.5
truth_cube.npz came from ATLAS's own pipeline; z = 0.2 had none). AbacusSummit_base_c000_ph000 A-subsample particles
(field_rv_A + halo_rv_A, the public product), REAL space, CIC onto the snapshot model's nodes: node i at
(cube origin) + i dx, dx = 1000/512, N nodes per side (256 = the 500 Mpc/h cube). Two half-samples (alternate particles in
file order) so the shot noise cancels in their cross power. Output axes are ABACUS (x, y, z) shifted coordinates, like
truth_cube.npz (the scoring scripts transpose to the driver's (x, z, y)).
    python abacus_cube_truth.py Z [N=256] [NPROC=16]  -> $PSCRATCH/hyppm_runs/abacus_lrg_cube_map/truth_cube_z<Z>_n<N>.npz
       (h1, h2: 1 + delta normalised by the box-mean particle density of each half, as delta; plus counts)"""
import glob
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as onp

ABA = "/global/cfs/cdirs/desi/public/cosmosim/AbacusSummit/AbacusSummit_base_c000_ph000/halos"
L, DXC, DX = 2000.0, 2000.0 / 512, 1000.0 / 512
CUBE_O = onp.array([278, 433, 183]) * DXC                # shifted coordinates [0, L)
Z = sys.argv[1]
N = int(sys.argv[2]) if len(sys.argv) > 2 else 256
NPROC = int(sys.argv[3]) if len(sys.argv) > 3 else 16
OUT = Path("/pscratch/sd/c/cjacobus/hyppm_runs/abacus_lrg_cube_map") / f"truth_cube_z{Z}_n{N}.npz"


def cic(pos):
    """CIC onto nodes i dx (i = 0 .. N-1) from the cube origin; particles within one cell of the cube only."""
    g = onp.zeros((N, N, N))
    u = ((pos - CUBE_O) % L) / DX
    ok = onp.all((u > -1) & (u < N), axis=1)
    u = u[ok]
    i0 = onp.floor(u).astype(onp.int64); f = u - i0
    for dx_ in (0, 1):
        for dy_ in (0, 1):
            for dz_ in (0, 1):
                w = (f[:, 0] if dx_ else 1 - f[:, 0]) * (f[:, 1] if dy_ else 1 - f[:, 1]) * (f[:, 2] if dz_ else 1 - f[:, 2])
                ii = i0 + onp.array([dx_, dy_, dz_])
                m = onp.all((ii >= 0) & (ii < N), axis=1)
                onp.add.at(g, (ii[m, 0], ii[m, 1], ii[m, 2]), w[m])
    return g


def work(fn):
    from abacusnbody.data.read_abacus import read_asdf
    pos = onp.asarray(read_asdf(fn, load=["pos"], verbose=False)["pos"], onp.float64) + L / 2
    return cic(pos[0::2]), cic(pos[1::2]), len(pos)


if __name__ == "__main__":
    t0 = time.time()
    files = sorted(glob.glob(f"{ABA}/z{Z}/field_rv_A/*.asdf")) + sorted(glob.glob(f"{ABA}/z{Z}/halo_rv_A/*.asdf"))
    assert any("field_rv_A" in f for f in files), f"no field_rv_A at z{Z}"
    print(f"[truth] z {Z}: {len(files)} files, CIC on {N}^3 nodes from the cube origin {CUBE_O}", flush=True)
    h1 = onp.zeros((N, N, N)); h2 = onp.zeros((N, N, N)); ntot = 0
    with Pool(NPROC) as P:
        for k, (a, b, n) in enumerate(P.imap_unordered(work, files)):
            h1 += a; h2 += b; ntot += n
            print(f"[truth] {k + 1}/{len(files)} files, {ntot:.3e} particles  ({time.time() - t0:.0f}s)", flush=True)
    nbar = ntot / 2 / L ** 3 * DX ** 3                        # per half, per cell, box mean
    d1, d2 = h1 / nbar - 1, h2 / nbar - 1
    # absolute check: the cube's matter must be strongly non-Gaussian at dx ~ 2 (CLAUDE.md READ FIRST)
    sk = float(((d1 - d1.mean()) ** 3).mean() / d1.std() ** 3)
    print(f"[truth] half 1: mean 1+delta {1 + d1.mean():.4f}, sigma {d1.std():.3f}, skew {sk:+.2f}, max {d1.max():.1f}; "
          f"r(h1, h2) real space {onp.corrcoef(d1.ravel(), d2.ravel())[0, 1]:.4f}", flush=True)
    onp.savez(OUT, h1=d1.astype(onp.float32), h2=d2.astype(onp.float32), n_particles=ntot, z=float(Z), dx=DX,
              cube_origin_shifted=CUBE_O)
    print(f"[truth] -> {OUT}  ({time.time() - t0:.0f}s)", flush=True)
