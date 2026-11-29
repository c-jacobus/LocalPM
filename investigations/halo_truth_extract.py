"""Quijote HR sim 0, z = 0 (Gadget-III, 1024^3 in 1 Gpc/h): the particles of a LAGRANGIAN lattice crop [lo, hi)^3 (lattice cells, matched to
our lattice by the 2LPTic glass-tile IDs, quijote_hr_matched_forward.lattice_index), lattice-indexed (n, n, n, 6) float32: x mod 1000 Mpc/h,
peculiar velocity km/s (Gadget's Velocities x sqrt(a), a = 1). The truth side of halo_profiles_hr.py (2026-11-22, user: "Test the
per-halo velocity distributions and particle density profiles, for massive halos and on average").
Needs h5py + hdf5plugin (LagrangianCA env; not in hyperion):
    /pscratch/sd/c/cjacobus/conda-envs/LagrangianCA/bin/python halo_truth_extract.py 0 512 /pscratch/.../truth_crop.npy
"""
import glob
import sys
import time

import numpy as onp
import hdf5plugin  # noqa: F401
import h5py

RES, TILE, NTILE = 1024, 64, 16
lo, hi, out = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
n = hi - lo


def lattice_xyz(ids):
    idx = ids - 1
    t, w = idx // TILE ** 3, idx % TILE ** 3
    X = (t // (NTILE * NTILE)) * TILE + w // (TILE * TILE)
    Y = ((t // NTILE) % NTILE) * TILE + (w // TILE) % TILE
    Z = (t % NTILE) * TILE + w % TILE
    return X, Y, Z


t0 = time.time()
A = onp.lib.format.open_memmap(out, mode="w+", dtype=onp.float32, shape=(n, n, n, 6))
got = 0
for f in sorted(glob.glob("/pscratch/sd/c/cjacobus/Quijote/latin_hypercube_HR/0/snapdir_004/snap_004.*.hdf5")):
    with h5py.File(f, "r") as h:
        a = float(h["Header"].attrs["Time"])
        ids = h["PartType1/ParticleIDs"][:].astype(onp.int64)
        X, Y, Z = lattice_xyz(ids)
        m = (X >= lo) & (X < hi) & (Y >= lo) & (Y < hi) & (Z >= lo) & (Z < hi)
        x = h["PartType1/Coordinates"][:][m] / 1000.0
        v = h["PartType1/Velocities"][:][m] * onp.sqrt(a)
    A[X[m] - lo, Y[m] - lo, Z[m] - lo] = onp.concatenate([x, v], 1).astype(onp.float32)
    got += int(m.sum())
    print(f"[truth] {f.split('/')[-1]}: a = {a:.4f}, {int(m.sum())} crop particles ({time.time() - t0:.0f} s)", flush=True)
A.flush()
assert got == n ** 3, (got, n ** 3)
print(f"[truth] wrote {out}: {got} particles, lattice crop [{lo}, {hi})^3", flush=True)
