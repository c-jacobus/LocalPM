"""The PRODUCTION halo-model MAP (LIGHTCONE_MAP_RUNBOOK.md sec 1, `lightcone_map_sharded.py`) on a flat-sky SNAPSHOT:
the ATLAS LRG cluster cube of AbacusSummit ph000 at z = 0.5 (SNAPSHOT_HALO_MAP.md). The production files are run as
they are; `hyppm.lightcone.snapshot_overrides.apply()` installs the snapshot forward / Abacus cosmology at runtime.

Geometry (user, 2026-10-05: 3 x 3 x 1 to save time; SN_NZ=3: 3 x 3 x 3, the whole cube with 125 Mpc/h margins on
every side, footprint = the cube -- SNAPSHOT_HALO_MAP.md "Round 2"): the driver's periodic plane of 3 x 3 x 1 chunks of C = 128 (+32)
at dx = 1.953 = 750 x 750 x 250 Mpc/h, oriented so the ATLAS figure plane lies IN the slab:
    driver (x, y, z) = Abacus (x, z, y);  line of sight = Abacus z = driver y  (SN_LOS = 1)
The cube's 500 x 500 Mpc/h figure plane (Abacus x-z) is centred in the slab's x-y with 125 Mpc/h margins; the slab's
250 Mpc/h thickness is the central 250 Mpc/h of the cube in Abacus y (the figure layer at its middle). As in the
production DESI slab, the plane is periodic across its thickness.

    python snapshot_halo_map.py data                       (CPU: LH_DATA / LH_NBAR_MAP files)
    python snapshot_halo_map.py run C B TAG                (the driver, overrides installed; env as the runbook)
"""
import json
import os
import sys
from pathlib import Path

import numpy as onp

ATL = "/pscratch/sd/c/cjacobus/atlas/cg_wiener"
L_FULL, DXC = 2000.0, 2000.0 / 512                       # the ATLAS lattice
CUBE_O = (278, 433, 183)                                 # 123 --cluster-map origin, coarse cells (Abacus x, y, z)
C, NCH = 128, 3
NZ = int(os.environ.get("SN_NZ", 1))                     # 1: the 250 Mpc/h slab; 3: the whole cube + 125 Mpc/h margins
DX = 1000.0 / 512                                        # the tracer's calibration dx
NX, NZC = NCH * C, NZ * C                                # 384 x 384 x 128
OUTP = os.environ.get("SN_OUTP", f"/pscratch/sd/c/cjacobus/snapshot_lrg_cluster_3x3x{NZ}")
MARGIN = 125.0                                           # Mpc/h on each side of the cube in the slab plane
NBAR = float(os.environ.get("SN_NBAR", 3.019e-4))


def data():
    Hh = onp.load(os.environ.get("SN_SAMPLE_NPZ", f"{ATL}/nbody_box_rsd/lrg_z0.500_halos.npz"))
    x, v = Hh["x"].astype(onp.float64), Hh["v"].astype(onp.float64)
    # the snapshot epoch: SN_A, as the runtime overrides read it (default 1/1.5: z = 0.5, unchanged)
    z, Om = 1.0 / float(os.environ.get("SN_A", 1.0 / 1.5)) - 1.0, (0.12 + 0.0006442 + 0.02237) / 0.6736 ** 2
    Ez = float(onp.sqrt(Om * (1 + z) ** 3 + 1 - Om))
    s = x + L_FULL / 2                                    # shifted coordinates [0, L)
    s[:, 2] = (s[:, 2] + v[:, 2] * (1 + z) / (100.0 * Ez)) % L_FULL     # RSD along Abacus z (ATLAS's s_z)
    s = s % L_FULL
    O = onp.asarray(CUBE_O) * DXC
    # ATLAS's own cube membership (its NGP voxel of the 3.906 lattice inside the cube)
    vc = onp.floor(((s - O) % L_FULL) / DXC).astype(int)
    inc = onp.all((vc >= 0) & (vc < 128), axis=1)
    # the slab: Abacus y within the cube's central 250 Mpc/h
    y0 = O[1] + 250.0 - 0.5 * NZC * DX
    insl = ((s[:, 1] - y0) % L_FULL) < NZC * DX
    sel = inc & insl
    org = onp.array([O[0] - MARGIN, O[2] - MARGIN, y0])  # driver (x, y, z) origin = Abacus (x, z, y)
    pd = onp.stack([s[sel, 0], s[sel, 2], s[sel, 1]], 1)
    idx = onp.floor(((pd - org) % L_FULL) / DX + 0.5).astype(int)      # NGP onto the model's nodes at i dx
    idx[:, 0] %= NX; idx[:, 1] %= NX; idx[:, 2] %= NZC
    N = onp.zeros((NX, NX, NZC), onp.float32)
    onp.add.at(N, (idx[:, 0], idx[:, 1], idx[:, 2]), 1.0)
    m0 = int(round(MARGIN / DX))
    fp = onp.zeros((NX, NX, NZC), bool)
    if NZC * DX > 500.0:                                  # the whole cube in the box: footprint = the cube itself
        z0c = int(round((O[1] - y0) / DX))
        fp[m0:m0 + 256, m0:m0 + 256, z0c:z0c + 256] = True
    else:
        fp[m0:m0 + 256, m0:m0 + 256, :] = True
    lam = NBAR * DX ** 3
    nbar = onp.where(fp, NBAR, 0.0).astype(onp.float32)
    dat = onp.where(fp, N / lam, 0.0).astype(onp.float32)
    lost = int(sel.sum() - N[fp].sum())
    onp.save(OUTP + "_nbar.npy", nbar); onp.save(OUTP + "_data.npy", dat)
    meta = dict(origin_abacus_shifted=org.tolist(), permutation="driver (x,y,z) = Abacus (x,z,y)", los_driver_axis=1,
                cube_origin_coarse=CUBE_O, margin=MARGIN, slab_y0_abacus=y0, n_halos_slab=int(sel.sum()),
                n_in_footprint=int(N[fp].sum()), lost_at_node_edge=lost, footprint_fraction=float(fp.mean()),
                mean_count_in_fp_over_lambda=float(N[fp].mean() / lam), dx=DX, shape=[NX, NX, NZC])
    json.dump(meta, open(OUTP + "_meta.json", "w"), indent=1)
    print(json.dumps(meta, indent=1))


def crop(argv):
    """REALISTIC_HALO_MODEL.md 7.47 (user, 2026-10-22): a SMALL box cut from the 3x3x3 products -- box nodes
    [OFF, OFF + N)^3 of the 3x3x3 box, footprint only on its nodes [LO, HI)^3 (the data / nbar zeroed elsewhere).
    Meta gains cube_node_offset (= 64 - OFF: the 500 Mpc/h cube's first node in the new box) and the footprint range.
        python snapshot_halo_map.py crop SRC_PREFIX OUT_PREFIX OFF N LO HI"""
    src, outp = argv[0], argv[1]
    off, n, lo, hi = (int(v) for v in argv[2:6])
    s = slice(off, off + n)
    dat, nbar = onp.load(src + "_data.npy")[s, s, s], onp.load(src + "_nbar.npy")[s, s, s]
    fp = onp.zeros(dat.shape, bool); fp[lo:hi, lo:hi, lo:hi] = True
    fp &= nbar > 0
    meta = json.load(open(src + "_meta.json"))
    lam = float(meta.get("nbar", NBAR)) * DX ** 3
    org = [o + off * DX for o in meta["origin_abacus_shifted"]]
    meta.update(origin_abacus_shifted=org, slab_y0_abacus=org[2], shape=list(dat.shape), cube_node_offset=64 - off,
                footprint_nodes=[lo, hi], cropped_from=src, n_in_footprint=int(round(float(dat[fp].sum()) * lam)),
                footprint_fraction=float(fp.mean()), mean_count_in_fp_over_lambda=float(dat[fp].mean()))
    onp.save(outp + "_nbar.npy", onp.where(fp, nbar, 0.0).astype(onp.float32))
    onp.save(outp + "_data.npy", onp.where(fp, dat, 0.0).astype(onp.float32))
    json.dump(meta, open(outp + "_meta.json", "w"), indent=1)
    print(json.dumps(meta, indent=1))


def run(argv):
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from hyppm.lightcone import snapshot_overrides
    snapshot_overrides.apply()
    import lightcone_map_sharded as D
    Cc, B, tag = int(argv[0]), int(argv[1]), argv[2]
    D.main(Cc, B, tag, seed=int(os.environ.get("LA_SEED", 0)))


if __name__ == "__main__":
    if sys.argv[1] == "data":
        data()
    elif sys.argv[1] == "crop":
        crop(sys.argv[2:])
    elif sys.argv[1] == "run":
        run(sys.argv[2:])
