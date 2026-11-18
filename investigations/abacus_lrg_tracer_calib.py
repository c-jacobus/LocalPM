"""Calibrate the PRODUCTION halo tracer's hod shape theta for LRGs at z = 0.5 on the AbacusSummit small boxes
(snapshot-halo-model task, 2026-10-05; SNAPSHOT_HALO_MAP.md). A thin wrapper: it does not modify
`abacus_tracer_validation.py` (the validated REALISTIC_HALO_MODEL.md 7.7 / 7.17 path), it re-targets it --
  * the epoch: z = 0.5 (the ATLAS cluster cube's snapshot), module constants Z / A_END / E_Z / RSD_FAC overridden;
  * the target: ATLAS's LRG sample (cg_wiener scripts/118/123): the round(nbar V) MOST MASSIVE CompaSO halos
    (cleaned=False), centrals only (f_sat = 0), at their x_L2com, RSD along axis 2 with v_L2com -- "T_lrg";
  * the output directory (abacus_tracer_val_z0p5) so the validated z = 0.2 products are untouched.
Everything else -- true ICs (ic_dens_N576 -> 256^3, dx = 1.953), the BullFrog forward, the production collapse
ladder's per-level central / satellite channels, O_1, and the calib_hod fit -- is the validated code, called as is.

    python abacus_lrg_tracer_calib.py build PH [PH ...]       (GPU)
    python abacus_lrg_tracer_calib.py calib TRAIN TEST        (CPU; e.g. 3000,3001,3002,3003 3004,3005)
"""
import os
import sys
from pathlib import Path

import numpy as onp

sys.path.insert(0, str(Path(__file__).resolve().parent))
import abacus_tracer_validation as AV  # noqa: E402

AV.Z = 0.5
AV.A_END = 1.0 / (1.0 + AV.Z)
AV.E_Z = float(onp.sqrt(AV.OM * (1 + AV.Z) ** 3 + 1 - AV.OM))
AV.RSD_FAC = (1 + AV.Z) / (100.0 * AV.E_Z)
AV.OUT = Path("/pscratch/sd/c/cjacobus/hyppm_runs/abacus_tracer_val_z0p5")
AV.NBAR = 3.019e-4                                    # the ATLAS LRG density (lrg_z0.500.json)
AV.HODS = {"lrg": None}


def lrg_centrals(kind, M, x, v, ps, pn, sp, sv, seed):
    """ATLAS's LRG sample: the round(nbar V) most massive haloes, centrals only, redshift space along axis 2."""
    need = int(round(AV.NBAR * AV.BOX ** 3))
    rng = onp.random.default_rng(seed)
    order = onp.lexsort((rng.random(len(M)), -onp.log10(onp.maximum(M, 1.0))))[:need]
    s = x[order].copy()
    s[:, 2] = (s[:, 2] + v[order, 2] * AV.RSD_FAC) % AV.BOX
    AV.log(f"  LRG: {need} most massive haloes (log10 M >= {onp.log10(M[order].min()):.3f}), centrals only, "
           f"n {need / AV.BOX ** 3:.3e}")
    return s, dict(log_Mmin=float(onp.log10(M[order].min())), f_sat=0.0, n_gal=need)


AV.hod_galaxies = lrg_centrals
if os.environ.get("AL_SAMPLE", "lrg") == "bgs":     # BGS-like HOD with satellites (bgs_hod_nfw.py), its own products
    from bgs_hod_nfw import bgs_galaxies
    AV.OUT = Path("/pscratch/sd/c/cjacobus/hyppm_runs/abacus_tracer_val_z0p5_bgs")
    AV.HODS = {"bgs": None}
    AV.NBAR = 3.0e-4

    def _bgs(kind, M, x, v, ps, pn, sp, sv, seed):
        pos, vel, info = bgs_galaxies(M, x, v, AV.BOX, nbar=AV.NBAR, seed=seed, z=AV.Z, log=AV.log)
        s = pos.copy(); s[:, 2] = (s[:, 2] + vel[:, 2] * AV.RSD_FAC) % AV.BOX
        return s, info
    AV.hod_galaxies = _bgs

if os.environ.get("AL_SAMPLE") == "satrich":         # REALISTIC_HALO_MODEL.md 7.24: the satellite-rich HOD (f_sat ~ 0.3)
    from bgs_hod_nfw import bgs_galaxies
    from snapshot_satrich_catalog import HOD_SAT
    AV.OUT = Path("/pscratch/sd/c/cjacobus/hyppm_runs/abacus_tracer_val_z0p5_satrich")
    AV.HODS = {"satrich": None}
    AV.NBAR = 3.0e-4

    def _sat(kind, M, x, v, ps, pn, sp, sv, seed):
        pos, vel, info = bgs_galaxies(M, x, v, AV.BOX, nbar=AV.NBAR, seed=seed, z=AV.Z, log=AV.log, hod=HOD_SAT)
        s = pos.copy(); s[:, 2] = (s[:, 2] + vel[:, 2] * AV.RSD_FAC) % AV.BOX
        return s, info
    AV.hod_galaxies = _sat

if os.environ.get("AL_SAMPLE") == "bgsany":          # REALISTIC_HALO_MODEL.md 7.48: the BGS_ANY-like sample (7.41) -- z = 0.2,
    from bgs_hod_nfw import bgs_galaxies                # n = 4e-3, the 'bgs' NFW-satellite HOD shape (snapshot_bgsany_catalog.py)
    AV.Z = 0.2
    AV.A_END = 1.0 / (1.0 + AV.Z)
    AV.E_Z = float(onp.sqrt(AV.OM * (1 + AV.Z) ** 3 + 1 - AV.OM))
    AV.RSD_FAC = (1 + AV.Z) / (100.0 * AV.E_Z)
    AV.OUT = Path("/pscratch/sd/c/cjacobus/hyppm_runs/abacus_tracer_val_z0p2_bgsany")
    AV.HODS = {"bgsany": None}
    AV.NBAR = 4.0e-3

    def _bgsany(kind, M, x, v, ps, pn, sp, sv, seed):
        pos, vel, info = bgs_galaxies(M, x, v, AV.BOX, nbar=AV.NBAR, seed=seed, z=AV.Z, log=AV.log)
        s = pos.copy(); s[:, 2] = (s[:, 2] + vel[:, 2] * AV.RSD_FAC) % AV.BOX
        return s, info
    AV.hod_galaxies = _bgsany

if __name__ == "__main__":
    if sys.argv[1] == "build":
        for ph in sys.argv[2:]:
            if (AV.OUT / f"ph{ph}.npz").exists():
                AV.log(f"[ph{ph}] exists, skipped")
                continue
            AV.build(ph)
    elif sys.argv[1] == "calib":
        AV.RES_DIR.mkdir(exist_ok=True)
        tr, te = sys.argv[2].split(","), sys.argv[3].split(",")
        AV.calib_hod(tr, te, target="T_" + os.environ.get("AL_SAMPLE", "lrg"), c0_mat=float(os.environ.get("AL_C0_MAT", 0.1)),
                     fsat0=float(os.environ.get("AL_FSAT0", 0.05)))
