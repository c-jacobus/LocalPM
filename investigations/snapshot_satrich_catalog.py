"""REALISTIC_HALO_MODEL.md 7.24: a SATELLITE-RICH galaxy sample on AbacusSummit base c000 ph000 at z = 0.5 for the snapshot
pipeline -- the same NFW-satellite generator as the BGS-like sample (bgs_hod_nfw.bgs_galaxies), with the 7.5 'sat' HOD
(sigma_logM 0.25, log M1 - log Mmin 0.55, alpha 1.05: f_sat ~ 0.3), n = 3e-4, on ph000's own CompaSO haloes.
Writes an npz with x (box-centred, as the ATLAS halo files) and v, for `snapshot_halo_map.py data` (SN_SAMPLE_NPZ).

    python snapshot_satrich_catalog.py OUT.npz
"""
import sys
import numpy as onp
from bgs_hod_nfw import bgs_galaxies

ABA = "/global/cfs/cdirs/desi/public/cosmosim/AbacusSummit/AbacusSummit_base_c000_ph000/halos/z0.500"
HOD_SAT = (0.25, 0.55, 1.05)


def main(out):
    from abacusnbody.data.compaso_halo_catalog import CompaSOHaloCatalog
    cat = CompaSOHaloCatalog(ABA, fields=["N", "x_L2com", "v_L2com"], cleaned=False)
    mp = float(cat.header["ParticleMassHMsun"]); box = float(cat.header["BoxSize"])
    h = cat.halos
    M = onp.asarray(h["N"], onp.float64) * mp
    x = onp.asarray(h["x_L2com"], onp.float64) + 0.5 * box          # [0, L) for the generator
    v = onp.asarray(h["v_L2com"], onp.float64)
    print(f"CompaSO ph000 z=0.5: {len(M)} haloes, m_p {mp:.3e}, box {box}", flush=True)
    pos, vel, info = bgs_galaxies(M, x, v, box, nbar=3.0e-4, seed=1000, z=0.5, hod=HOD_SAT)
    onp.savez(out, x=(pos - 0.5 * box).astype(onp.float32), v=vel.astype(onp.float32), nbar=3.0e-4, **{k: v_ for k, v_ in info.items()})
    print(info, "->", out, flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
