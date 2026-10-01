"""Produce a seed's PM displacement with the EXACT driver `heft_s7_fiducial_seed2.py` used, so a
cross-seed comparison is not confounded by the two sides having been produced differently.

v3 sec 5's cross-fitting rule -- fit on one seed, evaluate on the other, and quote the
seed-to-seed difference as `Delta_seed` -- is the error bar every v3 gate is literally written
against, and it is the one thing the programme has been missing. Realization 1 already has both
its PM run (`pos_final_fiducial_seed2.npy`, HEFT Session 7) and its FoF catalog cached; what was
missing is a realization-0 PM run from the SAME code path. The seed-A displacement used up to now
(`a2_cic_control_pos_respm768.npy`) comes from a different programme's control arm, and using it
against Session 7's seed-B product would put an unknown configuration difference inside the very
quantity the cross-fit is supposed to measure.

`HS_REAL` selects the Quijote realization directory; output goes to
`pos_final_fiducial_realN.npy` / `pi_final_fiducial_realN.npy` under the HEFT cache.
"""
import os
import sys
import time
from pathlib import Path

import numpy as onp
import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from hyppm import hyperbolic
from abacus_realphase_wholebox_vs_abacus_res768 import scatter_batched, run_no_split_lowmem_fp32safe
from hyppm.inference import heft_common as hc
from collapse_roc import build_fof_catalog_from_positions

REAL = int(os.environ.get("HS_REAL", 0))
REAL_DIR = f"/pscratch/sd/c/cjacobus/Quijote/Training/fiducial_numpy/{REAL}"
TAG = f"fiducial_real{REAL}"


def main():
    t0 = time.time()
    pos_path = hc.CACHE_DIR / f"pos_final_{TAG}.npy"
    pi_path = hc.CACHE_DIR / f"pi_final_{TAG}.npy"
    print(f"=== PM for Quijote fiducial realization {REAL} "
          f"(RES={hc.RES_PARTICLE}, RES_PM={hc.RES_PM}, N_P={hc.N_P}) ===", flush=True)
    if pos_path.exists() and pi_path.exists():
        print(f"[cache hit] {pos_path}", flush=True)
        return 0

    disp_IC = onp.load(f"{REAL_DIR}/disp_IC.npy")
    cosmo = hc.build_cosmo()
    D_ai = float(cosmo.Dplus(hc.A_INI))
    gp_grid = (disp_IC / D_ai).astype(onp.float32)
    del disp_IC
    q_grid = hc.load_q_grid()
    n_part = hc.RES_PARTICLE ** 3
    q_j = jnp.asarray(q_grid.reshape(-1, 3), dtype=jnp.float32)
    gp_j = jnp.asarray(gp_grid.reshape(-1, 3), dtype=jnp.float32)
    del gp_grid
    tau = float(hyperbolic.critical_damping(hc.CS, 2 * onp.pi / hc.BOXSIZE))
    t1 = time.time()
    out = run_no_split_lowmem_fp32safe(cosmo, q_j, gp_j, jnp.float32(0.0), hc.BOXSIZE, hc.RES_PM,
                                       hc.A_INI, hc.A_END, hc.N_P, cs=hc.CS, tau=tau,
                                       dtype_num=32, worder=hc.WORDER, check_momentum=False,
                                       batch_size=max(1, n_part // 8))
    pos = onp.asarray(out["pos"])
    pi = onp.asarray(out["pi"])
    print(f"... dynamics done in {time.time()-t1:.1f}s, final a={out['a']:.4f}", flush=True)
    delta = onp.asarray(scatter_batched(pos, n_part, hc.RES_PARTICLE, hc.BOXSIZE, 64, hc.WORDER,
                                        batch_size=n_part // 4))
    rel_err = abs(float((delta + 1.0).sum()) - n_part) / n_part
    print(f"MASS AUDIT rel_err={rel_err:.3e}", flush=True)
    assert rel_err < 1e-8
    del delta
    onp.save(pos_path, pos.astype(onp.float32))
    onp.save(pi_path, pi.astype(onp.float32))
    print(f"... saved {pos_path}", flush=True)

    print(f"=== FoF for realization {REAL} (its own real z=0 snapshot) ===", flush=True)
    disp_z0 = onp.load(f"{REAL_DIR}/disp_z0.0.npy")
    pos_eul = ((q_grid + disp_z0) % hc.BOXSIZE).reshape(-1, 3).astype(onp.float32)
    build_fof_catalog_from_positions(pos_eul, tag=TAG)
    print(f"=== {TAG} DONE in {time.time()-t0:.1f}s ===", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
