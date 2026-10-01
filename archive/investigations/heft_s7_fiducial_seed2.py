"""HEFT_FORWARD_MODEL.md Session 7, item 5: second seed for the differentiator claim. Runs the
SAME production BullFrog config at fiducial cosmology, REALIZATION 1 (matched-phase pair to the
s8_p/s8_m realization-1 runs already done, but here at fiducial's own sigma8=0.834), using the
already-cached, already-validated `Training/fiducial_numpy/1/disp_IC.npy` (bare 1LPT, KALEIDO's
own established extraction -- no new Picard iteration needed, unlike s8_p/s8_m). Produces
pos_final/pi_final + a fresh FoF catalog from realization 1's own real z=0 snapshot (already
cached: disp_z0.0.npy/vel_z0.0.npy), so the H4 2x2 differentiator test can be repeated at a second,
independent realization.
"""
import time

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from discodj import DiscoDJ
from hyppm import hyperbolic

from abacus_realphase_wholebox_vs_abacus_res768 import scatter_batched, run_no_split_lowmem_fp32safe
from hyppm.inference import heft_common as hc
from collapse_roc import build_fof_catalog_from_positions

REAL1_DIR = "/pscratch/sd/c/cjacobus/Quijote/Training/fiducial_numpy/1"
OUT_TAG = "fiducial_seed2"


def main():
    t0 = time.time()
    pos_path = hc.CACHE_DIR / f"pos_final_{OUT_TAG}.npy"
    pi_path = hc.CACHE_DIR / f"pi_final_{OUT_TAG}.npy"
    if not (pos_path.exists() and pi_path.exists()):
        print("=== building gp_grid for fiducial realization 1 ===", flush=True)
        disp_IC = onp.load(f"{REAL1_DIR}/disp_IC.npy")
        cosmo = hc.build_cosmo()
        D_ai = float(cosmo.Dplus(hc.A_INI))
        gp_grid = (disp_IC / D_ai).astype(onp.float32)
        q_grid = hc.load_q_grid()

        print("=== running BullFrog dynamics for fiducial/1 ===", flush=True)
        n_part = hc.RES_PARTICLE ** 3
        q_j = jnp.asarray(q_grid.reshape(-1, 3), dtype=jnp.float32)
        gp_j = jnp.asarray(gp_grid.reshape(-1, 3), dtype=jnp.float32)
        gm_j = jnp.float32(0.0)
        k_f_box = 2 * onp.pi / hc.BOXSIZE
        tau = float(hyperbolic.critical_damping(hc.CS, k_f_box))
        batch_size = max(1, n_part // 8)
        t1 = time.time()
        out = run_no_split_lowmem_fp32safe(cosmo, q_j, gp_j, gm_j, hc.BOXSIZE, hc.RES_PM,
                                           hc.A_INI, hc.A_END, hc.N_P, cs=hc.CS, tau=tau,
                                           dtype_num=32, worder=hc.WORDER, check_momentum=False,
                                           batch_size=batch_size)
        pos = onp.asarray(out["pos"])
        pi = onp.asarray(out["pi"])
        print(f"... dynamics done in {time.time()-t1:.1f}s, final a={out['a']:.4f}", flush=True)
        assert pos.shape[0] == n_part
        delta = onp.asarray(scatter_batched(pos, n_part, hc.RES_PARTICLE, hc.BOXSIZE, 64,
                                            hc.WORDER, batch_size=n_part // 4))
        rel_err = abs(float((delta + 1.0).sum()) - n_part) / n_part
        print(f"MASS AUDIT rel_err={rel_err:.3e}", flush=True)
        assert rel_err < 1e-8
        del delta
        onp.save(pos_path, pos.astype(onp.float32))
        onp.save(pi_path, pi.astype(onp.float32))
        print(f"... saved {pos_path}", flush=True)
    else:
        print(f"[cache hit] {pos_path}", flush=True)

    print("=== building FoF catalog for fiducial/1 (real z=0, already-cached disp_z0.0.npy) ===",
         flush=True)
    res = hc.RES_PARTICLE
    q_grid = hc.load_q_grid()
    disp_z0 = onp.load(f"{REAL1_DIR}/disp_z0.0.npy")
    pos_eul = ((q_grid + disp_z0) % hc.BOXSIZE).reshape(-1, 3).astype(onp.float32)
    build_fof_catalog_from_positions(pos_eul, tag=OUT_TAG)

    print(f"=== {OUT_TAG} DONE in {time.time()-t0:.1f}s ===", flush=True)


if __name__ == "__main__":
    main()
