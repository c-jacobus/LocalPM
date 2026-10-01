"""HEFT_FORWARD_MODEL.md Session 12, item 4 (the falsifiable prediction of the effective-growth-
deficit mechanism): the "one expensive step" (`heft_forward_run.py`), generalized to stop the
SAME BullFrog dynamics (fiducial cosmology, RES_PARTICLE=512, RES_PM=768, N_P=16, worder=3,
z_ic=127) at an arbitrary target redshift instead of hardcoding z=0. If the deficit accumulates
over the dynamical integration (the mechanism's own claim), |Delta_ln_sigma8| should SHRINK
monotonically at higher z (less elapsed dynamical time); if flat in z, the mechanism is wrong.

Usage: python3 heft_s12_zdep_forward_run.py <z_final>   (e.g. 0.5 or 1.0)
"""
import sys
import time

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from hyppm import hyperbolic

from abacus_realphase_wholebox_vs_abacus_res768 import (
    scatter_batched, run_no_split_lowmem_fp32safe,
)
from hyppm.inference import heft_common as hc


def main(z_final):
    a_end = 1.0 / (1.0 + z_final)
    t0 = time.time()
    out_pos_path = hc.CACHE_DIR / f"pos_final_respm{hc.RES_PM}_z{z_final:.1f}.npy"
    out_pi_path = hc.CACHE_DIR / f"pi_final_respm{hc.RES_PM}_z{z_final:.1f}.npy"
    if out_pos_path.exists() and out_pi_path.exists():
        print(f"[cache hit] {out_pos_path}, {out_pi_path}", flush=True)
        return

    print(f"=== HEFT z-dependence forward run: z_final={z_final}, a_end={a_end:.6f}, "
         f"BOXSIZE={hc.BOXSIZE}, RES_PARTICLE={hc.RES_PARTICLE}, RES_PM={hc.RES_PM}, "
         f"N_P={hc.N_P}, z_ic={hc.Z_INIT} ===", flush=True)

    q_grid = hc.load_q_grid()
    gp_grid = hc.load_gp_grid()
    n_part = hc.RES_PARTICLE ** 3
    q_j = jnp.asarray(q_grid.reshape(-1, 3), dtype=jnp.float32)
    gp_j = jnp.asarray(gp_grid.reshape(-1, 3), dtype=jnp.float32)
    gm_j = jnp.float32(0.0)
    del q_grid, gp_grid
    print(f"... loaded real-phase IC, n_part={n_part}, {time.time()-t0:.1f}s", flush=True)

    cosmo = hc.build_cosmo()
    k_f_box = 2 * onp.pi / hc.BOXSIZE
    tau = float(hyperbolic.critical_damping(hc.CS, k_f_box))
    batch_size = max(1, n_part // 8)

    t1 = time.time()
    out = run_no_split_lowmem_fp32safe(cosmo, q_j, gp_j, gm_j, hc.BOXSIZE, hc.RES_PM,
                                       hc.A_INI, a_end, hc.N_P, cs=hc.CS, tau=tau,
                                       dtype_num=32, worder=hc.WORDER, check_momentum=False,
                                       batch_size=batch_size)
    pos = onp.asarray(out["pos"])
    pi = onp.asarray(out["pi"])
    t_dyn = time.time() - t1
    print(f"... dynamics done in {t_dyn:.1f}s, pos.shape={pos.shape}, final a={out['a']:.4f} "
         f"(target={a_end:.4f})", flush=True)

    assert pos.shape[0] == n_part, f"particle count changed: {pos.shape[0]} != {n_part}"
    delta = onp.asarray(scatter_batched(pos, n_part, hc.RES_PARTICLE, hc.BOXSIZE, 64, hc.WORDER,
                                        batch_size=n_part // 4))
    mass_total = float((delta + 1.0).sum())
    rel_err = abs(mass_total - n_part) / n_part
    print(f"MASS AUDIT: sum(1+delta)={mass_total:.6f} (expect {n_part}), rel_err={rel_err:.3e}",
         flush=True)
    assert rel_err < 1e-8, "mass audit FAILED"
    del delta

    onp.save(out_pos_path, pos.astype(onp.float32))
    onp.save(out_pi_path, pi.astype(onp.float32))
    print(f"Saved {out_pos_path}, {out_pi_path}", flush=True)
    print(f"total wall time: {time.time()-t0:.1f}s", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main(float(sys.argv[1]))
