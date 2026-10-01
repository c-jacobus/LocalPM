"""HEFT_FORWARD_MODEL.md v2 sec 8, H7.2: re-run the same whole-box, real-phase-matched forward
model as `heft_forward_run.py` at a DIFFERENT N_P (BullFrog step count), to measure whether
field-particle displacement/velocity error falls with step count (integration error, fixable by
budget) or plateaus (something structural). Everything else IDENTICAL to `heft_forward_run.py`
(same IC, same RES_PM=768, same worder=3, same z_ic->z=0) -- only N_P changes, and outputs go to
N_P-specific filenames so the validated N_P=16 cache (`pos_final_respm768.npy`) is never touched.

Usage: python3 heft_forward_run_np.py <N_P>
"""
import sys
import time
from pathlib import Path

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from hyppm import hyperbolic

from abacus_realphase_wholebox_vs_abacus_res768 import (
    scatter_batched, run_no_split_lowmem_fp32safe,
)
from hyppm.inference import heft_common as hc


def main(n_p):
    t0 = time.time()
    out_pos_path = hc.CACHE_DIR / f"pos_final_respm{hc.RES_PM}_np{n_p}.npy"
    out_pi_path = hc.CACHE_DIR / f"pi_final_respm{hc.RES_PM}_np{n_p}.npy"
    if out_pos_path.exists() and out_pi_path.exists():
        print(f"[cache hit] {out_pos_path}, {out_pi_path}", flush=True)
        return

    print(f"=== HEFT forward run (H7.2 N_P sweep): BOXSIZE={hc.BOXSIZE}, "
         f"RES_PARTICLE={hc.RES_PARTICLE}, RES_PM={hc.RES_PM}, worder={hc.WORDER}, N_P={n_p}, "
         f"z_ic={hc.Z_INIT}->z=0 ===", flush=True)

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
                                       hc.A_INI, hc.A_END, n_p, cs=hc.CS, tau=tau,
                                       dtype_num=32, worder=hc.WORDER, check_momentum=False,
                                       batch_size=batch_size)
    pos = onp.asarray(out["pos"])
    pi = onp.asarray(out["pi"])
    t_dyn = time.time() - t1
    print(f"... dynamics done in {t_dyn:.1f}s, pos.shape={pos.shape}, final a={out['a']:.4f}",
         flush=True)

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
    main(int(sys.argv[1]))
