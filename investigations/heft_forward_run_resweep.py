"""HEFT_FORWARD_MODEL.md v2 Session 5, item 6 (H7.5): force-resolution confound on H7.2's own
N_P convergence trend. Same IC/worder/z_ic as `heft_forward_run.py`; RES_PM and N_P both now CLI
args. H0.4 forbids an INTEGER RES_PM/RES_PARTICLE ratio (checkerboard aliasing) -- the requested
`res_pm=1536` gives EXACTLY ratio=3.0 at RES_PARTICLE=512, violating this; substituted with 1537
(ratio=3.002, non-commensurate, same intent) and logged here rather than silently either breaking
H0.4 or silently deviating from the instruction.

Usage: python3 heft_forward_run_resweep.py <RES_PM> <N_P>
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

RES_PM_SUBSTITUTIONS = {1536: 1537}  # H0.4: integer ratio forbidden; 1536/512=3.0 exactly


def main(res_pm_requested, n_p):
    res_pm = RES_PM_SUBSTITUTIONS.get(res_pm_requested, res_pm_requested)
    if res_pm != res_pm_requested:
        print(f"H0.4 substitution: requested res_pm={res_pm_requested} gives an INTEGER ratio "
             f"({res_pm_requested/hc.RES_PARTICLE}) -- using {res_pm} instead "
             f"(ratio={res_pm/hc.RES_PARTICLE:.4f}, non-commensurate)", flush=True)

    t0 = time.time()
    out_pos_path = hc.CACHE_DIR / f"pos_final_respm{res_pm}_np{n_p}.npy"
    out_pi_path = hc.CACHE_DIR / f"pi_final_respm{res_pm}_np{n_p}.npy"
    if out_pos_path.exists() and out_pi_path.exists():
        print(f"[cache hit] {out_pos_path}, {out_pi_path}", flush=True)
        return

    print(f"=== HEFT forward run (H7.5 res_pm sweep): BOXSIZE={hc.BOXSIZE}, "
         f"RES_PARTICLE={hc.RES_PARTICLE}, RES_PM={res_pm} (ratio={res_pm/hc.RES_PARTICLE:.4f}), "
         f"worder={hc.WORDER}, N_P={n_p}, z_ic={hc.Z_INIT}->z=0 ===", flush=True)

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

    batch_size = max(1, n_part // 16)

    t1 = time.time()
    out = run_no_split_lowmem_fp32safe(cosmo, q_j, gp_j, gm_j, hc.BOXSIZE, res_pm,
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
    main(int(sys.argv[1]), int(sys.argv[2]))
