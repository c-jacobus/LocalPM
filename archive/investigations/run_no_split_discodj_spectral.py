"""Session-2, third follow-up critique, priority #3 (originally): 'wire DISCO-DJ's evaluate_
acceleration(method="pm") into the BullFrog loop in place of the local solve ... same ICs, phases,
N_P=16. Then score P_ratio and the mu slope.' This is the PRODUCTION-SCALE analog of
`discodj_pm_baseline_compare.py`'s own `build_discodj_pm_reference` (already established in this
project at RES=64 for an unrelated purpose) -- same algorithm, scaled up to RES_PARTICLE=512/
RES_PM=1024 using the memory fixes `force_compare_localpm_vs_discodj.py` already found
(`precision="single"`, `chunk_size`).

Same cached real-phase Quijote IC (`q_grid_512.npy`/`gp_grid_512.npy`) and the SAME `hyppm_driver.
bullfrog_schedule`/`initial_state` convention as `run_no_split_lowmem_fp32safe` (the baseline
driver) -- only the PER-STEP FORCE differs (DISCO-DJ's own native spectral PM instead of our own
CIC-deposit + local relaxation/FFT-Poisson-and-gradient composite). This makes the resulting z=0
positions directly comparable to the already-cached baseline/A3 results through the SAME
`halo_arm_pk_compare.py`/`mu_calibration_test.py` machinery, unmodified.

Session-2, FOURTH follow-up critique, priority #2: 'the step-count hypothesis is now cheap ...
Run the spectral driver at N_P in {16,64,256,1024}, scoring the mu slope ... at two mesh
resolutions.' Parametrized `n_p`/`res_pm` for this; ALSO removed the per-step `jax.clear_caches()`
the original N_P=16 version had (copied from `stencil_pm_driver_gated.py`'s own OOM-driven
convention, but never actually needed here -- `evaluate_acceleration` is called with the IDENTICAL
shapes every step, so JAX's own dispatch cache reuses the compiled program across steps for free;
verified directly, see the N_P ladder's own write-up for the measured speedup this bought before
committing to the full N_P=1024 runs).
"""
import gc
import time
from pathlib import Path

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from discodj import DiscoDJ
from hyppm import driver as hyppm_driver, forcesplit

from quijote_realphase_wholebox_compare import (
    QUIJOTE_COSMO_KWARGS, BOXSIZE_SUPER, RES_PM as RES_PARTICLE, A_INI, A_END,
    CACHE_DIR as WHOLEBOX_CACHE_DIR,
)

CACHE_DIR = Path("/pscratch/sd/c/cjacobus/hyppm_runs/halo_collapse")
CACHE_DIR.mkdir(parents=True, exist_ok=True)


def main(n_p, res_pm, force=False, chunk_divisor=8):
    out_path = CACHE_DIR / f"discodj_spectral_pos_respm{res_pm}_np{n_p}.npy"
    if out_path.exists() and not force:
        print(f"[cache hit] {out_path}", flush=True)
        return

    t0 = time.time()
    q_grid = onp.load(WHOLEBOX_CACHE_DIR / "q_grid_512.npy")
    gp_grid = onp.load(WHOLEBOX_CACHE_DIR / "gp_grid_512.npy")
    q = jnp.asarray(q_grid.reshape(-1, 3), dtype=jnp.float32)
    gp = jnp.asarray(gp_grid.reshape(-1, 3), dtype=jnp.float32)
    n_part = RES_PARTICLE ** 3
    chunk = n_part // chunk_divisor
    del q_grid, gp_grid

    cosmo = (DiscoDJ(dim=3, res=4, boxsize=BOXSIZE_SUPER, cosmo=QUIJOTE_COSMO_KWARGS,
                     precision="double").with_timetables().cosmo)

    schedule = hyppm_driver.bullfrog_schedule(cosmo, A_INI, A_END, n_p, dtype_num=32)
    D_i = float(forcesplit.growth_D(cosmo, A_INI))
    x = (q + D_i * gp).astype(jnp.float32)
    pi = gp.astype(jnp.float32)  # Zel'dovich-only IC (grad_inv_mu2=0), same as the baseline driver
    del gp
    gc.collect()

    dj = DiscoDJ(dim=3, res=RES_PARTICLE, boxsize=BOXSIZE_SUPER, cosmo=QUIJOTE_COSMO_KWARGS,
                precision="single")

    print(f"=== DISCO-DJ spectral-force substitution: res_pm={res_pm}, res_particle="
         f"{RES_PARTICLE}, N_P={n_p} ===", flush=True)
    t_compile_done = None
    for n in range(n_p):
        alpha_n = float(schedule["alpha"][n]); beta_n = float(schedule["beta"][n])
        ddrift1_n = float(schedule["ddrift1"][n]); ddrift2_n = float(schedule["ddrift2"][n])

        x_mid = x + ddrift1_n * pi
        del x
        psi_mid = x_mid - q
        A_mid = dj.evaluate_acceleration(psi_mid, method="pm", antialias=0, grad_kernel_order=4,
                                         laplace_kernel_order=0, res_pm=res_pm, worder=2,
                                         chunk_size=chunk)
        del psi_mid
        pi1 = alpha_n * pi + beta_n * A_mid
        x1 = x_mid + ddrift2_n * pi1
        del x_mid, pi, A_mid
        x, pi = x1, pi1
        jax.block_until_ready((x, pi))
        gc.collect()
        if n == 0:
            t_compile_done = time.time()
            print(f"    [diag] step 1/{n_p} done (incl. compile), {t_compile_done - t0:.1f}s",
                 flush=True)
        elif (n + 1) % max(1, n_p // 10) == 0 or n == n_p - 1:
            print(f"    [diag] step {n + 1}/{n_p} done, {time.time() - t0:.1f}s total", flush=True)

    pos = onp.asarray(x, dtype=onp.float32)
    t_total = time.time() - t0
    per_step_warm = (t_total - (t_compile_done - t0)) / max(n_p - 1, 1)
    print(f"... dynamics done in {t_total:.1f}s total (compile+step0={t_compile_done-t0:.1f}s, "
         f"warm/step={per_step_warm:.3f}s), pos.shape={pos.shape}", flush=True)
    onp.save(out_path, pos)
    print(f"Saved {out_path}", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    import sys
    n_p = int(sys.argv[1]) if len(sys.argv) > 1 else 16
    res_pm = int(sys.argv[2]) if len(sys.argv) > 2 else 1024
    chunk_divisor = int(sys.argv[3]) if len(sys.argv) > 3 else 8
    main(n_p=n_p, res_pm=res_pm, chunk_divisor=chunk_divisor)
