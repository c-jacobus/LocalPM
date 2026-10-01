"""Rebuild periodic-ablation and spectral-reference baselines from the NEW bigger tiled super-box's
own 1000 Mpc/h core -- needed because lightcone_512_tiled_extract.py's super-box (BOXSIZE_SUPER=
2000 Mpc/h) is an INDEPENDENT realization from the original single-chunk test's super-box
(1351.5625 Mpc/h): DiscoDJ's white_noise_space="real" convention is resolution/boxsize-dependent,
not phase-consistent across different box sizes even at the same seed (already established
elsewhere in this project). The tiled-assembly comparison needs baselines built from THIS SAME
super-box's own core, or the r(k) comparison would be comparing two uncorrelated realizations.

Reuses run_no_split_lowmem (lightcone_512_periodic_ablation.py) and run_spectral_reference
(lightcone_512_spectral_reference.py) unmodified -- both are generic over their kernel/schedule
arguments, no module-level coupling to the old super-box's constants.
"""
import gc
import time

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from discodj import DiscoDJ
from hyppm import hyperbolic

from lightcone_512_periodic_ablation import run_no_split_lowmem
from lightcone_512_spectral_reference import run_spectral_reference
from lightcone_512_tiled_extract import (
    build_and_cache_super_box_ic, RES_SUPER, OFFSET, RES_CORE_TOTAL, DX, A_INI, CACHE_DIR,
)
from lightcone_geometry import COSMO_KWARGS

BOXSIZE_CORE = 1000.0
RES_PM = 512
CS = 1.0
N_P = 16
K_F_CORE = 2 * onp.pi / BOXSIZE_CORE
TAU = float(hyperbolic.critical_damping(CS, K_F_CORE))

PERIODIC_OUT_PATH = CACHE_DIR / "periodic_ablation_tiled_core.npz"
SPECTRAL_OUT_PATH = CACHE_DIR / "spectral_reference_tiled_core.npz"


def _crop_core():
    q_grid, gp_grid, gm_grid = build_and_cache_super_box_ic()
    lo, hi = OFFSET, OFFSET + RES_CORE_TOTAL
    assert hi <= RES_SUPER

    q_core = q_grid[lo:hi, lo:hi, lo:hi, :].copy()
    q_core[..., 0] -= lo * DX
    q_core[..., 1] -= lo * DX
    q_core[..., 2] -= lo * DX
    q_core = q_core.reshape(-1, 3)
    gp_core = gp_grid[lo:hi, lo:hi, lo:hi, :].reshape(-1, 3)
    gm_core = gm_grid[lo:hi, lo:hi, lo:hi, :].reshape(-1, 3)
    del q_grid, gp_grid, gm_grid
    gc.collect()
    return q_core, gp_core, gm_core


def main(force=False):
    t0 = time.time()
    print(f"CS={CS}, N_P={N_P}, TAU={TAU:.6e}, A_INI={A_INI}, RES_PM={RES_PM}", flush=True)

    cosmo = DiscoDJ(dim=3, res=4, boxsize=BOXSIZE_CORE, cosmo=COSMO_KWARGS,
                    precision="double").with_timetables().cosmo

    if not PERIODIC_OUT_PATH.exists() or force:
        q_core, gp_core, gm_core = _crop_core()
        n_part = q_core.shape[0]
        print(f"... core kernels ready, n_part={n_part}, {time.time()-t0:.1f}s", flush=True)
        q_j = jnp.asarray(q_core, dtype=jnp.float32)
        gp_j = jnp.asarray(gp_core, dtype=jnp.float32)
        gm_j = jnp.asarray(gm_core, dtype=jnp.float32)
        del q_core, gp_core, gm_core
        gc.collect()
        chunk_size = n_part // 32

        t1 = time.time()
        out = run_no_split_lowmem(cosmo, q_j, gp_j, gm_j, BOXSIZE_CORE, RES_PM, A_INI, 1.0, N_P,
                                  cs=CS, tau=TAU, dtype_num=32, chunk_size=chunk_size,
                                  check_momentum=False)
        pos = onp.asarray(out["pos"])
        t_dyn = time.time() - t1
        print(f"... periodic-ablation dynamics done in {t_dyn:.1f}s, pos.shape={pos.shape}", flush=True)
        onp.savez_compressed(PERIODIC_OUT_PATH, pos=pos.astype(onp.float32), a_final=out["a"],
                             boxsize=BOXSIZE_CORE, res_pm=RES_PM, n_p=N_P, cs=CS, tau=TAU,
                             a_ini=A_INI, t_dyn=t_dyn)
        print(f"... saved to {PERIODIC_OUT_PATH}", flush=True)
        del q_j, gp_j, gm_j
        gc.collect()
    else:
        print(f"periodic-ablation already cached at {PERIODIC_OUT_PATH}", flush=True)

    if not SPECTRAL_OUT_PATH.exists() or force:
        q_core, gp_core, gm_core = _crop_core()
        n_part = q_core.shape[0]
        q_j = jnp.asarray(q_core, dtype=jnp.float32)
        gp_j = jnp.asarray(gp_core, dtype=jnp.float32)
        gm_j = jnp.asarray(gm_core, dtype=jnp.float32)
        del q_core, gp_core, gm_core
        gc.collect()
        chunk_size = n_part // 64

        t1 = time.time()
        out = run_spectral_reference(cosmo, q_j, gp_j, gm_j, BOXSIZE_CORE, RES_PM, A_INI, 1.0, N_P,
                                     dtype_num=32, chunk_size=chunk_size)
        pos = onp.asarray(out["pos"])
        t_dyn = time.time() - t1
        print(f"... spectral-reference dynamics done in {t_dyn:.1f}s, pos.shape={pos.shape}", flush=True)
        onp.savez_compressed(SPECTRAL_OUT_PATH, pos=pos.astype(onp.float32), a_final=out["a"],
                             boxsize=BOXSIZE_CORE, res_pm=RES_PM, n_p=N_P, cs=CS, a_ini=A_INI,
                             t_dyn=t_dyn)
        print(f"... saved to {SPECTRAL_OUT_PATH}", flush=True)
    else:
        print(f"spectral-reference already cached at {SPECTRAL_OUT_PATH}", flush=True)

    print(f"total wall time: {time.time()-t0:.1f}s", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
