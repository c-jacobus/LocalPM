"""Follow-up to Item 0's bit-identical gate, per user critique: the original "8.5s vs 7.0s"
comparison called `driver.run_no_split` and `run_no_split_scan` ONCE EACH -- for the scan version,
that includes one-time JIT compilation of the cached closure; for the original (plain eager,
Python-unrolled, no enclosing jit), repeated calls should already be "warm" in the sense that each
individual jitted primitive (scatter/gather/field_subcycle) it calls has its own compile cache, but
that was never explicitly separated from any first-call overhead either. This calls each path
TWICE in the same process and reports first-call ("cold", pays whatever one-time compilation
either path has) vs second-call ("warm", pure execution) separately -- the honest per-substep-cost
comparison the critique asked for.
"""
import time

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from discodj import DiscoDJ
from hyppm.ic.local_2lpt import fft_2lpt
from lpt_mesh_viability import DEFAULT_COSMO_KWARGS, Z_INIT_DEFAULT, build_delta_ini_fiducial

from hyppm import driver
from run_no_split_scan import run_no_split_scan


def main(res_pm=192, boxsize=1000.0, n_p=6, seed=0):
    dj_cosmo = DiscoDJ(dim=3, res=4, boxsize=boxsize, cosmo=DEFAULT_COSMO_KWARGS, precision="double").with_timetables()
    delta_ini = build_delta_ini_fiducial(res_pm, boxsize, DEFAULT_COSMO_KWARGS, seed=seed)
    psi_1, psi_2_ex = fft_2lpt(delta_ini, boxsize)
    idx = onp.arange(res_pm) * (boxsize / res_pm)
    qx, qy, qz = onp.meshgrid(idx, idx, idx, indexing="ij")
    q = jnp.asarray(onp.stack([qx, qy, qz], axis=-1).reshape(-1, 3))
    gpi = psi_1.reshape(-1, 3)
    ginv = psi_2_ex.reshape(-1, 3)

    a_ini = 1.0 / (1.0 + Z_INIT_DEFAULT)
    k_split_hint = 2 * onp.pi / boxsize * 2

    print("=== original (unrolled), two calls ===", flush=True)
    for call in ("cold", "warm"):
        t0 = time.time()
        out = driver.run_no_split(dj_cosmo.cosmo, q, gpi, ginv, boxsize, res_pm, a_ini, 1.0, n_p,
                                  cs=1.0, k_split_hint=k_split_hint, check_momentum=False)
        jax.block_until_ready(out["pos"])
        print(f"  {call}: {time.time()-t0:.2f}s", flush=True)

    print("\n=== scan-based, two calls (same process, same cached jitted closure) ===", flush=True)
    for call in ("cold", "warm"):
        t0 = time.time()
        out = run_no_split_scan(dj_cosmo.cosmo, q, gpi, ginv, boxsize, res_pm, a_ini, 1.0, n_p,
                                cs=1.0, k_split_hint=k_split_hint)
        jax.block_until_ready(out["pos"])
        print(f"  {call}: {time.time()-t0:.2f}s", flush=True)

    print("\nDONE", flush=True)


if __name__ == "__main__":
    main()
