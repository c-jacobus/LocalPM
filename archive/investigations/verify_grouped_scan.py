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
from run_no_split_scan_grouped import run_no_split_scan_grouped, best_2group_split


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

    dx = boxsize / res_pm
    schedule = driver.bullfrog_schedule(dj_cosmo.cosmo, a_ini, 1.0, n_p, dtype_num=64)
    m_n, _ = driver.subcycle_counts(dj_cosmo.cosmo, schedule["all_a"], dx, 1.0, safety=0.9)
    m_n = [int(m) for m in m_n]
    best_k, best_cost = best_2group_split(m_n)
    groups = (tuple(range(0, best_k)), tuple(range(best_k, n_p)))
    print(f"m_n={m_n}, best 2-group split at k={best_k}, groups={groups}, padded_cost={best_cost} "
         f"(vs single-group {n_p*max(m_n)}, vs real {sum(m_n)})", flush=True)

    print("\n=== original (unrolled), warm ===", flush=True)
    for call in ("cold", "warm"):
        t0 = time.time()
        out_orig = driver.run_no_split(dj_cosmo.cosmo, q, gpi, ginv, boxsize, res_pm, a_ini, 1.0, n_p,
                                       cs=1.0, k_split_hint=k_split_hint, check_momentum=False)
        jax.block_until_ready(out_orig["pos"])
        print(f"  {call}: {time.time()-t0:.2f}s", flush=True)

    print("\n=== single-group scan, warm ===", flush=True)
    for call in ("cold", "warm"):
        t0 = time.time()
        out_scan = run_no_split_scan(dj_cosmo.cosmo, q, gpi, ginv, boxsize, res_pm, a_ini, 1.0, n_p,
                                     cs=1.0, k_split_hint=k_split_hint)
        jax.block_until_ready(out_scan["pos"])
        print(f"  {call}: {time.time()-t0:.2f}s", flush=True)

    print(f"\n=== grouped scan {groups}, warm ===", flush=True)
    for call in ("cold", "warm"):
        t0 = time.time()
        out_grouped = run_no_split_scan_grouped(dj_cosmo.cosmo, q, gpi, ginv, boxsize, res_pm, a_ini,
                                                1.0, n_p, groups, cs=1.0, k_split_hint=k_split_hint)
        jax.block_until_ready(out_grouped["pos"])
        print(f"  {call}: {time.time()-t0:.2f}s", flush=True)

    diff_scan = float(jnp.max(jnp.abs(out_orig["pos"] - out_scan["pos"])))
    diff_grouped = float(jnp.max(jnp.abs(out_orig["pos"] - out_grouped["pos"])))
    scale = float(jnp.max(jnp.abs(out_orig["pos"])))
    print(f"\nmax|pos_orig - pos_scan|         = {diff_scan:.3e}  (rel {diff_scan/scale:.3e})", flush=True)
    print(f"max|pos_orig - pos_grouped_scan| = {diff_grouped:.3e}  (rel {diff_grouped/scale:.3e})", flush=True)


if __name__ == "__main__":
    main()
