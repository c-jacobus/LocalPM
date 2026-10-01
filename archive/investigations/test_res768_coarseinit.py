import time

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from discodj import DiscoDJ
from hyppm.ic.local_2lpt import fft_2lpt
from lpt_mesh_viability import DEFAULT_COSMO_KWARGS, Z_INIT_DEFAULT, build_delta_ini_fiducial

from hyppm import driver, hyperbolic
from run_no_split_scan_coarseinit import run_no_split_scan_coarseinit, _build_jitted_scan_loop_coarseinit
from run_no_split_scan import _build_jitted_scan_loop

BOXSIZE = 1000.0
N_P = 6
CS = 1.0
K_SPLIT_HINT = 2 * onp.pi / BOXSIZE


def build_ic(res_particle, seed=0):
    dj_cosmo = DiscoDJ(dim=3, res=4, boxsize=BOXSIZE, cosmo=DEFAULT_COSMO_KWARGS, precision="double").with_timetables()
    delta_ini = build_delta_ini_fiducial(res_particle, BOXSIZE, DEFAULT_COSMO_KWARGS, seed=seed)
    psi_1, psi_2_ex = fft_2lpt(delta_ini, BOXSIZE)
    idx = onp.arange(res_particle) * (BOXSIZE / res_particle)
    qx, qy, qz = onp.meshgrid(idx, idx, idx, indexing="ij")
    q = jnp.asarray(onp.stack([qx, qy, qz], axis=-1).reshape(-1, 3))
    gpi = psi_1.reshape(-1, 3)
    ginv = psi_2_ex.reshape(-1, 3)
    return dj_cosmo.cosmo, q, gpi, ginv


def main(res_pm=768, res_particle=256):
    cosmo, q, gpi, ginv = build_ic(res_particle)
    a_ini = 1.0 / (1.0 + Z_INIT_DEFAULT)
    dx = BOXSIZE / res_pm
    n_part_tot = int(q.shape[0])
    tau = float(hyperbolic.critical_damping(CS, K_SPLIT_HINT))

    schedule = driver.bullfrog_schedule(cosmo, a_ini, 1.0, N_P, dtype_num=64)
    m_n, deta_n = driver.subcycle_counts(cosmo, schedule["all_a"], dx, CS, safety=0.9)
    m_n = tuple(int(m) for m in m_n)
    deta_n = tuple(float(d) for d in deta_n)
    alphas = tuple(float(a) for a in schedule["alpha"])
    betas = tuple(float(b) for b in schedule["beta"])
    ddrift1s = tuple(float(d) for d in schedule["ddrift1"])
    ddrift2s = tuple(float(d) for d in schedule["ddrift2"])

    x0, pi0 = driver.initial_state(cosmo, q, gpi, ginv, a_ini)
    x0, pi0 = x0.astype(jnp.float64), pi0.astype(jnp.float64)

    print(f"=== res_pm={res_pm}: compile-time memory analysis ===", flush=True)
    for label, jitted in [
        ("scan-only (Item 0)", _build_jitted_scan_loop(res_pm, BOXSIZE, n_part_tot, N_P, dx, CS, tau,
                                                       64, 2, m_n, deta_n, alphas, betas, ddrift1s,
                                                       ddrift2s, False, 8)),
        ("scan+coarse-init (factor=2)", _build_jitted_scan_loop_coarseinit(
            res_pm, BOXSIZE, n_part_tot, N_P, dx, CS, tau, 64, 2, m_n, deta_n, alphas, betas,
            ddrift1s, ddrift2s, 8, 2)),
    ]:
        try:
            compiled = jitted.lower(x0, pi0).compile()
            an = compiled.memory_analysis()
            print(f"  {label}: COMPILE OK, temp={an.temp_size_in_bytes/1e9:.3f} GB "
                 f"arg={an.argument_size_in_bytes/1e9:.3f} GB output={an.output_size_in_bytes/1e9:.3f} GB",
                 flush=True)
        except Exception as e:
            print(f"  {label}: COMPILE FAILED -- {str(e)[:300]}", flush=True)

    print(f"\n=== res_pm={res_pm}: REAL execution, scan+coarse-init ===", flush=True)
    try:
        t0 = time.time()
        out = run_no_split_scan_coarseinit(cosmo, q, gpi, ginv, BOXSIZE, res_pm, a_ini, 1.0, N_P,
                                           cs=CS, tau=tau, coarse_factor=2)
        jax.block_until_ready(out["pos"])
        print(f"  SUCCESS, {time.time()-t0:.1f}s", flush=True)
    except Exception as e:
        print(f"  FAILED -- {str(e)[:500]}", flush=True)


if __name__ == "__main__":
    main()

def main_scanonly_execute(res_pm=768, res_particle=256):
    from run_no_split_scan import run_no_split_scan
    cosmo, q, gpi, ginv = build_ic(res_particle)
    a_ini = 1.0 / (1.0 + Z_INIT_DEFAULT)
    print(f"\n=== res_pm={res_pm}: REAL execution, scan-ONLY (no coarse-init) ===", flush=True)
    try:
        t0 = time.time()
        out = run_no_split_scan(cosmo, q, gpi, ginv, BOXSIZE, res_pm, a_ini, 1.0, N_P,
                                cs=CS, k_split_hint=K_SPLIT_HINT)
        jax.block_until_ready(out["pos"])
        print(f"  SUCCESS, {time.time()-t0:.1f}s", flush=True)
    except Exception as e:
        print(f"  FAILED -- {str(e)[:500]}", flush=True)
