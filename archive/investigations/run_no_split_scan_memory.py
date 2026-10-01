"""MOVING_MESH_IMPLEMENTATION.md Item 0: does the lax.scan conversion (`run_no_split_scan.py`,
already verified bit-identical to `driver.run_no_split` at res_pm=192, relative diff 2e-15) actually
fix the memory blowup under `jax.jit` at res_pm=384/768? Wraps BOTH the original (unrolled, via
`run_no_split_jitted._build_jitted_loop`, this project's own already-validated jit-wrapping) and the
new (scan-based, `run_no_split_scan._build_jitted_scan_loop`) BullFrog loop and compares COMPILED
memory via `jax.jit(fn).lower(...).compile().memory_analysis()` -- this project's own established
compile-only profiling technique (CLAUDE.md's "res768 memory wall" sessions; no actual EXECUTION is
needed to see whether the compiled program's own memory footprint fits, so this is safe to run even
for configs expected to fail).
"""
import time

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from discodj import DiscoDJ
from hyppm.ic.local_2lpt import fft_2lpt
from lpt_mesh_viability import DEFAULT_COSMO_KWARGS, Z_INIT_DEFAULT, build_delta_ini_fiducial

from hyppm import driver, hyperbolic
from run_no_split_scan import _build_jitted_scan_loop
from hyppm.run_no_split_jitted import _build_jitted_loop

BOXSIZE = 1000.0
N_P = 6
CS = 1.0
K_SPLIT_HINT = 2 * onp.pi / BOXSIZE * 2


def build_ic(res_particle, seed=0):
    """Particle grid resolution DECOUPLED from the force-mesh resolution (res_pm), matching this
    project's own established "mesh-only scaling" convention (CLAUDE.md: res_pm=768 tests fix the
    particle grid at res=256, not 768^3 particles) -- otherwise a naive res_pm=768 test would build
    an unrepresentative 453M-particle IC, not the ~90GB memory wall the brief actually describes."""
    dj_cosmo = DiscoDJ(dim=3, res=4, boxsize=BOXSIZE, cosmo=DEFAULT_COSMO_KWARGS, precision="double").with_timetables()
    delta_ini = build_delta_ini_fiducial(res_particle, BOXSIZE, DEFAULT_COSMO_KWARGS, seed=seed)
    psi_1, psi_2_ex = fft_2lpt(delta_ini, BOXSIZE)
    idx = onp.arange(res_particle) * (BOXSIZE / res_particle)
    qx, qy, qz = onp.meshgrid(idx, idx, idx, indexing="ij")
    q = jnp.asarray(onp.stack([qx, qy, qz], axis=-1).reshape(-1, 3))
    gpi = psi_1.reshape(-1, 3)
    ginv = psi_2_ex.reshape(-1, 3)
    return dj_cosmo.cosmo, q, gpi, ginv


def measure(label, res_pm, use_scan, res_particle=256):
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

    try:
        if use_scan:
            jitted = _build_jitted_scan_loop(res_pm, BOXSIZE, n_part_tot, N_P, dx, CS, tau, 64, 2,
                                             m_n, deta_n, alphas, betas, ddrift1s, ddrift2s, False, 8)
        else:
            jitted = _build_jitted_loop(res_pm, BOXSIZE, n_part_tot, N_P, dx, CS, tau, 64, 2,
                                        m_n, deta_n, alphas, betas, ddrift1s, ddrift2s)

        t0 = time.time()
        lowered = jitted.lower(x0, pi0)
        compiled = lowered.compile()
        t_compile = time.time() - t0
        an = compiled.memory_analysis()
        print(f"{label} (res_pm={res_pm}): COMPILE OK, {t_compile:.1f}s  "
             f"temp={an.temp_size_in_bytes/1e9:.3f} GB  arg={an.argument_size_in_bytes/1e9:.3f} GB  "
             f"output={an.output_size_in_bytes/1e9:.3f} GB  "
             f"generated_code={an.generated_code_size_in_bytes/1e6:.1f} MB", flush=True)
        return dict(label=label, res_pm=res_pm, ok=True, temp_gb=an.temp_size_in_bytes / 1e9,
                   arg_gb=an.argument_size_in_bytes / 1e9, output_gb=an.output_size_in_bytes / 1e9,
                   compile_s=t_compile)
    except Exception as e:
        msg = str(e)[:300]
        print(f"{label} (res_pm={res_pm}): COMPILE/RUN FAILED -- {msg}", flush=True)
        return dict(label=label, res_pm=res_pm, ok=False, error=msg)


def main():
    results = []
    for res_pm in [192, 384, 768]:
        for use_scan, label in [(False, "original (unrolled)"), (True, "scan-based")]:
            results.append(measure(label, res_pm, use_scan))
    print("\n=== Summary ===", flush=True)
    for r in results:
        if r["ok"]:
            print(f"  {r['label']:22s} res_pm={r['res_pm']:4d}: temp={r['temp_gb']:.2f} GB", flush=True)
        else:
            print(f"  {r['label']:22s} res_pm={r['res_pm']:4d}: FAILED", flush=True)


if __name__ == "__main__":
    main()
