"""User's explicit question: "What is the current per-GPU best chunk-size/speed?" -- sweeps
`chunk_size` for `run_no_split_production` (the current recommended driver: jit + refit composite
correction) at a realistic production-scale config (RES=256/RES_PM=512/BOXSIZE=1000/N_p=6, the
same config `run_gpc_volume_v4.py` demonstrated), measuring warm (post-compile) wall time per
chunk_size. `chunk_size` only changes how `scatter`/`gather` internally batch their particle-loop
`jax.lax.scan` (DISCO-DJ's own `scatter_or_gather_core`: each chunk's kernel/neighbor-index
computation is O(chunk_size), and the mesh scatter-add/gather-read happens once per chunk) -- so
this is a genuine speed (not just memory) question: too large a chunk pays more peak-memory-bound
overhead per call; too small pays more `jax.lax.scan` iteration/kernel-launch overhead. A minimum
should exist in between.
"""
import time
import json
from pathlib import Path

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from discodj import DiscoDJ
from hyppm import forcesplit, hyperbolic

from run_no_split_production import run_no_split_production

RES = 256
BOXSIZE = 1000.0
RES_PM = 512
Z_INIT = 49.0
A_INI = 1.0 / (1.0 + Z_INIT)
A_END = 1.0
N_P = 6
SEED = 0
CS = 1.0
K_F = 2 * onp.pi / BOXSIZE
TAU = float(hyperbolic.critical_damping(CS, K_F))
COSMO_KWARGS = dict(Omega_c=0.259622, Omega_b=0.0488911, h=0.67742, n_s=0.96822, sigma8=0.8105)
RESULTS_DIR = Path(__file__).resolve().parent.parent / "results" / "p_suite"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def main():
    print(f"=== Building IC (RES={RES}, RES_PM={RES_PM}) ===")
    dj = DiscoDJ(dim=3, res=RES, boxsize=BOXSIZE, cosmo=COSMO_KWARGS, precision="double")
    dj = (dj.with_timetables().with_linear_ps(transfer_function="Eisenstein-Hu")
            .with_ics(white_noise_space="real", seed=SEED, convert_to_numpy=True)
            .with_lpt(n_order=2, exact_growth=True, convert_to_numpy=True))
    cosmo = dj.cosmo
    q_np = onp.asarray(dj.q, dtype=onp.float64).reshape(-1, 3)
    grad_phi_ini_mesh, grad_inv_mu2_mesh = forcesplit.extract_kernels(dj._lpt.psi)
    grad_phi_ini_np = onp.asarray(grad_phi_ini_mesh, dtype=onp.float64).reshape(-1, 3)
    grad_inv_mu2_np = onp.asarray(grad_inv_mu2_mesh, dtype=onp.float64).reshape(-1, 3)
    n_part_tot = q_np.shape[0]
    del dj
    print(f"    n_part_tot={n_part_tot}")

    q = jnp.asarray(q_np, dtype=jnp.float64)
    grad_phi_ini = jnp.asarray(grad_phi_ini_np, dtype=jnp.float64)
    grad_inv_mu2 = jnp.asarray(grad_inv_mu2_np, dtype=jnp.float64)

    # Divisors of n_part_tot (16777216 = 2^24) plus None (unchunked) -- sweep across a wide range
    fractions = [None, 1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024]
    rows = []
    for frac in fractions:
        chunk_size = None if frac is None else n_part_tot // frac
        label = "None (unchunked)" if frac is None else f"n/{frac} ({chunk_size})"
        print(f"\n=== chunk_size={label} ===")
        try:
            # cold call (compiles a fresh jitted loop for this chunk_size -- part of _build_jitted_loop's
            # own cache key)
            t0 = time.time()
            out = run_no_split_production(cosmo, q, grad_phi_ini, grad_inv_mu2, BOXSIZE, RES_PM,
                                          A_INI, A_END, N_P, cs=CS, tau=TAU, apply_correction=True,
                                          check_momentum=(frac in (None, 1)), chunk_size=chunk_size)
            jax.block_until_ready(out["pos"])
            t_cold = time.time() - t0

            # warm call (same static config -> lru_cache hit -> pure execution)
            t0 = time.time()
            out2 = run_no_split_production(cosmo, q, grad_phi_ini, grad_inv_mu2, BOXSIZE, RES_PM,
                                           A_INI, A_END, N_P, cs=CS, tau=TAU, apply_correction=True,
                                           check_momentum=False, chunk_size=chunk_size)
            jax.block_until_ready(out2["pos"])
            t_warm = time.time() - t0

            print(f"  cold={t_cold:.2f}s  warm={t_warm:.2f}s")
            rows.append({"chunk_size_label": label, "chunk_size": chunk_size, "t_cold": t_cold, "t_warm": t_warm,
                        "status": "ok"})
        except Exception as e:
            print(f"  FAILED: {type(e).__name__}: {e}")
            rows.append({"chunk_size_label": label, "chunk_size": chunk_size, "status": "error",
                        "error": f"{type(e).__name__}: {e}"})
        jax.clear_caches()

    with open(RESULTS_DIR / "chunk_size_sweep.json", "w") as f:
        json.dump({"res": RES, "res_pm": RES_PM, "n_part_tot": n_part_tot, "rows": rows}, f, indent=2)

    ok_rows = [r for r in rows if r["status"] == "ok"]
    if ok_rows:
        best = min(ok_rows, key=lambda r: r["t_warm"])
        print(f"\n=== Best (warm): chunk_size={best['chunk_size_label']}, t_warm={best['t_warm']:.2f}s ===")
    print("DONE")


if __name__ == "__main__":
    main()
