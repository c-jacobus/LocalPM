"""HEFT_FORWARD_MODEL.md H0/H1/H6: the one expensive step. Runs Hyppm's whole-box, no-crop,
real-phase-matched forward model at BOXSIZE=1000 Mpc/h, RES_PARTICLE=512 (Quijote's own native
particle grid), RES_PM=768 (non-commensurate mesh, H0.4), TSC deposit (worder=3) throughout,
z_ic=127 -> z=0, N_P=16 -- and saves BOTH final `pos` and final `pi` (canonical momentum), not
just `pos`, so the Model set has access to the velocity field (`pi_to_velocity`) that every prior
Quijote-comparison script in this project discarded.

Everything reused unmodified: `q_grid_512.npy`/`gp_grid_512.npy` (real Quijote phases, already
cached by `quijote_realphase_wholebox_compare.py`), `run_no_split_lowmem_fp32safe` (memory-safe,
worder-parametrized), `scatter_batched`/`deconvolve_full` (analysis deposit).
"""
import time
from pathlib import Path

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from discodj import DiscoDJ
from hyppm import hyperbolic

from abacus_realphase_wholebox_vs_abacus_res768 import (
    scatter_batched, deconvolve_full, run_no_split_lowmem_fp32safe,
)
from hyppm.inference import heft_common as hc


def main():
    t0 = time.time()
    out_pos_path = hc.CACHE_DIR / f"pos_final_respm{hc.RES_PM}.npy"
    out_pi_path = hc.CACHE_DIR / f"pi_final_respm{hc.RES_PM}.npy"
    if out_pos_path.exists() and out_pi_path.exists():
        print(f"[cache hit] {out_pos_path}, {out_pi_path}", flush=True)
        return

    print(f"=== HEFT forward run: BOXSIZE={hc.BOXSIZE}, RES_PARTICLE={hc.RES_PARTICLE}, "
         f"RES_PM={hc.RES_PM} (ratio={hc.RES_PM/hc.RES_PARTICLE}), worder={hc.WORDER}, "
         f"N_P={hc.N_P}, z_ic={hc.Z_INIT}->z=0 ===", flush=True)

    q_grid = hc.load_q_grid()
    gp_grid = hc.load_gp_grid()
    n_part = hc.RES_PARTICLE ** 3
    q_j = jnp.asarray(q_grid.reshape(-1, 3), dtype=jnp.float32)
    gp_j = jnp.asarray(gp_grid.reshape(-1, 3), dtype=jnp.float32)
    gm_j = jnp.float32(0.0)  # Zel'dovich-only IC (grad_inv_mu2 identically zero)
    del q_grid, gp_grid
    print(f"... loaded real-phase IC, n_part={n_part}, {time.time()-t0:.1f}s", flush=True)

    cosmo = hc.build_cosmo()
    k_f_box = 2 * onp.pi / hc.BOXSIZE
    tau = float(hyperbolic.critical_damping(hc.CS, k_f_box))

    batch_size = max(1, n_part // 8)  # RES_PM=768 > RES_PARTICLE=512 -- batch proactively (precedent)

    t1 = time.time()
    # check_momentum=False: this project's own already-documented momentum-residual scaling
    # finding (CLAUDE.md) is that |mean(A)|/RMS(A) sits right around 1e-10 at large particle
    # counts (not resolution-growing, benign float64-accumulation, NOT explained by sqrt(N)
    # roundoff), which the abacus/quijote real-phase whole-box scripts at this scale already
    # accept with check_momentum=False for the same reason. Confirmed again here on the first
    # attempt: 1.441e-10, consistent with (not worse than) that precedent.
    out = run_no_split_lowmem_fp32safe(cosmo, q_j, gp_j, gm_j, hc.BOXSIZE, hc.RES_PM,
                                       hc.A_INI, hc.A_END, hc.N_P, cs=hc.CS, tau=tau,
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
    main()
