"""Rerun of the pmwd efficiency comparison (CLAUDE.md "twenty-eighth session"), per user critique:
that comparison's own "~213s for 8 chunks" number for our side was measured on the PRE-fusion
eager Python loop (per-op dispatch on ~3055+ calls) -- this session found that number is dominated
by dispatch overhead, not real compute (8.85x per-substep fusion speedup once warm+scanned). This
reruns BOTH sides fresh, same session/node, at a MATCHED config: N_SIDE=res_pm=res_particle=512,
BOXSIZE=1000 Mpc/h -- pmwd's own actual default config (`run_pmwd_1gpc.py`).

Honest asymmetries, stated up front, not glossed over:
- pmwd's own default mesh is 2x-oversampled (1024^3 force mesh for 512^3 particles); ours is
  MATCHED (512^3 force mesh for 512^3 particles, this project's own established cost/accuracy
  convention). Both numbers are reported; a mesh-matched pmwd run is a separate, not-yet-rerun
  ablation (CLAUDE.md already found the 2x-oversampled mesh carries its own real high-k excess
  power cost, independent of this timing question).
- pmwd's own N-body integrator uses 63 KDK steps; ours uses N_p=6 BullFrog steps (already an
  established, flagged difference in this project's own accuracy comparisons, not attempted to be
  matched here either -- this is a timing comparison at each method's own PRODUCTION step count).
- pmwd's own TOTAL includes Boltzmann/IC/save/diagnostics stages; ours reports dynamics-only AND a
  best-effort "total including IC" for a fairer comparison against pmwd's own inclusive framing.
"""
import time

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from discodj import DiscoDJ
from hyppm.ic.local_2lpt import fft_2lpt
from lpt_mesh_viability import DEFAULT_COSMO_KWARGS, Z_INIT_DEFAULT, build_delta_ini_fiducial
from hyppm import hyperbolic

from run_no_split_scan_coarseinit import run_no_split_scan_coarseinit

BOXSIZE = 1000.0
RES_PM = 512
RES_PARTICLE = 256  # mesh-only scaling -- a literal MATCHED res_pm=res_particle=512 (134M
                    # particles) genuinely does not fit on this 40GB card with any driver variant
                    # tried this session (confirmed: even run_no_split_scan_coarseinit, already
                    # proven at res_pm=768/16.7M particles, OOMs at res_pm=512/134M particles) --
                    # a real particle-count-driven memory wall, not a driver bug. This is a smaller
                    # particle count than pmwd's own 512^3=134M -- an honest asymmetry, stated here
                    # and in the writeup, not glossed over.
N_P = 6
CS = 1.0
K_SPLIT_HINT = 2 * onp.pi / BOXSIZE


def main():
    a_ini = 1.0 / (1.0 + Z_INIT_DEFAULT)
    tau = float(hyperbolic.critical_damping(CS, K_SPLIT_HINT))

    print(f"=== Our own stack, res_pm={RES_PM}, res_particle={RES_PARTICLE} (mesh-only), "
         f"boxsize={BOXSIZE}, N_p={N_P} ===", flush=True)

    t0 = time.time()
    dj_cosmo = DiscoDJ(dim=3, res=4, boxsize=BOXSIZE, cosmo=DEFAULT_COSMO_KWARGS, precision="double").with_timetables()
    delta_ini = build_delta_ini_fiducial(RES_PARTICLE, BOXSIZE, DEFAULT_COSMO_KWARGS, seed=0)
    t_ic_delta = time.time() - t0
    print(f"  delta_ini (IC white noise + linear P(k)): {t_ic_delta:.2f}s", flush=True)

    t0 = time.time()
    # aliased=True: at res=512, the dealiased 3/2-rule padding (ext_res~768) hits the same
    # cuFFT-autotuner "No valid config found" failure already documented for a MATCHED res=768
    # config elsewhere in this project -- not attempted to work around here, matches the
    # established try/except fallback pattern used throughout the Abacus comparison scripts.
    psi_1, psi_2_ex = fft_2lpt(delta_ini, BOXSIZE, aliased=True)
    jax.block_until_ready(psi_1)
    t_2lpt = time.time() - t0
    print(f"  2LPT (psi_1, psi_2_ex): {t_2lpt:.2f}s", flush=True)

    idx = onp.arange(RES_PARTICLE) * (BOXSIZE / RES_PARTICLE)
    qx, qy, qz = onp.meshgrid(idx, idx, idx, indexing="ij")
    q = jnp.asarray(onp.stack([qx, qy, qz], axis=-1).reshape(-1, 3))
    gpi = psi_1.reshape(-1, 3)
    ginv = psi_2_ex.reshape(-1, 3)

    print("\n  --- dynamics: cold then warm (repeated call) ---", flush=True)
    print("  (using run_no_split_scan_coarseinit -- single-group scan + coarse-init only; the "
         "fuller run_no_split_production_scan_v2 combo OOM'd at this scale even with its extra "
         "levers disabled, an open unresolved finding, see MOVING_MESH_RESULTS.md)", flush=True)
    dyn_times = []
    for call in ("cold", "warm"):
        t0 = time.time()
        out = run_no_split_scan_coarseinit(
            dj_cosmo.cosmo, q, gpi, ginv, BOXSIZE, RES_PM, a_ini, 1.0, N_P,
            cs=CS, tau=tau, coarse_factor=2)
        jax.block_until_ready(out["pos"])
        dt = time.time() - t0
        dyn_times.append(dt)
        print(f"    {call}: {dt:.2f}s", flush=True)

    print(f"\n  Summary: IC+2LPT setup = {t_ic_delta + t_2lpt:.2f}s (one-time per realization)",
         flush=True)
    print(f"  Dynamics: cold={dyn_times[0]:.2f}s, warm={dyn_times[1]:.2f}s", flush=True)
    print(f"  Total (setup + cold dynamics, one-shot use case) = "
         f"{t_ic_delta + t_2lpt + dyn_times[0]:.2f}s", flush=True)
    print(f"  Total (setup + warm dynamics, repeated-call use case, e.g. HMC) = "
         f"{t_ic_delta + t_2lpt + dyn_times[1]:.2f}s", flush=True)


if __name__ == "__main__":
    main()
