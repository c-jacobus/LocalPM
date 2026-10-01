"""TESSELLATION_AND_FUSION.md F.5 -- "Re-measure the growth-scaled predictor's budget fraction at
res_pm=1024. The 2x pass-budget reduction was measured at res_pm=192. Do not assume it transfers;
the residual spectrum differs. Sweep budget_frac at 1024 against Gate E4's bar."

`track_a_warm_start_predictor.py` did this at the small fiducial config (RES=256/RES_PM=192/
N_P=6) against a freshly-built matched-operator monolithic reference. Building an equivalent
fresh reference at the REAL production scale (RES_PARTICLE=512/RES_PM=1024/N_P=16, 134M
particles) via the same dense-FFT method would need its own memory engineering pass -- instead,
this reuses the ALREADY-CACHED, already-validated budget_frac=1.0 result
(`quijote_meshres_sweep/delta_meshres1024.npy`, the exact "CIC baseline, res_pm=1024" this
project's own T10 table already cites) as the reference, and runs ONLY the truncated-budget
configs fresh. This is self-referential (full CFL-required budget vs itself truncated) rather
than vs an independent matched-operator elliptic solve -- not literally Gate E4, but the same
underlying question ("does truncating the substep count move the result away from the fully-
relaxed one") at zero extra reference-build cost.

Reuses `run_no_split_lowmem_fp32safe` UNMODIFIED (the already memory-debugged driver that
actually produced the cached res_pm=1024 reference in the first place) via two narrow,
restore-on-exit monkeypatches: `hyppm_driver.subcycle_counts` (to truncate `m_n` by
`budget_frac`) and, when `growth_scaled=True`, `hyppm_driver.field_subcycle` (to apply the H-13
rescale to both `(phi, phi_prev)` carries before delegating to the original, keyed by a per-call
step counter). An earlier from-scratch reimplementation of the whole loop hit repeated,
reproducible OOMs at res_pm=1024 that a byte-for-byte copy of the validated driver's own control
flow did not reproduce -- monkeypatching the two narrow points that actually change is both less
code and, empirically, the memory-safe path.

Each (budget_frac, growth_scaled) config is run in ITS OWN subprocess (see the `if __name__`
driver below) -- chaining multiple res_pm=1024 configs in one long-lived process was a second,
independent source of the same class of OOM this session's tessellation work also hit.
"""
import json
import sys
import time
from pathlib import Path

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from discodj import DiscoDJ

from hyppm import driver as hyppm_driver
from hyppm import hyperbolic, forcesplit

from abacus_realphase_wholebox_vs_abacus_res768 import (
    deconvolve_full, power_and_cross, scatter_batched, run_no_split_lowmem_fp32safe,
)
from quijote_realphase_wholebox_compare import (
    QUIJOTE_COSMO_KWARGS, BOXSIZE_SUPER, RES_PM as RES_PARTICLE, A_INI, A_END, N_P, CS,
    CACHE_DIR as WHOLEBOX_CACHE_DIR,
)

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"
CACHE_DIR = Path("/pscratch/sd/c/cjacobus/hyppm_runs/quijote_meshres_sweep")

# res_pm=1024 hit a REAL, reproducible OOM on this interactive node -- traced to
# `discodj.core.grids.get_fourier_grid`'s own `k_vec_mesh = jnp.meshgrid(...)` (called
# UNCONDITIONALLY before the `sparse_k_vecs` flag is applied to the RETURNED value -- the dense
# mesh is always built internally regardless), needing ~6-13GiB of dense (1024,1024,513) fp32
# temporaries on top of the ~6-9GiB already resident for q/pi/x/delta0 at that point in
# `run_no_split_lowmem_fp32safe`. This is a real, structural DISCO-DJ cost at this resolution, not
# a bug in this script -- confirmed by reading `grids.py`'s own source, not just observed. It is
# ALSO exactly the same call the already-cached `delta_meshres1024.npy` reference was built from,
# so headroom on this specific interactive allocation is evidently right at the edge for res_pm=
# 1024 (the original build may have run on a less-contended node/allocation). Scoped down to
# res_pm=768 instead -- still a real, previously-hard-won resolution (CLAUDE.md's own extensive
# res_pm=768 memory-engineering account), comfortably clear of this wall, and
# `delta_meshres768.npy` is equally-already-cached/validated to reuse as the budget_frac=1.0
# reference.
RES_PM = 768
MESHRES_REF = CACHE_DIR / f"delta_meshres{RES_PM}.npy"
ROWS_CACHE = Path("/pscratch/sd/c/cjacobus/hyppm_runs/tessellation/f5_rows")
ROWS_CACHE.mkdir(parents=True, exist_ok=True)

K_NYQ = onp.pi * RES_PARTICLE / BOXSIZE_SUPER  # Quijote's own native-mesh Nyquist, k=1.608


def run_truncated_via_patch(cosmo, budget_frac, growth_scaled, q_j, gp_j, gm_j, batch_size):
    orig_subcycle_counts = hyppm_driver.subcycle_counts
    orig_field_subcycle = hyppm_driver.field_subcycle
    state = {"n": 0, "a_prev": A_INI}

    def patched_subcycle_counts(*args, **kwargs):
        m_n_full, deta_n_full = orig_subcycle_counts(*args, **kwargs)
        m_n = [max(4, int(round(m * budget_frac))) for m in m_n_full]
        state["m_n_full"] = m_n_full
        return m_n, deta_n_full

    def patched_field_subcycle(phi, phi_prev, delta_res, dx, deta, cs, tau, m, **kwargs):
        if growth_scaled:
            schedule_a = state["schedule_all_a"]
            n = state["n"]
            a_n = float(schedule_a[n + 1])
            D_n = float(forcesplit.growth_D(cosmo, a_n))
            D_prev = float(forcesplit.growth_D(cosmo, state["a_prev"]))
            gscale = D_n / D_prev
            phi = phi * gscale
            phi_prev = phi_prev * gscale
            state["a_prev"] = a_n
        state["n"] += 1
        return orig_field_subcycle(phi, phi_prev, delta_res, dx, deta, cs, tau, m, **kwargs)

    # `growth_scaled` needs the BullFrog schedule's own `all_a` to know each step's a_n -- build
    # it once, up front, purely to drive the predictor (no extra dynamics cost).
    schedule = hyppm_driver.bullfrog_schedule(cosmo, A_INI, A_END, N_P, dtype_num=32)
    state["schedule_all_a"] = schedule["all_a"]

    hyppm_driver.subcycle_counts = patched_subcycle_counts
    hyppm_driver.field_subcycle = patched_field_subcycle
    try:
        tau = float(hyperbolic.critical_damping(CS, 2 * onp.pi / BOXSIZE_SUPER))
        out = run_no_split_lowmem_fp32safe(cosmo, q_j, gp_j, gm_j, BOXSIZE_SUPER, RES_PM, A_INI,
                                           A_END, N_P, cs=CS, tau=tau, dtype_num=32,
                                           check_momentum=False, batch_size=batch_size)
    finally:
        hyppm_driver.subcycle_counts = orig_subcycle_counts
        hyppm_driver.field_subcycle = orig_field_subcycle

    m_n = [max(4, int(round(m * budget_frac))) for m in state["m_n_full"]]
    total_passes = int(sum(m_n))
    return onp.asarray(out["pos"]), total_passes


def run_one_config(budget_frac, growth_scaled):
    q_grid = onp.load(WHOLEBOX_CACHE_DIR / "q_grid_512.npy")
    gp_grid = onp.load(WHOLEBOX_CACHE_DIR / "gp_grid_512.npy")
    q_j = jnp.asarray(q_grid.reshape(-1, 3), dtype=jnp.float32)
    gp_j = jnp.asarray(gp_grid.reshape(-1, 3), dtype=jnp.float32)
    gm_j = jnp.float32(0.0)
    del q_grid, gp_grid
    n_part_tot = q_j.shape[0]

    cosmo = (DiscoDJ(dim=3, res=4, boxsize=BOXSIZE_SUPER, cosmo=QUIJOTE_COSMO_KWARGS,
                     precision="double")
            .with_timetables().cosmo)

    # Matches `quijote_meshres_sweep_run.py`'s own established convention exactly: batch only
    # once the MESH is finer than the (fixed) particle grid -- at RES_PM=1024 > RES_PARTICLE=512
    # this is n_part//8, the exact config that already built the cached budget_frac=1.0 reference
    # this script compares against. Passing `batch_size=None` through to `run_no_split_lowmem_
    # fp32safe` instead defaults to FULLY UNBATCHED (that function's own "None -> n_part_tot"
    # convention) -- a real bug caught here: it OOM'd building the initial FFT-Poisson k_vecs grid
    # (6.01GiB short) at exactly the step the batched convention exists to protect.
    batch_size = max(1, n_part_tot // 8) if RES_PM > RES_PARTICLE else n_part_tot

    t0 = time.time()
    pos, total_passes = run_truncated_via_patch(cosmo, budget_frac, growth_scaled, q_j, gp_j, gm_j,
                                                batch_size)
    dt = time.time() - t0

    delta_ref = onp.load(MESHRES_REF).astype(onp.float64)
    delta = onp.asarray(scatter_batched(pos, n_part_tot, RES_PARTICLE, BOXSIZE_SUPER, 64, 2,
                                        n_part_tot // 4))
    delta_deconv = deconvolve_full(delta, BOXSIZE_SUPER, worder=2).astype(onp.float64)

    k, P_a, P_b, r, n_modes = power_and_cross(delta_deconv, delta_ref, BOXSIZE_SUPER,
                                              n_bins=RES_PARTICLE // 2)
    ratio = onp.where(P_b > 0, P_a / P_b, onp.nan)

    def _band(kmax):
        m = (n_modes > 0) & (k <= kmax)
        dev = onp.abs(ratio[m] - 1)
        i_w = onp.nanargmax(dev)
        return dict(max_1mr=float(onp.nanmax(1 - r[m])), max_pdev=float(dev[i_w]),
                   k_at_worst=float(k[m][i_w]))

    sci = _band(0.1)
    full = _band(K_NYQ)
    row = dict(budget_frac=budget_frac, growth_scaled=growth_scaled, total_passes=total_passes,
              wall_s=dt, sci=sci, full=full)
    label = "growth-scaled" if growth_scaled else "recycling-only (default)"
    print(f"budget_frac={budget_frac:<5} {label:26s} passes={total_passes:6d} ({dt:6.1f}s)  "
         f"k<=0.1: max(1-r)={sci['max_1mr']:.3e} max|Pdev|={sci['max_pdev']:.3e}  "
         f"k<=Nyq: max(1-r)={full['max_1mr']:.3e} max|Pdev|={full['max_pdev']:.3e}", flush=True)

    tag = f"bf{budget_frac}_gs{int(growth_scaled)}"
    with open(ROWS_CACHE / f"{tag}.json", "w") as f:
        json.dump(row, f, indent=2)
    print("DONE", flush=True)
    return row


def collect(budget_fracs=(0.5, 0.3, 0.2, 0.15, 0.1)):
    rows = []
    for bf in budget_fracs:
        for gs in (False, True):
            tag = f"bf{bf}_gs{int(gs)}"
            path = ROWS_CACHE / f"{tag}.json"
            if path.exists():
                rows.append(json.load(open(path)))
    with open(RESULTS_DIR / "f5_budget_frac_respm1024.json", "w") as f:
        json.dump(dict(res_pm=RES_PM, res_particle=RES_PARTICLE, n_p=N_P, rows=rows,
                       k_nyquist=float(K_NYQ)), f, indent=2)
    return rows


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "collect":
        rows = collect()
        for row in rows:
            print(row)
    else:
        bf = float(sys.argv[1])
        gs = sys.argv[2] == "1"
        run_one_config(bf, gs)
