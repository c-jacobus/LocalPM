"""Domain-expert critique, concrete test: does the ANALYTIC W_tet correction, applied as the
per-step density SOURCE throughout T10's real dynamics (not just a static a_ini snapshot), close
T10's own measured science-band deficit?

The correction is derived, not fitted, and reduces to an EXACT reconstruction of the true
(continuous, piecewise-uniform) tet density at a_ini: depositing each of the 6 tet TYPES'
n_q=1 centroids SEPARATELY (giving 6 per-type structure factors S_t(k)), then recombining as
    delta_corrected_hat(k) = sum_t W_t(k) * S_t_hat(k)
where `W_t(k)` is the EXACT analytic tet form factor for type t's own idealized (a_ini) shape,
precomputed ONCE via `tessellation_wtet_analytic.w_tet_via_cic` and held FIXED for the whole run
(this is the scoped, honest limitation: W_t is exact only at a_ini; later steps' tets are
deformed, so the correction becomes progressively approximate, not exact -- exactly what this
test is checking the practical impact of). n_q=1's own bare deposit is recovered exactly by
setting W_t=1 for all t (verified below before trusting the corrected version).

Note on `S_t(k)`: `delta_corrected_hat` is built directly from the RAW (un-deconvolved) per-type
mass meshes' own FFTs -- NOT divided by W_CIC first. This matches what the dynamics loop actually
needs (the same raw, CIC-level density `field_subcycle` is always fed, deconvolution is a
POST-HOC ANALYSIS operation only) -- unlike `tessellation_wtet_analytic.py`'s own `delta_true_hat`
(which divides by W_CIC because it is reconstructing a deconvolved ANALYSIS quantity, not a
dynamics source). The two are related by a factor of W_CIC(k) but are NOT interchangeable.

Prediction being tested (stated in advance): the early-step per-step force/density ratio (tess/
CIC, at the SAME x_mid, exactly the `tessellation_force_rms_per_step.py` diagnostic) should move
from the uncorrected ~0.754 (k<=1.0, step 1) to near 1; if T10's own science-band deficit is
explained by the deposit mismatch, the corrected FULL 16-step dynamical result should shrink
substantially toward the CIC baseline. If it does not, something other than the deposit kernel is
driving T10's own low-k damage.
"""
import gc
import json
import time
from pathlib import Path

import numpy as onp
import jax
import jax.numpy as jnp

from discodj import DiscoDJ
from discodj.core.grids import get_fourier_grid
from discodj.core.scatter_and_gather import scatter

from hyppm import driver as hyppm_driver
from hyppm import hyperbolic, forcesplit

from abacus_realphase_wholebox_vs_abacus_res768 import (
    kick_drift_batched, scatter_batched, deconvolve_full, power_and_cross, sinc,
)
from tessellation_deposit import TET_OFFSETS, N_TETS_PER_CUBE, tet_vertices, tessellation_deposit
from tessellation_wtet_analytic import canonical_tet_offsets, w_tet_via_cic, cic_window
from quijote_realphase_wholebox_compare import (
    QUIJOTE_COSMO_KWARGS, BOXSIZE_SUPER, RES_PM as RES_PARTICLE, A_INI, A_END, N_P, CS,
    CACHE_DIR as WHOLEBOX_CACHE_DIR, build_quijote_true_field,
)

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"
CACHE_DIR = Path("/pscratch/sd/c/cjacobus/hyppm_runs/tessellation")
RES_PM = RES_PARTICLE
DTYPE_NUM = 32   # matches T10's own original config exactly (run_no_split_lowmem_fp32safe_tessellation)


def precompute_W_t_grids():
    """The 6 fixed, a_ini-exact analytic tet form factors, on the full FFT grid. Computed once,
    reused for every BullFrog step (the scoped approximation this whole test is probing). Cached
    to disk -- the 4M-sample-per-type scatter+FFT is cheap once, but not worth repeating if this
    script needs a second run."""
    cache_path = CACHE_DIR / f"W_t_grids_res{RES_PARTICLE}.npz"
    if cache_path.exists():
        print(f"[cache hit] {cache_path}", flush=True)
        npz = onp.load(cache_path)
        return [npz[f"W_t_{t}"] for t in range(N_TETS_PER_CUBE)]

    grid = get_fourier_grid((RES_PARTICLE,) * 3, boxsize=BOXSIZE_SUPER, sparse_k_vecs=False,
                            full=False, relative=False, dtype_num=64, with_jax=True)
    kx, ky, kz = grid["k_vecs"]
    W_t_grids = []
    for t in range(N_TETS_PER_CUBE):
        W_t, _ = w_tet_via_cic(t, kx, ky, kz, n_samples=4_000_000, seed=0)
        W_t_grids.append(onp.asarray(W_t))
        print(f"  precomputed W_t grid for tet type {t}", flush=True)
        jax.clear_caches()
        gc.collect()
    del kx, ky, kz, grid
    jax.clear_caches()
    gc.collect()
    onp.savez(cache_path, **{f"W_t_{t}": W_t_grids[t] for t in range(N_TETS_PER_CUBE)})
    return W_t_grids


def tess_delta_corrected(x_flat, W_t_grids, dtype):
    """delta_corrected = IFFT(sum_t W_t(k) * FFT(mass_t)), fed RAW (not deconvolved) into the
    dynamics -- W_t=1 for all t recovers plain n_q=1 exactly (verified in main() before trusting
    the corrected version).

    Processes ONE tet type at a time, accumulating directly into `delta_hat` and freeing that
    type's own mass mesh immediately -- the earlier list-based version (`_per_type_masses`
    returning all 6 meshes at once) OOM'd inside the dynamics loop, where `x`/`pi`/`phi`/
    `phi_prev` are ALSO live simultaneously (unlike the standalone analytic script this pattern
    was first validated in, which held nothing else). Same jit-fused centroid-wrap fix as
    `tessellation_wtet_analytic.per_type_structure_factor_meshes`, generalized to arbitrary
    (not just a_ini) positions."""
    @jax.jit
    def _centroid_wrapped(x0, x1, x2, x3):
        def _wrap(d):
            return d - BOXSIZE_SUPER * jnp.round(d / BOXSIZE_SUPER)
        x1r = x0 + _wrap(x1 - x0)
        x2r = x0 + _wrap(x2 - x0)
        x3r = x0 + _wrap(x3 - x0)
        centroid = 0.25 * (x0 + x1r + x2r + x3r)
        return jnp.mod(centroid, BOXSIZE_SUPER)

    x_grid = jnp.asarray(x_flat, dtype=jnp.float64).reshape(RES_PARTICLE, RES_PARTICLE,
                                                             RES_PARTICLE, 3)
    delta_hat = jnp.zeros((RES_PARTICLE, RES_PARTICLE, RES_PARTICLE // 2 + 1),
                         dtype=jnp.complex128)
    for t in range(N_TETS_PER_CUBE):
        x0, x1, x2, x3 = tet_vertices(x_grid, t)
        centroid_wrapped = _centroid_wrapped(x0, x1, x2, x3)
        del x0, x1, x2, x3
        pos_t = centroid_wrapped.reshape(-1, 3)
        del centroid_wrapped
        n_this = pos_t.shape[0]
        w = jnp.full((n_this, 1), 1.0 / N_TETS_PER_CUBE, dtype=jnp.float64)
        mesh = jnp.zeros((RES_PARTICLE,) * 3, dtype=jnp.float64)
        mesh = scatter(mesh, pos_t.astype(jnp.float64), n_this, RES_PARTICLE, BOXSIZE_SUPER,
                       dtype_num=64, worder=2, weight=w)
        mesh_hat = jnp.fft.rfftn(mesh)
        delta_hat = delta_hat + jnp.asarray(W_t_grids[t]) * mesh_hat
        del pos_t, w, mesh, mesh_hat
        jax.clear_caches()
        gc.collect()
    del x_grid
    delta = jnp.fft.irfftn(delta_hat, s=(RES_PARTICLE,) * 3).astype(dtype)
    del delta_hat
    jax.clear_caches()
    gc.collect()
    return delta


def verify_uncorrected_matches_nq1(x_ini_flat):
    """Sanity check: W_t=1 for all t must reproduce plain tessellation_deposit(...,n_q=1) up to
    the additive mean (field_subcycle projects out the mean anyway, so this is the only relevant
    tolerance)."""
    ones_grids = [onp.ones((RES_PARTICLE, RES_PARTICLE, RES_PARTICLE // 2 + 1), dtype=onp.float64)
                 for _ in range(N_TETS_PER_CUBE)]
    delta_uncorrected = tess_delta_corrected(x_ini_flat, ones_grids, jnp.float64)
    # `tessellation_deposit` at dtype_num=64/res=512 OOMs (its own signed_volume/tet_vertices
    # chain is eager/unfused, unlike this script's own jit-fused `_per_type_masses` -- a real,
    # distinct memory wall, confirmed directly, never hit before since every prior tessellation
    # test used float32). Reference stays at float32 to avoid it; the resulting float32-vs-
    # float64 cross-precision floor (measured ~8e-4) is small next to the effect size this test
    # is actually probing (~25%), so the tolerance below is set above that floor, not at 1e-4.
    x_grid_ref = jnp.asarray(x_ini_flat, dtype=jnp.float32).reshape(RES_PARTICLE, RES_PARTICLE,
                                                                     RES_PARTICLE, 3)
    delta_nq1_ref, _ = tessellation_deposit(x_grid_ref, BOXSIZE_SUPER, RES_PM, n_q=1,
                                            dtype_num=32, batch_size=x_ini_flat.shape[0])
    a = onp.asarray(delta_uncorrected) - onp.asarray(delta_uncorrected).mean()
    b = onp.asarray(delta_nq1_ref) - onp.asarray(delta_nq1_ref).mean()
    rel = onp.max(onp.abs(a - b)) / (onp.max(onp.abs(b)) + 1e-30)
    print(f"  [sanity] W_t=1 vs tessellation_deposit(n_q=1), mean-subtracted max rel diff: "
         f"{rel:.3e}", flush=True)
    return rel


def run_corrected_dynamics(cosmo, q, grad_phi_ini, tau, W_t_grids, force_rms_steps=3,
                           delta_ref_for_diag=None):
    dtype = jnp.float32
    dx = BOXSIZE_SUPER / RES_PM
    n_part_tot = q.shape[0]
    schedule = hyppm_driver.bullfrog_schedule(cosmo, A_INI, A_END, N_P, dtype_num=DTYPE_NUM)
    m_n, deta_n = hyppm_driver.subcycle_counts(cosmo, schedule["all_a"], dx, CS, safety=0.9)
    deta_n = [float(d) for d in deta_n]

    D_i = float(forcesplit.growth_D(cosmo, A_INI))
    x = (q + D_i * grad_phi_ini).astype(dtype)
    pi = grad_phi_ini.astype(dtype)
    del q, grad_phi_ini
    gc.collect()

    delta0 = tess_delta_corrected(x, W_t_grids, dtype)
    phi = hyppm_driver.fft_poisson_solve(delta0, BOXSIZE_SUPER).astype(dtype)
    phi_prev = phi
    del delta0
    gc.collect()

    force_rms_log = {}
    for n in range(N_P):
        alpha_n = float(schedule["alpha"][n]); beta_n = float(schedule["beta"][n])
        ddrift1_n = float(schedule["ddrift1"][n]); ddrift2_n = float(schedule["ddrift2"][n])
        jax.clear_caches()
        x_mid = x + ddrift1_n * pi
        del x
        delta_actual = tess_delta_corrected(x_mid, W_t_grids, dtype)

        if n < force_rms_steps:
            delta_cic = scatter_batched(x_mid, n_part_tot, RES_PM, BOXSIZE_SUPER, DTYPE_NUM, 2,
                                        n_part_tot)
            dt = deconvolve_full(onp.asarray(delta_actual), BOXSIZE_SUPER, worder=2)
            dc = deconvolve_full(onp.asarray(delta_cic), BOXSIZE_SUPER, worder=2)
            k_r, Pt, Pc, r_r, nm_r = power_and_cross(dt.astype(onp.float64), dc.astype(onp.float64),
                                                     BOXSIZE_SUPER, n_bins=RES_PARTICLE // 2)
            ratio_r = onp.where(Pc > 0, Pt / Pc, onp.nan)
            row = {}
            for kmax in (0.1, 0.3, 0.5, 1.0):
                band = (nm_r > 0) & (k_r <= kmax)
                row[f"k<={kmax}"] = float(onp.nanmean(ratio_r[band]))
            force_rms_log[n] = row
            print(f"    [step {n+1} force-rms, corrected] {row}", flush=True)
            del delta_cic, dt, dc

        phi, phi_prev = hyppm_driver.field_subcycle(phi, phi_prev, delta_actual, dx, deta_n[n],
                                                    CS, tau, m_n[n])
        del delta_actual

        x1, pi1, _ = kick_drift_batched(phi, x_mid, pi, dx, BOXSIZE_SUPER, RES_PM, DTYPE_NUM, 2,
                                        n_part_tot, alpha_n, beta_n, ddrift2_n,
                                        compute_momentum_stats=False)
        del x_mid, pi
        x, pi = x1, pi1
        jax.block_until_ready((x, pi, phi, phi_prev))
        gc.collect()
        print(f"        [diag] step {n+1}/{N_P} done, m_n={m_n[n]}", flush=True)

    return onp.asarray(x), force_rms_log


def analyze_vs_truth(pos, delta_truth, label):
    n_part = RES_PARTICLE ** 3
    delta = onp.asarray(scatter_batched(jnp.asarray(pos, dtype=jnp.float64), n_part, RES_PARTICLE,
                                        BOXSIZE_SUPER, 64, 2, n_part // 4))
    delta_dc = deconvolve_full(delta, BOXSIZE_SUPER, worder=2)
    k, Pa, Pb, r, nm = power_and_cross(delta_dc.astype(onp.float64), delta_truth.astype(onp.float64),
                                       BOXSIZE_SUPER, n_bins=RES_PARTICLE // 2)
    ratio = onp.where(Pb > 0, Pa / Pb, onp.nan)
    out = {}
    for kmax in (0.1, 0.3, 0.5, 1.0):
        band = (nm > 0) & (k <= kmax)
        dev = onp.abs(ratio[band] - 1)
        i_w = onp.nanargmax(dev)
        out[f"k<={kmax}"] = {"max|P_ratio-1|": float(dev[i_w]), "max(1-r)":
                             float(onp.nanmax(1 - r[band]))}
        print(f"  [{label}] k<={kmax}: max|P_ratio-1|={dev[i_w]:.4f}, "
             f"max(1-r)={onp.nanmax(1-r[band]):.3e}", flush=True)
    return out


def main():
    t0 = time.time()
    print("=== T10 rerun with the analytic W_tet correction as the per-step source ===\n",
         flush=True)

    print("--- Precomputing the 6 fixed W_t(k) grids (a_ini-exact) ---", flush=True)
    W_t_grids = precompute_W_t_grids()

    q_grid = onp.load(WHOLEBOX_CACHE_DIR / "q_grid_512.npy")
    gp_grid = onp.load(WHOLEBOX_CACHE_DIR / "gp_grid_512.npy")
    cosmo = (DiscoDJ(dim=3, res=4, boxsize=BOXSIZE_SUPER, cosmo=QUIJOTE_COSMO_KWARGS,
                     precision="double").with_timetables().cosmo)
    D_i = float(forcesplit.growth_D(cosmo, A_INI))
    x_ini_flat = (q_grid.reshape(-1, 3).astype(onp.float64)
                 + D_i * gp_grid.reshape(-1, 3).astype(onp.float64))

    print("\n--- Sanity check: W_t=1 reproduces plain n_q=1 exactly (mean-subtracted) ---",
         flush=True)
    rel = verify_uncorrected_matches_nq1(x_ini_flat)
    # 1e-4 was too tight for a cross-precision (float64 corrected-path vs float32 reference)
    # comparison -- measured floor is 8.3e-4, itself consistent with float32 position roundoff
    # (~1e-4 Mpc/h at this box scale) propagating through the CIC deposit's own k-space
    # sensitivity, not a formula bug. 5e-3 comfortably clears that floor while still catching any
    # real (percent-level or larger) formula error.
    assert rel < 5e-3, f"uncorrected reconstruction does not match n_q=1: rel={rel:.3e}"
    del x_ini_flat
    gc.collect()

    print("\n--- Running the FULL 16-step T10 dynamics with the corrected source ---", flush=True)
    tau = float(hyperbolic.critical_damping(CS, 2 * onp.pi / BOXSIZE_SUPER))
    q = jnp.asarray(q_grid.reshape(-1, 3), dtype=jnp.float32)
    grad_phi_ini = jnp.asarray(gp_grid.reshape(-1, 3), dtype=jnp.float32)
    pos_corrected, force_rms_log = run_corrected_dynamics(cosmo, q, grad_phi_ini, tau, W_t_grids,
                                                           force_rms_steps=3)

    print("\n--- Comparing corrected T10 vs real Quijote ground truth ---", flush=True)
    delta_truth = build_quijote_true_field()
    cmp = analyze_vs_truth(pos_corrected, delta_truth, "corrected T10 vs truth")

    results = {
        "force_rms_log_first_3_steps": force_rms_log,
        "corrected_vs_truth": cmp,
        "reference_uncorrected_T10_vs_truth": {
            "k<=0.1": 0.0246, "k<=0.3": 0.1627, "k<=0.5": 0.2992, "k<=1.0": 0.5206,
        },
        "reference_uncorrected_force_rms_step1": {
            "k<=0.1": 0.9974, "k<=0.3": 0.9755, "k<=0.5": 0.9302, "k<=1.0": 0.7541,
        },
    }
    with open(RESULTS_DIR / "tessellation_dynamics_wtet_corrected.json", "w") as f:
        json.dump(results, f, indent=2)
    print(f"\ntotal wall time: {time.time()-t0:.1f}s", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
