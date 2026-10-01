"""Task A (NEXT_STEPS_2LPT_AND_SAMPLER.md sec 1.5): standalone gates for the band-split local
2LPT construction (`local_2lpt_split.py`), JSON results to $HYPPM_OUT, k-resolved reporting.

G1 -- trace identity: sum_i D_ii(phi) - apply_laplacian(phi) == 0, on a random field, where D_ii
is the SAME per-axis second difference `local_2lpt_split.local_S2` actually uses. This is the
literal sec 1.4 gate (compares against the DISCRETE 7-point stencil already in production use,
NOT `local_2lpt.trace_identity_check`'s own internal-spectral-self-consistency check, which is a
narrower, different thing).

G2 -- single-box (no chunking yet) local-2LPT (`local_2lpt_split.local_2lpt`) vs
`local_2lpt.fft_2lpt` (the DISCO-DJ-matched reference, verified to 4.7e-16). Reports 1-r(k)/
P_ratio(k) for the full displacement, k-resolved, and decomposes the gap into its two known
contributors by ALSO reporting `fft_2lpt(aliased=True)` vs `fft_2lpt(aliased=False)` (pure
dealiasing effect, already measured at ~6.4% at k<0.1) alongside `local_2lpt` vs
`fft_2lpt(aliased=True)` (the ADDITIONAL effect of the discrete-lambda_disc Poisson solve + local
finite-difference S2/gradient, on top of the shared no-dealiasing choice).

G3 -- split completeness: phi1_long + phi1_short (`kernelsplit.screened_split_kernels`'s own
complementary Green's function, applied to the POISSON problem, sourced by delta_ini) versus
`local_2lpt_split.monolithic_poisson_disc` (the SAME discrete lambda_disc Green's function,
solved directly). Both channels via FFT at this stage (no chunking, no finite-substep
relaxation) -- mirrors test_b2_kernelsplit_completeness.py's own scope. Sweep mu_split and
confirm insensitivity.
"""
import json
import os
import time
from pathlib import Path

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from discodj import DiscoDJ
from discodj.core.grids import get_fourier_grid

from hyppm.operators import apply_laplacian

from hyppm.ic.local_2lpt import fft_2lpt
from local_2lpt_split import (band_split_poisson, monolithic_poisson_disc, local_S2, local_2lpt,
                             fit_phi2_gain)

OUT_DIR = Path(os.environ.get("HYPPM_OUT", "."))

RES = 256
BOXSIZE = 500.0  # dx=1.953125, this project's own fine-mesh convention (matches the round-10
                # dealiasing check, for direct, apples-to-apples comparability)
COSMO_KWARGS = dict(Omega_c=0.259622, Omega_b=0.0488911, h=0.67742, n_s=0.96822, sigma8=0.8105)
DX = BOXSIZE / RES
MU_SPLIT_DEFAULT = 0.1  # screening wavenumber, 1/(Mpc/h) -- order of the science-band edge k<0.1;
                       # G3 sweeps around this to confirm the split's own completeness doesn't
                       # depend on the choice (as it must not, by construction)


def _build_delta_ini(res=RES, boxsize=BOXSIZE, seed=0):
    dj = (DiscoDJ(dim=3, res=res, boxsize=boxsize, cosmo=COSMO_KWARGS, precision="double")
          .with_timetables().with_linear_ps(transfer_function="Eisenstein-Hu")
          .with_ics(white_noise_space="real", seed=seed, convert_to_numpy=False))
    k_vecs = get_fourier_grid((res,) * 3, boxsize=boxsize, sparse_k_vecs=True, full=False,
                             relative=False, dtype_num=64, with_jax=True)["k_vecs"]
    ksq = sum(k ** 2 for k in k_vecs)
    fdelta = -ksq * dj._ics["fphi"]
    return jnp.fft.irfftn(fdelta, s=(res, res, res))


def _aggregate_ratio(P_a, P_b, cross, mask):
    """Shell-averaged (aggregate-then-ratio, NOT per-mode-then-max -- the few-mode/high-variance
    trap this project's own methodology repeatedly warns against, see
    local_2lpt_dealiasing_check.py's own docstring for the concrete numbers that trap produced
    before being caught)."""
    Pa = P_a[mask].mean()
    Pb = P_b[mask].mean()
    C = cross[mask].mean().real
    r = C / onp.sqrt(Pa * Pb) if Pa > 0 and Pb > 0 else onp.nan
    p_ratio_m1 = Pa / Pb - 1.0 if Pb > 0 else onp.nan
    return float(1 - r), float(p_ratio_m1)


def run_g1(res=64, seed=1234):
    """Free, exact gate (sec 1.4): sum_i D_ii(phi) == apply_laplacian(phi) identically, by
    construction (D_ii IS apply_laplacian's own per-axis term, just summed outside instead of
    inside the loop) -- expect ~0.0, not just <1e-14; this gate exists to catch a FUTURE edit
    that breaks the identity, not because the current code is in doubt about it."""
    key = jax.random.PRNGKey(seed)
    phi = jax.random.normal(key, (res, res, res), dtype=jnp.float64)
    dx = 1.0

    def d_ii(axis):
        return (jnp.roll(phi, -1, axis=axis) + jnp.roll(phi, 1, axis=axis) - 2.0 * phi) / dx ** 2

    trace_dd = sum(d_ii(ax) for ax in range(3))
    lap = apply_laplacian(phi, dx)
    max_abs_diff = float(jnp.max(jnp.abs(trace_dd - lap)))
    rms = float(jnp.sqrt(jnp.mean(lap ** 2)))
    max_rel_diff = max_abs_diff / (rms + 1e-300)
    passed = max_rel_diff < 1e-14

    result = {"gate": "G1 (trace identity)", "res": res, "max_abs_diff": max_abs_diff,
             "rms_laplacian": rms, "max_rel_diff": max_rel_diff, "tolerance": 1e-14,
             "pass": bool(passed)}
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(OUT_DIR / "gate_g1_trace_identity.json", "w") as f:
        json.dump(result, f, indent=2)
    print(f"G1: max_rel_diff={max_rel_diff:.3e}  pass={passed}", flush=True)
    assert passed, f"G1 FAILED: max_rel_diff={max_rel_diff} >= 1e-14"
    return result


def run_g2(res=RES, boxsize=BOXSIZE, mu_split=MU_SPLIT_DEFAULT):
    t0 = time.time()
    delta_ini = _build_delta_ini(res, boxsize)
    print(f"IC built, {time.time() - t0:.1f}s", flush=True)

    _, psi2_dealiased = fft_2lpt(delta_ini, boxsize, aliased=False)
    _, psi2_aliased = fft_2lpt(delta_ini, boxsize, aliased=True)
    _, psi2_local = local_2lpt(delta_ini, boxsize, mu_split)
    print(f"all three psi_2_ex variants computed, {time.time() - t0:.1f}s", flush=True)

    k_vecs = get_fourier_grid((res,) * 3, boxsize=boxsize, sparse_k_vecs=True, full=False,
                             relative=False, dtype_num=64, with_jax=True)["k_vecs"]
    kmag_full = onp.sqrt(sum(onp.asarray(k) ** 2 for k in onp.broadcast_arrays(*k_vecs)))
    k_nyq = onp.pi * res / boxsize
    k_gate = k_nyq / 2.0

    mag_dealiased = onp.asarray(jnp.linalg.norm(psi2_dealiased, axis=-1))
    mag_aliased = onp.asarray(jnp.linalg.norm(psi2_aliased, axis=-1))
    mag_local = onp.asarray(jnp.linalg.norm(psi2_local, axis=-1))

    f_dealiased = onp.fft.rfftn(mag_dealiased)
    f_aliased = onp.fft.rfftn(mag_aliased)
    f_local = onp.fft.rfftn(mag_local)

    P_dealiased = onp.abs(f_dealiased) ** 2
    P_aliased = onp.abs(f_aliased) ** 2
    P_local = onp.abs(f_local) ** 2
    cross_al_de = f_aliased * onp.conj(f_dealiased)     # pure dealiasing effect (already known)
    cross_lo_de = f_local * onp.conj(f_dealiased)       # local-2LPT vs true DISCO-DJ reference
    cross_lo_al = f_local * onp.conj(f_aliased)         # local-2LPT vs aliased-spectral (isolates
                                                        # the discrete-symbol + local-FD piece)

    def band(mask, label):
        r1, p1 = _aggregate_ratio(P_aliased, P_dealiased, cross_al_de, mask)
        r2, p2 = _aggregate_ratio(P_local, P_dealiased, cross_lo_de, mask)
        r3, p3 = _aggregate_ratio(P_local, P_aliased, cross_lo_al, mask)
        print(f"{label}: aliased-vs-dealiased      1-r={r1:.4e}  P_ratio-1={p1:.4e}", flush=True)
        print(f"{label}: local-vs-dealiased(TOTAL)  1-r={r2:.4e}  P_ratio-1={p2:.4e}", flush=True)
        print(f"{label}: local-vs-aliased(EXTRA)     1-r={r3:.4e}  P_ratio-1={p3:.4e}", flush=True)
        return dict(aliased_vs_dealiased=dict(one_minus_r=r1, p_ratio_m1=p1),
                   local_vs_dealiased_total=dict(one_minus_r=r2, p_ratio_m1=p2),
                   local_vs_aliased_extra=dict(one_minus_r=r3, p_ratio_m1=p3))

    mask_science = (kmag_full > 0) & (kmag_full < 0.1)
    mask_gate = (kmag_full > 0) & (kmag_full <= k_gate)

    n_bins = 14
    edges = onp.linspace(1e-6, k_nyq, n_bins + 1)
    centers = 0.5 * (edges[:-1] + edges[1:])
    print(f"\n{'k':>8s} {'1-r(al/de)':>12s} {'Pr-1(al/de)':>12s} "
         f"{'1-r(lo/de)':>12s} {'Pr-1(lo/de)':>12s} {'gate':>8s}", flush=True)
    for b in range(n_bins):
        m = (kmag_full >= edges[b]) & (kmag_full < edges[b + 1])
        if m.sum() == 0:
            continue
        r1, p1 = _aggregate_ratio(P_aliased, P_dealiased, cross_al_de, m)
        r2, p2 = _aggregate_ratio(P_local, P_dealiased, cross_lo_de, m)
        gate = "k<0.1" if centers[b] < 0.1 else ("<k_Nyq/2" if centers[b] <= k_gate else "")
        print(f"{centers[b]:8.4f} {r1:12.4e} {p1:12.4e} {r2:12.4e} {p2:12.4e} {gate:>8s}",
             flush=True)

    print(f"\nk<0.1 (science band):", flush=True)
    band_science = band(mask_science, "  k<0.1")
    print(f"\nk<=k_Nyq/2:", flush=True)
    band_full = band(mask_gate, "  k<=k_Nyq/2")

    pass_science = band_science["local_vs_dealiased_total"]["one_minus_r"] < 1e-4

    result = {"gate": "G2 (local-2LPT vs DISCO-DJ spectral)", "res": res, "boxsize": boxsize,
             "mu_split": mu_split, "k_nyq": float(k_nyq), "k_gate": float(k_gate),
             "science_band_k_lt_0.1": band_science, "gate_band_k_le_knyq2": band_full,
             "pass_1mr_lt_1e4_at_k_lt_0.1": bool(pass_science),
             "wall_time_s": time.time() - t0}
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(OUT_DIR / "gate_g2_local_2lpt_vs_spectral.json", "w") as f:
        json.dump(result, f, indent=2)
    print(f"\nG2 pass (1-r<1e-4 at k<0.1, local vs dealiased total): {pass_science}", flush=True)
    print(f"total wall time: {time.time() - t0:.1f}s", flush=True)
    return result


def run_g3(res=RES, boxsize=BOXSIZE, mu_splits=(0.02, 0.05, 0.1, 0.2, 0.5)):
    t0 = time.time()
    delta_ini = _build_delta_ini(res, boxsize)
    dx = boxsize / res
    phi1_mono = monolithic_poisson_disc(delta_ini, boxsize, dx)
    rms_mono = float(jnp.sqrt(jnp.mean(phi1_mono ** 2)))

    sweep = []
    for mu in mu_splits:
        phi1_long, phi1_short = band_split_poisson(delta_ini, boxsize, dx, mu)
        phi1_sum = phi1_long + phi1_short
        max_abs = float(jnp.max(jnp.abs(phi1_sum - phi1_mono)))
        max_rel = max_abs / (rms_mono + 1e-300)
        sweep.append({"mu_split": mu, "max_abs_diff": max_abs, "max_rel_diff": max_rel})
        print(f"mu_split={mu:.3f}: max_rel_diff={max_rel:.3e}", flush=True)

    max_rel_overall = max(s["max_rel_diff"] for s in sweep)
    passed = max_rel_overall < 1e-12

    result = {"gate": "G3 (split completeness, phi1)", "res": res, "boxsize": boxsize,
             "rms_phi1_monolithic": rms_mono, "sweep": sweep,
             "max_rel_diff_overall": max_rel_overall, "tolerance": 1e-12, "pass": bool(passed),
             "wall_time_s": time.time() - t0}
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(OUT_DIR / "gate_g3_split_completeness.json", "w") as f:
        json.dump(result, f, indent=2)
    print(f"G3 pass: {passed}  (max_rel_diff_overall={max_rel_overall:.3e})", flush=True)
    return result


def run_g2_direction_binned(res=RES, boxsize=BOXSIZE, mu_split=MU_SPLIT_DEFAULT):
    """Per the user's critique: a deterministic transfer function T(k) applied identically to two
    fields cancels exactly in the correlation coefficient r -- so a nonzero, k-dependent 1-r must
    come from something ANISOTROPIC (a direction-dependent gain, shell-averaged into apparent
    decorrelation even with zero stochastic error) or something genuinely stochastic/convention-
    mismatched (e.g. a k=0/mean-handling discrepancy, which would show as a coherent LOW-k offset
    breaking an otherwise-smooth trend, not a smooth k^2-like growth).

    Classifies every mode by direction (axis / face-diagonal / body-diagonal) via
    cos_theta_axis = max_i(|k_i|) / |k| -- 1.0 for a pure axis mode, 1/sqrt(2)=0.707 for a pure
    face diagonal, 1/sqrt(3)=0.577 for a pure body diagonal -- and reports 1-r/P_ratio for
    local-vs-dealiased WITHIN each class, at fixed k-range (k<0.1 and k<=k_Nyq/2), plus a
    finer-grained low-k table to check for a coherent low-k offset (candidate 2) as distinct from
    a smooth trend (candidate 1 / transfer function).
    """
    t0 = time.time()
    delta_ini = _build_delta_ini(res, boxsize)
    _, psi2_dealiased = fft_2lpt(delta_ini, boxsize, aliased=False)
    _, psi2_aliased = fft_2lpt(delta_ini, boxsize, aliased=True)
    _, psi2_local = local_2lpt(delta_ini, boxsize, mu_split)
    print(f"fields ready, {time.time() - t0:.1f}s", flush=True)

    k_vecs = get_fourier_grid((res,) * 3, boxsize=boxsize, sparse_k_vecs=True, full=False,
                             relative=False, dtype_num=64, with_jax=True)["k_vecs"]
    kx, ky, kz = (onp.asarray(k) for k in onp.broadcast_arrays(*k_vecs))
    kmag_full = onp.sqrt(kx ** 2 + ky ** 2 + kz ** 2)
    k_nyq = onp.pi * res / boxsize
    k_gate = k_nyq / 2.0
    with onp.errstate(divide="ignore", invalid="ignore"):
        cos_axis = onp.where(kmag_full > 0,
                             onp.maximum(onp.abs(kx), onp.maximum(onp.abs(ky), onp.abs(kz)))
                             / onp.where(kmag_full > 0, kmag_full, 1.0), 0.0)

    mag_dealiased = onp.asarray(jnp.linalg.norm(psi2_dealiased, axis=-1))
    mag_aliased = onp.asarray(jnp.linalg.norm(psi2_aliased, axis=-1))
    mag_local = onp.asarray(jnp.linalg.norm(psi2_local, axis=-1))
    f_dealiased = onp.fft.rfftn(mag_dealiased)
    f_aliased = onp.fft.rfftn(mag_aliased)
    f_local = onp.fft.rfftn(mag_local)
    P_dealiased = onp.abs(f_dealiased) ** 2
    P_local = onp.abs(f_local) ** 2
    cross_lo_de = f_local * onp.conj(f_dealiased)

    direction_classes = [("axis (cos>0.85)", cos_axis > 0.85),
                        ("face-diag (0.65<cos<=0.85)", (cos_axis > 0.65) & (cos_axis <= 0.85)),
                        ("body-diag (cos<=0.65)", cos_axis <= 0.65)]

    result = {"gate": "G2 direction-binned diagnostic", "res": res, "boxsize": boxsize,
             "mu_split": mu_split, "bands": {}}

    for band_label, mask_k in [("k<0.1", (kmag_full > 0) & (kmag_full < 0.1)),
                               ("k<=k_Nyq/2", (kmag_full > 0) & (kmag_full <= k_gate))]:
        print(f"\n{band_label}, split by direction (local-2LPT vs dealiased):", flush=True)
        band_result = {}
        for name, mask_dir in direction_classes:
            mask = mask_k & mask_dir
            n = int(mask.sum())
            if n == 0:
                print(f"  {name:>28s}: (no modes)", flush=True)
                continue
            r, p = _aggregate_ratio(P_local, P_dealiased, cross_lo_de, mask)
            print(f"  {name:>28s}: n_modes={n:6d}  1-r={r:.4e}  P_ratio-1={p:.4e}", flush=True)
            band_result[name] = dict(n_modes=n, one_minus_r=r, p_ratio_m1=p)
        r_all, p_all = _aggregate_ratio(P_local, P_dealiased, cross_lo_de, mask_k)
        print(f"  {'ALL (mixed directions)':>28s}: n_modes={int(mask_k.sum()):6d}  "
             f"1-r={r_all:.4e}  P_ratio-1={p_all:.4e}", flush=True)
        band_result["all_mixed"] = dict(n_modes=int(mask_k.sum()), one_minus_r=r_all,
                                        p_ratio_m1=p_all)
        result["bands"][band_label] = band_result

    # finer low-k table: a coherent low-k OFFSET (candidate 2, k=0/mean convention) would break
    # the smooth trend right at the lowest few bins; a smooth transfer function (candidate 1)
    # would not.
    k_F = 2.0 * onp.pi / boxsize
    fine_edges = onp.array([0.0, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 10.0, 14.0, 20.0]) * k_F
    print(f"\nfine low-k table (k_F={k_F:.5f}), local-vs-dealiased, mixed directions:", flush=True)
    fine_rows = []
    for b in range(len(fine_edges) - 1):
        m = (kmag_full > fine_edges[b]) & (kmag_full <= fine_edges[b + 1])
        n = int(m.sum())
        if n == 0:
            continue
        r, p = _aggregate_ratio(P_local, P_dealiased, cross_lo_de, m)
        k_mean = float(kmag_full[m].mean())
        print(f"  k in ({fine_edges[b]:.4f},{fine_edges[b + 1]:.4f}] (k/k_F~{k_mean / k_F:4.1f})"
             f"  n={n:6d}  1-r={r:.4e}  P_ratio-1={p:.4e}", flush=True)
        fine_rows.append(dict(k_lo=float(fine_edges[b]), k_hi=float(fine_edges[b + 1]),
                              k_mean=k_mean, n_modes=n, one_minus_r=r, p_ratio_m1=p))
    result["fine_low_k_table"] = fine_rows

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(OUT_DIR / "gate_g2_direction_binned.json", "w") as f:
        json.dump(result, f, indent=2)
    print(f"\ntotal wall time: {time.time() - t0:.1f}s", flush=True)
    return result


def run_g2_shell_direction_binned(res=RES, boxsize=BOXSIZE, mu_split=MU_SPLIT_DEFAULT,
                                  k_lo=0.09, k_hi=0.11, n_dir_bins=8):
    """A properly CONTROLLED version of the anisotropy test: fix a single NARROW k-shell (so the
    smooth k-dependent transfer function is nearly constant across it), then bin ONLY by direction
    within that shell. If the shell's own mixed-direction 1-r is dominated by direction-dependent
    gain variation (the Cauchy-Schwarz shell-averaging mechanism: a real, POSITIVE, per-mode gain
    that varies across modes averaged together produces r_shell<1 even with zero stochastic error
    -- verified algebraically: two modes with equal dealiased amplitude but gains 0.9/1.1 give
    r_shell=0.995, not 1, from averaging alone), then EACH fine direction bin's own 1-r should be
    much smaller than the shell's mixed-direction value. The broader 3-class test in
    `run_g2_direction_binned` did not cleanly test this: it averaged over the FULL k<0.1 range
    (mixing the smooth k-growth in with any direction effect), not a fixed shell.
    """
    t0 = time.time()
    delta_ini = _build_delta_ini(res, boxsize)
    _, psi2_dealiased = fft_2lpt(delta_ini, boxsize, aliased=False)
    _, psi2_aliased = fft_2lpt(delta_ini, boxsize, aliased=True)
    _, psi2_local = local_2lpt(delta_ini, boxsize, mu_split)
    print(f"fields ready, {time.time() - t0:.1f}s", flush=True)

    k_vecs = get_fourier_grid((res,) * 3, boxsize=boxsize, sparse_k_vecs=True, full=False,
                             relative=False, dtype_num=64, with_jax=True)["k_vecs"]
    kx, ky, kz = (onp.asarray(k) for k in onp.broadcast_arrays(*k_vecs))
    kmag_full = onp.sqrt(kx ** 2 + ky ** 2 + kz ** 2)
    with onp.errstate(divide="ignore", invalid="ignore"):
        cos_axis = onp.where(kmag_full > 0,
                             onp.maximum(onp.abs(kx), onp.maximum(onp.abs(ky), onp.abs(kz)))
                             / onp.where(kmag_full > 0, kmag_full, 1.0), 0.0)

    mag_dealiased = onp.asarray(jnp.linalg.norm(psi2_dealiased, axis=-1))
    mag_aliased = onp.asarray(jnp.linalg.norm(psi2_aliased, axis=-1))
    mag_local = onp.asarray(jnp.linalg.norm(psi2_local, axis=-1))
    f_dealiased = onp.fft.rfftn(mag_dealiased)
    f_aliased = onp.fft.rfftn(mag_aliased)
    f_local = onp.fft.rfftn(mag_local)
    P_dealiased = onp.abs(f_dealiased) ** 2
    P_aliased = onp.abs(f_aliased) ** 2
    P_local = onp.abs(f_local) ** 2
    comparisons = {
        "aliased_vs_dealiased": (P_aliased, P_dealiased, f_aliased * onp.conj(f_dealiased)),
        "local_vs_dealiased_TOTAL": (P_local, P_dealiased, f_local * onp.conj(f_dealiased)),
        "local_vs_aliased_EXTRA": (P_local, P_aliased, f_local * onp.conj(f_aliased)),
    }

    shell = (kmag_full >= k_lo) & (kmag_full < k_hi)
    n_shell = int(shell.sum())
    print(f"\nshell k in [{k_lo},{k_hi}), n_modes={n_shell}", flush=True)

    cos_lo, cos_hi = 1.0 / onp.sqrt(3.0), 1.0
    edges = onp.linspace(cos_lo, cos_hi, n_dir_bins + 1)

    result = {"gate": "G2 shell direction-binned (controlled)", "res": res, "boxsize": boxsize,
             "k_lo": k_lo, "k_hi": k_hi, "n_shell": n_shell, "comparisons": {}}

    for label, (Pa, Pb, cross) in comparisons.items():
        r_shell, p_shell = _aggregate_ratio(Pa, Pb, cross, shell)
        print(f"\n  [{label}] MIXED-direction 1-r={r_shell:.4e}  P_ratio-1={p_shell:.4e}",
             flush=True)
        rows = []
        for b in range(n_dir_bins):
            hi_pad = 1e-9 if b == n_dir_bins - 1 else 0
            m = shell & (cos_axis >= edges[b]) & (cos_axis < edges[b + 1] + hi_pad)
            n = int(m.sum())
            if n == 0:
                continue
            r, p = _aggregate_ratio(Pa, Pb, cross, m)
            print(f"    cos in [{edges[b]:.3f},{edges[b + 1]:.3f}) n={n:6d}  "
                 f"1-r={r:.4e}  P_ratio-1={p:.4e}", flush=True)
            rows.append(dict(cos_lo=float(edges[b]), cos_hi=float(edges[b + 1]), n_modes=n,
                             one_minus_r=r, p_ratio_m1=p))
        max_bin_1mr = max((row["one_minus_r"] for row in rows), default=float("nan"))
        print(f"  [{label}] mixed 1-r={r_shell:.4e} vs max per-bin 1-r={max_bin_1mr:.4e} "
             f"(ratio {max_bin_1mr / r_shell:.3f})", flush=True)
        result["comparisons"][label] = dict(mixed_direction=dict(one_minus_r=r_shell,
                                                                  p_ratio_m1=p_shell),
                                            direction_bins=rows, max_bin_one_minus_r=max_bin_1mr)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(OUT_DIR / "gate_g2_shell_direction_binned.json", "w") as f:
        json.dump(result, f, indent=2)
    print(f"\ntotal wall time: {time.time() - t0:.1f}s", flush=True)
    return result


def run_g2_s2_correction_check(res=RES, boxsize=BOXSIZE, mu_split=MU_SPLIT_DEFAULT):
    """Direct empirical test of the user's proposed one-line correction (`phi1_tilde = phi1 -
    (dx^2/12)*delta_ini` before computing S2) against the algebraic prediction that a smooth,
    deterministic, real per-mode gain can shrink `P_ratio` but is UNABLE to shrink `1-r` (proven:
    for real fields, r is invariant under a real, k-diagonal rescaling of one field -- it can only
    change the amplitude ratio, never the phase/correlation). Runs local-vs-dealiased both with
    and without the correction, at the same k<0.1 / k<=k_Nyq/2 bands `run_g2` already reports, for
    a direct, honest before/after comparison."""
    t0 = time.time()
    delta_ini = _build_delta_ini(res, boxsize)
    _, psi2_dealiased = fft_2lpt(delta_ini, boxsize, aliased=False)
    _, psi2_uncorrected = local_2lpt(delta_ini, boxsize, mu_split, s2_correction=False)
    _, psi2_corrected = local_2lpt(delta_ini, boxsize, mu_split, s2_correction=True)
    print(f"fields ready, {time.time() - t0:.1f}s", flush=True)

    k_vecs = get_fourier_grid((res,) * 3, boxsize=boxsize, sparse_k_vecs=True, full=False,
                             relative=False, dtype_num=64, with_jax=True)["k_vecs"]
    kmag_full = onp.sqrt(sum(onp.asarray(k) ** 2 for k in onp.broadcast_arrays(*k_vecs)))
    k_nyq = onp.pi * res / boxsize
    k_gate = k_nyq / 2.0

    mag_dealiased = onp.asarray(jnp.linalg.norm(psi2_dealiased, axis=-1))
    mag_uncorrected = onp.asarray(jnp.linalg.norm(psi2_uncorrected, axis=-1))
    mag_corrected = onp.asarray(jnp.linalg.norm(psi2_corrected, axis=-1))
    f_dealiased = onp.fft.rfftn(mag_dealiased)
    f_uncorrected = onp.fft.rfftn(mag_uncorrected)
    f_corrected = onp.fft.rfftn(mag_corrected)
    P_dealiased = onp.abs(f_dealiased) ** 2
    P_uncorrected = onp.abs(f_uncorrected) ** 2
    P_corrected = onp.abs(f_corrected) ** 2
    cross_unc = f_uncorrected * onp.conj(f_dealiased)
    cross_cor = f_corrected * onp.conj(f_dealiased)

    n_bins = 14
    edges = onp.linspace(1e-6, k_nyq, n_bins + 1)
    centers = 0.5 * (edges[:-1] + edges[1:])
    print(f"\n{'k':>8s} {'1-r(unc)':>11s} {'Pr-1(unc)':>11s} {'1-r(cor)':>11s} "
         f"{'Pr-1(cor)':>11s} {'gate':>8s}", flush=True)
    for b in range(n_bins):
        m = (kmag_full >= edges[b]) & (kmag_full < edges[b + 1])
        if m.sum() == 0:
            continue
        r_u, p_u = _aggregate_ratio(P_uncorrected, P_dealiased, cross_unc, m)
        r_c, p_c = _aggregate_ratio(P_corrected, P_dealiased, cross_cor, m)
        gate = "k<0.1" if centers[b] < 0.1 else ("<k_Nyq/2" if centers[b] <= k_gate else "")
        print(f"{centers[b]:8.4f} {r_u:11.4e} {p_u:11.4e} {r_c:11.4e} {p_c:11.4e} {gate:>8s}",
             flush=True)

    result = {"gate": "G2 S2-correction check", "res": res, "boxsize": boxsize,
             "mu_split": mu_split, "bands": {}}
    for label, mask in [("k<0.1", (kmag_full > 0) & (kmag_full < 0.1)),
                       ("k<=k_Nyq/2", (kmag_full > 0) & (kmag_full <= k_gate))]:
        r_u, p_u = _aggregate_ratio(P_uncorrected, P_dealiased, cross_unc, mask)
        r_c, p_c = _aggregate_ratio(P_corrected, P_dealiased, cross_cor, mask)
        print(f"\n{label}: UNCORRECTED  1-r={r_u:.4e}  P_ratio-1={p_u:.4e}", flush=True)
        print(f"{label}: CORRECTED    1-r={r_c:.4e}  P_ratio-1={p_c:.4e}", flush=True)
        result["bands"][label] = dict(uncorrected=dict(one_minus_r=r_u, p_ratio_m1=p_u),
                                      corrected=dict(one_minus_r=r_c, p_ratio_m1=p_c))

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(OUT_DIR / "gate_g2_s2_correction_check.json", "w") as f:
        json.dump(result, f, indent=2)
    print(f"\ntotal wall time: {time.time() - t0:.1f}s", flush=True)
    return result


def run_g2_phi2_gain_check(res=RES, boxsize=BOXSIZE, mu_split=MU_SPLIT_DEFAULT):
    """Correct, OUTPUT-side version of the composite-ratio correction (see `local_2lpt.
    local_2lpt`'s own `phi2_gain` docstring for why this is the safe form, unlike the retired
    input-side `s2_correction`). Fits (c1,c2) via `fit_phi2_gain`, applies it, and verifies BOTH
    halves of the prediction directly: `1-r` should be UNCHANGED (provably, a real k-diagonal
    gain cannot move a correlation coefficient) while `P_ratio` should improve substantially."""
    t0 = time.time()
    delta_ini = _build_delta_ini(res, boxsize)
    _, psi2_dealiased = fft_2lpt(delta_ini, boxsize, aliased=False)
    print(f"dealiased reference ready, {time.time() - t0:.1f}s", flush=True)

    k_nyq = onp.pi * res / boxsize
    k_gate = k_nyq / 2.0
    c1, c2 = fit_phi2_gain(delta_ini, boxsize, mu_split, psi2_dealiased, k_fit_max=k_gate)
    print(f"fit: c0=1 (pinned), c1={c1:.6e}, c2={c2:.6e}, {time.time() - t0:.1f}s", flush=True)

    _, psi2_uncorrected = local_2lpt(delta_ini, boxsize, mu_split)
    _, psi2_corrected = local_2lpt(delta_ini, boxsize, mu_split, phi2_gain=(c1, c2))

    k_vecs = get_fourier_grid((res,) * 3, boxsize=boxsize, sparse_k_vecs=True, full=False,
                             relative=False, dtype_num=64, with_jax=True)["k_vecs"]
    kmag_full = onp.sqrt(sum(onp.asarray(k) ** 2 for k in onp.broadcast_arrays(*k_vecs)))

    mag_dealiased = onp.asarray(jnp.linalg.norm(psi2_dealiased, axis=-1))
    mag_uncorrected = onp.asarray(jnp.linalg.norm(psi2_uncorrected, axis=-1))
    mag_corrected = onp.asarray(jnp.linalg.norm(psi2_corrected, axis=-1))
    f_dealiased = onp.fft.rfftn(mag_dealiased)
    f_uncorrected = onp.fft.rfftn(mag_uncorrected)
    f_corrected = onp.fft.rfftn(mag_corrected)
    P_dealiased = onp.abs(f_dealiased) ** 2
    P_uncorrected = onp.abs(f_uncorrected) ** 2
    P_corrected = onp.abs(f_corrected) ** 2
    cross_unc = f_uncorrected * onp.conj(f_dealiased)
    cross_cor = f_corrected * onp.conj(f_dealiased)

    n_bins = 14
    edges = onp.linspace(1e-6, k_nyq, n_bins + 1)
    centers = 0.5 * (edges[:-1] + edges[1:])
    print(f"\n{'k':>8s} {'1-r(unc)':>11s} {'Pr-1(unc)':>11s} {'1-r(cor)':>11s} "
         f"{'Pr-1(cor)':>11s} {'gate':>8s}", flush=True)
    for b in range(n_bins):
        m = (kmag_full >= edges[b]) & (kmag_full < edges[b + 1])
        if m.sum() == 0:
            continue
        r_u, p_u = _aggregate_ratio(P_uncorrected, P_dealiased, cross_unc, m)
        r_c, p_c = _aggregate_ratio(P_corrected, P_dealiased, cross_cor, m)
        gate = "k<0.1" if centers[b] < 0.1 else ("<k_Nyq/2" if centers[b] <= k_gate else "")
        print(f"{centers[b]:8.4f} {r_u:11.4e} {p_u:11.4e} {r_c:11.4e} {p_c:11.4e} {gate:>8s}",
             flush=True)

    result = {"gate": "G2 phi2-gain correction check", "res": res, "boxsize": boxsize,
             "mu_split": mu_split, "c0": 1.0, "c1": c1, "c2": c2, "bands": {}}
    for label, mask in [("k<0.1", (kmag_full > 0) & (kmag_full < 0.1)),
                       ("k<=k_Nyq/2", (kmag_full > 0) & (kmag_full <= k_gate))]:
        r_u, p_u = _aggregate_ratio(P_uncorrected, P_dealiased, cross_unc, mask)
        r_c, p_c = _aggregate_ratio(P_corrected, P_dealiased, cross_cor, mask)
        print(f"\n{label}: UNCORRECTED  1-r={r_u:.4e}  P_ratio-1={p_u:.4e}", flush=True)
        print(f"{label}: CORRECTED    1-r={r_c:.4e}  P_ratio-1={p_c:.4e}", flush=True)
        result["bands"][label] = dict(uncorrected=dict(one_minus_r=r_u, p_ratio_m1=p_u),
                                      corrected=dict(one_minus_r=r_c, p_ratio_m1=p_c))

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(OUT_DIR / "gate_g2_phi2_gain_check.json", "w") as f:
        json.dump(result, f, indent=2)
    print(f"\ntotal wall time: {time.time() - t0:.1f}s", flush=True)
    return result


if __name__ == "__main__":
    import sys
    gates = sys.argv[1:] if len(sys.argv) > 1 else ["g1", "g2", "g3"]
    if "g1" in gates:
        run_g1()
    if "g2" in gates:
        run_g2()
    if "g3" in gates:
        run_g3()
    if "g2dir" in gates:
        run_g2_direction_binned()
    if "g2shell" in gates:
        run_g2_shell_direction_binned()
    if "g2corr" in gates:
        run_g2_s2_correction_check()
    if "g2gain" in gates:
        run_g2_phi2_gain_check()
    print("DONE", flush=True)
