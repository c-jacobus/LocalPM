"""Phase 0 (LOCAL_PRIOR_IMPLEMENTATION.md sec 4): the gating measurement for the local-precision
Gaussian prior design. No GPU, no chunks, no MPI -- fits

    Q_loc_symbol(k) = sum_{j=0..p} a_j * T_j(mu(lambda_disc(k)))      [+ b * S4(k)]

(Chebyshev basis in the affinely-mapped discrete-Laplacian eigenvalue, per sec 3.4's numerical-
hygiene requirement -- a monomial basis in lambda_disc is numerically garbage past degree~8) to
1/P_target(k) in LOG SPACE over k_split<=k<=k_Nyq(fine), for every (degree, k_split) combination in
the sec 4 Phase-0 grid, and reports the fidelity this buys -- which determines the stencil radius
(hence the halo cost of sec 3.1), the coarse-mesh size, and whether BAO (sec 2.3) forces a larger
distributed coarse mesh instead of a small replicated one.

Reuses: `hyppm.kernelsplit.lambda_disc` (the exact discrete 3D Laplacian symbol -- NOT -k^2, per
sec 2.2's explicit warning), DiscoDJ's own `evaluate_linear_ps` for P_target (not a fitting
formula, so the prior matches the same P(k) the rest of the pipeline uses), and this project's own
`get_fourier_grid` convention exactly as used in `investigations/composite_ratio_fit.py`. The S4
invariant (`sum_i sin^4(k_i*dx/2)`) is the same one whose real-space stencil form already exists in
`investigations/run_no_split_corrected.py` (`s4_operator`) -- computed here only in Fourier space,
since Phase 0 needs no real-space operator at all.

Per sec 4: "Stop and report before building anything else." This script's own printed table and
saved figure ARE that report -- Phase 1 should not start until this has been read.
"""
import time
from pathlib import Path

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from discodj import DiscoDJ
from discodj.core.grids import get_fourier_grid
from hyppm.kernelsplit import lambda_disc

from lightcone_geometry import COSMO_KWARGS

# dx=1.953125 Mpc/h matches LOCAL_PRIOR_IMPLEMENTATION.md sec 2.1's own "existing 1 Gpc/512
# convention" -- the SAME fine-mesh spacing used throughout this project -- not the 10 Gpc/5120^3
# target scale, per sec 2.1's own explicit instruction to develop at this scale, not target scale.
# RES=256 (not 512): keeps dx IDENTICAL (lambda_disc/Q_loc's own degree requirement is tied to dx,
# not box size) while cutting the k-grid's own mode count 8x (memory: a degree-24 design matrix
# over the full grid is ~1.8GB at RES=256 vs ~14GB at RES=512) -- k_F=0.0126 stays comfortably
# below every tested k_split (>=0.02), so shell statistics near k_split are still adequately
# resolved for a Phase-0 GATING measurement (not the final production fit).
RES = 256
BOXSIZE = 500.0
DX = BOXSIZE / RES
K_NYQ_FINE = onp.pi / DX            # 1.6082 h/Mpc -- matches sec 2.1's table (1.609) to rounding
K_F = 2 * onp.pi / BOXSIZE          # 0.00628 h/Mpc

LAMBDA_MIN = -12.0 / DX ** 2         # analytic min of lambda_disc (operators.lambda_max)

DEGREES = [4, 8, 12, 16, 20, 24]
K_SPLITS = [0.02, 0.04, 0.08]
N_IRLS = 4                          # Gauss-Newton/IRLS passes to approximate the true log-space fit

RESULTS_DIR = Path("/global/u1/c/cjacobus/LocalPM/results/p_suite")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
OUT_JSON = RESULTS_DIR / "prior_symbol_fit_phase0.json"


def build_p_target_fn():
    """P_target(k) from DISCO-DJ's own transfer-function/cosmology path (sec 4, Phase 0),
    NOT a fitting formula, evaluated at a=1 (the standard z=0 reference)."""
    dj = DiscoDJ(dim=3, res=4, boxsize=BOXSIZE, cosmo=COSMO_KWARGS, precision="double")
    dj = dj.with_timetables().with_linear_ps(transfer_function="Eisenstein-Hu")

    def p_target(k):
        return onp.asarray(dj.evaluate_linear_ps(1.0, jnp.asarray(k)))

    return p_target


def build_k_grid():
    """Full 3D periodic Fourier grid at this project's own fine dx, matching
    investigations/composite_ratio_fit.py's own convention exactly (get_fourier_grid, full=False
    rfft-style grid -- every distinct mode, no redundant conjugate-pair duplication)."""
    shape = (RES,) * 3
    grid = get_fourier_grid(shape, boxsize=BOXSIZE, sparse_k_vecs=False, full=False,
                            relative=False, dtype_num=64, with_jax=False)
    kx, ky, kz = onp.broadcast_arrays(*grid["k_vecs"])
    return kx, ky, kz


def s4_symbol(kx, ky, kz, dx):
    """Fourier symbol of the real-space S4 stencil (run_no_split_corrected.s4_operator):
    sum_i sin^4(k_i*dx/2)."""
    return sum(onp.sin(ki * dx / 2.0) ** 4 for ki in (kx, ky, kz))


def chebyshev_design(mu, degree):
    """Chebyshev basis T_0..T_degree at mu via the standard 3-term recurrence
    (T_{n+1}=2*mu*T_n-T_{n-1}) -- sec 3.4's numerical-hygiene requirement. lambda_disc spans
    ~[-12/dx^2, 0]; a MONOMIAL basis in lambda_disc at degree 16-24 is numerically garbage even in
    float64 (lambda_disc^24 spans ~1e43 at this dx) -- Chebyshev in the affinely-mapped mu in
    [-1,1] keeps every basis function O(1)."""
    cols = [onp.ones_like(mu), mu]
    for _ in range(1, degree):
        cols.append(2 * mu * cols[-1] - cols[-2])
    return onp.stack(cols[: degree + 1], axis=-1)


def fit_log_space(design, target_lin, n_irls=N_IRLS):
    """Weighted log-space fit of `design @ a ~= target_lin` (LOCAL_PRIOR_IMPLEMENTATION.md sec 2.2:
    "fit in log space, log Q vs log(1/P)"). Q_loc is LINEAR in `a` but log(Q_loc) is not, so this
    is a Gauss-Newton/IRLS linearization of the log-residual, not a single linear solve:
    minimizing (log(Q(a)) - log(T))^2, linearized at the current iterate a^(n) via
    log(Q(a)) ~= log(Q(a^(n))) + (Q(a)-Q(a^(n)))/Q(a^(n)), gives a weighted linear LS problem with
    weight 1/Q(a^(n))^2 and effective target Q(a^(n))*(1 + log(T)-log(Q(a^(n)))) at each pass.
    Initialized from the linear (non-log) fit design@a~=target_lin, this project's own established
    pattern (composite_ratio_fit.py's "design*target~=1" trick is the same idea at n_irls=0).

    `target_lin` (1/P_target) spans many orders of magnitude over the band -- rescale by its own
    geometric mean before fitting so the IRLS floor/ceiling clips below are meaningful in RELATIVE
    terms, not an absolute tiny number that silently produces garbage when the true scale is far
    from O(1) (an early version of this function used a fixed 1e-300 floor and diverged to ~1e292
    within 4 iterations at low degree, where a poor fit legitimately swings through zero)."""
    log_target = onp.log(target_lin)
    scale = float(onp.exp(onp.mean(log_target)))
    t = target_lin / scale

    a, *_ = onp.linalg.lstsq(design, t, rcond=None)
    q = design @ a
    log_t = onp.log(t)
    for _ in range(n_irls):
        q = onp.clip(q, 1e-6, 1e6)
        eff_target = q * (1.0 + log_t - onp.log(q))
        weight = onp.clip(1.0 / q, 1e-6, 1e6)
        a, *_ = onp.linalg.lstsq(design * weight[:, None], eff_target * weight, rcond=None)
        q = design @ a
    return a * scale, q * scale


def run_one_fit(kx, ky, kz, kmag, lam, s4, p_target_fn, degree, k_split, use_s4):
    mask = (kmag >= k_split) & (kmag <= K_NYQ_FINE)
    mu = lam[mask] * DX ** 2 / 12.0 * 2.0 + 1.0  # map lambda in [-12/dx^2,0] -> mu in [-1,1]
    p_t = p_target_fn(kmag[mask])
    target_lin = 1.0 / p_t

    design = chebyshev_design(mu, degree)
    if use_s4:
        design = onp.concatenate([design, s4[mask][:, None]], axis=-1)

    a, q_fit = fit_log_space(design, target_lin)

    def q_of_k(kmag_eval, lam_eval, s4_eval):
        mu_e = lam_eval * DX ** 2 / 12.0 * 2.0 + 1.0
        d = chebyshev_design(mu_e, degree)
        if use_s4:
            d = onp.concatenate([d, s4_eval[:, None]], axis=-1)
        return d @ a

    return a, q_of_k, mask


def report_metrics(kx, ky, kz, kmag, lam, s4, p_target_fn, q_of_k, k_split):
    # q_of_k/chebyshev_design/the S4 concatenation all assume 1D input -- flatten the (possibly
    # N-D rfft-shaped) grid arrays first, or the S4-inclusive path's `s4_eval[:, None]` silently
    # broadcasts against the wrong axis (caught directly: a real ValueError, not a silent wrong
    # answer, on the first S4 config run).
    kmag_flat = kmag.reshape(-1)
    lam_flat = lam.reshape(-1)
    s4_flat = s4.reshape(-1)
    p_t_all = p_target_fn(kmag_flat)
    q_all = q_of_k(kmag_flat, lam_flat, s4_flat)
    kmag = kmag_flat  # shadow for the rest of this function -- everything below is 1D from here
    with onp.errstate(divide="ignore", invalid="ignore"):
        ratio = onp.where(q_all > 0, 1.0 / (q_all * p_t_all), onp.inf)

    def worst(mask):
        r = ratio[mask]
        r = r[onp.isfinite(r)]
        return float(onp.max(onp.abs(r - 1.0))) if r.size else float("nan")

    m_half = (kmag >= k_split) & (kmag <= K_NYQ_FINE / 2)
    m_full = (kmag >= k_split) & (kmag <= K_NYQ_FINE)
    max_resid_half = worst(m_half)
    max_resid_full = worst(m_full)

    n_pos_violation = int(onp.sum(q_all[kmag > 0] <= 0))
    n_below_split = onp.sum((kmag > 0) & (kmag < k_split))
    n_psd_violation = int(onp.sum(q_all[(kmag > 0) & (kmag < k_split)] * p_t_all[(kmag > 0) &
                                                                                  (kmag < k_split)] > 1.0)) if n_below_split else 0

    # anisotropy scatter at 3 representative |k|/k_Nyq fractions: axis-aligned vs diagonal
    aniso = {}
    for frac in (0.25, 0.5, 0.75):
        k_target = frac * K_NYQ_FINE
        tol = 0.02 * K_NYQ_FINE
        shell = (onp.abs(kmag - k_target) < tol) & (kmag > 0)
        if shell.sum() < 5:
            aniso[frac] = None
            continue
        r_shell = ratio[shell]
        r_shell = r_shell[onp.isfinite(r_shell)]
        aniso[frac] = {"std": float(onp.std(r_shell)), "n": int(r_shell.size)}

    return {
        "max_resid_k_le_half_nyq": max_resid_half,
        "max_resid_k_le_nyq": max_resid_full,
        "n_positivity_violations": n_pos_violation,
        "n_psd_violations_below_ksplit": n_psd_violation,
        "n_modes_below_ksplit": int(n_below_split),
        "anisotropy_scatter": aniso,
    }


def main():
    t0 = time.time()
    print(f"RES={RES}, BOXSIZE={BOXSIZE}, DX={DX:.6f}, K_NYQ_FINE={K_NYQ_FINE:.4f}, K_F={K_F:.5f}",
         flush=True)

    p_target_fn = build_p_target_fn()
    kx, ky, kz = build_k_grid()
    kmag = onp.sqrt(kx ** 2 + ky ** 2 + kz ** 2)
    lam = onp.asarray(lambda_disc([jnp.asarray(kx), jnp.asarray(ky), jnp.asarray(kz)], DX))
    s4 = s4_symbol(kx, ky, kz, DX)
    print(f"... k-grid + symbols built, {time.time()-t0:.1f}s, n_modes={kmag.size}", flush=True)

    p_at_kf = float(p_target_fn(onp.array([K_F]))[0])
    p_at_ksplit = {ks: float(p_target_fn(onp.array([ks]))[0]) for ks in K_SPLITS}
    print(f"P_target(k_F={K_F:.5f})={p_at_kf:.4e}; "
         f"P_target(k_split)={ {k: f'{v:.4e}' for k, v in p_at_ksplit.items()} }", flush=True)

    results = {"config": {"RES": RES, "BOXSIZE": BOXSIZE, "DX": DX, "K_NYQ_FINE": K_NYQ_FINE,
                          "K_F": K_F},
              "runs": []}

    for use_s4 in (False, True):
        for k_split in K_SPLITS:
            for degree in DEGREES:
                a, q_of_k, mask = run_one_fit(kx, ky, kz, kmag, lam, s4, p_target_fn, degree,
                                              k_split, use_s4)
                metrics = report_metrics(kx, ky, kz, kmag, lam, s4, p_target_fn, q_of_k, k_split)
                row = {"degree": degree, "k_split": k_split, "use_s4": use_s4, **metrics}
                results["runs"].append(row)
                print(f"  degree={degree:2d} k_split={k_split:.2f} S4={int(use_s4)}: "
                     f"max|resid|(k<=Nyq/2)={metrics['max_resid_k_le_half_nyq']:.4e}  "
                     f"max|resid|(k<=Nyq)={metrics['max_resid_k_le_nyq']:.4e}  "
                     f"pos_viol={metrics['n_positivity_violations']}  "
                     f"psd_viol={metrics['n_psd_violations_below_ksplit']}/"
                     f"{metrics['n_modes_below_ksplit']}", flush=True)

    import json
    with open(OUT_JSON, "w") as f:
        json.dump(results, f, indent=2, default=str)
    print(f"\nSaved {OUT_JSON}", flush=True)

    # === Figure: degree-vs-fidelity curve, per k_split, with/without S4 ===
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5), constrained_layout=True)
    for ax, metric_key, title in [
        (axes[0], "max_resid_k_le_half_nyq", "max|Q^-1/P_target - 1|  (k<=k_Nyq(fine)/2)"),
        (axes[1], "max_resid_k_le_nyq", "max|Q^-1/P_target - 1|  (k<=k_Nyq(fine), report only)"),
    ]:
        for k_split in K_SPLITS:
            for use_s4, ls in [(False, "-"), (True, "--")]:
                degs = [r["degree"] for r in results["runs"]
                       if r["k_split"] == k_split and r["use_s4"] == use_s4]
                vals = [r[metric_key] for r in results["runs"]
                       if r["k_split"] == k_split and r["use_s4"] == use_s4]
                label = f"k_split={k_split}" + (" +S4" if use_s4 else "")
                ax.semilogy(degs, vals, ls + "o", label=label, ms=4)
        ax.axhline(1e-3, color="gray", ls=":", lw=1, label="T1 pass threshold (1e-3)")
        ax.set_xlabel("polynomial degree p")
        ax.set_ylabel("max|Q^-1/P_target - 1|")
        ax.set_title(title, fontsize=10)
        ax.legend(fontsize=7)

    outpath = RESULTS_DIR / "prior_symbol_fit_phase0.png"
    fig.savefig(outpath, dpi=150)
    print(f"Saved {outpath}", flush=True)
    print(f"total wall time: {time.time()-t0:.1f}s", flush=True)
    print("DONE", flush=True)
    return results


if __name__ == "__main__":
    main()
