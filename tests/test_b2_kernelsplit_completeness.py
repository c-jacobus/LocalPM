"""New Gate B (kernel-split completeness) -- REPLACES the original Gate B for the range-based
split (`hyppm/kernelsplit.py`), which has no k_split/retardation-formula concept at all (see
kernelsplit.py's module docstring). The original Gate B (`test_b_ksplit.py`) still applies,
unchanged, to the original analytic-2LPT + hyperbolic-residual scheme (`hyppm/forcesplit.py`,
`driver.run`) -- both coexist.

This is the static algebraic identity check the original design never had for its OWN split: sum
the two channels' EXACT (both spectral) force against a single monolithic FFT force on the same,
genuinely nonlinear particle configuration, no time evolution. Because G_long_hat + G_short_hat =
G_hat identically (a pure Fourier-space multiplicative partition), this must agree to numerical
precision -- if it doesn't, the kernel definitions or their handling of the zero mode are wrong.

Its absence from the original DESIGN.md spec (which gated the hyperbolic SOLVER's own dynamics but
never checked that the SPLIT recombines exactly) is the real gap that let the original 2LPT-
truncation bug through undetected for an entire investigation session -- see RESULTS.md.
"""
import json
import os
from pathlib import Path

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from discodj import DiscoDJ
from discodj.core.scatter_and_gather import scatter, gather
from discodj.core.grids import get_fourier_grid
from discodj.core.kernels import inv_laplace_kernel, gradient_kernel

from hyppm import kernelsplit

OUT_DIR = Path(os.environ.get("HYPPM_OUT", "."))

RES = 256
BOXSIZE = 1000.0
Z_INIT = 49.0
A_INI = 1.0 / (1.0 + Z_INIT)
A_END = 1.0
RES_PM = 192
N_P = 6
COSMO_KWARGS = dict(Omega_c=0.259622, Omega_b=0.0488911, h=0.67742, n_s=0.96822, sigma8=0.8105)
SEED = 0
RS = 4.0 * (BOXSIZE / RES_PM)

TOLERANCE = 1e-4  # relative, per-particle -- looser than the "~1e-6" headline to allow for the
                  # order-4 spectral gradient kernel's own (tiny but nonzero) truncation, not just
                  # the kernel-split algebra itself; see result JSON for the actual measured value.


def _monolithic_force(delta, boxsize, pos, res, n_part_tot, grad_order=4):
    dim = delta.ndim
    shape = delta.shape
    k_vecs = get_fourier_grid(shape, boxsize=boxsize, sparse_k_vecs=True, full=False,
                              relative=False, dtype_num=64, with_jax=True)["k_vecs"]
    G_hat = inv_laplace_kernel(k_vecs, order=0, with_jax=True)
    fdelta = jnp.fft.rfftn(delta)
    fphi = G_hat * fdelta
    grids = []
    for ax in range(dim):
        grad_k = gradient_kernel(k_vecs, axis=ax, order=grad_order, with_jax=True)
        grids.append(-jnp.fft.irfftn(grad_k * fphi, s=shape))
    return jnp.stack([
        gather(grids[ax], pos, n_part_tot=n_part_tot, res=res, boxsize=boxsize,
               dtype_num=64, worder=2)
        for ax in range(dim)
    ], axis=-1)


def test_kernelsplit_completeness():
    dj = DiscoDJ(dim=3, res=RES, boxsize=BOXSIZE, cosmo=COSMO_KWARGS, precision="double")
    dj = (dj.with_timetables()
            .with_linear_ps(transfer_function="Eisenstein-Hu")
            .with_ics(white_noise_space="real", seed=SEED, convert_to_numpy=False)
            .with_lpt(n_order=2, exact_growth=True, convert_to_numpy=False))
    n_part_tot = RES ** 3

    # A realistic, genuinely NONLINEAR z=0 snapshot -- the point of the range split is that it has
    # no perturbative regime of validity to stay inside, so the completeness check must hold here,
    # not just for quasi-linear ICs.
    X_final, P_final, a_final = dj.run_nbody(
        a_ini=A_INI, a_end=A_END, n_steps=N_P, time_var="D", stepper="bullfrog", method="pm",
        res_pm=RES_PM, antialias=0, grad_kernel_order=4, laplace_kernel_order=0, worder=2,
        deconvolve=False, nlpt_order_ics=2, exact_growth=True, convert_to_numpy=False)
    pos = jnp.asarray(X_final).reshape(-1, 3)

    mesh0 = jnp.zeros((RES_PM,) * 3, dtype=jnp.float64)
    delta = scatter(mesh0, pos, n_part_tot, RES_PM, BOXSIZE, dtype_num=64, worder=2)

    A_long = kernelsplit.long_range_force(delta, BOXSIZE, RS, pos, RES_PM, n_part_tot,
                                          dtype_num=64, worder=2, grad_order=4)
    # Exact (spectral) short-range force, for the algebra check only -- production uses the local
    # relaxation instead (see test_e2_kernelsplit_crosscorr.py for that separate, non-trivial
    # accuracy question).
    _, G_short_hat = kernelsplit.green_split_kernels(delta.shape, BOXSIZE, RS, dtype_num=64)
    k_vecs = get_fourier_grid(delta.shape, boxsize=BOXSIZE, sparse_k_vecs=True, full=False,
                              relative=False, dtype_num=64, with_jax=True)["k_vecs"]
    fphi_short = G_short_hat * jnp.fft.rfftn(delta)
    short_grid = []
    for ax in range(3):
        grad_k = gradient_kernel(k_vecs, axis=ax, order=4, with_jax=True)
        short_grid.append(-jnp.fft.irfftn(grad_k * fphi_short, s=delta.shape))
    A_short = jnp.stack([
        gather(short_grid[ax], pos, n_part_tot=n_part_tot, res=RES_PM, boxsize=BOXSIZE,
              dtype_num=64, worder=2)
        for ax in range(3)
    ], axis=-1)

    A_mono = _monolithic_force(delta, BOXSIZE, pos, RES_PM, n_part_tot, grad_order=4)

    A_sum = onp.asarray(A_long + A_short)
    A_mono_np = onp.asarray(A_mono)
    resid = A_sum - A_mono_np
    rel_resid = onp.linalg.norm(resid, axis=-1) / (onp.linalg.norm(A_mono_np, axis=-1) + 1e-300)

    max_rel_resid = float(onp.max(rel_resid))
    median_rel_resid = float(onp.median(rel_resid))
    passed = max_rel_resid < TOLERANCE

    result = {
        "gate": "B2 (kernel-split completeness)",
        "res": RES, "res_pm": RES_PM, "boxsize": BOXSIZE, "rs": RS,
        "z_init": Z_INIT, "a_ini": A_INI, "a_end": A_END, "n_p": N_P,
        "max_rel_resid": max_rel_resid, "median_rel_resid": median_rel_resid,
        "tolerance": TOLERANCE,
        "pass": bool(passed),
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(OUT_DIR / "gate_b2_kernelsplit_completeness.json", "w") as f:
        json.dump(result, f, indent=2)

    assert passed, (f"max relative force residual {max_rel_resid} (median {median_rel_resid}) "
                    f"exceeds tolerance {TOLERANCE} -- A_long + A_short does not recombine into "
                    f"the monolithic FFT force to the expected precision")


if __name__ == "__main__":
    test_kernelsplit_completeness()
    print("PASS")
