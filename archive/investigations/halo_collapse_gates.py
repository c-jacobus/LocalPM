"""`DIFFERENTIABLE_HALO_COLLAPSE.md` sec 7's own requested ladder-runner: consolidates HC4, HC9,
HC10 (not yet covered by any single module's own `__main__` self-test) across every arm, at toy
scale (matching this project's own established convention for correctness gates -- HC6/HC7/HC8
are already exercised per-module in `deformation.py`/`adaptive_deposit.py`/`gated_stencil.py`/
`two_tier_stencil.py`/`adhesion.py`'s own `__main__` blocks and are not duplicated here).

HC9 (gradient correctness): central finite difference on ONE coordinate of ONE particle, compared
against `jax.grad` of the same scalar loss, tolerance `rel err < 1e-3` per the design brief.
HC10 (zero-limit exactness): for every arm that HAS a genuine "off" control (A3 at f=0; A6 with
an empty outer shell; A4 at alpha=0), verify the mechanism vanishes exactly. A1/A2 do NOT have a
literal zero-limit control -- they replace the deposit KERNEL FAMILY (Gaussian vs CIC) rather than
scaling a knob within one family, so no parameter setting reduces them bit-for-bit to CIC; this is
stated explicitly rather than a test being forced where none is meaningful (HC3's direct CIC-vs-
adaptive comparison is the natural analogue for A1/A2 instead).
"""
import numpy as onp
import jax
import jax.numpy as jnp
jax.config.update("jax_enable_x64", True)

from deformation import wrap_pm, deformation_tensor, invariants_from_F, s3_indicator
from adaptive_deposit import compute_sigma_p, adaptive_deposit, adaptive_gather
from short_range_lagrangian import offsets_for_width, short_range_force
from gated_stencil import short_range_force_gated, select_capacity
from two_tier_stencil import short_range_force_two_tier, two_tier_offsets
from adhesion import compute_s3_grid, adhesion_dv

RES = 16
BOXSIZE = 32.0
DX = BOXSIZE / RES
RNG = onp.random.default_rng(0)


def _toy_grid():
    idx = onp.arange(RES) * DX
    qx, qy, qz = onp.meshgrid(idx, idx, idx, indexing="ij")
    q_grid = onp.stack([qx, qy, qz], axis=-1)
    disp = RNG.normal(scale=0.3, size=q_grid.shape)
    x_grid = (q_grid + disp) % BOXSIZE
    return jnp.asarray(q_grid), jnp.asarray(x_grid)


def finite_diff_check(loss_fn, x, i, j, k, c, h=1e-4, tol=1e-3, label=""):
    """Central FD on x[i,j,k,c] vs jax.grad, for a scalar `loss_fn(x)`."""
    g = jax.grad(loss_fn)(x)
    g_ijkc = float(g[i, j, k, c])
    xp = x.at[i, j, k, c].add(h)
    xm = x.at[i, j, k, c].add(-h)
    fd = float((loss_fn(xp) - loss_fn(xm)) / (2 * h))
    rel_err = abs(fd - g_ijkc) / (abs(fd) + 1e-30)
    status = "PASS" if rel_err < tol else "FAIL"
    print(f"HC9 [{label}]: analytic={g_ijkc:.6e}, FD={fd:.6e}, rel_err={rel_err:.3e} "
         f"(tol {tol}) -- {status}")
    assert rel_err < tol, f"HC9 failed for {label}: rel_err={rel_err:.3e}"


def hc4_minimum_image():
    q_grid, x_grid = _toy_grid()
    psi = x_grid - q_grid  # UNWRAPPED, deliberately, to test the wrap itself
    psi_wrapped = wrap_pm(psi, BOXSIZE)
    max_abs = float(jnp.max(jnp.abs(psi_wrapped)))
    print(f"HC4: max|psi_wrapped| = {max_abs:.4f} (must be < L/2 = {BOXSIZE/2}) -- "
         f"{'PASS' if max_abs < BOXSIZE/2 else 'FAIL'}")
    assert max_abs < BOXSIZE / 2

    # also verify a deliberately-large, pre-wrap displacement (exceeding L/2 before wrapping) is
    # correctly brought inside the minimum-image interval by wrap_pm.
    psi_big = psi.at[0, 0, 0, 0].set(BOXSIZE * 0.9)
    max_abs_before = float(jnp.max(jnp.abs(psi_big)))
    psi_big_wrapped = wrap_pm(psi_big, BOXSIZE)
    max_abs_after = float(jnp.max(jnp.abs(psi_big_wrapped)))
    print(f"HC4: deliberately-large offset {max_abs_before:.4f} -> wrapped {max_abs_after:.4f} "
         f"(must be < L/2) -- {'PASS' if max_abs_after < BOXSIZE/2 else 'FAIL'}")
    assert max_abs_after < BOXSIZE / 2


def hc9_a1_a2_adaptive_deposit():
    x_p = jnp.asarray(RNG.uniform(0, BOXSIZE, size=(50, 3)))
    sigma_p = jnp.asarray(RNG.uniform(0.5, 2.0, size=50))
    def loss_fn(xp):
        m = adaptive_deposit(xp, sigma_p, 1.0, RES, BOXSIZE, S=4)
        return jnp.sum(m ** 2)
    g = jax.grad(loss_fn)(x_p)
    idx0 = 3
    g0 = float(g[idx0, 0])
    h = 1e-4
    xp_plus = x_p.at[idx0, 0].add(h)
    xp_minus = x_p.at[idx0, 0].add(-h)
    fd = float((loss_fn(xp_plus) - loss_fn(xp_minus)) / (2 * h))
    rel_err = abs(fd - g0) / (abs(fd) + 1e-30)
    print(f"HC9 [A1/A2 adaptive_deposit]: analytic={g0:.6e}, FD={fd:.6e}, rel_err={rel_err:.3e} "
         f"-- {'PASS' if rel_err < 1e-3 else 'FAIL'}")
    assert rel_err < 1e-3


def hc9_a3_gated_stencil():
    q_grid, x_grid = _toy_grid()
    r_arr_ext = onp.linspace(0.001, 4 * DX, 200)
    delta_f_ext = -1.0 / (r_arr_ext + 0.1) ** 2
    delta_f_ext = onp.where(r_arr_ext > 3 * DX, 0.0, delta_f_ext)
    s3_flat = jnp.asarray(RNG.uniform(0, 1, size=RES ** 3))

    # place a particle's score deliberately NEAR the selection threshold (HC9's own explicit
    # request: verify gradients near the compaction boundary, where the design brief argues the
    # boundary itself is measure-zero and gradients should still flow cleanly through VALUES)
    idx, valid, n_overflow, capacity = select_capacity(s3_flat, f=0.2)
    thresh_est = float(jnp.sort(s3_flat)[-int(0.2 * RES**3)])
    near_idx = int(jnp.argmin(jnp.abs(s3_flat - thresh_est)))
    ii, jj, kk = near_idx // (RES * RES), (near_idx // RES) % RES, near_idx % RES

    def loss_fn(xg):
        F, _, _ = short_range_force_gated(xg, BOXSIZE, DX, w=2, r_arr_ext=r_arr_ext,
                                          delta_f_ext=delta_f_ext, s3_flat=s3_flat, f=0.2)
        return jnp.sum(F ** 2)
    finite_diff_check(loss_fn, x_grid, ii, jj, kk, 0, label="A3 gated_stencil (near-threshold)")


def hc9_a4_adhesion():
    q_grid, x_grid = _toy_grid()
    pi_grid = jnp.asarray(RNG.normal(scale=1.0, size=x_grid.shape))
    def loss_fn(xg):
        s3g = compute_s3_grid(xg, q_grid, DX, BOXSIZE)
        dv = adhesion_dv(pi_grid, s3g, alpha=0.1, w=1)
        return jnp.sum(dv ** 2)
    finite_diff_check(loss_fn, x_grid, 5, 5, 5, 1, label="A4 adhesion")


def hc9_a6_two_tier():
    q_grid, x_grid = _toy_grid()
    r_arr_ext = onp.linspace(0.001, 4 * DX, 200)
    delta_f_ext = -1.0 / (r_arr_ext + 0.1) ** 2
    delta_f_ext = onp.where(r_arr_ext > 3 * DX, 0.0, delta_f_ext)
    def loss_fn(xg):
        F, _, _ = short_range_force_two_tier(xg, BOXSIZE, DX, r_arr_ext, delta_f_ext, w_dense=2,
                                             w_shell=6, stride=2)
        return jnp.sum(F ** 2)
    finite_diff_check(loss_fn, x_grid, 7, 2, 9, 2, label="A6 two_tier_stencil")


def hc10_a3_zero_limit():
    q_grid, x_grid = _toy_grid()
    r_arr_ext = onp.linspace(0.001, 4 * DX, 200)
    delta_f_ext = -1.0 / (r_arr_ext + 0.1) ** 2
    delta_f_ext = onp.where(r_arr_ext > 3 * DX, 0.0, delta_f_ext)
    s3_flat = jnp.asarray(RNG.uniform(0, 1, size=RES ** 3))
    F, n_overflow, capacity = short_range_force_gated(x_grid, BOXSIZE, DX, w=2, r_arr_ext=r_arr_ext,
                                                      delta_f_ext=delta_f_ext, s3_flat=s3_flat, f=0.0)
    max_abs = float(jnp.max(jnp.abs(F)))
    print(f"HC10 [A3, f=0]: capacity={capacity}, max|F_short|={max_abs:.3e} (must be exactly 0.0) "
         f"-- {'PASS' if max_abs == 0.0 else 'FAIL'}")
    assert max_abs == 0.0, "A3 at f=0 must produce identically zero force"


def hc10_a6_zero_limit():
    q_grid, x_grid = _toy_grid()
    r_arr_ext = onp.linspace(0.001, 4 * DX, 200)
    delta_f_ext = -1.0 / (r_arr_ext + 0.1) ** 2
    delta_f_ext = onp.where(r_arr_ext > 3 * DX, 0.0, delta_f_ext)
    # w_shell == w_dense -> empty outer shell -> two-tier must reduce EXACTLY to the plain dense
    # w=2 stencil (short_range_lagrangian.short_range_force), bit-for-bit.
    F_two_tier, n_used, n_full = short_range_force_two_tier(
        x_grid, BOXSIZE, DX, r_arr_ext, delta_f_ext, w_dense=2, w_shell=2, stride=2)
    F_plain = short_range_force(x_grid, BOXSIZE, DX, w=2, r_arr_ext=r_arr_ext,
                               delta_f_ext=delta_f_ext)
    max_diff = float(jnp.max(jnp.abs(F_two_tier - F_plain)))
    print(f"HC10 [A6, w_shell=w_dense (empty shell)]: max|F_two_tier - F_plain(w=2)| = "
         f"{max_diff:.3e} (must be bit-for-bit, i.e. ~0) -- "
         f"{'PASS' if max_diff < 1e-12 else 'FAIL'}")
    assert max_diff < 1e-12, "A6 with an empty shell must reduce exactly to the dense w stencil"


def hc10_a4_zero_limit():
    q_grid, x_grid = _toy_grid()
    pi_grid = jnp.asarray(RNG.normal(scale=1.0, size=x_grid.shape))
    s3_grid = compute_s3_grid(x_grid, q_grid, DX, BOXSIZE)
    dv = adhesion_dv(pi_grid, s3_grid, alpha=0.0, w=1)
    max_abs = float(jnp.max(jnp.abs(dv)))
    print(f"HC10 [A4, alpha=0]: max|dv|={max_abs:.3e} (must be exactly 0.0) -- "
         f"{'PASS' if max_abs == 0.0 else 'FAIL'}")
    assert max_abs == 0.0, "A4 at alpha=0 must produce identically zero velocity update"


if __name__ == "__main__":
    print("=== HC4: minimum-image wrapping ===")
    hc4_minimum_image()
    print("\n=== HC9: gradient correctness (finite-difference) ===")
    hc9_a1_a2_adaptive_deposit()
    hc9_a3_gated_stencil()
    hc9_a4_adhesion()
    hc9_a6_two_tier()
    print("\n=== HC10: zero-limit exactness ===")
    hc10_a3_zero_limit()
    hc10_a6_zero_limit()
    hc10_a4_zero_limit()
    print("\nNote: A1/A2 have no literal zero-limit control (Gaussian vs CIC are different kernel "
         "families, not the same family at a limiting parameter value) -- HC3's direct CIC-vs-"
         "adaptive comparison is the natural analogue and is already reported for A1 above.")
    print("\nDONE")
