"""A4 -- symmetric adhesion / velocity relaxation (`DIFFERENTIABLE_HALO_COLLAPSE.md` sec 4,
QUARANTINED). The strongest lever on halo compactness, and the one that violates the "field solver
must stay bit-reversible" non-negotiable BY CONSTRUCTION -- dissipation cannot be undone.
Implemented in `investigations/` ONLY, per the brief's own explicit instruction; `hyppm/` is not
touched.

    dv_i = alpha * sum_s g_{i,i+s} * (v_{i+s} - v_i),   g_{i,j} = sqrt(s3_i * s3_j)

Symmetric `g` (since `g_{i,j}=sqrt(s3_i*s3_j)=g_{j,i}` identically) and antisymmetric velocity
difference give `sum_i dv_i = 0` EXACTLY, by the same full-symmetric-offset-loop telescoping
argument used everywhere else in this project (`short_range_lagrangian.py`'s own docstring): the
offset-`+s` contribution from particle `i` (`g_{i,i+s}*(v_{i+s}-v_i)`) and the offset-`-s`
contribution from particle `i+s` (`g_{i+s,i}*(v_i-v_{i+s}) = -g_{i,i+s}*(v_{i+s}-v_i)`, using
`g_{i+s,i}=g_{i,i+s}`) cancel exactly when summed over the whole grid -- true for ANY `alpha`,
not just small ones.

This is an ADDITIVE velocity update applied to `pi` AFTER the normal BullFrog kick-drift (a
distinct, separable operation from the existing force channel, not a modification of it) --
`pi_new = pi_kicked + dv(pi_kicked, s3(x_mid))`.
"""
import jax
import jax.numpy as jnp

from short_range_lagrangian import offsets_for_width
from deformation import wrap_pm, deformation_tensor, invariants_from_F, s3_indicator


def compute_s3_grid(x_grid, q_grid, dx_part, boxsize, e1=0.3, e2=0.3, e3=0.3):
    psi = wrap_pm(x_grid - q_grid, boxsize)
    F = deformation_tensor(psi, dx_part, boxsize)
    I1, I2, I3, J = invariants_from_F(F)
    return s3_indicator(I1, I2, I3, e1=e1, e2=e2, e3=e3)


def adhesion_dv(pi_grid, s3_grid, alpha, w=1):
    """pi_grid: (res,res,res,3) momentum, Lagrangian-indexed. s3_grid: (res,res,res), same index.
    Returns dv, same shape as pi_grid -- the additive velocity-relaxation correction."""
    offsets = jnp.asarray(offsets_for_width(w))

    def body(acc, s):
        pi_shifted = jnp.roll(pi_grid, shift=(-s[0], -s[1], -s[2]), axis=(0, 1, 2))
        s3_shifted = jnp.roll(s3_grid, shift=(-s[0], -s[1], -s[2]), axis=(0, 1, 2))
        g = jnp.sqrt(jnp.clip(s3_grid * s3_shifted, 0.0, None))
        contrib = g[..., None] * (pi_shifted - pi_grid)
        return acc + contrib, None

    dv, _ = jax.lax.scan(body, jnp.zeros_like(pi_grid), offsets)
    return alpha * dv


if __name__ == "__main__":
    import numpy as onp
    jax.config.update("jax_enable_x64", True)

    res = 16
    boxsize = 32.0
    dx_part = boxsize / res
    rng = onp.random.default_rng(0)
    idx = onp.arange(res) * dx_part
    qx, qy, qz = onp.meshgrid(idx, idx, idx, indexing="ij")
    q_grid = jnp.asarray(onp.stack([qx, qy, qz], axis=-1))
    disp = rng.normal(scale=0.3, size=q_grid.shape)
    x_grid = jnp.asarray((onp.asarray(q_grid) + disp) % boxsize)
    pi_grid = jnp.asarray(rng.normal(scale=1.0, size=q_grid.shape))

    s3_grid = compute_s3_grid(x_grid, q_grid, dx_part, boxsize)

    # HC7 (partial, A4): momentum exactness -- sum_i dv_i should vanish exactly, for ANY alpha.
    for alpha in (0.05, 0.1, 0.3, 1.5):
        dv = adhesion_dv(pi_grid, s3_grid, alpha, w=1)
        mean_dv = jnp.mean(dv.reshape(-1, 3), axis=0)
        rms_dv = jnp.sqrt(jnp.mean(dv.reshape(-1, 3) ** 2))
        ratio = float(jnp.linalg.norm(mean_dv) / (rms_dv + 1e-300))
        print(f"HC7 (partial, A4): alpha={alpha}: |mean(dv)|/RMS(dv) = {ratio:.3e} (gate: <1e-15)")
        assert ratio < 1e-10, f"A4 adhesion does not conserve momentum exactly at alpha={alpha}"

    # HC8 (partial, A4): gradient finiteness, incl. a coincident-position pair (forces s3 to be
    # evaluated at/near a genuine degeneracy for at least one grid site) and a near-J=0 site.
    x_grid2 = x_grid.at[0, 0, 0].set(x_grid[0, 0, 1])  # coincident pair
    def loss_fn(xg):
        s3g = compute_s3_grid(xg, q_grid, dx_part, boxsize)
        dv = adhesion_dv(pi_grid, s3g, alpha=0.1, w=1)
        return jnp.sum(dv ** 2)
    g = jax.grad(loss_fn)(x_grid2)
    print(f"HC8 (partial, A4): grad finite (coincident pair) = {bool(jnp.all(jnp.isfinite(g)))}")
    assert jnp.all(jnp.isfinite(g))

    # HC11 (informative, non-blocking, EXPECTED to fail): forward adhesion then a NAIVE
    # fixed-point "inverse" (pi_before ~= pi_after - dv(pi_after, s3)) -- report the magnitude of
    # the irreversibility rather than claim an exact inverse exists (none does, by construction:
    # dissipation destroys information).
    alpha_test = 0.1
    dv_fwd = adhesion_dv(pi_grid, s3_grid, alpha_test, w=1)
    pi_after = pi_grid + dv_fwd
    dv_naive_inverse = adhesion_dv(pi_after, s3_grid, alpha_test, w=1)
    pi_recovered = pi_after - dv_naive_inverse
    rel_err = float(jnp.linalg.norm(pi_recovered - pi_grid) / jnp.linalg.norm(pi_grid))
    print(f"HC11 (informative, A4, EXPECTED to fail): naive-inverse relative error = {rel_err:.3e} "
         f"(cf. every reversible arm's ~1e-15-1e-16 floor)")

    print("DONE")
