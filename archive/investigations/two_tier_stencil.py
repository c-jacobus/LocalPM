"""A6 -- two-tier stencil: dense `w=2` plus a subsampled, weighted shell out to `w=6`, weights
correcting for the subsampling (`SHORT_RANGE_LAGRANGIAN_STENCIL.md` sec 7.1;
`DIFFERENTIABLE_HALO_COLLAPSE.md` sec 4, A6). Reuses `short_range_lagrangian.py`'s calibrated
`Delta_F(r)` table and offset machinery UNCHANGED -- this arm changes only WHICH offsets
contribute and with what weight, not the force law itself.

Purpose, stated explicitly per the design brief: this is the non-collapse-gated cost-reduction
BASELINE. A3 (`gated_stencil.py`) reduces cost by evaluating the full `w=3` stencil on a
COLLAPSE-SELECTED subset of PARTICLES. A6 reduces cost a different way -- evaluating a WIDER
(`w=6`) stencil on a fixed, data-independent SUBSET of OFFSETS, uniformly for every particle.
Without A6, A3's own gain is unattributable: it could be "gating finds the particles that
matter" (the claim) or merely "using fewer offsets/pairs is fine in general" (a confound this arm
isolates and rules out or confirms).

Subsampling rule: keep an offset in the outer shell (Chebyshev distance in (w_dense, w_shell])
iff ALL THREE integer components are divisible by `stride` (a fixed spatial decimation lattice,
chosen without reference to any particle data -- purely geometric, hence cosmology-independent by
construction, sec 5.3's own table entry for A6). This selection rule is, critically, INVARIANT
under negation (`(-a) mod n == 0 <=> a mod n == 0` for any integer `a`, any positive integer
`n`), so if offset `s` is kept, `-s` is too -- the FULL symmetric-offset-pair momentum-
conservation argument (`short_range_lagrangian.py`'s own docstring: every unordered pair
contributes `+contrib` to one particle and `-contrib` to the other, cancelling exactly in the sum)
carries over UNCHANGED to this subsampled shell, since every kept offset shares one common scalar
reweight factor (`shell_weight`, offset-independent) that factors out of the cancellation.
Reweighting `shell_weight = n_shell_total / n_shell_kept` makes the subsampled shell's sum an
unbiased estimator of the full shell's sum in the ensemble sense (uniform decimation of an
approximately locally-homogeneous force field), not an exact per-particle equality -- exactly the
caveat the design brief's own sec 7.1 flags ("unbiased if the subsampling weights are right").
"""
import jax
import jax.numpy as jnp
import numpy as onp

from short_range_lagrangian import offsets_for_width, NUMERICAL_FLOOR


def two_tier_offsets(w_dense=2, w_shell=6, stride=2):
    """Returns (dense (n_dense,3), shell_kept (n_shell_kept,3), shell_weight (scalar),
    n_shell_total, n_shell_kept) -- all plain numpy, static/data-independent."""
    dense = offsets_for_width(w_dense)
    full = offsets_for_width(w_shell)
    cheb = onp.max(onp.abs(full), axis=-1)
    shell = full[cheb > w_dense]
    keep_mask = onp.all(onp.mod(shell, stride) == 0, axis=-1)
    shell_kept = shell[keep_mask]
    n_shell_total = int(shell.shape[0])
    n_shell_kept = int(shell_kept.shape[0])
    shell_weight = (n_shell_total / n_shell_kept) if n_shell_kept > 0 else 1.0  # empty shell
    # (w_shell==w_dense, HC10's own zero-limit case): weight is irrelevant since there is nothing
    # to weight, but division by zero must not raise.
    return dense, shell_kept, shell_weight, n_shell_total, n_shell_kept


def short_range_force_two_tier(x_grid, boxsize, dx_mesh, r_arr_ext, delta_f_ext, w_dense=2,
                               w_shell=6, stride=2, eps=NUMERICAL_FLOOR, unroll=1):
    """Mirrors `short_range_lagrangian.short_range_force`'s own scan-over-offsets structure
    exactly, with one extra per-offset scalar WEIGHT (1.0 for the dense w=2 cube, `shell_weight`
    for the kept shell offsets) multiplying each contribution before accumulation."""
    dense, shell_kept, shell_weight, n_shell_total, n_shell_kept = two_tier_offsets(
        w_dense, w_shell, stride)
    offsets_np = onp.concatenate([dense, shell_kept], axis=0)
    weights_np = onp.concatenate(
        [onp.ones(dense.shape[0]), onp.full(shell_kept.shape[0], shell_weight)])

    offsets = jnp.asarray(offsets_np)
    weights = jnp.asarray(weights_np, dtype=x_grid.dtype)
    r_arr_ext = jnp.asarray(r_arr_ext, dtype=x_grid.dtype)
    delta_f_ext = jnp.asarray(delta_f_ext, dtype=x_grid.dtype)
    boxsize = jnp.asarray(boxsize, dtype=x_grid.dtype)
    eps = jnp.asarray(eps, dtype=x_grid.dtype)

    def body(acc, s_and_w):
        s, wgt = s_and_w
        x_shifted = jnp.roll(x_grid, shift=(-s[0], -s[1], -s[2]), axis=(0, 1, 2))
        dx_vec = x_shifted - x_grid
        dx_vec = dx_vec - boxsize * jnp.round(dx_vec / boxsize)
        r2 = jnp.sum(dx_vec ** 2, axis=-1) + eps ** 2
        r = jnp.sqrt(r2)
        delta_f_val = jnp.interp(r, r_arr_ext, delta_f_ext)
        contrib = -wgt * delta_f_val[..., None] * (dx_vec / r[..., None])
        return acc + contrib, None

    F_short_grid, _ = jax.lax.scan(body, jnp.zeros_like(x_grid), (offsets, weights), unroll=unroll)
    n_offsets_used = offsets.shape[0]
    n_offsets_full_w6 = offsets_for_width(w_shell).shape[0]
    return F_short_grid, n_offsets_used, n_offsets_full_w6


if __name__ == "__main__":
    import time
    jax.config.update("jax_enable_x64", True)

    # Report the offset-count cost reduction the two-tier design buys, at the brief's own w_shell=6.
    for stride in (1, 2, 3):
        dense, shell_kept, shell_weight, n_shell_total, n_shell_kept = two_tier_offsets(
            w_dense=2, w_shell=6, stride=stride)
        n_used = dense.shape[0] + shell_kept.shape[0]
        n_full = offsets_for_width(6).shape[0]
        print(f"stride={stride}: n_dense={dense.shape[0]}, n_shell_kept={n_shell_kept}/"
             f"{n_shell_total} (weight={shell_weight:.3f}), total_used={n_used} vs "
             f"full-w=6={n_full} ({100*n_used/n_full:.1f}%)")

    # HC7 (partial): momentum exactness of the two-tier construction, on a small clustered grid +
    # a real (but toy-shaped) monotone Delta_F table -- same self-test convention as gated_stencil.py.
    res = 16
    boxsize = 32.0
    dx_mesh = boxsize / res
    rng = onp.random.default_rng(0)
    idx_grid = onp.arange(res) * dx_mesh
    qx, qy, qz = onp.meshgrid(idx_grid, idx_grid, idx_grid, indexing="ij")
    q = onp.stack([qx, qy, qz], axis=-1)
    disp = rng.normal(scale=0.3, size=q.shape)
    x_grid = jnp.asarray((q + disp) % boxsize)

    r_arr_ext = onp.linspace(0.001, 4 * dx_mesh, 200)
    delta_f_ext = -1.0 / (r_arr_ext + 0.1) ** 2
    delta_f_ext = onp.where(r_arr_ext > 3 * dx_mesh, 0.0, delta_f_ext)

    F_short, n_used, n_full = short_range_force_two_tier(
        x_grid, boxsize, dx_mesh, r_arr_ext, delta_f_ext, w_dense=2, w_shell=6, stride=2)
    mean_F = jnp.mean(F_short.reshape(-1, 3), axis=0)
    rms_F = jnp.sqrt(jnp.mean(F_short.reshape(-1, 3) ** 2))
    ratio = float(jnp.linalg.norm(mean_F) / rms_F)
    print(f"HC7 (partial, A6 two-tier): |mean(F_short)|/RMS(F_short) = {ratio:.3e} "
         f"(gate: <1e-15), n_offsets_used={n_used}, n_full_w6={n_full}")
    assert ratio < 1e-10, "A6's two-tier stencil does not conserve momentum exactly"

    # HC8 (partial): gradient finiteness through the two-tier stencil, incl. a coincident pair
    x_grid2 = x_grid.at[0, 0, 0].set(x_grid[0, 0, 1])
    def loss_fn(xg):
        F, _, _ = short_range_force_two_tier(xg, boxsize, dx_mesh, r_arr_ext, delta_f_ext,
                                             w_dense=2, w_shell=6, stride=2)
        return jnp.sum(F ** 2)
    g = jax.grad(loss_fn)(x_grid2)
    print(f"HC8 (partial, A6): grad finite = {bool(jnp.all(jnp.isfinite(g)))}")
    assert jnp.all(jnp.isfinite(g))

    # HC5 (partial): timing at a more realistic (but still single-GPU-cheap) scale
    res_t = 128
    boxsize_t = res_t * dx_mesh
    x_t = jnp.asarray(rng.uniform(0, boxsize_t, size=(res_t, res_t, res_t, 3)))
    f_jit = jax.jit(lambda xg: short_range_force_two_tier(
        xg, boxsize_t, dx_mesh, r_arr_ext, delta_f_ext, w_dense=2, w_shell=6, stride=2)[0])
    out = f_jit(x_t); jax.block_until_ready(out)
    t0 = time.time()
    out = f_jit(x_t); jax.block_until_ready(out)
    print(f"HC5 (partial): two-tier (stride=2) on {res_t}^3 grid: {time.time()-t0:.4f}s/call (warm)")

    print("DONE")
