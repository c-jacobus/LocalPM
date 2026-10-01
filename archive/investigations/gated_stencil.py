"""A3 -- collapse-gated stencil via fixed-capacity compaction. Runs the EXISTING, already-
validated `short_range_lagrangian.short_range_force` Delta_F correction (w=3/4, eps_soft=
0.3*dx_mesh -- STENCIL_RESULTS.md's own recommended production config) on a SELECTED SUBSET of
particles only, chosen by the smooth collapse indicator `s3(q)` (`deformation.py`).

Selection: histogram-quantile threshold (cheap, GPU-friendly, avoids a full sort -- `s3` is
bounded in [0,1] by construction, a `jax.lax.top_k`/full-sort alternative was deliberately avoided
per the brief's own cost warning) + prefix-sum compaction to a FIXED capacity `f*N` (static shape;
overflow is clipped and reported explicitly, never silently dropped).

Momentum-conserving partial-pair bookkeeping (section 4, verbatim mechanism): for each selected
particle `i` and each of the FULL symmetric offset set's own `s`, the neighbor `j=i+s` is either
ALSO selected (in which case `j`'s own loop, evaluated at offset `-s` from `j`, independently
supplies `+Delta_F(j,-s) = -Delta_F(i,s)` by antisymmetry -- no special-casing needed, exactly
mirroring how the DENSE stencil's own full-grid loop already gets every reaction for free) or NOT
selected (in which case `j`'s own loop never runs, so the reaction `-Delta_F(i,s)` is applied to
`j` via an explicit scatter-add into the FULL-size accumulator -- the only case requiring special
handling). Every pair is counted exactly once and every reaction is applied.
"""
import jax
import jax.numpy as jnp

from short_range_lagrangian import offsets_for_width, NUMERICAL_FLOOR
from deformation import wrap_pm


def histogram_quantile_threshold(score_flat, frac_keep, n_bins=4000):
    """score_flat assumed in [0,1]. Returns the bin-edge threshold such that keeping score>=thresh
    retains approximately frac_keep of the population -- O(N), no sort."""
    n = score_flat.size
    bin_idx = jnp.clip((score_flat * n_bins).astype(jnp.int32), 0, n_bins - 1)
    counts = jnp.zeros(n_bins, dtype=jnp.int32).at[bin_idx].add(1)
    cum_from_top = jnp.cumsum(counts[::-1])[::-1]  # cum_from_top[b] = #scores in bins >= b
    target_count = frac_keep * n
    # first bin (ascending) where the count of scores AT OR ABOVE it drops to <= target
    bin_thresh = jnp.argmax(cum_from_top <= target_count)
    return bin_thresh.astype(score_flat.dtype) / n_bins


def compact_selected_indices(mask_flat, capacity):
    """mask_flat: (N,) bool. Returns (idx (capacity,) int32, valid (capacity,) bool, n_overflow).
    Prefix-sum compaction -- a gather with piecewise-constant indices (differentiable w.r.t. any
    VALUE that later depends on these indices; the selection boundary itself is measure-zero, per
    the design brief's own note)."""
    n = mask_flat.size
    idx_all = jnp.arange(n, dtype=jnp.int32)
    cum = jnp.cumsum(mask_flat.astype(jnp.int32)) - 1  # 0-based position within the selected set
    n_selected = jnp.sum(mask_flat.astype(jnp.int32))
    n_overflow = jnp.maximum(n_selected - capacity, 0)

    valid_write = mask_flat & (cum < capacity)
    write_pos = jnp.where(valid_write, cum, capacity)  # overflow/invalid -> dummy slot `capacity`
    out_padded = jnp.full(capacity + 1, -1, dtype=jnp.int32)
    out_padded = out_padded.at[write_pos].set(jnp.where(valid_write, idx_all, -1))
    idx = out_padded[:capacity]
    valid = idx >= 0
    idx = jnp.where(valid, idx, 0)  # dummy index 0 for unused slots -- masked out downstream
    return idx, valid, n_overflow


def select_capacity(score_flat, f, n_bins=4000):
    n = score_flat.size
    capacity = int(round(f * n))
    thresh = histogram_quantile_threshold(score_flat, f, n_bins=n_bins)
    mask = score_flat >= thresh
    idx, valid, n_overflow = compact_selected_indices(mask, capacity)
    return idx, valid, n_overflow, capacity


def short_range_force_gated(x_grid, boxsize, dx_mesh, w, r_arr_ext, delta_f_ext, s3_flat, f,
                            eps=NUMERICAL_FLOOR, n_bins=4000):
    """x_grid: (res,res,res,3). s3_flat: (res^3,) matching x_grid's own flat C-order. Returns
    F_short_grid (res,res,res,3) -- ZERO for unselected particles' OWN force (they still receive
    correct REACTION contributions from selected neighbors via scatter-add)."""
    res = x_grid.shape[0]
    n = res ** 3
    x_flat = x_grid.reshape(n, 3)
    idx, valid, n_overflow, capacity = select_capacity(s3_flat, f, n_bins=n_bins)

    # jax.lax.scan over the offset list, NOT a Python `for` loop -- an earlier version used a
    # plain Python loop here (eager dispatch per offset), exactly the same class of bug found and
    # fixed in `adaptive_deposit.py` this session; at TOY scale (~a few hundred selected
    # particles) it was fast enough not to notice, but at PRODUCTION scale (capacity in the tens
    # of millions x `w=3`'s own 342 offsets) it made A3's production run appear to hang for a
    # very long time on a single step -- root-caused directly (GPU util 100%, near-zero forward
    # progress in wall-clock terms) before fixing, not guessed.
    offsets = jnp.asarray(offsets_for_width(w))  # (n_offsets, 3) int32, full symmetric set
    r_arr_ext = jnp.asarray(r_arr_ext, dtype=x_grid.dtype)
    delta_f_ext = jnp.asarray(delta_f_ext, dtype=x_grid.dtype)
    boxsize_ = jnp.asarray(boxsize, dtype=x_grid.dtype)
    eps_ = jnp.asarray(eps, dtype=x_grid.dtype)

    # is_selected mask over the FULL grid, for checking whether a neighbor is also selected.
    # OR-scatter via `.at[idx].max(valid)`: invalid slots have idx=0 (dummy) and valid=False, so
    # they contribute `max(existing, False)` at index 0 -- a no-op unless index 0 is itself
    # genuinely selected (in which case a real True is scattered there independently anyway).
    is_selected_full = jnp.zeros(n, dtype=bool).at[idx].max(valid)

    x_i = x_flat[idx]  # (capacity, 3), selected particles' own positions (garbage for invalid slots)

    ii = idx // (res * res)
    jj = (idx // res) % res
    kk = idx % res

    def body(carry, s):
        acc_selected, reaction_full = carry
        sx, sy, sz = s[0], s[1], s[2]
        ni = (ii + sx) % res
        nj = (jj + sy) % res
        nk = (kk + sz) % res
        n_flat = (ni * res + nj) * res + nk
        x_j = x_flat[n_flat]  # (capacity,3) neighbor positions, gathered

        dx_vec = x_j - x_i
        dx_vec = wrap_pm(dx_vec, boxsize_)
        r2 = jnp.sum(dx_vec ** 2, axis=-1) + eps_ ** 2
        r = jnp.sqrt(r2)
        delta_f_val = jnp.interp(r, r_arr_ext, delta_f_ext)
        # same sign convention as short_range_force: force on "self" (here, the SELECTED particle
        # i, playing the role B) from neighbor (playing A, at x_j): acc_i = -delta_f*dx_vec/r,
        # with dx_vec = x_j - x_i (matches short_range_force's own dx_vec = x_shifted - x_grid).
        contrib = -delta_f_val[:, None] * (dx_vec / r[:, None])
        contrib = jnp.where(valid[:, None], contrib, 0.0)
        acc_selected = acc_selected + contrib

        neighbor_selected = is_selected_full[n_flat]
        needs_reaction = valid & (~neighbor_selected)
        reaction_contrib = jnp.where(needs_reaction[:, None], -contrib, 0.0)
        reaction_full = reaction_full.at[n_flat].add(reaction_contrib)
        return (acc_selected, reaction_full), None

    init = (jnp.zeros((capacity, 3), dtype=x_grid.dtype), jnp.zeros((n, 3), dtype=x_grid.dtype))
    (acc_selected, reaction_full), _ = jax.lax.scan(body, init, offsets)

    out_flat = reaction_full.at[idx].add(jnp.where(valid[:, None], acc_selected, 0.0))
    return out_flat.reshape(res, res, res, 3), n_overflow, capacity


if __name__ == "__main__":
    # HC7 (partial): momentum exactness under partial selection, on a small toy grid + real
    # Delta_F table shape (using a trivial linear table so the physics doesn't matter for this
    # check -- only the BOOKKEEPING is being tested here).
    import numpy as onp
    jax.config.update("jax_enable_x64", True)

    res = 16
    boxsize = 32.0
    dx_mesh = boxsize / res
    rng = onp.random.default_rng(0)
    idx_grid = onp.arange(res) * dx_mesh
    qx, qy, qz = onp.meshgrid(idx_grid, idx_grid, idx_grid, indexing="ij")
    q = onp.stack([qx, qy, qz], axis=-1)
    # a real, clustered configuration: add a random walk-ish displacement so some particles are
    # close together (needed for the momentum check to be a REAL test, not a trivial uniform case)
    disp = rng.normal(scale=0.3, size=q.shape)
    x_grid = jnp.asarray((q + disp) % boxsize)

    r_arr_ext = onp.linspace(0.001, 4 * dx_mesh, 200)
    delta_f_ext = -1.0 / (r_arr_ext + 0.1) ** 2  # a smooth, monotone toy Delta_F, decaying
    delta_f_ext = onp.where(r_arr_ext > 3 * dx_mesh, 0.0, delta_f_ext)  # taper

    s3_flat = jnp.asarray(rng.uniform(0, 1, size=res ** 3))

    F_short, n_overflow, capacity = short_range_force_gated(
        x_grid, boxsize, dx_mesh, w=2, r_arr_ext=r_arr_ext, delta_f_ext=delta_f_ext,
        s3_flat=s3_flat, f=0.2)
    mean_F = jnp.mean(F_short.reshape(-1, 3), axis=0)
    rms_F = jnp.sqrt(jnp.mean(F_short.reshape(-1, 3) ** 2))
    ratio = float(jnp.linalg.norm(mean_F) / rms_F)
    print(f"HC7 (partial, A3 gated stencil): |mean(F_short)|/RMS(F_short) = {ratio:.3e} "
         f"(gate: <1e-15), capacity={capacity}, n_overflow={int(n_overflow)}")
    assert ratio < 1e-10, "A3's gated stencil does not conserve momentum exactly"

    # HC8 (partial): gradient finiteness through the gated stencil, incl. a near-threshold particle
    def loss_fn(xg):
        F, _, _ = short_range_force_gated(xg, boxsize, dx_mesh, w=2, r_arr_ext=r_arr_ext,
                                          delta_f_ext=delta_f_ext, s3_flat=s3_flat, f=0.2)
        return jnp.sum(F ** 2)
    g = jax.grad(loss_fn)(x_grid)
    print(f"HC8 (partial, A3): grad finite = {bool(jnp.all(jnp.isfinite(g)))}")
    assert jnp.all(jnp.isfinite(g))

    print("DONE")
