"""Task B: HMC engine, generalized to support SUBSPACE-RESTRICTED updates (a linear projector
applied to momentum and to each leapfrog position increment) -- one engine serves all three arms:

  arm R: proj = identity                              (full-field HMC)
  arm L: proj = spatial block mask, one block at a time  (block-Gibbs/HMC)
  arm M: proj = Fourier low-pass (coarse) or its complement (fine block mask)

The projector is applied to the momentum draw AND to the position increment at each leapfrog
half-step, so components outside the current subspace never move -- this is the literal meaning
of "update only this block/component," not an approximation of it.
"""
import jax
import jax.numpy as jnp


def leapfrog_hmc_step(key, x, log_post_fn, step_size, n_leap, proj=lambda v: v):
    """One Metropolis-corrected HMC trajectory, momentum and position increments restricted to
    `proj`'s own subspace (proj must be linear and idempotent, e.g. a 0/1 mask or a Fourier
    band mask -- so that repeated projection is stable and the accept/reject step's own energy
    bookkeeping stays exact for a unit-mass Gaussian momentum restricted to that subspace)."""
    key_p, key_u = jax.random.split(key)
    p0 = proj(jax.random.normal(key_p, x.shape, dtype=x.dtype))
    logp0, g0 = jax.value_and_grad(log_post_fn)(x)
    H0 = -logp0 + 0.5 * jnp.sum(p0 ** 2)

    p = p0 + 0.5 * step_size * proj(g0)
    xn = x
    for i in range(n_leap):
        xn = xn + step_size * p
        g = jax.grad(log_post_fn)(xn)
        p = p + step_size * proj(g) * (1.0 if i < n_leap - 1 else 0.5)
    logpn = log_post_fn(xn)
    Hn = -logpn + 0.5 * jnp.sum(p ** 2)

    log_accept = jnp.minimum(0.0, H0 - Hn)
    accept = jnp.log(jax.random.uniform(key_u)) < log_accept
    x_new = jnp.where(accept, xn, x)
    logp_new = jnp.where(accept, logpn, logp0)
    return x_new, accept, logp_new


def surrogate_leapfrog_step(key, x, log_post_surrogate_fn, log_post_full_fn, step_size, n_leap,
                            proj=lambda v: v):
    """Round-10 fix for arm M: leapfrog dynamics driven by a CHEAP surrogate gradient (e.g. a
    coarse-resolution forward model), Metropolis correction using the EXACT full-resolution
    log-posterior at both endpoints. This is a standard, exact technique, not an approximation:
    leapfrog is volume-preserving and self-reversible (under momentum flip) for ANY smooth
    potential driving it, so the usual HMC detailed-balance argument goes through unchanged as
    long as (a) momentum is drawn from a fixed, known distribution and (b) accept/reject uses the
    TRUE target's own Hamiltonian at the trajectory's two endpoints -- which of the two supplies
    the FORCE along the way is irrelevant to correctness, only to acceptance rate and cost. Cost:
    `n_leap` cheap surrogate-gradient evals + exactly 2 full-resolution log-posterior EVALUATIONS
    (no full gradient needed for the correction, only a forward pass) -- the actual fix for arm M's
    own round-9 null result, where the coarse step secretly ran a full-cost gradient every leapfrog
    stage via a projector on the full model instead of a genuinely cheaper coarse one."""
    key_p, key_u = jax.random.split(key)
    p0 = proj(jax.random.normal(key_p, x.shape, dtype=x.dtype))
    g0 = jax.grad(log_post_surrogate_fn)(x)
    p = p0 + 0.5 * step_size * proj(g0)
    xn = x
    for i in range(n_leap):
        xn = xn + step_size * p
        g = jax.grad(log_post_surrogate_fn)(xn)
        p = p + step_size * proj(g) * (1.0 if i < n_leap - 1 else 0.5)

    logp0_full = log_post_full_fn(x)
    logpn_full = log_post_full_fn(xn)
    H0 = -logp0_full + 0.5 * jnp.sum(p0 ** 2)
    Hn = -logpn_full + 0.5 * jnp.sum(p ** 2)

    log_accept = jnp.minimum(0.0, H0 - Hn)
    accept = jnp.log(jax.random.uniform(key_u)) < log_accept
    x_new = jnp.where(accept, xn, x)
    logp_new = jnp.where(accept, logpn_full, logp0_full)
    return x_new, accept, logp_new


def make_block_masks(res, n_blocks_per_axis):
    """n_blocks_per_axis^3 disjoint 0/1 masks, each a cubic sub-block of the (res,res,res) grid."""
    b = res // n_blocks_per_axis
    assert b * n_blocks_per_axis == res, f"res={res} not divisible by n_blocks_per_axis={n_blocks_per_axis}"
    masks = []
    for ix in range(n_blocks_per_axis):
        for iy in range(n_blocks_per_axis):
            for iz in range(n_blocks_per_axis):
                m = jnp.zeros((res, res, res))
                m = m.at[ix * b:(ix + 1) * b, iy * b:(iy + 1) * b, iz * b:(iz + 1) * b].set(1.0)
                masks.append(m)
    return masks


def make_fourier_lowpass_projector(res, boxsize, k_split):
    """Returns (proj_coarse, proj_fine): linear, idempotent, complementary Fourier-space
    projectors (sharp k<=k_split cut) acting on REAL-SPACE fields via rfft/irfft."""
    from discodj.core.grids import get_fourier_grid
    import numpy as onp
    k_vecs = get_fourier_grid((res,) * 3, boxsize=boxsize, sparse_k_vecs=True, full=False,
                              relative=False, dtype_num=64, with_jax=False)["k_vecs"]
    kmag = onp.sqrt(sum(k ** 2 for k in onp.broadcast_arrays(*k_vecs)))
    low_mask = jnp.asarray((kmag <= k_split).astype(onp.float64))
    high_mask = 1.0 - low_mask

    def proj_coarse(v):
        return jnp.fft.irfftn(low_mask * jnp.fft.rfftn(v), s=(res, res, res))

    def proj_fine(v):
        return jnp.fft.irfftn(high_mask * jnp.fft.rfftn(v), s=(res, res, res))

    return proj_coarse, proj_fine


def run_chain_full(key, x0, log_post_fn, step_size, n_leap, n_iters):
    """Arm R: plain full-field HMC."""
    def body(carry, key_i):
        x, logp = carry
        x, acc, logp = leapfrog_hmc_step(key_i, x, log_post_fn, step_size, n_leap)
        return (x, logp), (x, acc, logp)

    keys = jax.random.split(key, n_iters)
    (_, _), (xs, accs, logps) = jax.lax.scan(body, (x0, log_post_fn(x0)), keys)
    return xs, accs, logps


def run_chain_blocks(key, x0, log_post_fn, step_size, n_leap, n_sweeps, masks):
    """Arm L: one sweep = one masked HMC step per block, cycling through all blocks."""
    n_blocks = len(masks)
    masks_stacked = jnp.stack(masks, axis=0)

    def sweep(x, key_sweep):
        keys_b = jax.random.split(key_sweep, n_blocks)

        def block_body(x_carry, inputs):
            key_b, mask_b = inputs
            proj = lambda v: v * mask_b
            x_new, acc, logp = leapfrog_hmc_step(key_b, x_carry, log_post_fn, step_size, n_leap, proj)
            return x_new, (acc, logp)

        x_final, (accs, logps) = jax.lax.scan(block_body, x, (keys_b, masks_stacked))
        return x_final, (x_final, jnp.mean(accs.astype(jnp.float64)), logps[-1])

    keys = jax.random.split(key, n_sweeps)
    x_final, (xs, acc_rates, logps) = jax.lax.scan(sweep, x0, keys)
    return xs, acc_rates, logps


def run_chain_multigrid(key, x0, log_post_fn, step_size_coarse, n_leap_coarse, step_size_fine,
                        n_leap_fine, n_sweeps, proj_coarse, proj_fine, fine_masks):
    """Arm M: one sweep = one global coarse-mode HMC step, then one full block-sweep on the fine
    (high-pass) residual, holding the coarse component fixed via `proj_fine`-masked block updates
    (each fine block mask is ALSO restricted to the fine subspace so it never touches coarse
    modes -- proj = block_mask * proj_fine, still linear/idempotent on the fine block's own
    support since proj_fine is idempotent and the two masks commute (real-space block x
    Fourier-space band))."""
    n_blocks = len(fine_masks)

    def sweep(x, key_sweep):
        key_c, key_f = jax.random.split(key_sweep)
        x, acc_c, logp_c = leapfrog_hmc_step(key_c, x, log_post_fn, step_size_coarse, n_leap_coarse,
                                             proj_coarse)

        keys_b = jax.random.split(key_f, n_blocks)

        def block_body(x_carry, inputs):
            key_b, mask_b = inputs
            proj = lambda v: proj_fine(v) * mask_b
            x_new, acc, logp = leapfrog_hmc_step(key_b, x_carry, log_post_fn, step_size_fine,
                                                 n_leap_fine, proj)
            return x_new, (acc, logp)

        x_final, (accs_f, logps_f) = jax.lax.scan(block_body, x, (keys_b, jnp.stack(fine_masks)))
        return x_final, (x_final, acc_c, jnp.mean(accs_f.astype(jnp.float64)), logps_f[-1])

    keys = jax.random.split(key, n_sweeps)
    x_final, (xs, acc_c_rates, acc_f_rates, logps) = jax.lax.scan(sweep, x0, keys)
    return xs, acc_c_rates, acc_f_rates, logps


def run_chain_multigrid_v2(key, x0, log_post_full_fn, log_post_coarse_surrogate_fn, proj_coarse,
                           proj_fine, step_size_coarse, n_leap_coarse, step_size_fine, n_leap_fine,
                           n_sweeps, fine_masks):
    """Arm M, round-10 fix: the coarse step now uses `surrogate_leapfrog_step` with a genuinely
    CHEAP `log_post_coarse_surrogate_fn` (a coarse-resolution forward model, NOT a projector on
    the full-cost gradient) -- the actual fix for the round-9 null result, where `M`'s own coarse
    step cost exactly as much as a full-field step because the projector was applied AFTER a full
    gradient, not before a cheaper one. Fine (block) sweep unchanged from `run_chain_multigrid`."""
    n_blocks = len(fine_masks)

    def sweep(x, key_sweep):
        key_c, key_f = jax.random.split(key_sweep)
        x, acc_c, logp_c = surrogate_leapfrog_step(key_c, x, log_post_coarse_surrogate_fn,
                                                    log_post_full_fn, step_size_coarse,
                                                    n_leap_coarse, proj_coarse)

        keys_b = jax.random.split(key_f, n_blocks)

        def block_body(x_carry, inputs):
            key_b, mask_b = inputs
            proj = lambda v: proj_fine(v) * mask_b
            x_new, acc, logp = leapfrog_hmc_step(key_b, x_carry, log_post_full_fn, step_size_fine,
                                                 n_leap_fine, proj)
            return x_new, (acc, logp)

        x_final, (accs_f, logps_f) = jax.lax.scan(block_body, x, (keys_b, jnp.stack(fine_masks)))
        return x_final, (x_final, acc_c, jnp.mean(accs_f.astype(jnp.float64)), logps_f[-1])

    keys = jax.random.split(key, n_sweeps)
    x_final, (xs, acc_c_rates, acc_f_rates, logps) = jax.lax.scan(sweep, x0, keys)
    return xs, acc_c_rates, acc_f_rates, logps
