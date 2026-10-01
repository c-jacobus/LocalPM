"""GPU-resident (jax.numpy) version of lightcone_selection.select_lightcone_shell -- identical
math, ported from onp to jnp so the selection step runs on-device instead of round-tripping every
BullFrog step's position array to host memory first. Pure implementation change, verified to match
the original CPU/numpy function exactly before use in any timed/production path (see
verify_selection_jax.py)."""
import jax.numpy as jnp


def select_lightcone_shell_jax(a_arr, pos_arr, comoving_dist_fn, observer_pos, global_offset=None):
    """
    :param a_arr: (n_snap,) jnp array, STRICTLY INCREASING
    :param pos_arr: (n_snap, n_part, 3) jnp array, chunk-LOCAL comoving coordinates
    :param comoving_dist_fn: vectorized forward z -> Mpc/h function (must accept/return jnp arrays)
    :param observer_pos: (3,) GLOBAL observer position (Mpc/h)
    :param global_offset: (3,) added to every snapshot's "pos"; default zeros
    :return: dict of jnp arrays, same keys/semantics as select_lightcone_shell
    """
    global_offset = jnp.zeros(3) if global_offset is None else jnp.asarray(global_offset, dtype=jnp.float64)
    pos_arr = pos_arr + global_offset[None, None, :]
    n_snap, n_part, _ = pos_arr.shape

    z_arr = 1.0 / a_arr - 1.0
    r_shell_arr = comoving_dist_fn(z_arr)

    r_particle = jnp.linalg.norm(pos_arr - jnp.asarray(observer_pos, dtype=jnp.float64)[None, None, :], axis=-1)
    f = r_particle - r_shell_arr[:, None]

    crossed_per_snap = f >= 0.0
    ever_crossed = crossed_per_snap.any(axis=0)
    idx_hi = jnp.argmax(crossed_per_snap, axis=0)
    idx_hi = jnp.clip(idx_hi, 1, n_snap - 1)
    idx_lo = idx_hi - 1

    part_idx = jnp.arange(n_part)
    f_lo, f_hi = f[idx_lo, part_idx], f[idx_hi, part_idx]
    denom = f_hi - f_lo
    denom_safe = jnp.where(jnp.abs(denom) < 1e-300, 1.0, denom)
    t = jnp.clip(-f_lo / denom_safe, 0.0, 1.0)

    a_lo, a_hi = a_arr[idx_lo], a_arr[idx_hi]
    a_cross = a_lo + t * (a_hi - a_lo)

    pos_lo, pos_hi = pos_arr[idx_lo, part_idx], pos_arr[idx_hi, part_idx]
    pos_cross = pos_lo + t[:, None] * (pos_hi - pos_lo)

    return dict(pos_global=pos_cross, a_cross=a_cross, z_cross=1.0 / a_cross - 1.0, crossed=ever_crossed)
