"""Task B: log_prior (FFT-diagonal, exact) + log_likelihood (Gaussian on final density) +
log_posterior, built on top of `sampler_premise_forward.get_forward`.

log_prior normalization verified empirically (not assumed): drawing 200 realizations via
DISCO-DJ's own `with_ics(...)`, `mean(|rfft(delta)|^2)` matches `P(k)*(res^6/boxsize^3)` to
<0.2% per k-bin (sampling-noise-limited) -- confirms `Var(delta_hat(k)) = P(k)*res^6/boxsize^3` is
the right normalization for this project's own rfft/grid convention, not derived from a textbook
formula alone.

Multiplicity weight for the rfft half-spectrum: 2 for every mode except kz=0 and kz=Nyquist
(standard convention; the residual measure-zero self-conjugate corner points at kz in {0,Nyq} AND
kx,ky in {0,Nyq} are not specially handled -- negligible for a sampler-mixing experiment, verified
not to matter via the E[log_prior]~=-0.5*d.o.f. sanity check below).
"""
from hyppm._optional import optional as _optional  # DISCO-DJ is optional: legacy paths only (hyppm/_optional.py)
import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

DiscoDJ = _optional('discodj', 'DiscoDJ')
get_fourier_grid = _optional('discodj.core.grids', 'get_fourier_grid')

from hyppm.inference import sampler_premise_forward as spf
from hyppm.inference.sampler_premise_forward import get_forward


def build_p_target_grid(res, boxsize):
    """Uses `spf.COSMO_KWARGS` (the MODULE, referenced at call time), not a by-value import --
    fixes a real, previously-uncaught bug (SMOOTHED_LPT_MESH.md sec 2.2): the old
    `from sampler_premise_forward import get_forward, COSMO_KWARGS` bound this file's OWN
    `COSMO_KWARGS` name to whatever `sampler_premise_forward.COSMO_KWARGS` was AT IMPORT TIME --
    since every Abacus-track caller imports this module before ever calling
    `abacus_ic_recovery_test.patch_abacus_cosmology()`, the prior's own target-P(k) grid has
    silently used the DEFAULT (non-Abacus) cosmology in every Abacus-track run to date, making the
    prior inconsistent with the (correctly-patched) forward model. Numerically small at the
    Abacus cosmology specifically (sigma8 0.8079 vs default 0.8105), but a real correctness gap."""
    dj0 = (DiscoDJ(dim=3, res=res, boxsize=boxsize, cosmo=spf.COSMO_KWARGS, precision="double")
          .with_timetables().with_linear_ps(transfer_function="Eisenstein-Hu"))
    k_vecs = get_fourier_grid((res,) * 3, boxsize=boxsize, sparse_k_vecs=True, full=False,
                             relative=False, dtype_num=64, with_jax=False)["k_vecs"]
    kmag = onp.sqrt(sum(k ** 2 for k in onp.broadcast_arrays(*k_vecs)))
    p_target = onp.asarray(dj0.evaluate_linear_ps(1.0, jnp.asarray(kmag)))
    p_target = onp.where(kmag > 0, p_target, onp.inf)  # k=0: excluded from the prior sum (mean mode)
    weight = onp.full(kmag.shape, 2.0)
    weight[..., 0] = 1.0
    weight[..., -1] = 1.0
    return jnp.asarray(p_target), jnp.asarray(weight)


def make_log_prior(res, boxsize):
    p_target_grid, weight = build_p_target_grid(res, boxsize)
    norm = res ** 6 / boxsize ** 3
    inv_var = weight / (p_target_grid * norm)

    def log_prior(delta_ini):
        fdelta = jnp.fft.rfftn(delta_ini)
        return -0.5 * jnp.sum(inv_var * jnp.abs(fdelta) ** 2)

    return log_prior


def make_log_posterior(res, boxsize, n_bullfrog_steps, data, noise_std):
    forward = get_forward(res, boxsize, n_bullfrog_steps)
    log_prior = make_log_prior(res, boxsize)

    def log_likelihood(delta_ini):
        fd = forward(delta_ini)
        return -0.5 * jnp.sum((fd - data) ** 2) / noise_std ** 2

    def log_posterior(delta_ini):
        return log_prior(delta_ini) + log_likelihood(delta_ini)

    return log_posterior, log_prior, log_likelihood, forward


def downsample_field(field, res_from, res_to):
    """Fourier-truncate (keep |k_i|<=Nyquist(res_to) per axis) then subsample to `res_to` --
    information-preserving for a field with no power above `res_to`'s own Nyquist (true by
    construction for `delta_coarse`, which is already Fourier low-pass masked at a `k_split` below
    that Nyquist)."""
    f = jnp.fft.rfftn(field)
    half = res_to // 2
    # keep low frequencies on the two full (non-rfft) axes (both +k and -k ends, wrapped rfftn
    # layout), and [0,half] on the rfft axis.
    f_lo = jnp.zeros((res_to, res_to, res_to // 2 + 1), dtype=f.dtype)
    f_lo = f_lo.at[:half, :half, :half + 1].set(f[:half, :half, :half + 1])
    f_lo = f_lo.at[:half, -half:, :half + 1].set(f[:half, -half:, :half + 1])
    f_lo = f_lo.at[-half:, :half, :half + 1].set(f[-half:, :half, :half + 1])
    f_lo = f_lo.at[-half:, -half:, :half + 1].set(f[-half:, -half:, :half + 1])
    scale = (res_to / res_from) ** 3  # rfftn/irfftn amplitude convention for a resolution change
    return jnp.fft.irfftn(f_lo, s=(res_to, res_to, res_to)) * scale


def make_coarse_surrogate_log_posterior(res_fine, res_coarse, boxsize, n_bullfrog_steps, data,
                                        noise_std, proj_coarse):
    """Round-10 fix for arm M: a genuinely CHEAP log-posterior surrogate for the coarse HMC step,
    using an independent, small-mesh forward model (`get_forward(res_coarse,...)`, its own cached
    jit) instead of a Fourier projector wrapped around the FULL-resolution gradient. `delta_coarse`
    (the sampler's own state, at full resolution but with zero power above `k_split`) is
    downsampled once per evaluation to `res_coarse` before the cheap forward model runs; `data` is
    downsampled ONCE, here, not per-call. The prior term is evaluated at FULL resolution directly
    (cheap, no forward model involved, and exact since delta_coarse has no high-k power to miss)."""
    coarse_forward = get_forward(res_coarse, boxsize, n_bullfrog_steps)
    log_prior_full = make_log_prior(res_fine, boxsize)
    data_coarse = downsample_field(data, res_fine, res_coarse)

    def log_post_coarse_surrogate(delta_ini):
        delta_coarse_fullres = proj_coarse(delta_ini)
        prior_term = log_prior_full(delta_coarse_fullres)
        delta_coarse_lowres = downsample_field(delta_coarse_fullres, res_fine, res_coarse)
        fd_coarse = coarse_forward(delta_coarse_lowres)
        lik_term = -0.5 * jnp.sum((fd_coarse - data_coarse) ** 2) / noise_std ** 2
        return prior_term + lik_term

    return log_post_coarse_surrogate


if __name__ == "__main__":
    RES, BOXSIZE = 32, 150.0
    log_prior = make_log_prior(RES, BOXSIZE)

    # sanity: E[log_prior(draw)] should be ~ -0.5 * (number of independent real dof) = -0.5*res^3
    # (up to the k=0 mode's own exclusion and O(1) edge-mode bookkeeping)
    dj0 = (DiscoDJ(dim=3, res=RES, boxsize=BOXSIZE, cosmo=spf.COSMO_KWARGS, precision="double")
          .with_timetables().with_linear_ps(transfer_function="Eisenstein-Hu"))
    vals = []
    for seed in range(30):
        dj = dj0.with_ics(white_noise_space="real", seed=seed, convert_to_numpy=True)
        k_vecs = get_fourier_grid((RES,) * 3, boxsize=BOXSIZE, sparse_k_vecs=True, full=False,
                                  relative=False, dtype_num=64, with_jax=False)["k_vecs"]
        fdelta = dj._ics["fphi"] * (-sum(k ** 2 for k in onp.broadcast_arrays(*k_vecs)))
        delta_ini = jnp.fft.irfftn(jnp.asarray(fdelta), s=(RES, RES, RES))
        vals.append(float(log_prior(delta_ini)))
    vals = onp.array(vals)
    expected = -0.5 * (RES ** 3 - 1)  # minus the excluded k=0 mode
    print(f"E[log_prior] measured = {vals.mean():.1f} +/- {vals.std() / onp.sqrt(len(vals)):.1f}  "
         f"(expected ~ {expected:.1f})")
