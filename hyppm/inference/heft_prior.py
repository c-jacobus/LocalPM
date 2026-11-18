"""PHASE_INFERENCE.md P2.2: the whitened prior for the HEFT/Quijote track.

`log_prior(delta) = -0.5*sum_k weight(k)*|rfft(delta)_k|^2/(P_lin(k)*norm)`, `norm=res^6/
boxsize^3` -- the SAME formula `sampler_premise_posterior.make_log_prior` already built and
empirically verified (200 realizations, `mean(|rfft(delta)|^2)` matches `P(k)*norm` to <0.2%),
rebuilt here (not imported) with `heft_common.QUIJOTE_COSMO_KWARGS` instead of that file's own
`sampler_premise_forward.COSMO_KWARGS` -- avoids the exact cross-track cosmology-mismatch bug
that file's own docstring warns about (silently using the wrong cosmology's own P(k) target).

Whitened variable (P2.2's own literal ask, "sample in x_k = s_k/sqrt(P_lin(k)) so the prior is
unit Gaussian and the mass matrix is identity"): `x_hat_k = s_hat_k * sqrt(inv_var(k))`, giving
`log_prior_whitened(x_hat) = -0.5*sum|x_hat_k|^2` -- a plain i.i.d. standard Gaussian on every
stored rfft entry's real and imaginary parts (Im forced to exactly 0 at the self-conjugate
boundary points, weight=1, matching a real-valued 1-dof mode there).

`draw_prior_s_hat` inverts this to sample a genuine `P_lin(k)`-consistent mock field: draw i.i.d.
N(0,1) per stored (re, im) entry (im=0 at the weight=1 boundary), map through
`x_hat_to_s_hat`. This is the correctly-scaled way to build P3's "self-consistent mock" data, and
also fixes a real confound flagged in PHASE_RESULTS.md's own P1.3 section: that diagnostic's own
test field was a plain N(0, 0.05^2) per-voxel draw, NOT actually a P_lin(k)-consistent sample.
"""
from hyppm._optional import optional as _optional  # DISCO-DJ is optional: legacy paths only (hyppm/_optional.py)
import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

DiscoDJ = _optional('discodj', 'DiscoDJ')
get_fourier_grid = _optional('discodj.core.grids', 'get_fourier_grid')


def build_p_lin_grid(res, boxsize, cosmo_kwargs):
    dj0 = (DiscoDJ(dim=3, res=res, boxsize=boxsize, cosmo=cosmo_kwargs, precision="double")
          .with_timetables().with_linear_ps(transfer_function="Eisenstein-Hu"))
    k_vecs = get_fourier_grid((res,) * 3, boxsize=boxsize, sparse_k_vecs=True, full=False,
                             relative=False, dtype_num=64, with_jax=False)["k_vecs"]
    kmag = onp.sqrt(sum(k ** 2 for k in onp.broadcast_arrays(*k_vecs)))
    p_lin = onp.asarray(dj0.evaluate_linear_ps(1.0, jnp.asarray(kmag)))
    p_lin = onp.where(kmag > 0, p_lin, onp.inf)   # k=0 (mean mode): excluded from the prior
    weight = onp.full(kmag.shape, 2.0)
    weight[..., 0] = 1.0
    weight[..., -1] = 1.0
    return jnp.asarray(p_lin), jnp.asarray(weight), kmag


def build_whitening_heft(res, boxsize, cosmo_kwargs):
    p_lin, weight, kmag = build_p_lin_grid(res, boxsize, cosmo_kwargs)
    norm = res ** 6 / boxsize ** 3
    inv_var = weight / (p_lin * norm)
    sqrt_inv_var = jnp.sqrt(inv_var)
    # k=0: inv_var=0 (p_lin=inf there) -- sqrt_inv_var=0, so x_hat_to_s_hat's own division needs
    # guarding (the mean mode is excluded from the prior/whitening; s_hat[0,0,0] passed through 0
    # would blow up under plain division by zero, so route k=0 as an identity map instead).
    is_k0 = jnp.asarray(kmag) == 0.0

    def s_hat_to_x_hat(s_hat):
        return jnp.where(is_k0, s_hat, s_hat * sqrt_inv_var)

    def x_hat_to_s_hat(x_hat):
        safe_sqrt_inv_var = jnp.where(is_k0, 1.0, sqrt_inv_var)
        return jnp.where(is_k0, x_hat, x_hat / safe_sqrt_inv_var)

    def log_prior_whitened(x_hat):
        return -0.5 * jnp.sum(jnp.where(is_k0, 0.0, jnp.abs(x_hat) ** 2))

    def draw_prior_s_hat(rng):
        """A draw from the whitened prior that is a VALID rfft of a real field.

        The previous version built `x_hat = re + 1j*im` entry-by-entry and set `im = 0` wherever
        `weight == 1`, with the comment "boundary modes: real-valued, 1 dof". That is true only for
        the EIGHT self-conjugate points (`kx, ky, kz` each in `{0, Nyq}`), not for the whole
        `kz in {0, Nyq}` planes: on those planes the correct constraint is Hermitian symmetry
        WITHIN the plane, `x(-kx, -ky) = conj(x(kx, ky))`, which leaves the imaginary part free
        almost everywhere. Zeroing it instead produced an array that is not any real field's rfft
        (`max|rfftn(irfftn(x)) - x| / max|x| = 0.51-0.63`, against `5e-16` for a genuine one), so
        `irfftn` silently kept only the even part and HALVED the power on those two planes
        (measured ratios `0.4932` and `0.4919`). That is `8192` of `262144` dofs, i.e. `1.56%` of
        the total prior power -- but concentrated at low `k`, because the `kz = 0` plane contains
        the longest-wavelength modes: shell 1's per-dof power came out `1.49` against `1.91` for a
        correct draw, a `22%` deficit. It also imposed an unphysical exact parity symmetry on the
        `z`-averaged field, whose 2D transform was forced to be purely real.

        Generating in REAL space and transforming is the construction that cannot get this wrong,
        since `rfftn` of a real field is Hermitian-valid by definition. Normalization: for
        `g ~ N(0,1)` i.i.d. real, `E|rfftn(g)_k|^2 = res^3`, so `x = rfftn(g) sqrt(weight/res^3)`
        gives `E|x_k|^2 = weight` and hence `E[-2 log_prior] = sum(weight) = res^3` exactly -- one
        unit of prior per real degree of freedom, which is the whitened prior's defining property.
        """
        res = p_lin.shape[0]
        g = rng.normal(size=(res, res, res))
        x_hat = jnp.fft.rfftn(jnp.asarray(g)) * jnp.sqrt(weight) / onp.sqrt(res ** 3)
        return x_hat_to_s_hat(x_hat)

    return s_hat_to_x_hat, x_hat_to_s_hat, log_prior_whitened, draw_prior_s_hat
