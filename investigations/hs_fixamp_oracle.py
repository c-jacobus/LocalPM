"""What does pinning mode amplitudes cost, as a function of WHERE they are pinned?

The fixed-amplitude parametrisation holds the IC power spectrum at the prior's by forcing every
mode's modulus to its expectation. Even the truth's own phases then fit the data far worse than
the truth, because the truth's amplitudes scatter (Rayleigh, ~50% per mode) and the data measure
them where the Fisher information is large. This measures the likelihood cost of pinning
amplitudes only ABOVE a split scale `k_c`, keeping the truth's own amplitudes below it: if the
cost collapses once `k_c` passes the F(k) = 1 crossing, the hybrid is well-posed there.
"""
import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
from discodj.core.grids import get_fourier_grid

from hyppm.inference import heft_common as hc
from hyppm.inference.heft_prior import build_whitening_heft, build_p_lin_grid
from hyppm.inference.heft_p3_1_map_improve import hermitian_weight, smoothstep_taper
from hyppm.inference.ladder_schedule import kmax_for_ngrid
from hyppm.tracer import hs_collapse_anneal as A

RES, BOX = A.RES, A.BOX


def main():
    dx = BOX / RES
    cosmo = hc.build_cosmo()
    B, tau, masses, bvec, sig_los, gamma = A.load_collapse_config()
    fwd = A.make_collapse_forward_at_s(cosmo, RES, BOX, hc.A_INI, 1.0, 8, B, tau, sig_los)
    s2x, x2s, log_prior, draw = build_whitening_heft(RES, BOX, hc.QUIJOTE_COSMO_KWARGS)
    _, w, _ = build_p_lin_grid(RES, BOX, hc.QUIJOTE_COSMO_KWARGS)
    sqrt_w = jnp.sqrt(jnp.asarray(w))
    x_true = s2x(draw(onp.random.default_rng(0))).at[0, 0, 0].set(0.0)
    kv = get_fourier_grid((RES,) * 3, boxsize=BOX, sparse_k_vecs=True, full=False,
                          relative=False, dtype_num=64, with_jax=False)["k_vecs"]
    kmag = onp.sqrt(sum(k ** 2 for k in onp.broadcast_arrays(*kv)))
    w_H = hermitian_weight((RES, RES, RES // 2 + 1))
    noise_var = 1.0 / (3.0e-4 * dx ** 3)
    norm_ll = 1.0 / (RES ** 3 * noise_var)
    k_cap = float(kmax_for_ngrid(RES, BOX))
    Wl = jnp.asarray(smoothstep_taper(kmag, k_cap, 6.0) ** 2 * w_H)
    d_clean = fwd(x2s(x_true), bvec, None, 8.0)
    D = jnp.fft.rfftn(d_clean + jnp.asarray(onp.random.default_rng(12345).normal(
        scale=onp.sqrt(noise_var), size=d_clean.shape)))

    def lik(xx):
        rk = jnp.fft.rfftn(fwd(x2s(xx), bvec, None, 8.0)) - D
        return float(0.5 * norm_ll * jnp.sum(Wl * jnp.abs(rk) ** 2))

    pinned = sqrt_w * x_true / jnp.maximum(jnp.abs(x_true), 1e-30)
    l0 = lik(x_true)
    print(f"  truth itself                      -lnL = {l0:10.1f}   (noise expectation "
          f"{float(jnp.sum(Wl))/2:.0f})")
    for kc in (0.0, 0.10, 0.15, 0.20, 0.30, 0.45, 0.70):
        xx = jnp.where(jnp.asarray(kmag) > kc, pinned, x_true).at[0, 0, 0].set(0.0)
        li = lik(xx)
        frac = float(onp.mean(kmag > kc))
        print(f"  amplitudes pinned for k > {kc:4.2f}   -lnL = {li:10.1f}   cost {li-l0:+9.1f} nats"
              f"   ({100*frac:5.1f}% of modes pinned)", flush=True)


if __name__ == "__main__":
    main()
