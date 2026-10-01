"""Verify `heft_prior.build_whitening_heft` before trusting it anywhere: round-trip exactness,
the P(k)-normalization empirical check (same convention `sampler_premise_posterior`'s own
docstring already validated: 200 realizations, mean(|rfft(delta)|^2) vs P(k)*norm per k-bin), and
the E[-2*log_prior] ~ dof chi-square sanity check.
"""
import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from hyppm.inference import heft_common as hc
from hyppm.inference.heft_prior import build_whitening_heft

RES = 16
BOXSIZE = 200.0
N_REALIZATIONS = 200


def main():
    s_hat_to_x_hat, x_hat_to_s_hat, log_prior_whitened, draw_prior_s_hat = build_whitening_heft(
        RES, BOXSIZE, hc.QUIJOTE_COSMO_KWARGS)

    print("--- round-trip check ---", flush=True)
    rng = onp.random.default_rng(0)
    s_hat_test = draw_prior_s_hat(rng)
    x_hat_test = s_hat_to_x_hat(s_hat_test)
    s_hat_back = x_hat_to_s_hat(x_hat_test)
    max_diff = float(jnp.max(jnp.abs(s_hat_test - s_hat_back)))
    print(f"max|s_hat - roundtrip(s_hat)| = {max_diff:.3e}", flush=True)

    print("\n--- P(k)-normalization check (200 realizations) ---", flush=True)
    from discodj.core.grids import get_fourier_grid
    from hyppm.inference.heft_prior import build_p_lin_grid
    p_lin, weight, kmag = build_p_lin_grid(RES, BOXSIZE, hc.QUIJOTE_COSMO_KWARGS)
    norm = RES ** 6 / BOXSIZE ** 3

    accum = onp.zeros(p_lin.shape)
    rng2 = onp.random.default_rng(1)
    for _ in range(N_REALIZATIONS):
        s_hat = onp.asarray(draw_prior_s_hat(rng2))
        accum += onp.abs(s_hat) ** 2
    mean_power = accum / N_REALIZATIONS
    target = onp.asarray(p_lin) * norm

    k_np = onp.asarray(kmag)
    k_f = 2 * onp.pi / BOXSIZE
    k_nyq = onp.pi * RES / BOXSIZE
    k_edges = onp.geomspace(k_f, k_nyq * 1.001, 6)
    print(f"{'k_lo':>8} {'k_hi':>8} {'n_modes':>9} {'mean(|s_hat|^2)':>16} {'target=P*norm':>16} "
         f"{'ratio':>8}", flush=True)
    for i in range(len(k_edges) - 1):
        lo, hi = k_edges[i], k_edges[i + 1]
        mask = (k_np >= lo) & (k_np < hi)
        n = int(mask.sum())
        if n == 0:
            continue
        mp = float(mean_power[mask].mean())
        tp = float(target[mask].mean())
        print(f"{lo:8.4f} {hi:8.4f} {n:9d} {mp:16.4e} {tp:16.4e} {mp/tp:8.4f}", flush=True)

    print("\n--- chi-square sanity: E[-2*log_prior_whitened(x_hat)] ~ dof ---", flush=True)
    n_dof = int(onp.sum(onp.where(onp.asarray(weight) == 1.0, 1.0, 2.0)) - 1)  # -1 excludes k=0
    vals = []
    rng3 = onp.random.default_rng(2)
    for _ in range(50):
        s_hat = draw_prior_s_hat(rng3)
        x_hat = s_hat_to_x_hat(s_hat)
        vals.append(-2.0 * float(log_prior_whitened(x_hat)))
    mean_val = float(onp.mean(vals))
    print(f"n_dof (expected)={n_dof}  mean(-2*log_prior) over 50 draws={mean_val:.2f}  "
         f"ratio={mean_val/n_dof:.4f}", flush=True)

    print("\nDONE", flush=True)


if __name__ == "__main__":
    main()
