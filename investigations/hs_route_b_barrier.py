"""Route B sizing: the non-reversible PT communication barrier Lambda for the scale-taper ladder,
computed EXACTLY on the T2 linear-Gaussian surrogate, and checked against T2's measured swaps.

Syed, Bouchard-Cote, Deligiannidis & Doucet (2021): for rungs pi_beta ~ exp(-U_beta) the local
barrier is lambda(beta) = (1/2) E|V(X) - V(X')|, X, X' iid ~ pi_beta, V = dU/dbeta; the swap
rejection between beta and beta + dbeta is lambda(beta) dbeta; Lambda = int_0^1 lambda; with N
rungs placed uniformly in Lambda each pair rejects ~ Lambda/(N-1), and the optimal non-reversible
round-trip rate is ~ 1/(2 + 2 Lambda) per sweep.

Here U_beta = prior + (norm_ll/2) sum_k W_beta(k) R_k(x), so V = (norm_ll/2) sum_k W'_beta(k) R_k.
In T2 each interior mode's residual r = a x - D is complex Gaussian under pi_beta (mean
mu = a m_beta - D, per-component variance s^2 = a^2 / lam_beta), R = 2|r|^2 (hermitian weight 2),
Var R = 4 (4 s^4 + 4 |mu|^2 s^2). V is a sum of ~2e6 independent terms, hence Gaussian, and
E|V - V'| = 2 sigma_V / sqrt(pi): lambda = sigma_V / sqrt(pi). Exact up to the ~2% of modes on
the kz = 0 / Nyquist planes, which are dropped.

Ladder: W_beta = smoothstep_taper(k, k_max(beta), 6)^2 with k_max = K_HOT (K_COLD/K_HOT)^beta,
beta = 1 the cold end. Two cold ends: `0.6` (the sec 58.9 target) and `10` (W = 1 on the whole
grid: the exact posterior).

usage: python hs_route_b_barrier.py
"""
import json
from pathlib import Path

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
from discodj.core.grids import get_fourier_grid

from hyppm.inference import heft_common as hc
from hyppm.inference.heft_prior import build_whitening_heft
from hyppm.inference.heft_p3_1_map_improve import hermitian_weight, smoothstep_taper

RES, BOX, N_BAR = 128, 250.0, 3.0e-4
OUTJ = Path(__file__).resolve().parent.parent / "results"


def main():
    dx = BOX / RES
    s2x, x2s, _, draw = build_whitening_heft(RES, BOX, hc.QUIJOTE_COSMO_KWARGS)
    kv = get_fourier_grid((RES,) * 3, boxsize=BOX, sparse_k_vecs=True, full=False,
                          relative=False, dtype_num=64, with_jax=False)["k_vecs"]
    kmag = onp.sqrt(sum(k ** 2 for k in onp.broadcast_arrays(*kv)))
    wH = onp.asarray(hermitian_weight((RES, RES, RES // 2 + 1)))
    inner = wH == 2
    c = onp.asarray(x2s(jnp.ones(kmag.shape, dtype=jnp.complex128))).real
    a = (2.0 * onp.exp(-(kmag / 0.3) ** 2) * c)[inner]
    sigma2 = 1.0 / (N_BAR * dx ** 3)
    nl = 1.0 / (RES ** 3 * sigma2)
    rng = onp.random.default_rng(0)
    x_true = onp.asarray(s2x(draw(rng)).at[0, 0, 0].set(0.0))
    noise = onp.fft.rfftn(rng.normal(scale=onp.sqrt(sigma2), size=(RES,) * 3))
    D = (2.0 * onp.exp(-(kmag / 0.3) ** 2) * c * x_true + noise)[inner]
    km = kmag[inner]

    def lam_of(W):
        return 1.0 + 2.0 * nl * W * a ** 2

    def local_barrier(kmax, dlogk):
        """lambda per unit beta, for a geometric ladder with d log k_max / d beta = dlogk."""
        W = smoothstep_taper(km, kmax, 6.0) ** 2
        h = 1e-4
        W2 = smoothstep_taper(km, kmax * onp.exp(h), 6.0) ** 2
        dW = (W2 - W) / h * dlogk                          # dW/dbeta
        L = lam_of(W)
        m = 2.0 * nl * W * a * D / L                       # posterior mean (complex, per mode)
        mu = a * m - D
        s2 = a ** 2 / L
        varR = 4.0 * (4.0 * s2 ** 2 + 4.0 * onp.abs(mu) ** 2 * s2)
        sigV = onp.sqrt(onp.sum((0.5 * nl * dW) ** 2 * varR))
        return sigV / onp.sqrt(onp.pi)

    out = {}
    for k_hot in (0.15, 0.3):
        for k_cold in (0.6, 10.0):
            betas = onp.linspace(0.0, 1.0, 401)
            dlogk = onp.log(k_cold / k_hot)
            lam = onp.array([local_barrier(k_hot * (k_cold / k_hot) ** b, dlogk) for b in betas])
            Lam = float(onp.trapezoid(lam, betas))
            cum = onp.concatenate([[0.0], onp.cumsum(0.5 * (lam[1:] + lam[:-1]) * onp.diff(betas))])
            # predicted rejection of the T2 4-rung ladder (k_max inf/0.6/0.3/0.15)
            key = f"hot{k_hot}_cold{k_cold}"
            out[key] = dict(Lambda=Lam, rungs_for_30pct_rejection=int(onp.ceil(1 + Lam / 0.3)),
                            round_trip_rate_optimal=1.0 / (2.0 + 2.0 * Lam),
                            lam_profile=dict(beta=betas[::40].tolist(),
                                             k_max=(k_hot * (k_cold / k_hot) ** betas[::40]).tolist(),
                                             lam=lam[::40].tolist()))
            print(f"  ladder k_max {k_hot} -> {k_cold}: Lambda = {Lam:9.1f}  -> ~{out[key]['rungs_for_30pct_rejection']} rungs "
                  f"for 30% rejection per pair; optimal round trips ~ 1 per {2 + 2 * Lam:.0f} sweeps", flush=True)
    # the T2 4-rung ladder's pairs: rejection ~ 1 - exp(-...) ~ Lambda between them (>> 1 = 0 acc.)
    OUTJ.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(OUTJ / "routeB_barrier_T2.json", "w"), indent=1)
    print(f"  wrote {OUTJ / 'routeB_barrier_T2.json'}")


if __name__ == "__main__":
    main()
