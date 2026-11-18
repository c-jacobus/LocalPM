"""REALISTIC_HALO_MODEL.md 7.31 test 6: the EXACT Omega_m marginal of the linear toy (OM_TOY=1) and its Fisher file.
Model: d = 1 + b(Om) delta_L + n on the footprint, delta_L = irfft(rfft(e) S(Om)) with e white (the prior), b = 1 + f/3,
n white of variance 1/(n_bar dx^3). Then d - 1 ~ N(0, b^2 C(Om) + sigma^2 I) on the footprint, C(Om) the stationary
covariance irfftn(S^2) restricted to the footprint (dense, NC^3 x NC^3), and p(Om | d) is proportional to that Gaussian
evidence (flat prior on [OM_LO, OM_HI]).
    OM_TOY=1 OM_RES=32 OM_BOX=62.5 OM_NC=16 OM_BUF=4 ... python omega_toy_exact.py fisher OUT.npy   (F_k = n dx^3 f_obs b^2 S^2)
    ... python omega_toy_exact.py exact TAG                            -> results/omega_toy_exact_<TAG>.json"""
import json, os, sys
from pathlib import Path
import numpy as onp
import jax.numpy as jnp
import jax.scipy.linalg as jsl
sys.path.insert(0, str(Path(__file__).resolve().parent)); sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import omega_hmc_open as OH
RES = Path(__file__).resolve().parents[1] / "results"
assert OH.TOY, "set OM_TOY=1"


def fisher(out):
    p = OH.pack(OH.OM_TRUE); b = 1.0 + float(p["vfac"]) / 3.0; f_obs = (OH.NC / OH.RES) ** 3
    F = OH.N_BAR * OH.DX ** 3 * f_obs * b ** 2 * onp.asarray(p["sqrt_var"]) ** 2
    onp.save(out, F); print(f"toy Fisher -> {out}; F at k ~ 0.1 / 0.3: ", F.ravel()[[3, 9]], f"b {b:.4f}")


def exact(tag):
    PO = OH.Posterior()
    o, n = OH.ORIGIN, OH.NC
    ix = onp.stack(onp.meshgrid(*[onp.arange(o, o + n)] * 3, indexing="ij"), -1).reshape(-1, 3)
    diff = (ix[:, None, :] - ix[None, :, :]) % OH.RES
    d = jnp.asarray(onp.asarray(PO.data).ravel() - 1.0)
    sig2 = 1.0 / (OH.N_BAR * OH.DX ** 3)
    A = None
    if OH.POOL:
        # 7.34: the POOLED data -- block means over 2^l cells (exact noise sigma^2 / 8^l, independent blocks); signal
        # covariance A C A^T, A the block-averaging matrix (footprint cells -> blocks)
        bs = 2 ** OH.POOL; nb = n // bs
        blk = (ix - o) // bs
        bid = (blk[:, 0] * nb + blk[:, 1]) * nb + blk[:, 2]
        A = onp.zeros((nb ** 3, len(ix))); A[bid, onp.arange(len(ix))] = 1.0 / bs ** 3
        d = jnp.asarray(A @ onp.asarray(d))
        sig2 = sig2 / bs ** 3
    grid = onp.round(onp.arange(OH.LO + 0.0025, OH.HI - 0.0024, 0.0025), 5)
    ll = []
    for om in grid:
        p = OH.pack(float(om)); b = 1.0 + float(p["vfac"]) / 3.0
        corr = onp.fft.irfftn(onp.asarray(p["sqrt_var"]) ** 2, s=OH.SHAPE)
        Cf = b ** 2 * corr[diff[..., 0], diff[..., 1], diff[..., 2]]
        if A is not None:
            Cf = A @ Cf @ A.T
        K = jnp.asarray(Cf + sig2 * onp.eye(Cf.shape[0]))
        L = jnp.linalg.cholesky(K)
        a = jsl.solve_triangular(L, d, lower=True)
        ll.append(float(-0.5 * jnp.dot(a, a) - jnp.sum(jnp.log(jnp.diag(L)))))
    ll = onp.array(ll); post = onp.exp(ll - ll.max()); post /= post.sum()
    mean = float((grid * post).sum()); sd = float(onp.sqrt(((grid - mean) ** 2 * post).sum()))
    print(f"EXACT toy marginal: Om {mean:.4f} +- {sd:.4f} (truth {OH.OM_TRUE}); argmax {grid[onp.argmax(post)]:.4f}")
    (RES / f"omega_toy_exact_{tag}.json").write_text(json.dumps(dict(grid=grid.tolist(), loglik=ll.tolist(), post=post.tolist(),
                                                                       mean=mean, sd=sd, om_true=OH.OM_TRUE), indent=1))


if __name__ == "__main__":
    {"fisher": lambda: fisher(sys.argv[2]), "exact": lambda: exact(sys.argv[2])}[sys.argv[1]]()
