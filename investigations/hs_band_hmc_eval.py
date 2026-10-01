"""Sec 58.7: what the sampled posterior says, against the point estimate and the ceiling.

Pools the production chains' means (`hs_band_hmc.py`), reports per-shell `r`, `A` and `cos(dphi)`
for the posterior MEAN and for a single SAMPLE, next to the anneal endpoint they started from, and
estimates the effective sample size from the chains' own `r(sample)` traces -- because with a short
trajectory the mean is an average of few independent draws, and its `r` is then biased LOW (the
residual posterior scatter has not averaged down). Quoting the mean's `r` without that number would
overstate how settled it is.

usage: python hs_band_hmc_eval.py [SEED] [GLOB]   (default glob: band_hmc_1[123].npz)
"""
import sys
from pathlib import Path

import numpy as np
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
from discodj.core.grids import get_fourier_grid

from hyppm.inference import heft_common as hc
from hyppm.inference.heft_prior import build_whitening_heft
from hyppm.inference.heft_p3_1_map import rAcosdphi_by_kshell
from hyppm.tracer.hs_marginal_noise import FISHER

R = Path("/pscratch/sd/c/cjacobus/hyppm_runs")
RES, BOX = 128, 250.0
K_EDGES = np.array([0.0251, 0.0578, 0.1327, 0.3049, 0.7014, 1.6085])


def tau_int(series):
    """Integrated autocorrelation time by the standard initial-positive-sequence cut."""
    x = np.asarray(series) - np.mean(series)
    if np.all(x == 0):
        return np.nan
    n = len(x)
    c = np.correlate(x, x, "full")[n - 1:] / (np.arange(n, 0, -1) * np.var(series))
    t = 1.0
    for k in range(1, n // 2):
        if c[k] <= 0:
            break
        t += 2 * c[k]
    return t


def main():
    seed = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    run = FISHER[seed]
    s2x, x2s, _, draw = build_whitening_heft(RES, BOX, hc.QUIJOTE_COSMO_KWARGS)
    x_true = s2x(draw(np.random.default_rng(seed))).at[0, 0, 0].set(0.0)
    s_true = x2s(x_true)
    kv = get_fourier_grid((RES,) * 3, boxsize=BOX, sparse_k_vecs=True, full=False,
                          relative=False, dtype_num=64, with_jax=False)["k_vecs"]
    kmag = np.sqrt(sum(k ** 2 for k in np.broadcast_arrays(*kv)))

    pat = sys.argv[2] if len(sys.argv) > 2 else "band_hmc_1[123].npz"
    chains = sorted((R / run).glob(pat))
    if not chains:
        print("  no production chains found"); return
    acc, n_tot, taus, accept = None, 0, [], []
    for f in chains:
        z = np.load(f)
        n = int(z["n_mean"])
        acc = z["mean"] * n if acc is None else acc + z["mean"] * n
        n_tot += n
        rh = np.asarray(z["r_hist"])          # columns: 5 sample shells then 5 mean shells
        nb = int(z["n_burn"])
        taus.append([tau_int(rh[nb:, j]) for j in (1, 2, 3)])
        accept.append(float(np.mean(z["acc"])))
        print(f"  {f.name}: {len(rh)} its, burn {nb}, kept {n}, acceptance {accept[-1]:.2f},"
              f"  eps {float(z['eps']):.4f}, L {int(z['n_leap'])}")
    mean = jnp.asarray(acc / n_tot)
    tau = np.nanmean(np.array(taus), axis=0)
    print(f"  pooled: {n_tot} samples from {len(chains)} chains;  tau_int (shells 2-4) = "
          + " ".join(f"{t:.0f}" for t in tau) + f"  ->  n_eff ~ {n_tot / np.nanmax(tau):.0f}")

    x_last = jnp.asarray(np.load(chains[-1])["x_last"])
    # compare against the point estimate the chain actually STARTED from -- for a chain at another
    # n_bar that is its own anneal, not this seed's default one
    z0 = np.load(chains[-1])
    start = str(z0["start"]) if "start" in z0 else run
    x_map = jnp.asarray(np.load(R / start / "frames.npz")["x_final"])
    print(f"  point estimate for comparison: {start}")
    print(f"\n  {'estimator':>34} " + " ".join(f"{lo:.3f}-{hi:.3f}".rjust(13)
                                               for lo, hi in zip(K_EDGES[:-1], K_EDGES[1:])))
    rows = {}
    for lab, v in (("anneal endpoint (the point estimate)", x_map),
                   ("posterior MEAN (pooled chains)", mean),
                   ("one posterior SAMPLE (last state)", x_last)):
        tbl = rAcosdphi_by_kshell(x2s(v), s_true, kmag, K_EDGES)
        rows[lab] = tbl
        print(f"  {lab:>34} " + " ".join(f"r{t[3]:+.3f} A{t[4]:.2f}".rjust(13) for t in tbl))

    # THE estimator (sec 58.8): <mhat x> = <m^2> is unbiased while <mhat^2> is not, so the
    # converged mean's correlation is the GEOMETRIC MEAN sqrt(r A) -- exact at any chain noise
    # level, and |r - A| is the convergence diagnostic (they coincide for a converged mean).
    for lab in ("posterior MEAN (pooled chains)",):
        tbl = rows[lab]
        print(f"  {'-> r(m,x) = sqrt(rA)  [58.8]':>34} "
              + " ".join(f"{np.sqrt(max(t[3] * t[4], 0.0)):+.3f}".rjust(13) for t in tbl))
        print(f"  {'|r - A| (convergence)':>34} "
              + " ".join(f"{abs(t[3] - t[4]):.3f}".rjust(13) for t in tbl))

    # superseded, kept to show the two agree where the chain is well converged and diverge where
    # it is not (sec 58.7 used this and understated the weak shells badly)
    ne = n_tot / np.nanmax(tau)
    corr = []
    for t_m, t_s in zip(rows["posterior MEAN (pooled chains)"],
                        rows["one posterior SAMPLE (last state)"]):
        p_m, p_s = t_m[4] ** 2, t_s[4] ** 2
        s2 = max((p_s - p_m) / (1.0 - 1.0 / ne), 0.0)
        m2 = max(p_s - s2, 1e-12)
        corr.append(t_m[3] * np.sqrt(p_m / m2) if p_m > 0 else np.nan)
    print(f"  {'(superseded) n_eff-deconvolved':>34} "
          + " ".join(f"r{c:+.3f}".rjust(13) for c in corr))


if __name__ == "__main__":
    main()
