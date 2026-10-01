"""MULTISCALE_LIKELIHOOD.md D0 (blocking): is the obstruction in the LIKELIHOOD or in the PRIOR?

From the sec 55 endpoint (sliding resampled freeze, `c = 1`, band to 0.6, prior start, SC barrier --
the run `hs_marginal_noise.FISHER[seed]`), find proto-halos the TRUTH has and the endpoint lacks,
push the endpoint's initial field toward creating each one along a one-parameter path, and watch
`-ln L`, `-ln prior` and `U` along it. The plan's pre-registered branches:

  -lnL falls monotonically, -ln prior rises, U rises  -> prior-side geometry: skip A, C, D; do B
  -lnL has a local maximum along the path              -> a likelihood barrier: A and D on target
  both flat, |dU| < 10 nats                            -> the move is free and untried: B only
  U falls                                              -> the chain is not converged: re-examine 55

Implementation choices the plan leaves open (recorded in MULTISCALE_RESULTS.md):

* "Data has a halo above 3e13" in a SELF-CONSISTENT mock means the truth's own collapse model has a
  proto-halo there: a local maximum of `P_big = sum_{l: M_l > 3e13} p_l(truth)` above 0.5 on the
  Lagrangian grid. "Model's sum_l p_l below 0.1 within 2 Mpc/h" is the endpoint's `sum_l p_l` over
  ALL levels, maximised over the 3^3 Lagrangian neighbourhood (one cell = 1.95 Mpc/h).
* The bump is a periodic Gaussian in `delta_L` of width `sigma_l*` (the ladder's smoothing scale of
  the truth's dominant level there), normalised so its value in the level-`l*` smoothed field at the
  centre -- computed through the model's OWN cascade, not a Gaussian approximation -- is
  `a * std(delta_l*)`, `a` in [0, 3] over 31 points.
* `-ln L` is reported on the endpoint's own final objective (band `k_max = 0.6`, factor-6 taper,
  held modes at the endpoint's draw) AND untapered (full band); the branch is called on the former.

usage: python hs_d0_barrier_probe.py SEED [N_LOC]
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
from discodj.core.grids import get_fourier_grid

from hyppm.inference import heft_common as hc
from hyppm.tracer import halo_surrogate as hs
from hyppm.tracer import hs_collapse_anneal as A
from hyppm.inference.heft_prior import build_whitening_heft
from hyppm.inference.heft_p3_1_map_improve import hermitian_weight, smoothstep_taper
from hyppm.tracer.hs_marginal_noise import FISHER

R = Path("/pscratch/sd/c/cjacobus/hyppm_runs")
OUTJ = Path(__file__).resolve().parent.parent / "results"
RES, BOX, N_BAR, M_MIN = 128, 250.0, 3.0e-4, 3.0e13


def main():
    seed = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    n_loc = int(sys.argv[2]) if len(sys.argv) > 2 else 10
    OUTJ.mkdir(parents=True, exist_ok=True)
    dx = BOX / RES
    cosmo = hc.build_cosmo()
    B, tau, masses, bvec, sig_los, gamma = A.load_collapse_config()
    assert A.BARRIER_KIND == "sc", A.BARRIER_KIND
    fwd = A.make_collapse_forward_at_s(cosmo, RES, BOX, hc.A_INI, 1.0, 8, B, tau, sig_los)
    s2x, x2s, log_prior, draw = build_whitening_heft(RES, BOX, hc.QUIJOTE_COSMO_KWARGS)
    x_true = s2x(draw(np.random.default_rng(seed))).at[0, 0, 0].set(0.0)
    kv = get_fourier_grid((RES,) * 3, boxsize=BOX, sparse_k_vecs=True, full=False,
                          relative=False, dtype_num=64, with_jax=False)["k_vecs"]
    kmag = np.sqrt(sum(k ** 2 for k in np.broadcast_arrays(*kv)))
    wH = np.asarray(hermitian_weight((RES, RES, RES // 2 + 1)))
    noise_var = 1.0 / (N_BAR * dx ** 3)
    norm_ll = 1.0 / (RES ** 3 * noise_var)
    d_clean = fwd(x2s(x_true), bvec, None, 8.0)
    D = jnp.fft.rfftn(d_clean + jnp.asarray(np.random.default_rng(12345).normal(
        scale=np.sqrt(noise_var), size=d_clean.shape)))
    run = FISHER[seed]
    ref = np.load(R / run / "frames.npz")
    zc = RES // 2
    assert np.allclose(np.asarray(d_clean)[:, :, zc], ref["truth"], rtol=1e-5, atol=1e-5), \
        "mock differs from the sec 55 run's -- wrong tracer or seed"
    x_end = jnp.asarray(ref["x_final"])
    W_band = jnp.asarray(smoothstep_taper(kmag, 0.6, 6.0) ** 2 * wH)
    W_full = jnp.asarray(wH)

    @jax.jit
    def terms(xx):
        rk = jnp.fft.rfftn(fwd(x2s(xx), bvec, None, 8.0)) - D
        a2 = jnp.abs(rk) ** 2
        return (0.5 * norm_ll * jnp.sum(W_band * a2), 0.5 * norm_ll * jnp.sum(W_full * a2),
                -log_prior(xx))

    lad = hs.build_ladder(dx, RES)
    levels = [lv for lv in lad.levels if lv.index in A.LEVELS]

    def p_fields(dl):
        """per-level p_l prolonged to the fine grid, plus each level's smoothed field (own grid)"""
        tot = hs.survival_totals(dl, lad, B, tau)
        ps, dls = {}, {}
        for L, p_l, d_l in hs.first_crossing_iter(dl, lad, B, tau, tot):
            if L.index not in A.LEVELS:
                continue
            ps[L.index] = hs.prolong(p_l, L.n_dec) if L.n_dec else p_l
            dls[L.index] = d_l
        return ps, dls

    p_fields_j = jax.jit(p_fields)
    dl_true = jnp.fft.irfftn(x2s(x_true), s=(RES,) * 3)
    dl_end = jnp.fft.irfftn(x2s(x_end), s=(RES,) * 3)
    pt, dlt = p_fields_j(dl_true)
    pe, _ = p_fields_j(dl_end)
    big = [l for l in pt if masses[l] > M_MIN]
    P_big = np.asarray(sum(pt[l] for l in big))
    P_end = np.asarray(sum(pe.values()))
    from scipy.ndimage import maximum_filter
    locmax = (P_big == maximum_filter(P_big, size=3, mode="wrap")) & (P_big > 0.5)
    end_near = maximum_filter(P_end, size=3, mode="wrap")
    cand = np.argwhere(locmax & (end_near < 0.1))
    order = np.argsort(-P_big[tuple(cand.T)])
    cand = cand[order][:n_loc]
    std_l = {l: float(jnp.std(dlt[l])) for l in pt}
    print(f"  seed {seed}: {int(locmax.sum())} truth proto-halos with M > {M_MIN:.0e} "
          f"(levels {big}), {int((locmax & (end_near < 0.1)).sum())} missing from the endpoint; "
          f"probing {len(cand)}", flush=True)

    grid = np.arange(RES) * dx
    u0 = [float(v) for v in terms(x_end)]
    rows = []
    a_path = np.linspace(0.0, 3.0, 31)
    t0 = time.time()
    for i, q in enumerate(cand):
        lstar = max(big, key=lambda l: float(pt[l][tuple(q)]))
        lv = lad.level(lstar)
        sig = lv.sigma
        d2 = sum((((grid - grid[q[ax]] + BOX / 2) % BOX - BOX / 2) ** 2)
                 .reshape([-1 if a == ax else 1 for a in range(3)]) for ax in range(3))
        bump = np.exp(-0.5 * d2 / sig ** 2)
        resp = hs.smooth_to_level(jnp.asarray(bump), lad, lstar)
        qc = tuple(int(c) // (2 ** lv.n_dec) for c in q)
        c = float(resp[qc])
        x_b = s2x(jnp.fft.rfftn(jnp.asarray(bump / c * std_l[lstar]))).at[0, 0, 0].set(0.0)
        path = []
        for a in a_path:
            xa = x_end + a * x_b
            lb, lf, pr = [float(v) for v in terms(xa)]
            ps, dls = p_fields_j(jnp.fft.irfftn(x2s(xa), s=(RES,) * 3))
            psum = float(np.asarray(sum(ps.values()))[
                tuple(np.ix_(*[np.arange(q[ax] - 1, q[ax] + 2) % RES for ax in range(3)]))].max())
            path.append(dict(a=float(a), nll_band=lb, nll_full=lf, nlprior=pr, U_band=lb + pr,
                             U_full=lf + pr, psum=psum, delta_l=float(dls[lstar][qc])))
        nb = np.array([p["nll_band"] for p in path]) - path[0]["nll_band"]
        nf = np.array([p["nll_full"] for p in path]) - path[0]["nll_full"]
        npr = np.array([p["nlprior"] for p in path]) - path[0]["nlprior"]
        ub = nb + npr
        # a barrier = an interior maximum of -lnL higher than both its start and its minimum after
        barrier = float(nb.max() - 0.0) if (0 < np.argmax(nb) < len(nb) - 1) else 0.0
        row = dict(loc=[int(v) for v in q], level=lstar, mass=float(masses[lstar]),
                   sigma_l=sig, P_big_truth=float(P_big[tuple(q)]),
                   psum_end=float(end_near[tuple(q)]), path=path,
                   dnll_band_min=float(nb.min()), a_at_min=float(a_path[int(np.argmin(nb))]),
                   dnll_band_max_interior=barrier, dnll_band_end=float(nb[-1]),
                   dnll_full_min=float(nf.min()), dprior_end=float(npr[-1]),
                   dU_band_min=float(ub.min()), dU_band_end=float(ub[-1]),
                   psum_end_of_path=path[-1]["psum"])
        rows.append(row)
        print(f"  loc {i} q={list(q)} level {lstar} (M {masses[lstar]:.2e}, sigma {sig:.2f}): "
              f"-lnL_band min {row['dnll_band_min']:+.1f} at a={row['a_at_min']:.1f}, "
              f"end {row['dnll_band_end']:+.1f}, interior max {barrier:+.1f} | -lnL_full min "
              f"{row['dnll_full_min']:+.1f} | -lnprior end {row['dprior_end']:+.1f} | U_band min "
              f"{row['dU_band_min']:+.1f} end {row['dU_band_end']:+.1f} | sum p "
              f"{path[0]['psum']:.3f} -> {path[-1]['psum']:.3f}  ({time.time()-t0:.0f}s)",
              flush=True)
    out = dict(seed=seed, run=run, U0_band=u0[0] + u0[2], U0_full=u0[1] + u0[2],
               a_path=a_path.tolist(), rows=rows)
    json.dump(out, open(OUTJ / f"D0_seed{seed}.json", "w"), indent=1)
    print(f"  wrote {OUTJ / f'D0_seed{seed}.json'}", flush=True)


if __name__ == "__main__":
    main()
