"""Sec 58.10: error bars on the measured ceiling `r(m,x) = sqrt(r A)`, and on its density ratio.

Sec 58.9 quoted `1.61x` for tenfold density from one chain per density with no uncertainty. Three
independent error terms matter here and they do NOT enter the absolute ceiling and the RATIO the
same way:

1. **Chain (Monte Carlo) error** -- the chain has finite `n_eff`. Measured two ways: the spread
   between independent chains of the same configuration, and the scatter of the running-mean
   estimate over the chain's own last iterations (`r_hist`, which stores the mean's `r` and `A` per
   iteration, so `sqrt(rA)` can be traced).
2. **Mode / cosmic variance within the shell** -- a shell has finitely many modes and the truth is
   one realisation. Estimated by a delete-one-block JACKKNIFE over the modes of each shell.
   Crucially, the jackknife is PAIRED: the same mode blocks are deleted at both densities, so the
   ratio's jackknife error is the error on the ratio ITSELF, with the shared realisation cancelling
   -- which is why the ratio is better determined than either ceiling that goes into it.
3. **Realisation (truth-seed) error** -- a different truth field entirely. Only a second seed
   measures this; reported as the seed-to-seed difference where both exist.

usage: python hs_ceiling_errors.py [SEED]   (writes results/HS_CEILING_ERRORS.json)
"""
import json
import sys
from pathlib import Path

import numpy as np

R = Path("/pscratch/sd/c/cjacobus/hyppm_runs")
RES, BOX = 128, 250.0
K_EDGES = np.array([0.0251, 0.0578, 0.1327, 0.3049, 0.7014, 1.6085])
OUT = Path("/global/u1/c/cjacobus/LocalPM/results")
N_JACK = 8

# label -> (truth seed, glob).  n_bar in the label is what the density comparison uses.
CONFIGS = [
    ("n_bar=3e-4 (LRG-like)", 0, "band_hmc_2*_free.npz"),
    ("n_bar=3e-3 (10x)", 0, "band_hmc_3*_nbar3e3.npz"),
    ("n_bar=1e-2 (BGS-like)", 0, "band_hmc_6*_nbar1e2.npz"),
    ("n_bar=3e-4, truth seed 1", 1, "band_hmc_5*_free.npz"),
]
FISHER = {0: "hs_collapse_anneal_tslavedfull_freezeslide1rs_kf0.6",
          1: "hs_collapse_anneal_tslavedfull_freezeslide1rs_kf0.6_t1"}


def ceiling(a, b, w, m):
    """sqrt(r*A) on mask m -- the unbiased estimate of the converged posterior mean's r (58.8)."""
    pa = float(np.sum(w[m] * np.abs(a[m]) ** 2))
    pb = float(np.sum(w[m] * np.abs(b[m]) ** 2))
    c = float(np.sum(w[m] * np.real(a[m] * np.conj(b[m]))))
    if pb <= 0 or pa <= 0:
        return np.nan, np.nan, np.nan
    r, A = c / np.sqrt(pa * pb), np.sqrt(pa / pb)
    # sqrt(rA) = sqrt(<mhat x>/<x^2>) = sqrt(c/pb): the amplitude cancels, so this is just the
    # cross-correlation, which is what makes it unbiased in the chain noise.
    return float(np.sqrt(max(c / pb, 0.0))), r, A


def main():
    seed_arg = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    import jax
    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp
    from discodj.core.grids import get_fourier_grid
    from hyppm.inference import heft_common as hc
    from hyppm.inference.heft_prior import build_whitening_heft
    from hyppm.inference.heft_p3_1_map_improve import hermitian_weight

    s2x, x2s, _, draw = build_whitening_heft(RES, BOX, hc.QUIJOTE_COSMO_KWARGS)
    kv = get_fourier_grid((RES,) * 3, boxsize=BOX, sparse_k_vecs=True, full=False,
                          relative=False, dtype_num=64, with_jax=False)["k_vecs"]
    kmag = np.sqrt(sum(k ** 2 for k in np.broadcast_arrays(*kv)))
    wH = np.asarray(hermitian_weight((RES, RES, RES // 2 + 1)))
    truths = {s: np.asarray(x2s(s2x(draw(np.random.default_rng(s))).at[0, 0, 0].set(0.0)))
              for s in (0, 1)}
    rng = np.random.default_rng(99)
    blocks = rng.integers(0, N_JACK, size=kmag.shape)      # SAME blocks for every config -> paired

    fields, out = {}, {}
    for lab, sd, pat in CONFIGS:
        fs = sorted((R / FISHER[sd]).glob(pat))
        chains = []
        for f in fs:
            z = np.load(f)
            if int(z.get("n_mean", 0)) == 0:
                continue
            chains.append((np.asarray(x2s(jnp.asarray(z["mean"]))), int(z["n_mean"]),
                           np.asarray(z["r_hist"]), int(z["n_burn"]), f.name))
        if not chains:
            print(f"  {lab}: no chains yet")
            continue
        n_tot = sum(c[1] for c in chains)
        pooled = sum(c[0] * c[1] for c in chains) / n_tot
        fields[lab] = (pooled, sd)
        rows = []
        print(f"\n  {lab}   ({len(chains)} chains, {n_tot} samples: "
              f"{', '.join(c[4] for c in chains)})")
        print(f"    {'shell':>14} {'r(m,x)':>9} {'+-chain':>9} {'+-jack':>8} {'+-trace':>9} "
              f"{'drift':>8} {'|r-A|':>7}")
        for lo, hi in zip(K_EDGES[:-1], K_EDGES[1:]):
            m = (kmag >= lo) & (kmag < hi)
            val, r, A = ceiling(pooled, truths[sd], wH, m)
            # 1. chain-to-chain
            per = [ceiling(c[0], truths[sd], wH, m)[0] for c in chains]
            e_chain = float(np.std(per, ddof=1)) if len(per) > 1 else np.nan
            # 2. paired mode jackknife
            jk = [ceiling(pooled, truths[sd], wH, m & (blocks != b))[0] for b in range(N_JACK)]
            e_jack = float(np.sqrt((N_JACK - 1) / N_JACK * np.sum((np.array(jk) - np.mean(jk)) ** 2)))
            # 3. the running-mean trace over each chain's last third
            tr, drift = [], []
            for c in chains:
                rh, nb = c[2], c[3]
                if rh.shape[1] >= 15:
                    j = list(zip(K_EDGES[:-1], K_EDGES[1:])).index((lo, hi))
                    cur = np.sqrt(np.clip(rh[:, 5 + j] * rh[:, 10 + j], 0, None))
                    mid = nb + (len(rh) - nb) // 2
                    tr += list(cur[nb + (len(rh) - nb) * 2 // 3:])
                    # a cumulative mean that is still MOVING is burn-in bias, not just noise:
                    # sqrt(rA) is unbiased under stationarity, so drift is the thing to watch
                    drift.append(float(cur[-1] - cur[mid]))
            e_trace = float(np.std(tr, ddof=1)) if len(tr) > 2 else np.nan
            d_val = float(np.mean(drift)) if drift else np.nan
            rows.append(dict(k_lo=float(lo), k_hi=float(hi), ceiling=val, r=r, A=A,
                             e_chain=e_chain, e_jack=e_jack, e_trace=e_trace, drift=d_val,
                             per_chain=per))
            print(f"    {lo:.3f}-{hi:.3f} {val:9.3f} {e_chain:9.3f} {e_jack:8.3f} {e_trace:9.3f}"
                  f" {d_val:+8.3f} {abs(r - A):7.3f}")
        out[lab] = rows

    # --- density ratios, with the PAIRED jackknife error (shared truth/modes cancel)
    base = "n_bar=3e-4 (LRG-like)"
    if base in fields:
        b_field, b_seed = fields[base]
        for lab in ("n_bar=3e-3 (10x)", "n_bar=1e-2 (BGS-like)"):
            if lab not in fields:
                continue
            f_field, _ = fields[lab]
            print(f"\n  RATIO  {lab} / {base}   (paired jackknife over the same mode blocks)")
            print(f"    {'shell':>14} {'ratio':>8} {'+-jack':>8} {'+- chain':>9} "
                  f"{'linear-Gaussian predicts':>26}")
            rr = []
            for lo, hi in zip(K_EDGES[:-1], K_EDGES[1:]):
                m = (kmag >= lo) & (kmag < hi)
                c0 = ceiling(b_field, truths[b_seed], wH, m)[0]
                c1 = ceiling(f_field, truths[b_seed], wH, m)[0]
                if not (c0 > 0):
                    continue
                jk = []
                for bl in range(N_JACK):
                    mm = m & (blocks != bl)
                    a0 = ceiling(b_field, truths[b_seed], wH, mm)[0]
                    a1 = ceiling(f_field, truths[b_seed], wH, mm)[0]
                    if a0 > 0:
                        jk.append(a1 / a0)
                e_j = float(np.sqrt((N_JACK - 1) / N_JACK * np.sum((np.array(jk) - np.mean(jk)) ** 2)))
                # chain error propagated (independent chains at the two densities)
                r0 = [x for x in out[base][len(rr)]["per_chain"] if np.isfinite(x)]
                r1 = [x for x in out[lab][len(rr)]["per_chain"] if np.isfinite(x)]
                e_c = (abs(c1 / c0) * np.sqrt((np.std(r1, ddof=1) / c1) ** 2
                                              + (np.std(r0, ddof=1) / c0) ** 2)
                       if len(r0) > 1 and len(r1) > 1 and c1 > 0 else np.nan)
                # what r^2 = F/(1+F), F ~ n_bar would give
                fac = float(lab.split("=")[1].split()[0].replace("e-", "e-")) / 3.0e-4
                F0 = c0 ** 2 / max(1 - c0 ** 2, 1e-9)
                pred = np.sqrt(fac * F0 / (1 + fac * F0))
                rr.append(dict(k_lo=float(lo), k_hi=float(hi), ratio=c1 / c0, e_jack=e_j,
                               e_chain=e_c, lg_pred_ceiling=float(pred),
                               lg_pred_ratio=float(pred / c0)))
                print(f"    {lo:.3f}-{hi:.3f} {c1/c0:8.2f} {e_j:8.2f} {e_c:9.2f}"
                      f" {pred:12.3f} (={pred/c0:.2f}x)")
            out[f"RATIO {lab}"] = rr

    # --- the scaling law: turn each ceiling into an EFFECTIVE Fisher F = r^2/(1-r^2) and fit
    # log F = log alpha + beta log n_bar. The linear-Gaussian argument behind PHASE_INFERENCE
    # sec 1.2 assumes beta = 1 (information proportional to tracer density); beta < 1 is exactly
    # how much that overstates what another decade of density buys.
    dens = [("n_bar=3e-4 (LRG-like)", 3.0e-4), ("n_bar=3e-3 (10x)", 3.0e-3),
            ("n_bar=1e-2 (BGS-like)", 1.0e-2)]
    have = [(lab, nb) for lab, nb in dens if lab in out]
    if len(have) >= 3:
        print(f"\n  EFFECTIVE INFORMATION SCALING   F_eff = r^2/(1-r^2) ~ n_bar^beta"
              f"   (beta = 1 is the linear-Gaussian assumption)")
        print(f"    {'shell':>14} " + " ".join(f"F({nb:.0e})".rjust(11) for _, nb in have)
              + f" {'beta':>8} {'+-':>6}")
        scal = []
        for i in range(len(out[have[0][0]])):
            row = out[have[0][0]][i]
            cs = [out[lab][i]["ceiling"] for lab, _ in have]
            es = [max(out[lab][i]["e_jack"], 1e-4) for lab, _ in have]
            if min(cs) <= 0 or max(cs) >= 0.999:
                continue
            F = [c ** 2 / (1 - c ** 2) for c in cs]
            x = np.log([nb for _, nb in have])
            y = np.log(F)
            beta, a = np.polyfit(x, y, 1)
            # error: propagate each ceiling's jackknife error through F and refit
            bs = []
            for _ in range(200):
                cp = np.clip(np.array(cs) + np.random.default_rng().normal(0, es), 1e-3, 0.999)
                bs.append(np.polyfit(x, np.log(cp ** 2 / (1 - cp ** 2)), 1)[0])
            scal.append(dict(k_lo=row["k_lo"], k_hi=row["k_hi"], F=F, beta=float(beta),
                             e_beta=float(np.std(bs)), n_bars=[nb for _, nb in have]))
            print(f"    {row['k_lo']:.3f}-{row['k_hi']:.3f} "
                  + " ".join(f"{v:11.3g}" for v in F)
                  + f" {beta:8.2f} {np.std(bs):6.2f}")
        out["scaling"] = scal

    if "n_bar=3e-4, truth seed 1" in out:
        print("\n  REALISATION (truth-seed) scatter at n_bar=3e-4:")
        for a, b in zip(out[base], out["n_bar=3e-4, truth seed 1"]):
            print(f"    {a['k_lo']:.3f}-{a['k_hi']:.3f}  seed0 {a['ceiling']:.3f}   "
                  f"seed1 {b['ceiling']:.3f}   diff {b['ceiling'] - a['ceiling']:+.3f}")

    json.dump(out, open(OUT / "HS_CEILING_ERRORS.json", "w"), indent=1)
    print(f"\n  wrote {OUT / 'HS_CEILING_ERRORS.json'}")


if __name__ == "__main__":
    main()
