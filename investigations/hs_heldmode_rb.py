"""Is the anneal's "0.3-0.7 information left on the table" partly its HELD DRAW, not its fit?

Sec 58.8 compared the anneal endpoint's per-shell `r` against the posterior-mean ceiling and
found `c = 1` (final `k_pin = 0.6`) reaching `0.103` of a `0.244` ceiling in `0.305-0.701`, while
`c = 1.25` (final `k_pin = 0.75`) reached `0.217`. But the `0.305-0.701` shell STRADDLES `c = 1`'s
final `k_pin`: every mode in `0.6-0.701` (~41% of the shell's modes) is still the held prior draw
in the `c = 1` endpoint -- full prior amplitude, zero correlation -- and `r` is penalised by
uncorrelated power in its denominator. The `c = 1.25` endpoint has no held modes in that shell.

The posterior mean of a mode the data barely touch is ~0 (the WF mean there is `A_WF = 0.04`,
sec 57.1), so the Rao-Blackwellised point estimate -- fitted modes as they are, held modes replaced
by their conditional mean -- is the honest estimator to report. It uses no truth, so sec 58.8's
theorem still bounds it. This measures, on every sliding-freeze arm on file:

  1. wide-shell r / A as the record reports them (reproduces sec 55/58's numbers, as a gate);
  2. wide-shell r with the held modes (|k| >= final k_pin) replaced by 0;
  3. NARROW-shell r / A, where a shell never straddles k_pin, against the ceiling
     `sqrt(rA)` of the unconditional L = 40 chains (sec 58.9).

usage: python hs_heldmode_rb.py [SEED]
"""
import json
import sys
from pathlib import Path

import numpy as np

R = Path("/pscratch/sd/c/cjacobus/hyppm_runs")
RES, BOX = 128, 250.0
K_EDGES = np.array([0.0251, 0.0578, 0.1327, 0.3049, 0.7014])


def stats(a, b, w, m):
    pa = float(np.sum(w[m] * np.abs(a[m]) ** 2))
    pb = float(np.sum(w[m] * np.abs(b[m]) ** 2))
    c = float(np.sum(w[m] * np.real(a[m] * np.conj(b[m]))))
    return c / np.sqrt(pa * pb), np.sqrt(pa / pb)


def main():
    seed = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    import jax
    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp
    from discodj.core.grids import get_fourier_grid
    from hyppm.inference import heft_common as hc
    from hyppm.inference.heft_prior import build_whitening_heft
    from hyppm.inference.heft_p3_1_map_improve import hermitian_weight
    from hyppm.tracer.hs_marginal_noise import FISHER

    s2x, x2s, _, draw = build_whitening_heft(RES, BOX, hc.QUIJOTE_COSMO_KWARGS)
    truth = np.asarray(x2s(s2x(draw(np.random.default_rng(seed))).at[0, 0, 0].set(0.0)))
    kv = get_fourier_grid((RES,) * 3, boxsize=BOX, sparse_k_vecs=True, full=False,
                          relative=False, dtype_num=64, with_jax=False)["k_vecs"]
    kmag = np.sqrt(sum(k ** 2 for k in np.broadcast_arrays(*kv)))
    wH = np.asarray(hermitian_weight((RES, RES, RES // 2 + 1)))
    narrow = json.load(open(R / FISHER[seed] / "fisher_narrow.json"))["shells"]

    # ceiling: the unconditional L = 40 chains, pooled, sqrt(rA) (sec 58.8's estimator)
    acc, n = None, 0
    for f in sorted((R / FISHER[seed]).glob("band_hmc_*_free.npz")):
        z = np.load(f)
        k = int(z["n_mean"])
        acc = z["mean"] * k if acc is None else acc + z["mean"] * k
        n += k
    mh = np.asarray(x2s(jnp.asarray(acc / n)))
    ceil_w = [np.sqrt(max(np.prod(stats(mh, truth, wH, (kmag >= lo) & (kmag < hi))), 0))
              for lo, hi in zip(K_EDGES[:-1], K_EDGES[1:])]
    ceil_n = [np.sqrt(max(np.prod(stats(mh, truth, wH,
                                        (kmag >= s["k_lo"]) & (kmag < s["k_hi"]))), 0))
              for s in narrow]

    tag = "" if seed == 0 else "_t1"
    arms = [(f"freezeslide1rs_kf0.6{tag}", "c=1, 200 its"),
            (f"freezeslide1rs_kf0.6{tag}_i300", "c=1, 300 its"),
            (f"freezeslide1.25rs_kf0.6{tag}", "c=1.25, 200 its"),
            (f"freezeslide1rscap0.6_kf1.2{tag}", "k_pin cap 0.6, band 1.2"),
            (f"freezeslide1rswf0_kf0.6{tag}_i160", "WF start c=1, 160 its"),
            (f"freezeslide1rsM4_kf0.6{tag}", "M=4 draws, 100 its"),
            # the SAME sliding resampled freeze on `tblur` (s = 8 throughout, band opening only):
            # if it matches tslavedfull, the loop needs no step-count homotopy -- which is what a
            # fixed-N_P forward (the chunked/lightcone one) can afford
            (f"TBLUR:freezeslide1rs_kf0.6{tag}", "tblur (fixed s=8), c=1")]
    out = {"seed": seed, "ceiling_wide": ceil_w, "ceiling_narrow": ceil_n,
           "narrow_edges": [[s["k_lo"], s["k_hi"]] for s in narrow], "arms": {}}
    print(f"  seed {seed}; ceiling (unconditional chains, sqrt(rA)), wide: "
          + " ".join(f"{c:.3f}" for c in ceil_w))
    for d, lab in arms:
        p = (R / f"hs_collapse_anneal_tblur_{d[6:]}" if d.startswith("TBLUR:")
             else R / f"hs_collapse_anneal_tslavedfull_{d}")
        if not (p / "frames.npz").exists():
            continue
        meta = json.load(open(p / "meta.json"))
        kpin = float(meta.get("k_pin_ratio") or 1.0) * float(meta["k_final"])
        if meta.get("k_pin") and not meta.get("k_pin_ratio"):
            kpin = float(meta["k_pin"])
        if "cap" in d:
            kpin = 0.6
        x = np.asarray(np.load(p / "frames.npz")["x_final"])
        s_all = np.asarray(x2s(jnp.asarray(x).at[0, 0, 0].set(0.0)))
        s_rb = np.where(kmag >= kpin, 0.0, s_all)
        wide = [stats(s_all, truth, wH, (kmag >= lo) & (kmag < hi))
                for lo, hi in zip(K_EDGES[:-1], K_EDGES[1:])]
        wide_rb = [stats(s_rb, truth, wH, (kmag >= lo) & (kmag < hi))
                   for lo, hi in zip(K_EDGES[:-1], K_EDGES[1:])]
        nar = [stats(s_all, truth, wH, (kmag >= s["k_lo"]) & (kmag < s["k_hi"])) for s in narrow]
        out["arms"][lab] = dict(dir=d, k_pin_final=kpin,
                                wide=[list(map(float, v)) for v in wide],
                                wide_rb=[list(map(float, v)) for v in wide_rb],
                                narrow=[list(map(float, v)) for v in nar])
        print(f"\n  {lab:28s} (final k_pin = {kpin:.3f})")
        print("    wide r / A      " + "  ".join(f"{r:+.3f}/{A:.2f}" for r, A in wide))
        print("    wide r, held->0 " + "  ".join(f"{r:+.3f}/{A:.2f}" for r, A in wide_rb)
              + "   <- vs ceiling " + " ".join(f"{c:.3f}" for c in ceil_w))
        print("    narrow r/ceil   " + " ".join(
            f"{s['k_lo']:.2f}:{r / c:.2f}" if c > 0.05 else f"{s['k_lo']:.2f}:  --"
            for s, (r, _), c in zip(narrow, nar, ceil_n)))
        print("    narrow A        " + " ".join(f"{s['k_lo']:.2f}:{A:.2f}"
                                                for s, (_, A) in zip(narrow, nar)))
    json.dump(out, open(Path(__file__).resolve().parent.parent / "results"
                        / f"HS_HELDMODE_RB_seed{seed}.json", "w"), indent=1)


if __name__ == "__main__":
    main()
