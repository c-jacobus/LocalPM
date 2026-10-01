"""LAGRANGIAN_HALO_SURROGATE v3 -- the CROSS-FIT, and `Delta_seed`.

v3 sec 5: "Linear coefficients and any CAL barrier are fit on one seed and evaluated on the other,
both directions reported. The seed-to-seed difference is the error bar used in every gate, written
`Delta_seed`." Every S2 number reported so far is quoted WITHOUT that error bar, and S2a's own
tolerance ("within `2 Delta_seed`") was evaluated against a mode-split substitute that bounds
coefficient overfitting only. This closes it.

Both realizations' `delta_L`, `Psi` and FoF catalogue are produced by ONE code path
(`hs_seed.py` + `hs_seed_pm.py`), because a cross-seed measurement whose two sides were built
differently puts an unknown configuration difference inside the very quantity it is measuring.

Two passes over the (large) per-seed operator caches, so only one seed is resident at a time:
pass 1 fits the coefficients on each seed; pass 2 evaluates every seed with BOTH seeds' own
coefficients. `Delta_seed` is then read off directly as the change in the gate quantity from
swapping which seed the coefficients came from.
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as onp

from hyppm.inference import heft_common as hc
import heft_operators as hops
import hs_seed

RES = hc.RES_PARTICLE
BOX = hc.BOXSIZE
DX = BOX / RES
MOMENT = os.environ.get("HS_MOMENT", "exact")
LAM_FRAC = float(os.environ.get("HS_LAMFRAC", 0.5))
K_FIT = float(os.environ.get("HS_KFIT", 1.0))
SEEDS = [int(v) for v in os.environ.get("HS_SEEDS", "0,1").split(",")]
OUT = Path(__file__).resolve().parent.parent / "results"
CACHE = Path("/pscratch/sd/c/cjacobus/hyppm_runs/halo_surrogate")
RESULTS = {}


def log(m):
    print(m, flush=True)


def main():
    t0 = time.time()
    from hs_s2_headtohead import (kgrid, hermitian_weight, band_balanced_weight,
                                  fit_and_score, spectra, closure_transfer, build_targets,
                                  deposit, as_contrast)
    log(f"=== v3 cross-fit over realizations {SEEDS} ===")
    kmag = kgrid()
    w_H = hermitian_weight(kmag.shape)
    edges = onp.geomspace(2 * onp.pi / BOX * 0.999, onp.pi * RES / BOX * 1.001, 25)
    w_fit = band_balanced_weight(kmag, w_H, edges)
    sel_band = (kmag > 0) & (kmag < K_FIT)
    heft_names = list(hops.OPERATOR_NAMES)

    def load_seed(real):
        c = CACHE / f"s2_ops_res{RES}_lam{LAM_FRAC}_{MOMENT}_real{real}.npz"
        if not c.exists():
            raise FileNotFoundError(f"{c} -- run `HS_REAL={real} python hs_s2_headtohead.py`")
        z = onp.load(c)
        d = {n: onp.fft.rfftn(z[f"H_{n}"]) for n in heft_names}
        coll = sorted(int(k.split("_")[1]) for k in z.files if k.startswith("C_"))
        for l in coll:
            d[f"C{l}"] = onp.fft.rfftn(z[f"C_{l}"])
        del z
        psi = hs_seed.load_psi(real)
        gid = hs_seed.load_fof(real)
        tg = build_targets(gid, psi)
        del psi
        return d, {k: onp.fft.rfftn(v["field"]) for k, v in tg.items()}, \
            {k: v["n_bar"] for k, v in tg.items()}, [f"C{l}" for l in coll]

    # ---- pass 1: fit on each seed ----
    coeffs, n_bars = {}, {}
    for real in SEEDS:
        t = time.time()
        d_all, tks, nb, coll_names = load_seed(real)
        n_bars[real] = nb
        cfgs = {"H": (heft_names, ("O_1",)),
                "H+C": (heft_names + coll_names, ("O_1",)),
                "C": (coll_names, ())}
        coeffs[real] = {}
        for tag, tk in tks.items():
            coeffs[real][tag] = {}
            for cn, (names, pin) in cfgs.items():
                lam_s = 1e-3 if any(n.startswith("C") for n in names) else 0.0
                b, cond = fit_and_score(d_all, names, tk, kmag, w_fit, sel_band, pin,
                                        smooth_levels=[n for n in names if n.startswith("C")],
                                        lam_smooth=lam_s)
                coeffs[real][tag][cn] = b
            log(f"  [fit] seed {real}, {tag}: 1+b_delta(H) = "
                f"{1+coeffs[real][tag]['H']['O_delta']:.4f}, "
                f"H+C = {1+coeffs[real][tag]['H+C']['O_delta']:.4f}")
        del d_all, tks
        log(f"  [fit] seed {real} done in {time.time()-t:.1f}s")

    # ---- pass 2: evaluate every seed with both seeds' coefficients ----
    out = {}
    for real in SEEDS:
        t = time.time()
        d_all, tks, nb, coll_names = load_seed(real)
        out[real] = {}
        for tag, tk in tks.items():
            out[real][tag] = {"n_bar": nb[tag]}
            for src in SEEDS:
                for cn in ("H", "H+C", "C"):
                    b = coeffs[src][tag][cn]
                    model = sum(b[n] * d_all[n] for n in b)
                    sp = spectra(model, tk, kmag, w_H, edges)
                    T_cl = closure_transfer(model, tk, d_all["O_1"], kmag, w_H, edges)
                    i_lo = int(onp.argmin(onp.abs(onp.asarray(sp["k"]) - 0.04)))
                    out[real][tag][f"{cn}|fit{src}"] = dict(
                        k=sp["k"].tolist(), P_err=sp["P_err"].tolist(),
                        r=sp["r"].tolist(), P_target=sp["P_target"].tolist(),
                        closure_dev=abs(1.0 - float(T_cl[i_lo])))
                    del model
        del d_all, tks
        log(f"  [eval] seed {real} done in {time.time()-t:.1f}s")

    # ---- the gate, with Delta_seed ----
    log("\n=== S2b with cross-fit coefficients, and Delta_seed ===")
    gates = {}
    ktab = onp.array(out[SEEDS[0]]["T_HEFT"]["H|fit%d" % SEEDS[0]]["k"])
    kpts = (0.40, 0.62, 0.80)
    for tag in ("T_HEFT", "T14", "T_all", "T13"):
        log(f"\n  --- {tag} ---")
        log(f"  {'evaluated on':<14s} {'coeffs from':<12s} " + "".join(f"{f'k={k:g}':>10s}"
                                                                      for k in kpts))
        rows = {}
        for real in SEEDS:
            for src in SEEDS:
                eH = onp.array(out[real][tag][f"H|fit{src}"]["P_err"])
                eHC = onp.array(out[real][tag][f"H+C|fit{src}"]["P_err"])
                rr = []
                for kk in kpts:
                    i = int(onp.argmin(abs(ktab - kk)))
                    rr.append(float(eHC[i] / eH[i]) if eH[i] > 0 else onp.nan)
                rows[(real, src)] = rr
                mark = "  (self)" if real == src else "  (CROSS)"
                log(f"  seed {real:<9d} {'seed %d' % src:<12s} "
                    + "".join(f"{v:10.3f}" for v in rr) + mark)
        # Delta_seed: how much the gate quantity moves when the coefficients' seed is swapped
        d_cross = [max(abs(rows[(r, SEEDS[0])][i] - rows[(r, SEEDS[1])][i]) for r in SEEDS)
                   for i in range(len(kpts))]
        # and the realization-to-realization scatter of the self-fit result
        d_real = [abs(rows[(SEEDS[0], SEEDS[0])][i] - rows[(SEEDS[1], SEEDS[1])][i])
                  for i in range(len(kpts))]
        log(f"  {'Delta_seed (coefficient transfer)':<38s}" + "".join(f"{v:10.3f}" for v in d_cross))
        log(f"  {'realization scatter (self-fit)':<38s}" + "".join(f"{v:10.3f}" for v in d_real))
        cross_ok = all(max(rows[(r, 1 - r if len(SEEDS) == 2 else r)][i] for r in SEEDS)
                       <= req for i, req in enumerate((0.90, 0.80, 0.80)))
        gates[tag] = dict(rows={f"{r}|{s}": v for (r, s), v in rows.items()},
                          delta_seed=d_cross, realization_scatter=d_real,
                          S2b_crossfit=bool(cross_ok))
        log(f"  S2b under CROSS-fit coefficients: {'PASS' if cross_ok else 'FAIL'}")

    RESULTS.update(dict(gates=gates, coefficients={str(k): v for k, v in coeffs.items()},
                        meta=dict(seeds=SEEDS, k_fit=K_FIT, lam_frac=LAM_FRAC, moment=MOMENT,
                                  k_points=list(kpts), wall_seconds=time.time() - t0)))
    path = OUT / f"HS_S2_CROSSFIT_res{RES}_{MOMENT}.json"
    with open(path, "w") as f:
        json.dump(RESULTS, f, indent=2, default=float)
    log(f"\n=== done in {time.time()-t0:.1f}s | wrote {path} ===")
    return 0


if __name__ == "__main__":
    sys.exit(main())
