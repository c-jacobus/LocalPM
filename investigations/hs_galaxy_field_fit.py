"""The galaxy field each basis actually predicts, fitted against the HOD-painted target.

Everything upstream of this -- S2, the mass function, the barrier -- is scored on HALO fields. The
observable is galaxies, so this fits the same two bases (HEFT alone, HEFT + collapse) to the
Zheng-HOD galaxy field painted on the truth halos, and writes the fitted fields out as slabs so
they can be looked at rather than only summarised.

Target is the EXPECTED galaxy field, not the Poisson-sampled one. Push 1 measured why: 72% of
`P_err` against the sampled field is the target's own sampling noise, which is common to every arm
and swamps the difference between them. The sampled field is carried alongside for the figure, as
the thing an observation would actually hand you.

The fit is S2's own, unchanged and imported rather than re-implemented: constant `b_i` over
`k < K_FIT`, `O_1` pinned at 1, band-balanced weight, second-difference smoothness `1e-3` on the
collapse coefficients. Slabs are thin along a TRANSVERSE axis for the same reason as the
redshift-space figure.
"""
import json
import os
import time
from pathlib import Path

import numpy as onp
import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)

import hs_s2_headtohead as S2
import heft_operators as hops

RES, BOX, K_FIT = S2.RES, S2.BOX, S2.K_FIT
CORE_LEVELS = S2.CORE_LEVELS
CACHE = Path("/pscratch/sd/c/cjacobus/hyppm_runs/halo_surrogate")
OUT = Path("/global/u1/c/cjacobus/LocalPM/results")
REAL = int(os.environ.get("HS_REAL", 2))
BARRIER = os.environ.get("HS_BARRIER", "sc")
NBAR = float(os.environ.get("HS_NBAR", 3.0e-4))
SLAB_LO, SLAB_W = 0.0, 20.0
DX = BOX / RES
OPS_TAG = f"_real{REAL}_raw_pwhessian" + ("" if BARRIER == "smt" else f"_{BARRIER}")
TAG = OPS_TAG + ("_nested" if os.environ.get("HS_NESTED", "0") == "1" else "")


def log(m):
    print(m, flush=True)


def rfft_gpu(a):
    return onp.asarray(jnp.fft.rfftn(jnp.asarray(a, dtype=jnp.float64)))


def main():
    t0 = time.time()
    log(f"=== galaxy-field fit (seed {REAL}, barrier {BARRIER}, n_bar {NBAR:.1e}) ===")
    log(f"    devices: {jax.devices()}")

    z = onp.load(CACHE / f"s2_ops_res{RES}_lam{S2.LAM_FRAC}_{S2.MOMENT}{OPS_TAG}.npz")
    heft_names = list(hops.OPERATOR_NAMES)
    coll_names = [f"C{l}" for l in CORE_LEVELS]
    real_ops, d_all = {}, {}
    for n in heft_names:
        real_ops[n] = z[f"H_{n}"]
        d_all[n] = rfft_gpu(real_ops[n])
    for l in CORE_LEVELS:
        real_ops[f"C{l}"] = z[f"C_{l}"]
        d_all[f"C{l}"] = rfft_gpu(real_ops[f"C{l}"])
    log(f"[ops] {len(d_all)} operators transformed, {time.time()-t0:.0f}s")

    gal_exp = onp.load(CACHE / f"hod_expected_real{REAL}.npy").astype(onp.float64)
    gal_smp = onp.load(CACHE / f"hod_target_real{REAL}_nbar{NBAR:.1e}.npy").astype(onp.float64)
    tk = rfft_gpu(gal_exp)
    tk_s = rfft_gpu(gal_smp)
    log(f"[target] expected std={gal_exp.std():.4f}, sampled std={gal_smp.std():.4f}")

    kmag = S2.kgrid()
    w_H = S2.hermitian_weight(kmag.shape)
    edges = onp.geomspace(2 * onp.pi / BOX * 0.999, onp.pi * RES / BOX * 1.001, 25)
    w_fit = S2.band_balanced_weight(kmag, w_H, edges)
    sel_band = (kmag > 0) & (kmag < K_FIT)

    CONFIGS = {"H": (heft_names, ("O_1",)),
               "H+C": (heft_names + coll_names, ("O_1",))}
    if os.environ.get("HS_NESTED", "0") == "1":
        # sec 26's nested arms on the galaxy target: C0 = collapse only (no anchor), C1 = collapse
        # plus O_1 with b_1 = 1 PINNED -- the number-conservation anchor and the source of the
        # b_E runtime check that caught the four-session delta_L sign error
        CONFIGS = {"H": (heft_names, ("O_1",)),
                   "C0": (coll_names, ()),
                   "C1": (["O_1"] + coll_names, ("O_1",)),
                   "H+C": (heft_names + coll_names, ("O_1",))}
    results, slabs = {}, {}
    i0, i1 = int(SLAB_LO / DX), int((SLAB_LO + SLAB_W) / DX)
    sel_slab = (slice(i0, i1), slice(None), slice(None))
    slabs["gal_expected"] = gal_exp[sel_slab].mean(axis=0).astype(onp.float32)
    slabs["gal_sampled"] = gal_smp[sel_slab].mean(axis=0).astype(onp.float32)
    del gal_exp, gal_smp

    for cname, (names, pin) in CONFIGS.items():
        lam_s = 1e-3 if any(n.startswith("C") for n in names) else 0.0
        b, cond = S2.fit_and_score(d_all, names, tk, kmag, w_fit, sel_band, pin,
                                   smooth_levels=[n for n in names if n.startswith("C")],
                                   lam_smooth=lam_s)
        model_k = sum(b[n] * d_all[n] for n in names)
        sp = S2.spectra(model_k, tk, kmag, w_H, edges)
        sp_s = S2.spectra(model_k, tk_s, kmag, w_H, edges)
        del model_k
        # real-space synthesis is the SAME linear combination, no second transform needed
        model_r = sum(b[n] * real_ops[n] for n in names)
        slabs[f"gal_{cname.replace('+','')}"] = model_r[sel_slab].mean(axis=0).astype(onp.float32)
        del model_r
        i4 = int(onp.argmin(onp.abs(sp["k"] - 0.4)))
        i8 = int(onp.argmin(onp.abs(sp["k"] - 0.8)))
        results[cname] = dict(
            b={k: float(v) for k, v in b.items()}, cond=cond,
            k=sp["k"].tolist(), n_modes=sp["n_modes"].tolist(),
            P_err=sp["P_err"].tolist(), P_target=sp["P_target"].tolist(),
            T=sp["T"].tolist(), r=sp["r"].tolist(),
            P_err_sampled=sp_s["P_err"].tolist(), P_target_sampled=sp_s["P_target"].tolist(),
            T_sampled=sp_s["T"].tolist(), r_sampled=sp_s["r"].tolist())
        log(f"  {cname:<4s} cond={cond:9.2e}  b_delta={b.get('O_delta', float('nan')):+.4f}  "
            f"r(0.4)={sp['r'][i4]:.4f}  r(0.8)={sp['r'][i8]:.4f}  "
            f"P_err(0.4)={sp['P_err'][i4]:.2f}  P_err(0.8)={sp['P_err'][i8]:.2f}")

    kk = onp.array(results["H"]["k"])
    for tgt in ("", "_sampled"):
        rH = onp.array(results["H"][f"P_err{tgt}"])
        rHC = onp.array(results["H+C"][f"P_err{tgt}"])
        lab = "sampled" if tgt else "expected"
        for kq in (0.2, 0.4, 0.62, 0.8):
            i = int(onp.argmin(onp.abs(kk - kq)))
            log(f"  [{lab:8s}] k={kk[i]:.3f}  P_err(H+C)/P_err(H) = {rHC[i]/rH[i]:.4f}")

    onp.savez_compressed(CACHE / f"hod_fit_slabs{TAG}.npz", slab=SLAB_W, dx=DX, box=BOX,
                         slab_axis=0, **slabs)
    p = OUT / f"HS_GALFIT{TAG}.json"
    json.dump(dict(results=results,
                   meta=dict(res=RES, seed=REAL, barrier=BARRIER, n_bar=NBAR, k_fit=K_FIT,
                             target="expected", wall_seconds=time.time() - t0)),
              open(p, "w"), indent=1)
    log(f"\n=== done in {time.time()-t0:.1f}s | wrote {p} ===")


if __name__ == "__main__":
    main()
