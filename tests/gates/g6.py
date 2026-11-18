"""Gates G6 (chunked two-level vs global reference) and G7 (translation invariance), FFT_FREE_IC_LPT.md
sec 4. Periodic test box with a global FFT reference available: the same white noise synthesised
(i) globally by FFT with the exact continuum target and (ii) chunked by the two-level FFT-free path
(fine: G1_profile separable Gaussians per chunk; coarse: F = 4 coif3 restriction + multigrid/kernel
operator of `multilevel`; Psi's coarse part by a band-optimised derivative after prolongation).

G6 pass: r(k) > 0.9999 and |P_chunk/P_global - 1| < 1e-3 across the band (k_F .. k_band), for
delta and Psi. G7: shift the chunk decomposition by half a chunk on every axis, re-synthesise from
the same noise, report the difference power (low k specifically).

    CUDA_VISIBLE_DEVICES=0 python tests/gates/g6.py [RES] [NC]
"""
import os
import sys
import time

import numpy as onp
import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from hyppm.ic import gauss_fit as gf, sepconv as sc, multilevel as ml, synthesis as sy, twolevel as tl  # noqa
from hyppm.ic.ledger import record  # noqa: E402
from hyppm.ic.metrics import shell_stats, shell_stats_vec  # noqa: E402

RES = int(sys.argv[1]) if len(sys.argv) > 1 else 512
NC = int(sys.argv[2]) if len(sys.argv) > 2 else 2
RMAX = float(os.environ.get("G6_RMAX", 200.0))      # coarse kernel radius, Mpc/h
DR = float(os.environ.get("G6_DR", 6.0))            # its B-spline knot spacing
SCREEN = float(os.environ.get("G6_SCREEN", 5.0))    # shortest pole screening length
PPD = int(os.environ.get("G6_PPD", 3))              # poles per decade in b
CW = float(os.environ.get("G6_CW", 0.3))            # weight of the Brillouin-zone corner points
NCYC = int(os.environ.get("G6_NCYC", 16))           # multigrid V-cycles per pole
DTYPE = jnp.float32 if os.environ.get("G6_DTYPE", "64") == "32" else jnp.float64
KRANK = int(os.environ.get("G6_KRANK", 0)) or None   # Tucker rank of K_B (N2); None = dense
TAG = ("" if DTYPE == jnp.float64 else "_f32") + (f"_tucker{KRANK}" if KRANK else "") \
    + (f"_ncyc{NCYC}" if NCYC != 16 else "")


BAO = None


def main():
    global BAO
    pk = gf.load_pk()
    t0 = time.time()
    if os.environ.get("G6_FITS", "ledger") == "build":
        # 2026-11-16: the fits the PRODUCTION model uses under HYPPM_PHYSICS=diffpm (hyppm/ic/fits_build.py: broadband fine level +
        # coarse level fitted to the true spectrum), at G6_DX (default 1000 / 512); the reference below uses gf.load_pk() = that spectrum
        from hyppm.ic import fits_build as FB
        from hyppm import physics as _ph
        F_ = FB.cached(float(os.environ.get("G6_DX", 1000.0 / 512)), os.environ.get("G6_TAG", _ph.spectrum_tag(float(os.environ.get("G6_DX", 1000.0 / 512)))), gf.load_pk)
        spec, cd, cp = F_["spec"], F_["cd"], F_["cp"]
        BAO = F_.get("bao")                              # the three-level fits (tag ..._bao3): the BAO level's kernels
        h = spec.h
        kb = 0.65 * onp.pi / h
    else:
        fd, fp = gf.fits_from_ledger(0.25, key="G1_profile")
        spec = sc.make_spec(fd, fp)
        h = spec.h
        kb = 0.65 * onp.pi / h
        cd = ml.fit_coarse("delta", fd, fp, pk, rmax=RMAX, dr=DR, k_max=onp.pi / (4 * h), screen_min=SCREEN,
                           poles_per_decade=PPD, corner_weight=CW)
        cp = ml.fit_coarse("phi", fd, fp, pk, rmax=RMAX, dr=DR, k_max=onp.pi / (4 * h), screen_min=SCREEN,
                           poles_per_decade=PPD, corner_weight=CW)
    print(f"coarse fits: delta {cd.fit_err:.1e}/{cd.fit_err_all_dirs:.1e}, phi {cp.fit_err:.1e}/"
          f"{cp.fit_err_all_dirs:.1e} (dir-avg / all dirs), {len(cd.poles)} poles, kernel "
          f"{cd.kernel.shape} ({time.time() - t0:.0f}s)", flush=True)
    eps = jax.random.normal(jax.random.PRNGKey(7), (RES,) * 3, jnp.float64).astype(DTYPE)
    t0 = time.time()
    d, p, parts = sy.synthesize_two_level(eps, spec, cd, cp, nc=NC, n_cycles=NCYC,
                                          kernel_rank=KRANK, bao=BAO)
    d, p = onp.asarray(d, dtype=onp.float64), onp.asarray(p, dtype=onp.float64)
    print(f"two-level synthesis {time.time() - t0:.0f}s (incl. compiles)", flush=True)
    rd, rp = tl.global_reference(onp.asarray(eps, dtype=onp.float64), h, pk)
    kF = 2 * onp.pi / (RES * h)
    edges = onp.r_[onp.geomspace(kF * 0.999, 0.1, 8)[:-1], onp.geomspace(0.1, 0.45, 6)[:-1],
                   onp.geomspace(0.45, kb, 4)]
    sd = shell_stats(d, rd, h, edges=edges)
    sp = shell_stats_vec(p, rp, h, edges=edges)
    for name, st in [("delta", sd), ("psi", sp)]:
        print(f"{name:5s} k    " + " ".join(f"{v:8.4f}" for v in st["k"]))
        print(f"      P-1  " + " ".join(f"{v - 1:+8.1e}" for v in st["P_ratio"]))
        print(f"      1-r  " + " ".join(f"{v:8.1e}" for v in st["one_minus_r"]), flush=True)
    worst = dict(delta_dP=float(max(abs(onp.array(sd["P_ratio"]) - 1))),
                 delta_1mr=float(max(sd["one_minus_r"])),
                 psi_dP=float(max(abs(onp.array(sp["P_ratio"]) - 1))),
                 psi_1mr=float(max(sp["one_minus_r"])))
    g6_pass = max(worst["delta_dP"], worst["psi_dP"]) < 1e-3 and \
        max(worst["delta_1mr"], worst["psi_1mr"]) < 1e-4
    print("G6", worst, "PASS" if g6_pass else "FAIL", flush=True)
    # G7: shifted decomposition
    d2, p2, _ = sy.synthesize_two_level(eps, spec, cd, cp, nc=NC, shift=RES // NC // 2, n_cycles=NCYC,
                                     kernel_rank=KRANK, bao=BAO)
    g7 = dict(delta_rms_rel=float(onp.sqrt(onp.mean((d - d2) ** 2) / onp.mean(rd ** 2))),
              psi_rms_rel=float(onp.sqrt(onp.mean((p - p2) ** 2) / onp.mean(rp ** 2))),
              delta_diff_power_over_P=shell_stats(d - d2, rd, h, edges=edges)["P_ratio"],
              psi_diff_power_over_P=shell_stats_vec(p - p2, rp, h, edges=edges)["P_ratio"])
    print(f"G7 shift: rms diff/rms delta {g7['delta_rms_rel']:.1e}, psi {g7['psi_rms_rel']:.1e}; "
          f"lowest-k difference power / P: delta {g7['delta_diff_power_over_P'][0]:.1e} psi "
          f"{g7['psi_diff_power_over_P'][0]:.1e}", flush=True)
    record("G6" + TAG, dict(dtype=str(DTYPE.__name__),criterion="r > 0.9999 and |P_chunk/P_global - 1| < 1e-3 across the band",
                      config=dict(RES=RES, NC=NC, h=h, fine="G1_profile", F=4, filter="coif3",
                                  coarse=dict(rmax=RMAX, dr=DR, screen_min=SCREEN, corner_weight=CW,
                                              poles=len(cd.poles), n_cycles=NCYC,
                                              fit_err=dict(delta=[cd.fit_err, cd.fit_err_all_dirs],
                                                           phi=[cp.fit_err, cp.fit_err_all_dirs]))),
                      delta=sd, psi=sp, worst=worst, passed=bool(g6_pass)))
    record("G7" + TAG, dict(criterion="decomposition shifted by half a chunk: difference at roundoff, "
                                "no low-k excess", config=dict(RES=RES, NC=NC), **g7,
                      passed=bool(max(g7["delta_rms_rel"], g7["psi_rms_rel"]) < 1e-10)))


if __name__ == "__main__":
    main()
