"""IR3 -- G6 with the three-level synthesis (fine R + coarse band T(1-S)-R + IR level T S).

Same test as G6 (periodic 1 Gpc/h box, 512^3, exact FFT target on the same noise; pass: |dP| < 1e-3
and 1-r < 1e-4 over k_F .. 0.65 k_Nyq for delta and Psi), with the coarse multigrid refit to the band
and the IR level (irlevel.py) periodic on the whole box. Also: pole count and fit error of the band
refit against the 20-pole baseline, the coarse-operator time at the production settings (Tucker-12,
12 cycles), and the box mean (must be 0 after the IR0 fix).

    CUDA_VISIBLE_DEVICES=0 python tests/gates/ir3_three_level.py [k_s ...]
"""
import os
import sys
import time

import numpy as onp
import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from hyppm.ic import gauss_fit as gf, sepconv as sc, multilevel as ml, synthesis as sy, twolevel as tl, irlevel as il, restriction as rs  # noqa
from hyppm.ic.ledger import record  # noqa: E402
from hyppm.ic.metrics import shell_stats, shell_stats_vec  # noqa: E402

RES, NC = 512, 2
CO = dict(rmax=200.0, dr=6.0, screen_min=5.0, poles_per_decade=3, corner_weight=0.3)
PPD_BAND = int(os.environ.get("IR_PPD", 5))   # band refit: 5/decade halves the symbol error (4.4e-4 vs 9e-4)
KS = [float(a) for a in sys.argv[1:]] or [0.02, 0.03]
LEV_IR = int(os.environ.get("IR_LEVELS", 2))       # coarse -> IR restriction levels (h_ir = 4 h * 2^L)


def coarse_time(eps, cd, cp, n_cycles, kr):
    lo = jax.jit(lambda e: rs.restrict(e, "coif3", 2))(eps).astype(jnp.float32)
    f = jax.jit(lambda x: (ml.apply_coarse(x, cd, n_cycles, kernel_rank=kr),
                           ml.apply_coarse(x, cp, n_cycles, kernel_rank=kr)))
    jax.block_until_ready(f(lo))
    ts = []
    for _ in range(3):
        t = time.perf_counter()
        jax.block_until_ready(f(lo))
        ts.append(time.perf_counter() - t)
    return float(onp.median(ts))


def main():
    pk = gf.load_pk()
    fd, fp = gf.fits_from_ledger(0.25, key="G1_profile")
    spec = sc.make_spec(fd, fp)
    h = spec.h
    kb = 0.65 * onp.pi / h
    eps = jax.random.normal(jax.random.PRNGKey(7), (RES,) * 3, jnp.float64)
    rd, rp = tl.global_reference(onp.asarray(eps), h, pk)
    kF = 2 * onp.pi / (RES * h)
    edges = onp.r_[onp.geomspace(kF * 0.999, 0.1, 8)[:-1], onp.geomspace(0.1, 0.45, 6)[:-1],
                   onp.geomspace(0.45, kb, 4)]
    base_d = ml.fit_coarse("delta", fd, fp, pk, k_max=onp.pi / (4 * h), **CO)
    base_p = ml.fit_coarse("phi", fd, fp, pk, k_max=onp.pi / (4 * h), **CO)
    t_base = coarse_time(eps, base_d, base_p, 12, 12)
    print(f"baseline coarse: {len(base_d.poles)} poles, fit {base_d.fit_err:.1e}/{base_p.fit_err:.1e}, "
          f"{t_base * 1e3:.0f} ms (f32, Tucker-12, 12 cycles, delta+phi)", flush=True)
    for ks in KS:
        t0 = time.time()
        cd = il.fit_coarse_band("delta", fd, fp, pk, ks, k_max=onp.pi / (4 * h), **dict(CO, poles_per_decade=PPD_BAND))
        cp = il.fit_coarse_band("phi", fd, fp, pk, ks, k_max=onp.pi / (4 * h), **dict(CO, poles_per_decade=PPD_BAND))
        ir = il.IRSpec(h_fine=h, k_s=ks, levels_ir=LEV_IR)
        t_c = coarse_time(eps, cd, cp, 12, 12)
        print(f"k_s {ks}: band refit {len(cd.poles)} poles (screening {1 / onp.sqrt(cd.poles[0]):.0f}"
              f"-{1 / onp.sqrt(cd.poles[-1]):.0f} Mpc/h), fit {cd.fit_err:.1e}/{cd.fit_err_all_dirs:.1e} "
              f"delta, {cp.fit_err:.1e}/{cp.fit_err_all_dirs:.1e} phi; coarse {t_c * 1e3:.0f} ms "
              f"({t_base / t_c:.2f}x faster); fits {time.time() - t0:.0f}s", flush=True)
        d, p, _ = sy.synthesize_two_level(eps, spec, cd, cp, nc=NC, n_cycles=16, ir=ir, pk=pk)
        d, p = onp.asarray(d, onp.float64), onp.asarray(p, onp.float64)
        sd = shell_stats(d, rd, h, edges=edges)
        sp = shell_stats_vec(p, rp, h, edges=edges)
        for name, st in [("delta", sd), ("psi", sp)]:
            print(f"  {name:5s} k    " + " ".join(f"{v:8.4f}" for v in st["k"]))
            print(f"        P-1  " + " ".join(f"{v - 1:+8.1e}" for v in st["P_ratio"]))
            print(f"        1-r  " + " ".join(f"{v:8.1e}" for v in st["one_minus_r"]), flush=True)
        worst = dict(delta_dP=float(max(abs(onp.array(sd["P_ratio"]) - 1))),
                     delta_1mr=float(max(sd["one_minus_r"])),
                     psi_dP=float(max(abs(onp.array(sp["P_ratio"]) - 1))),
                     psi_1mr=float(max(sp["one_minus_r"])))
        ok = max(worst["delta_dP"], worst["psi_dP"]) < 1e-3 and max(worst["delta_1mr"], worst["psi_1mr"]) < 1e-4
        print(f"  IR3 k_s {ks} h_ir {ir.h_ir}: {worst} {'PASS' if ok else 'FAIL'}; box mean {d.mean():+.1e}", flush=True)
        record(f"IR3_ks{ks}" + ("" if LEV_IR == 2 else f"_lev{LEV_IR}") + ("" if PPD_BAND == 3 else f"_ppd{PPD_BAND}"), dict(criterion="G6's: |dP| < 1e-3, 1-r < 1e-4, k_F..0.65 k_Nyq",
                                   config=dict(RES=RES, NC=NC, k_s=ks, h_ir=ir.h_ir, coarse=CO,
                                               poles=len(cd.poles), s_min_factor=3.0,
                                               fit_err=dict(delta=[cd.fit_err, cd.fit_err_all_dirs],
                                                            phi=[cp.fit_err, cp.fit_err_all_dirs])),
                                   coarse_ms=dict(band=t_c * 1e3, baseline=t_base * 1e3,
                                                  baseline_poles=len(base_d.poles)),
                                   delta=sd, psi=sp, worst=worst, box_mean=float(d.mean()), passed=bool(ok)))


if __name__ == "__main__":
    main()
