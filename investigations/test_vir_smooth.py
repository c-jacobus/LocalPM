"""SAMPLING_RESULTS 9.111: what the smooth FoG threshold (OM_VIR_SMOOTH, 9.110) does to the forward model of the periodic harness.

    python test_vir_smooth.py field TAG     # (env: the cosmo3_muse_env.sh model, OM_VIR_SMOOTH / OM_PGD as wanted) the galaxy field of the
                                            # seed-1000 self-mock phases at the truth -> $R/cosmo3_muse_jhmc_k03/vir_smooth_TAG.npz
    python test_vir_smooth.py compare A B   # P0 / P2 of B over A per k bin (k_f bins of width 2 k_f to 0.5), real-space rms difference
                                            # -> results/vir_smooth_compare_A_vs_B.json
"""
import json
import os
import sys
from pathlib import Path

import numpy as onp

R = Path("/pscratch/sd/c/cjacobus/hyppm_runs/cosmo3_muse_jhmc_k03"); ROOT = Path(__file__).resolve().parents[1]
P_TRUE = onp.array([0.14302696453119998, 3.0366466285505247, 0.6736, 1.2222309084468395, 0.47837, -0.10194, -2.00395])

if sys.argv[1] == "field":
    sys.path.insert(0, str(Path(__file__).resolve().parent)); sys.argv = sys.argv[:2] + sys.argv[2:]
    tag = sys.argv[2]; sys.argv = sys.argv[:1]
    import jax.numpy as jnp
    import cosmo3 as C3
    M = C3.M; PO = M.Posterior(); T3 = C3.Theta3()          # Posterior() defines GALAXY_CH / SPLIT_FIXED
    rng = onp.random.default_rng(1000); s = jnp.asarray(rng.standard_normal(M.SHAPE)); _ = rng.standard_normal(4)
    Sv, vf, tb = T3.pack(jnp.asarray(P_TRUE[:3])); G = M.GALAXY_CH(s, Sv, vf, tb); Gf, dd = M.SPLIT_FIXED(G, jnp.zeros(M.SHAPE))
    g = -dd + jnp.tensordot(jnp.asarray(P_TRUE[3:]), Gf, 1)
    out = R / f"vir_smooth_{tag}.npz"; onp.savez(out, g=onp.asarray(g, onp.float32), smooth=float(os.environ.get("OM_VIR_SMOOTH", 0)), pgd=os.environ.get("OM_PGD", "0"),
                                                  box=float(M.BOX), res=int(M.RES))
    print(f"[vir_smooth] {tag}: OM_VIR_SMOOTH {os.environ.get('OM_VIR_SMOOTH', '0')} OM_PGD {os.environ.get('OM_PGD', '0')}; galaxy field mean {float(g.mean()):.4f} "
          f"sd {float(g.std()):.4f} max {float(g.max()):.1f} -> {out}")
    sys.exit(0)

if sys.argv[1] == "compare":
    a, b = sys.argv[2], sys.argv[3]; A, B = onp.load(R / f"vir_smooth_{a}.npz"), onp.load(R / f"vir_smooth_{b}.npz")
    ga, gb = A["g"].astype(onp.float64), B["g"].astype(onp.float64); n = ga.shape[0]; box = float(A["box"]); kf = 2 * onp.pi / box
    k1 = 2 * onp.pi * onp.fft.fftfreq(n, box / n); kz = 2 * onp.pi * onp.fft.rfftfreq(n, box / n)
    K = onp.sqrt(k1[:, None, None] ** 2 + k1[None, :, None] ** 2 + kz[None, None, :] ** 2); MU = onp.abs(kz)[None, None, :] / onp.maximum(K, 1e-12)
    L2 = 0.5 * (3 * MU ** 2 - 1); W = onp.ones_like(K); W[..., 1:-1] = 2.0            # rfft multiplicity
    Fa, Fb = onp.fft.rfftn(ga - ga.mean()), onp.fft.rfftn(gb - gb.mean()); Pa, Pb, X = onp.abs(Fa) ** 2, onp.abs(Fb) ** 2, onp.real(Fa * onp.conj(Fb))
    edges = kf * onp.arange(0.5, 0.5 / kf + 0.5 + 1e-9, 2); rows = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (K >= lo) & (K < hi)
        p0a, p0b = (W * Pa)[m].sum(), (W * Pb)[m].sum(); p2a, p2b = (W * Pa * L2)[m].sum() * 5, (W * Pb * L2)[m].sum() * 5
        r = (W * X)[m].sum() / onp.sqrt(p0a * p0b)
        rows.append(dict(k=0.5 * (lo + hi), P0_ratio=p0b / p0a, P2_ratio=p2b / p2a if abs(p2a) > 0 else None, P2a_over_P0a=p2a / p0a, r=r))
    rms = float(onp.sqrt(onp.mean((gb - ga) ** 2)) / ga.std())
    res = dict(a=a, b=b, smooth=[float(A["smooth"]), float(B["smooth"])], pgd=[str(A["pgd"]), str(B["pgd"])], realspace_rms_diff_over_sd=rms, bins=rows)
    (ROOT / "results" / f"vir_smooth_compare_{a}_vs_{b}.json").write_text(json.dumps(res, indent=1))
    print(f"{b} vs {a}: real-space rms difference / sd {rms:.2e}")
    for r_ in rows:
        if r_["k"] <= 0.5:
            print(f"  k {r_['k']:.3f}: P0 ratio {r_['P0_ratio']:.5f}  P2 ratio {r_['P2_ratio']:.4f} (P2/P0 {r_['P2a_over_P0a']:+.3f})  r {r_['r']:.6f}")
