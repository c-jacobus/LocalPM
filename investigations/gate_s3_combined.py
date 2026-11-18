"""Gate for the S3 COMBINED forward (2026-10-16, lightcone_hmc_mosaic forward(cvec=)): with held coefficients the chunk
paints sum_i c_i G_i directly (one field instead of NCHAN = 21). Compares it with sum_i c_i G_i from forward(channels=True)
on the same noise, for the reference c0 and a random positive c: max / rms relative difference, and k-resolved P ratio and
1 - r over the whole periodic plane; plus the warm wall time of each forward.
    LH_TRACER_BASIS=10 LH_TRACER_MATTER=1 LH_TRACER_SPLIT=1 LH_FSAT0=0.30 LH_TRACER_C0_MAT=0.1 LH_NCH=2 LH_NDEV=1 \
        python gate_s3_combined.py   -> results/gate_s3_combined.json
"""
import json
import os
import time
from pathlib import Path

import numpy as onp

os.environ.setdefault("LH_IC", "fftfree")
from hyppm.lightcone import lightcone_hmc_mosaic as LH  # noqa: E402
import jax  # noqa: E402

C, B = int(os.environ.get("GATE_C", 128)), int(os.environ.get("GATE_B", 32))
Mdl = LH.build(C, B)
assert Mdl["combine"], "needs the S3 tracer (LH_TRACER_SPLIT=1 with channels)"
eps = jax.random.normal(jax.random.PRNGKey(0), Mdl["shape"], LH.DT)
cs = {"c0": onp.asarray(LH.TRACER_C0, onp.float64),
      "random": onp.random.default_rng(3).uniform(0.2, 1.5, len(LH.TRACER_C0))}


def shells(a, b):
    A, Bf = onp.fft.rfftn(a), onp.fft.rfftn(b)
    n = a.shape
    k = [onp.fft.fftfreq(n[0]), onp.fft.fftfreq(n[1]), onp.fft.rfftfreq(n[2])]
    K = onp.sqrt(k[0][:, None, None] ** 2 + k[1][None, :, None] ** 2 + k[2][None, None, :] ** 2) * 2 * onp.pi / LH.DX
    e = onp.geomspace(0.02, K.max(), 16); i = onp.digitize(K, e) - 1
    pr, om = [], []
    for j in range(len(e) - 1):
        m = i == j
        paa, pbb, pab = (onp.abs(A[m]) ** 2).sum(), (onp.abs(Bf[m]) ** 2).sum(), (A[m] * Bf[m].conj()).real.sum()
        pr.append(pbb / paa - 1); om.append(1 - pab / onp.sqrt(paa * pbb))
    return float(onp.max(onp.abs(pr))), float(onp.max(om))


res = {}
for rep in range(2):                                     # rep 0 compiles
    t0 = time.time(); G = onp.asarray(Mdl["forward"](eps, channels=True)[0], onp.float64); t_ch = time.time() - t0
    for name, c in cs.items():
        t0 = time.time(); gc = onp.asarray(Mdl["forward"](eps, cvec=c)[0], onp.float64); t_c = time.time() - t0
        if rep == 0:
            continue
        ref = onp.tensordot(c, G, axes=1)
        d = gc - ref
        P1, R1 = shells(ref - ref.mean(), gc - gc.mean())
        res[name] = dict(max_rel=float(onp.abs(d).max() / onp.abs(ref).max()), rms_rel=float(d.std() / ref.std()),
                         max_abs_P_minus_1=P1, max_one_minus_r=R1, t_channels=t_ch, t_combined=t_c)
        print(f"{name}: max rel {res[name]['max_rel']:.2e} rms rel {res[name]['rms_rel']:.2e} max |P-1| {P1:.2e} "
              f"max 1-r {R1:.2e} | forward channels {t_ch:.2f} s, combined {t_c:.2f} s", flush=True)
res["passed"] = all(v["max_one_minus_r"] < 1e-8 and v["max_abs_P_minus_1"] < 1e-5 for v in res.values() if isinstance(v, dict))
print("GATE", "PASS" if res["passed"] else "FAIL")
(Path(__file__).resolve().parents[1] / "results" / "gate_s3_combined.json").write_text(json.dumps(res, indent=1))
