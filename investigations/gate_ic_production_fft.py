"""The PRODUCTION chunked FFT-free IC stage against the FFT reference of the same white noise and the same spectrum (2026-11-16,
user: "gate against FFT-based CAMB"): the lightcone model is built (its own tile, buffer, ghost shell, physics switch), its IC stage
synthesises delta_L from the noise (assembled from the chunk cores, `Mdl["ics"]`), and that field is compared per k shell with
hyppm.ic.twolevel.global_reference (numpy FFT, exact continuum target sqrt(P / h^3)) on the model's periodic prior domain.
Aggregated per shell before ratioing (P_model / P_ref - 1 and 1 - r), from k_F to 0.65 k_Nyq (the fine fit's band) and beyond.
The absolute check: sigma_8 of the reference field's spectrum is the table's (printed by the bench); here the field's own std.

    HYPPM_IC_LEVELS=3 CH_DX=3.90625 LH_NCH=1 LH_NDEV=1 LH_TRACER=none CH_GHOST=4 GATE_C=256 GATE_B=8 python gate_ic_production_fft.py
    -> results/gate_ic_production_fft_<tag>.json"""
import json
import os
from pathlib import Path

import numpy as onp
from hyppm.lightcone import lightcone_hmc_mosaic as LH
from hyppm import physics as PH
from hyppm.ic import gauss_fit as gf, twolevel as tl
from hyppm.ic.metrics import shell_stats
import jax

C, B = int(os.environ.get("GATE_C", 256)), int(os.environ.get("GATE_B", 16))
Mdl = LH.build(C, B)
shape = Mdl["shape"]
assert shape[0] == shape[1] == shape[2], shape
eps = jax.random.normal(jax.random.PRNGKey(7), shape, LH.DT)
dL = onp.asarray(Mdl["ics"](eps)[0], onp.float64)
h = LH.DX
pk = gf.load_pk()
ref, _ = tl.global_reference(onp.asarray(eps, onp.float64), h, pk)
kN, kF = onp.pi / h, 2 * onp.pi / (shape[0] * h)
edges = onp.r_[onp.geomspace(kF * 0.999, 0.1, 8)[:-1], onp.geomspace(0.1, 0.65 * kN, 12), [0.8 * kN, kN]]
st = shell_stats(dL, ref, h, edges=edges)
k, pr, r1 = onp.asarray(st["k"]), onp.asarray(st["P_ratio"]) - 1, onp.asarray(st["one_minus_r"])
band = k <= 0.65 * kN
print("[icfft] k    " + " ".join(f"{v:8.4f}" for v in k), flush=True)
print("[icfft] P-1  " + " ".join(f"{v:+8.1e}" for v in pr), flush=True)
print("[icfft] 1-r  " + " ".join(f"{v:8.1e}" for v in r1), flush=True)
rec = dict(C=C, B=B, dx=h, shape=list(shape), physics=PH.MODE, ic_levels=PH.ic_levels(LH.DX), spectrum=PH.spectrum_tag(LH.DX) if PH.diffpm_on() else "eh",
           std_model=float(dL.std()), std_reference=float(ref.std()), mean_model=float(dL.mean()),
           k=k.tolist(), P_ratio_minus_1=pr.tolist(), one_minus_r=r1.tolist(),
           worst_in_band=dict(dP=float(onp.max(onp.abs(pr[band]))), one_minus_r=float(onp.max(r1[band])), k_of_worst_dP=float(k[band][onp.argmax(onp.abs(pr[band]))])))
rec["passed"] = bool(rec["worst_in_band"]["dP"] < 1e-3 and rec["worst_in_band"]["one_minus_r"] < 1e-4)
print(f"[icfft] std model {rec['std_model']:.5f} reference {rec['std_reference']:.5f}; worst in band dP {rec['worst_in_band']['dP']:.2e} at k = "
      f"{rec['worst_in_band']['k_of_worst_dP']:.3f}, 1 - r {rec['worst_in_band']['one_minus_r']:.2e}: {'PASS' if rec['passed'] else 'FAIL'}", flush=True)
tag = os.environ.get("GATE_TAG", f"n{int(round(1000 / h))}_c{C}_lev{PH.ic_levels(LH.DX)}")
(Path(__file__).resolve().parents[1] / "results" / f"gate_ic_production_fft_{tag}.json").write_text(json.dumps(rec, indent=1))
