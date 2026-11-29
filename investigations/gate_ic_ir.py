"""The production chunked IC stage, delta_L AND psi_1, against the FFT reference of the same noise and spectrum -- the gate of the IR
level (HYPPM_IC_IR=1; DIFFPM_DESIGN.md section 14 step 1; the production counterpart of tests/gates/ir3_three_level.py).
gate_ic_production_fft.py checks delta_L only; the IR level exists for the DISPLACEMENT (its variance lives at k ~ 0.01-0.05), so
this gate assembles psi_1 from the chunk cores of the IC windows as well (device mode with kept windows, LH_DEVCACHE=full).

    HYPPM_IC_IR=1 LH_DEVCACHE=full LH_NCH=2 LH_NDEV=1 LH_TRACER=none GATE_C=256 GATE_B=16 python gate_ic_ir.py
    -> results/gate_ic_ir_<tag>.json      pass (G6's criterion): |dP| < 1e-3 and 1 - r < 1e-4 from k_F to 0.65 k_Nyq, both fields
"""
import json
import os
from pathlib import Path

import numpy as onp
from hyppm.lightcone import lightcone_hmc_mosaic as LH
from hyppm import physics as PH
from hyppm.ic import gauss_fit as gf, twolevel as tl
from hyppm.ic.metrics import shell_stats, shell_stats_vec
import jax

assert os.environ.get("LH_DEVCACHE") == "full", "run with LH_DEVCACHE=full (the IC windows are kept and returned)"
C, B = int(os.environ.get("GATE_C", 256)), int(os.environ.get("GATE_B", 16))
Mdl = LH.build(C, B)
shape = Mdl["shape"]
assert shape[0] == shape[1] == shape[2], shape
N = shape[0]
eps = jax.random.normal(jax.random.PRNGKey(7), shape, LH.DT)
if os.environ.get("HYPPM_IC_IR_EXT", "0") == "1":
    # the IR fields computed OUTSIDE the model (here: by the same function on the same noise, so the result must equal the internal
    # path) and handed in; the cotangent it returns is checked against the internal adjoint by gate_ic_ir_ext_adjoint below
    from hyppm.ic import fftfree_ic_chunked as FIC, irlevel as IL, restriction as RS
    Fq = FIC.load_fits(LH.DX)
    cshape = tuple(n // 4 for n in shape)
    glo = RS.restrict(eps, "coif3", 2).astype(LH.DT)
    irf, _ = IL.make_on_coarse(cshape, Fq["ir"], LH.DT)
    FIC.IR_EXT["fields"] = tuple(onp.asarray(v) for v in jax.jit(irf)(glo))
W, _ = Mdl["ic_groups"](eps)
chunks = [tuple(int(v) for v in c) for c in Mdl["chunks"]]
nd = W[0][0].shape[0]
dL = onp.zeros(shape, onp.float64)
psi = onp.zeros((3,) + tuple(shape), onp.float64)
for gi, (P1, _P2, DLw) in enumerate(W):
    P1, DLw = onp.asarray(P1), onp.asarray(DLw)
    Lp = int(round(P1.shape[1] ** (1 / 3)))
    Bp = (Lp - C) // 2
    P1 = onp.moveaxis(P1.reshape(nd, Lp, Lp, Lp, 3), -1, 1)
    for i, c in enumerate(chunks[gi * nd:(gi + 1) * nd]):
        x, y, z = (v * C for v in c)
        dL[x:x + C, y:y + C, z:z + C] = DLw[i] if DLw.shape[-1] == C else DLw[i, B:B + C, B:B + C, B:B + C]
        psi[:, x:x + C, y:y + C, z:z + C] = P1[i, :, Bp:Bp + C, Bp:Bp + C, Bp:Bp + C]
h = LH.DX
pk = gf.load_pk()
rd, rp = tl.global_reference(onp.asarray(eps, onp.float64), h, pk)
rp = rp - rp.mean(axis=(1, 2, 3), keepdims=True)
kN, kF = onp.pi / h, 2 * onp.pi / (N * h)
edges = onp.r_[onp.geomspace(kF * 0.999, 0.1, 8)[:-1], onp.geomspace(0.1, 0.65 * kN, 12), [0.8 * kN, kN]]
sd = shell_stats(dL, rd, h, edges=edges)
sp = shell_stats_vec(psi, rp, h, edges=edges)
rec = dict(C=C, B=B, dx=h, shape=list(shape), ic_ir=int(PH.ic_ir()), ic_levels=PH.ic_levels(h), spectrum=PH.spectrum_tag(h),
           std=dict(delta=float(dL.std()), delta_ref=float(rd.std()), psi_rms=float(onp.sqrt((psi ** 2).sum(0).mean())),
                    psi_rms_ref=float(onp.sqrt((rp ** 2).sum(0).mean()))), mean_delta=float(dL.mean()))
worst = {}
for name, st in (("delta", sd), ("psi", sp)):
    k, pr, r1 = onp.asarray(st["k"]), onp.asarray(st["P_ratio"]) - 1, onp.asarray(st["one_minus_r"])
    band = k <= 0.65 * kN
    print(f"[icir] {name:5s} k    " + " ".join(f"{v:8.4f}" for v in k), flush=True)
    print("[icir]       P-1  " + " ".join(f"{v:+8.1e}" for v in pr), flush=True)
    print("[icir]       1-r  " + " ".join(f"{v:8.1e}" for v in r1), flush=True)
    rec[name] = dict(k=k.tolist(), P_ratio_minus_1=pr.tolist(), one_minus_r=r1.tolist())
    worst[name] = dict(dP=float(onp.max(onp.abs(pr[band]))), one_minus_r=float(onp.max(r1[band])),
                       k_of_worst_dP=float(k[band][onp.argmax(onp.abs(pr[band]))]))
rec["worst_in_band"] = worst
rec["passed"] = bool(all(w["dP"] < 1e-3 and w["one_minus_r"] < 1e-4 for w in worst.values()))
print(f"[icir] IR {rec['ic_ir']}: std delta {rec['std']['delta']:.5f} (ref {rec['std']['delta_ref']:.5f}), |psi| rms {rec['std']['psi_rms']:.4f} "
      f"(ref {rec['std']['psi_rms_ref']:.4f}) Mpc/h; worst in band delta dP {worst['delta']['dP']:.2e} / 1 - r {worst['delta']['one_minus_r']:.1e}, "
      f"psi dP {worst['psi']['dP']:.2e} (k = {worst['psi']['k_of_worst_dP']:.4f}) / 1 - r {worst['psi']['one_minus_r']:.1e}: "
      f"{'PASS' if rec['passed'] else 'FAIL'}", flush=True)
_cmp = os.environ.get("GATE_SAVE")                    # GATE_SAVE=path.npz: save the assembled fields, or compare with a saved set
if _cmp:
    if os.path.exists(_cmp):
        o = onp.load(_cmp)
        rel = lambda a, b: float(onp.sqrt(((a - b) ** 2).mean() / (b ** 2).mean()))
        rec["vs_saved"] = dict(delta=rel(dL, o["dL"]), psi=rel(psi, o["psi"]))
        print(f"[icir] vs the saved fields ({_cmp}): rel rms delta {rec['vs_saved']['delta']:.2e}, psi {rec['vs_saved']['psi']:.2e}", flush=True)
    else:
        onp.savez(_cmp, dL=dL.astype(onp.float32), psi=psi.astype(onp.float32))
tag = os.environ.get("GATE_TAG", f"n{int(round(1000 / h))}_c{C}_ir{rec['ic_ir']}")
(Path(__file__).resolve().parents[1] / "results" / f"gate_ic_ir_{tag}.json").write_text(json.dumps(rec, indent=1))
