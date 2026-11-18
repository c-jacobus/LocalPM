"""R = 5 Gpc/h full-sky lightcone: our open-tile mosaic (GPU-h, A100-80GB) vs sCOLA lightcone tiles (Aubin, Leclercq, Lavaux 2026,
arXiv:2610.26639; CPU-h) -- 2026-11-10, user: "Return to estimating times in GPU-h for R=5 Gpc lightcones for our vs COLA using sCOLA".

sCOLA inputs (the paper; abstract / sec I verbatim, the rest from a summary of secs III-IV, Table 2, App. D -- re-check against the PDF):
  3.84 Gpc/h box, 3840^3 particles (d_p = 1 Mpc/h), 2x PM mesh, 10 KDK steps from a = 0.05, 216,000 tiles of 64 Mpc/h + 16 buffer + 8 LPT buffer;
  full run (all tiles to a = 1) 2,690 CPU-h, lightcone run (tiles stopped once the cone has left them) 1,300 CPU-h; oversimulation 3.38 (64/16)
  and 1.59 (192/16, ~2.1x cheaper); 15.6 CPU-s per M kept particles per step. IC generation (monofonIC, global FFT) not counted.
Scaling to R = 5 Gpc/h: the cone volume (64 Mpc/h tiles tile a sphere almost exactly) at the full-run cost density, times their measured
lightcone/full ratio (0.483: geometry-dependent; their z <= 10.9 run); dx = 1.953 by particle count (cost / particle-step held).
Ours (measured): C = 512 production chunk, full model incl. FFT-free ICs, fused in-loop PGD, potential-FoG HEFT painting (8.98 / 12.47 s fwd /
backward, results/bench_lc_chunk512_full_c512b24_potfog.json) x 720 tiles intersecting the cone (lightcone_mosaic_cost_model.py); N-body-only rates
per Gpc^3 from the step sweep (P3M_VS_PGD sec 10, C = 256); the dx = 0.98 sCOLA-class spec (2x / 24 / a = 0.05, chunk-local evolved source,
conv + multilevel SR) from the Quijote HR harness: 5.45 s per group of 4 C = 256 chunks on 4 GPUs = 87 s wall = 348 GPU-s per Gpc^3 (N-body only).
No per-tile early stop on our side (41% of the steps would suffice on average: lightcone_mosaic_cost_model.py)."""
import json
from pathlib import Path

import numpy as onp

REPO = Path(__file__).resolve().parents[1]
R = 5.0                                         # Gpc/h
V_cone = 4.0 / 3.0 * onp.pi * R ** 3            # 523.6 Gpc^3
# ---- sCOLA
V_box = 3.84 ** 3
full_per_gpc3 = 2690.0 / V_box                  # CPU-h per Gpc^3, all tiles to a = 1, 64/16, d_p = 1
lc_ratio = 1300.0 / 2690.0
os_64, os_192 = 3.38, 1.59
dx_ratio3 = 1.953125 ** 3                       # particles per volume, d_p = 1 vs 1.953
sc = {}
for dp, f in (("d_p 1.0", 1.0), ("d_p 1.953", 1.0 / dx_ratio3)):
    for tiles, o in (("64/16", 1.0), ("192/16", os_192 / os_64)):
        sc[f"{dp}, {tiles}"] = dict(cpu_h_full=full_per_gpc3 * V_cone * f * o, cpu_h_lightcone=full_per_gpc3 * V_cone * f * o * lc_ratio)
# ---- ours
T = 720
ours = {}
fwd, bwd = 8.98, 12.47
ours["d_p 1.953, 1x/8 + in-loop PGD, FULL model (ICs + N-body + HEFT painting)"] = dict(
    gpu_h_fwd=T * fwd / 3600, gpu_h_fwd_plus_grad=T * (fwd + bwd) / 3600)
for lab, f_, g_ in (("1x/8 + in-loop PGD", 4.7, 14.8), ("2x/16", 19.4, 60.3)):
    ours[f"d_p 1.953, {lab}, N-body only"] = dict(gpu_h_fwd=T * f_ / 3600, gpu_h_grad=T * g_ / 3600)
for vol, lab in ((600.0, "0.5 Gpc/h tiles, ~600 Gpc^3 covered"), (720.0, "720 Gpc^3 covered")):
    ours[f"d_p 0.977, 2x/24/a=0.05 (sCOLA-class), N-body only, {lab}"] = dict(gpu_h_fwd=348.0 * vol / 3600)
rec = dict(R_gpc=R, V_cone_gpc3=V_cone, scola=sc, ours=ours,
           scola_inputs=dict(full_cpu_h=2690, lightcone_cpu_h=1300, box_gpc=3.84, particles="3840^3", steps=10, mesh="2x",
                             oversim_64_16=os_64, oversim_192_16=os_192, lc_ratio=lc_ratio),
           notes="sCOLA forward only, ICs excluded, CPU-h (128-core nodes: /128 for node-h); ours GPU-h on A100-80GB (/4 for node-h); "
                 "different currencies; ours without per-tile early stop")
print(json.dumps(rec, indent=1))
(REPO / "results" / "lightcone_r5_vs_scola.json").write_text(json.dumps(rec, indent=1))
