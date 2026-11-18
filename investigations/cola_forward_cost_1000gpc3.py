"""Forward cost at 10^3 Gpc^3 (h^-3; the box enclosing the R = 5 Gpc/h cone) at dx = 1.953 Mpc/h (134 G particles): our mosaic and the GPU
PM codes vs COLA codes (2026-11-09, user: "Also compare forward times vs COLA/Picola at 10^3 Gpc"). Every input is a MEASURED cost per
particle-step (ours / pmwd / JaxPM / FastPM here; L-PICOLA and sCOLA from their papers), scaled linearly to 134 G particles x steps -- i.e.
PERFECT scaling for everyone (the periodic codes' all-to-all FFT cost at this size is in lightcone_mosaic_cost_model.py, not here).
    python cola_forward_cost_1000gpc3.py -> results/cola_forward_cost_1000gpc3.json"""
import json
from pathlib import Path
REPO = Path(__file__).resolve().parents[1]
NPART = 512 ** 3 * 1000 / 1e6                    # M particles in 1000 Gpc^3
rows = []


def add(name, kind, core_s_per_Mps, steps, mesh, overhead=1.0, note="", per_node=128, unit="CPU"):
    tot = core_s_per_Mps * NPART * steps * overhead     # core-seconds (CPU) or GPU-seconds
    rows.append(dict(code=name, kind=kind, unit_s_per_M_particle_step=core_s_per_Mps, steps=steps, mesh=mesh, overhead=overhead,
                     total_unit_s=tot, node_s=tot / per_node, node_h=tot / per_node / 3600, note=note, unit=unit))


# ---- CPU COLA codes (core-s per M particle-step; node = 128 cores)
add("FastPM COLA (LCDM growth), 1x", "CPU, measured here (Perlmutter Milan, 128 ranks)", 41.7 * 128 / (134.2 * 16), 16, "1x")
add("FastPM COLA (LCDM growth), 2x", "CPU, measured here", 72.4 * 128 / (134.2 * 10), 10, "2x")
add("FastPM PM, 2x (paper standard)", "CPU, measured here", 77.0 * 128 / (134.2 * 10), 10, "2x")
add("L-PICOLA, 1x", "CPU, Howlett+15 sec 8: 2048^3 / 1024 procs x 348 s (Ivy Bridge, 10 steps assumed)", 348 * 1024 / (2048 ** 3 / 1e6 * 10), 10, "1x")
add("L-PICOLA, 1x (HSC mocks)", "CPU, Ishikawa+23: 2560^3, 100 steps, 1080 cores x ~3 h (Cray XC50; '3 h' from garbled HTML)", 1080 * 3 * 3600 / (2560 ** 3 / 1e6 * 100), 10, "1x")
add("sCOLA lightcone tiles (Simbelmyne), 2x", "CPU, Aubin+26: 4.6 CPU-s / M evolved / step; 192/16 tiles oversimulate 1.59x", 4.6, 10, "2x", 1.59,
    "early stop on a lightcone saves 52% (theirs) -- not applied here")
# ---- GPU (GPU-s per M particle-step; node = 4 A100-80GB)
add("ours mosaic 1x / 12, N-body only", "GPU, measured (C = 256 + 32 tiles: 1.95x evolved per core)", 6.2 / (134.2 * 12), 12, "1x",
    note="per Gpc^3 of CORES incl. the buffer overhead", per_node=4, unit="GPU")
add("ours mosaic 1x / 12, full model (ICs + N-body + HEFT)", "GPU, measured C = 512 production chunk (7.4 s per Gpc^3 core)", 7.4 / (134.2 * 12), 12, "1x",
    per_node=4, unit="GPU")
add("ours mosaic 2x / 24 from a = 0.05, N-body only", "GPU, measured", 26.8 / (134.2 * 24), 24, "2x", per_node=4, unit="GPU")
add("pmwd 1x / 16 (periodic; no all-to-all cost)", "GPU, measured 512^3", 4.9 / (134.2 * 16), 16, "1x", per_node=4, unit="GPU")
add("JaxPM 1x / 16 (periodic; no all-to-all cost)", "GPU, measured 512^3", 4.3 / (134.2 * 16), 16, "1x", per_node=4, unit="GPU")
(REPO / "results" / "cola_forward_cost_1000gpc3.json").write_text(json.dumps(dict(particles_M=NPART, dx=1000 / 512, rows=rows), indent=1))
print(f"| code | per M particle-step | steps | node-hours for 10^3 Gpc^3 | node-h vs ours (full model) |")
ref = [r for r in rows if r["code"].startswith("ours mosaic 1x / 12, full")][0]["node_h"]
for r in rows:
    print(f"| {r['code']} | {r['unit_s_per_M_particle_step']:.3g} {r['unit']}-s | {r['steps']} | {r['node_h']:.1f} ({r['unit']} nodes) | {r['node_h'] / ref:.1f}x |")
