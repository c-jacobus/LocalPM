"""Run time of the 5 Gpc/h cube for each code of the matched-resolution comparison (2026-11-18, user: "extrapolate runtimes to the 5 Gpc Cube,
using the established aperiodic chunk losses"). Measured per-tile / per-box times x the tile count each code needs, with the established
stitching rules; nothing here is a new measurement.

Rules (CODE_AUDIT_2026-11-02.md addenda 2026-11-13 and (d)):
  ours        open tiles (Lagrangian ownership, 2LPT ghosts): the core volumes tile the cube exactly; cost = the production tile record per Gpc^3
              (DIFFPM_DESIGN.md 7.3; B = 16 at 512 / Gpc, 8 at 256) x 125 Gpc^3. Includes the FFT-free ICs and their gradient: no global stage.
  periodic    (DISCO-DJ, pmwd, JaxPM): tile = core + a 125 Mpc/h buffer each side (64 cells at 512 / Gpc -- the validated "B = 64 + large-scale
              correction" mosaic, stitching < 10% of each code's own error; 32 cells at 256 / Gpc = the same physical width, ASSUMED to carry
              over), evolved as its own periodic box; tiles = ceil(N_cube / core)^3; + the large-scale correction per tile (measured) + ONE global
              stage for the cube's linear field and psi_1 (2560^3: 253 s on a CPU node, bench_global_ic_2560.json; 1280^3 scaled N^3 log N).
              Each code uses the LARGEST tile it can run on one A100-80GB -- separately for the forward and the gradient (memory differs).
  gradient    one gradient evaluation from scratch: jax.vjp for the FFT codes (it includes the forward), forward + backward for ours.
Wall time = GPU-h / number of GPUs (tiles are independent after the global stage).
    python cube5_extrapolate.py   -> results/cube5_extrapolation.json"""
import json
import math
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
R = REPO / "results"
CD = Path("/global/cfs/cdirs/nyx/cjacobus_bench_codes")
ld = lambda p: json.load(open(p))
GIC_2560 = ld(R / "bench_global_ic_2560.json")["total"]                      # s, one CPU node
GIC = {2560: GIC_2560, 1280: GIC_2560 / 8 * math.log(1280 ** 3) / math.log(2560 ** 3)}


def periodic(n_cube, buf, fwd, grad):
    """fwd / grad = (tile particles per side, seconds per tile, source, note); returns tile counts and GPU-s."""
    out = {}
    for kind, spec in (("forward", fwd), ("gradient", grad)):
        if spec is None:
            out[kind] = None
            continue
        T, t, src, note = spec
        core = T - 2 * buf
        n = math.ceil(n_cube / core) ** 3
        out[kind] = dict(tile=T, core=core, tiles=n, s_per_tile=t, gpu_s=n * t, particles_evolved_over_cube=n * T ** 3 / n_cube ** 3,
                         source=src, note=note)
    return out


def ours(per_gpc3_rec, vol):
    r = ld(R / per_gpc3_rec)
    f, b = r["t_forward_warm"] / vol, r["t_gradient_warm"] / vol
    ov = (r["C"] + 2 * r["B"]) ** 3 / r["C"] ** 3                       # evolved particles (core + buffer) over the core; ghosts are deposited, not evolved
    return dict(forward=dict(gpu_s=125 * f, s_per_gpc3=f, source=per_gpc3_rec, particles_evolved_over_cube=ov),
                gradient=dict(gpu_s=125 * (f + b), s_per_gpc3=f + b, source=per_gpc3_rec, particles_evolved_over_cube=ov),
                note=f"open tiles C = {r['C']}, B = {r['B']}: cores tile the cube; per-Gpc^3 production record x 125")


dj5 = ld(R / "bench_5gpc_cube_ours_vs_discodj.json")
pm512 = ld(R / "bench_mosaic_time_pmwd_n16_T512.json")
jx512 = ld(R / "bench_mosaic_time_jaxpm_n64_T512.json")
jx256 = ld(R / "bench_mosaic_time_jaxpm_n64_T256.json")
dj2_512 = ld(CD / "meta_discodj_m2_n16.json")
dj2_256 = ld(R / "bench_discodj_matched_mf2_n16_r256.json")
jx2_256 = ld(CD / "meta_jaxpm_m2_n64_r256.json")
LS_DJ640 = 0.15                                                               # s / tile, DISCO-DJ 640^3 tile side of the LS correction (5 Gpc run)

C = {}
# ---- 512^3 per Gpc/h, 1x mesh (2560^3 particles)
C["512_1x"] = dict(cube_particles=2560, codes={
    "Ours (8)": ours("bench_lc_chunk512_full_diffpm_n512_c512_mf1_none.json", 1.0),
    "DISCO-DJ (8)": periodic(2560, 64, (640, dj5["dj_fwd"]["median"] + LS_DJ640, "5 Gpc run, 640^3 tiles (BFC)", "measured on the real cube"),
                             (512, dj5["dj_grad"]["median_grad"], "5 Gpc run, 512^3 tiles: the 640^3 gradient asks 162 GiB", "vjp, measured on the real cube")),
    "pmwd (16)": periodic(2560, 64, (512, pm512["t_tile_fwd_warm"] + pm512["t_ls_warm"], "bench_mosaic_time_pmwd_n16_T512", ""),
                          (512, pm512["t_tile_grad_warm"], "bench_mosaic_time_pmwd_n16_T512", "vjp")),
    "JaxPM (64)": periodic(2560, 64, (512, jx512["t_tile_fwd_warm"] + jx512["t_ls_warm"], "bench_mosaic_time_jaxpm_n64_T512", ""),
                           (256, jx256["t_tile_grad_warm"], "bench_mosaic_time_jaxpm_n64_T256", "vjp; the 512^3 gradient asks 348 GiB, 384^3 137 GiB")),
})
# ---- 512^3 per Gpc/h, 2x mesh
C["512_2x"] = dict(cube_particles=2560, codes={
    "Ours (16)": ours("bench_lc_chunk256_full_diffpm_n512_c256_mf2_none.json", 0.125),
    "DISCO-DJ (16)": periodic(2560, 64, (512, dj2_512["t_forward"], "meta_discodj_m2_n16 (512^3 box on 1024^3 mesh as a tile)", "LS not included (~0.03 s)"),
                              (256, dj2_256["t_grad"], "bench_discodj_matched_mf2_n16_r256 (256^3 on 512^3: same arrays as a 256^3 tile)",
                               "vjp; the 512^3 2x gradient runs out of memory; 384^3 not tried -> upper bound")),
    "JaxPM (64)": periodic(2560, 64, (256, jx2_256["t_forward"], "meta_jaxpm_m2_n64_r256 (patched 2x)", "the 512^3 2x forward asks 70 GiB"),
                           (256, jx2_256["t_grad"], "meta_jaxpm_m2_n64_r256", "vjp")),
})
# ---- 256^3 per Gpc/h, 2x mesh (1280^3 particles); periodic buffer 32 cells = 125 Mpc/h
C["256_2x"] = dict(cube_particles=1280, codes={
    "Ours (16)": ours("bench_lc_chunk256_full_diffpm_n256_c256_mf2_none.json", 1.0),
    "DISCO-DJ (16)": periodic(1280, 32, (512, dj2_512["t_forward"], "meta_discodj_m2_n16 (a 512^3 2x tile: same arrays)", ""),
                              (256, dj2_256["t_grad"], "bench_discodj_matched_mf2_n16_r256", "vjp; the 512^3 2x gradient runs out of memory")),
    "JaxPM (64)": periodic(1280, 32, (256, jx2_256["t_forward"], "meta_jaxpm_m2_n64_r256", "the 512^3 2x forward asks 70 GiB"),
                           (256, jx2_256["t_grad"], "meta_jaxpm_m2_n64_r256", "vjp")),
})

rows = []
for cfg, c in C.items():
    for code, v in c["codes"].items():
        is_ours = code.startswith("Ours")
        fw, gr = v["forward"], v["gradient"]
        rec = dict(config=cfg, code=code,
                   fwd_gpu_h=fw["gpu_s"] / 3600 if fw else None, grad_gpu_h=gr["gpu_s"] / 3600 if gr else None,
                   fwd_tiles=None if is_ours else (fw["tiles"] if fw else None), grad_tiles=None if is_ours else (gr["tiles"] if gr else None),
                   overhead_fwd=fw["particles_evolved_over_cube"] if fw else None,
                   overhead_grad=gr["particles_evolved_over_cube"] if gr else None,
                   global_stage_cpu_s=None if is_ours else GIC[c["cube_particles"]])
        rows.append(rec)
out = dict(rules=__doc__, configs=C, table=rows)
(R / "cube5_extrapolation.json").write_text(json.dumps(out, indent=1, default=str))
print(f"{'config':8s} {'code':15s} {'fwd GPU-h':>10s} {'grad GPU-h':>11s} {'tiles f/g':>12s} {'evolved/cube f/g':>17s} {'global (CPU s)':>15s}")
for r in rows:
    f = lambda x, d=3: "--" if x is None else f"{x:.{d}f}"
    tl = "open" if r["fwd_tiles"] is None else f"{r['fwd_tiles']}/{r['grad_tiles']}"
    ov = f"{f(r['overhead_fwd'], 2)}/{f(r['overhead_grad'], 2)}"
    print(f"{r['config']:8s} {r['code']:15s} {f(r['fwd_gpu_h']):>10s} {f(r['grad_gpu_h']):>11s} {tl:>12s} {ov:>17s} {f(r['global_stage_cpu_s'], 0):>15s}")
