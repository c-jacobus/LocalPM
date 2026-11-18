"""A 5 Gpc/h cube (2560^3 particles, dx = 1.953 Mpc/h, z = 0) as a MOSAIC with each GPU code (2026-11-13): tiles x the measured warm time per tile
at each code's tile, plus the stitched mosaic's accuracy measured on the 1 Gpc/h Quijote fiducial box (same codes, same stitching).
Inputs: results/bench_mosaic_time_<code>_n<N>_T<T>.json (bench_mosaic_codes.py time), results/bench_mosaic_<code>_n<N>_c256b64_ls.json (the
stitched validation), results/lc_stop_gate_c512_5gpc_full.json + results/bench_lc_nbody_only_c512_5gpc.json (ours, slurm/bench_mosaic_5gpc.sbatch),
results/quijote_hr_matched_fid512_b24_g8_np8_a0.1_convf_lp2_pgdlfa0.6k4.json (ours as an 8-tile mosaic, C = 256).
    python mosaic_5gpc_cost.py -> results/mosaic_5gpc_cost.json"""
import json
import math
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
R = REPO / "results"
N5 = 2560                                               # particles per side of the 5 Gpc/h cube
ld = lambda f: json.load(open(R / f)) if (R / f).exists() else None


def bands(sh, idx=(3, 4, 5, 6)):
    return [(round(100 * sh[i]["P_ratio_minus_1"], 2), float(f"{sh[i]['one_minus_r']:.2e}")) for i in idx]   # 0.1-0.2 .. 0.5-0.75


rows = []
# ours: one C = 512 + 24 (+ 8 ghost) open tile = 1 Gpc/h core; 125 tiles
# 2026-11-13: the in-loop PGD is no longer the default (user) -> our rows are the PGD-free default; the with-PGD numbers stay as a second row
full = ld("lc_stop_gate_c512_5gpc_full_nopgd.json"); nb = ld("bench_lc_nbody_only_c512_5gpc_nopgd.json")
acc_ours = ld("quijote_hr_matched_fid512_b24_g8_np8_a0.1_convf_lp2.json")
full_pgd = ld("lc_stop_gate_c512_5gpc_full.json"); nb_pgd = ld("bench_lc_nbody_only_c512_5gpc.json")
acc_ours_pgd = ld("quijote_hr_matched_fid512_b24_g8_np8_a0.1_convf_lp2_pgdlfa0.6k4.json")
n_ours = (N5 // 512) ** 3
if full:
    t = full["t"][-1]
    rows.append(dict(code="ours, 1x / 8 (default, no PGD), FULL model (FFT-free ICs + N-body + crossing + HEFT painting)", tile="C 512 + 24 buffer + 8 ghost (open, LPT boundary)",
                     tiles=n_ours, t_fwd=t[0], t_grad=t[0] + t[1]))      # gradient = forward (cached) + backward, as a vjp is
if nb:
    rows.append(dict(code="ours, 1x / 8 (default, no PGD), N-body only", tile="C 512 + 24 + 8 (open)", tiles=n_ours,
                     t_fwd=nb["t_nbody_forward"], t_grad=nb["t_nbody_gradient"]))
if full_pgd:
    t = full_pgd["t"][-1]
    rows.append(dict(code="ours, 1x / 8 + in-loop PGD (opt-in), FULL model", tile="C 512 + 24 + 8", tiles=n_ours, t_fwd=t[0], t_grad=t[0] + t[1]))
for code, n in (("pmwd", 16), ("jaxpm", 16), ("jaxpm", 64)):
    t512 = ld(f"bench_mosaic_time_{code}_n{n}_T512.json")
    t256 = ld(f"bench_mosaic_time_{code}_n{n}_T256.json")
    tiles512 = math.ceil(N5 / 384) ** 3              # core 384 + 2 x 64
    tiles256 = math.ceil(N5 / 128) ** 3              # core 128 + 2 x 64
    if t512:
        r = dict(code=f"{'pmwd' if code == 'pmwd' else 'JaxPM'} 1x / {n} (periodic tiles + large-scale displacement)", tile="512^3 = core 384 + 2 x 64",
                 tiles=tiles512, t_fwd=t512["t_tile_fwd_warm"] + t512["t_ls_warm"], t_grad=t512.get("t_tile_grad_warm"))
        if r["t_grad"] is None and t256 and t256.get("t_tile_grad_warm"):
            r.update(t_grad_tile="256^3 = core 128 + 2 x 64 (512^3 gradient does not fit)", tiles_grad=tiles256, t_grad=t256["t_tile_grad_warm"])
        rows.append(r)
for r in rows:
    tg = r.get("tiles_grad", r["tiles"])
    r["gpu_h_fwd"] = r["tiles"] * r["t_fwd"] / 3600
    r["gpu_h_grad"] = tg * r["t_grad"] / 3600 if r.get("t_grad") else None
    r["wall_h_fwd_64gpu"] = r["gpu_h_fwd"] / 64
acc = {}
if acc_ours:
    acc["ours"] = bands(acc_ours["shells"])
if acc_ours_pgd:
    acc["ours_pgd"] = bands(acc_ours_pgd["shells"])
for code, n in (("pmwd", 16), ("jaxpm", 16), ("jaxpm", 64)):
    v = ld(f"bench_mosaic_{code}_n{n}_c256b64_ls.json")
    if v:
        acc[f"{code}_n{n}"] = dict(vs_quijote=bands(v["vs_quijote"]), stitching_vs_own_full_box=bands(v["vs_full_box"]))
rec = dict(cube="5 Gpc/h, 2560^3 particles, dx 1.953 Mpc/h, z = 0", rows=rows, accuracy_bands="k 0.1-0.2 / 0.2-0.3 / 0.3-0.5 / 0.5-0.75: (P-1 %, 1-r)",
           accuracy=acc, notes="pmwd / JaxPM exclude their global IC stage (the 2560^3 linear field and its global psi_1 for the large-scale "
                               "correction need a distributed FFT); ours FULL includes its FFT-free ICs. Tiles independent: wall = GPU-h / GPUs.")
# PM-ONLY (2026-11-13, user: "run the PM-only timings for a more fair comparison"): ours = dynamics alone (2LPT start + B_k precompute + 8 BullFrog
# steps with the fused in-loop PGD + crossing; no ICs, no painting) on the production tile; pmwd / JaxPM = their LPT + PM per tile, WITHOUT the
# large-scale correction (a mosaic cost of theirs, reported above). Plus the cost per particle-step (evolved particles incl. buffers).
pm = []
if nb:
    ev = (512 + 2 * 24 + 2 * 8) ** 3                     # ghosts are deposited, not evolved: evolved = (C + 2B)^3; incl. ghosts for the mesh
    ev_ev = (512 + 2 * 24) ** 3
    pm.append(dict(code="ours 1x / 8, no PGD (N-body only)", tiles=n_ours, steps=8, t_fwd=nb["t_nbody_forward"], t_grad=nb["t_nbody_gradient"],
                   evolved_per_tile=ev_ev))
if nb_pgd:
    pm.append(dict(code="ours 1x / 8 + in-loop PGD (N-body only)", tiles=n_ours, steps=8, t_fwd=nb_pgd["t_nbody_forward"],
                   t_grad=nb_pgd["t_nbody_gradient"], evolved_per_tile=(512 + 2 * 24) ** 3))
for code, n in (("pmwd", 16), ("jaxpm", 16), ("jaxpm", 64)):
    t512 = ld(f"bench_mosaic_time_{code}_n{n}_T512.json"); t256 = ld(f"bench_mosaic_time_{code}_n{n}_T256.json")
    if t512:
        r = dict(code=f"{'pmwd' if code == 'pmwd' else 'JaxPM'} 1x / {n} (LPT + PM)", tiles=math.ceil(N5 / 384) ** 3, steps=n,
                 t_fwd=t512["t_tile_fwd_warm"], t_grad=t512.get("t_tile_grad_warm"), evolved_per_tile=512 ** 3)
        if r["t_grad"] is None and t256 and t256.get("t_tile_grad_warm"):
            r.update(tiles_grad=math.ceil(N5 / 128) ** 3, t_grad=t256["t_tile_grad_warm"], evolved_per_tile_grad=256 ** 3)
        pm.append(r)
for r in pm:
    r["gpu_h_fwd"] = r["tiles"] * r["t_fwd"] / 3600
    r["gpu_h_grad"] = r.get("tiles_grad", r["tiles"]) * r["t_grad"] / 3600 if r.get("t_grad") else None
    r["ns_per_particle_step_fwd"] = 1e9 * r["t_fwd"] / (r["evolved_per_tile"] * r["steps"])
    r["particle_overhead"] = r["tiles"] * r["evolved_per_tile"] / N5 ** 3
rec["pm_only"] = pm
(R / "mosaic_5gpc_cost.json").write_text(json.dumps(rec, indent=1))
print("\nPM-ONLY")
for r in pm:
    print(f"{r['code'][:48]:48s} tiles {r['tiles']:5d}  s/tile {r['t_fwd']:6.2f} / {(r['t_grad'] or float('nan')):6.2f}  GPU-h {r['gpu_h_fwd']:.3f} / "
          f"{(r['gpu_h_grad'] or float('nan')):.2f}  ns/particle-step {r['ns_per_particle_step_fwd']:.2f}  particles evolved {r['particle_overhead']:.2f}x"
          + (f"  (grad on {r['tiles_grad']} tiles of 256^3)" if r.get("tiles_grad") else ""))
print(f"{'method':92s} {'tiles':>6s} {'s/tile fwd':>10s} {'s/tile grad':>11s} {'GPU-h fwd':>9s} {'GPU-h grad':>10s}")
for r in rows:
    print(f"{r['code'][:92]:92s} {r['tiles']:6d} {r['t_fwd']:10.2f} {(r['t_grad'] or float('nan')):11.2f} {r['gpu_h_fwd']:9.2f} "
          f"{(r['gpu_h_grad'] or float('nan')):10.2f}" + (f"  (grad on {r['tiles_grad']} tiles of {r['t_grad_tile']})" if r.get("tiles_grad") else ""))
print(json.dumps(acc, indent=0))
