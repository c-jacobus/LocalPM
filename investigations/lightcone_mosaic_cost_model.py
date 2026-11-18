"""Extrapolate each GPU PM code to an R = 5 Gpc/h lightcone (2026-11-09, user: "figure out how to extrapolate each of these to its mosaic
performance on a R=5 Gpc lightcone. What does our aperiodic diffusion and LPT long-range communication buy us?").

Same resolution as the matched-IC benchmark (dx = 1.953 Mpc/h, 512^3 per Gpc^3, 1x mesh). Inputs are MEASURED single-GPU numbers
(results/bench_codes_matched_ic.json, bench_lc_nbody_only_*.json, the C = 512 production chunk); everything else is a stated model:

  ours      open tiles (C = 512 core = 1 Gpc/h, buffer 24 + ghost 8): only tiles that intersect the cone are evolved; tiles are
            independent after the ICs (lptbc: chunk-local Dirichlet long range with LPT boundary values, no global solve), so the
            only global traffic is the IC's L0 coarse grid (F = 4) once per forward / gradient. Per-tile cost = the measured C = 512
            FULL production model (ICs + N-body + crossing + HEFT painting: an upper bound for the N-body alone).
  periodic  pmwd / JaxPM / FlowPM need one periodic box enclosing the cone, side 2R, at the same dx (none ships a mosaic or a
            lightcone output); compute = measured per-Gpc^3 x box volume (perfect scaling assumed); memory = measured or bounded
            bytes / particle -> the minimum number of A100-80GB just to hold the state; communication = the distributed 3D FFTs (pencil:
            2 all-to-all transposes per FFT, 1 forward + 3 inverse FFTs per force evaluation, x 2 for the reverse pass), at an assumed
            effective all-to-all bandwidth per node (Slingshot-11: 4 x 25 GB/s injection; BW_EFF of it achieved at scale).
    python lightcone_mosaic_cost_model.py  -> results/lightcone_mosaic_cost_model.json + a markdown table on stdout
"""
import json
from pathlib import Path

import numpy as onp

REPO = Path(__file__).resolve().parents[1]
R, DX, OM = 5000.0, 1000.0 / 512, 0.3175          # Mpc/h, Mpc/h, Quijote
TILE, BUF, GH = 1000.0, 24 * DX, 8 * DX            # C = 512 core, buffer, ghost (Mpc/h)
NPV = 512 ** 3                                     # particles per Gpc^3
GPU_MEM = 80e9
NIC = 4 * 25e9                                     # bytes / s injection per Perlmutter GPU node (4 GPUs)
BW_EFF = 0.4                                       # achieved fraction of injection bandwidth in a large all-to-all (assumption)
runs = json.load(open(REPO / "results" / "bench_codes_matched_ic.json"))["runs"]
nb1 = json.load(open(REPO / "results" / "bench_lc_nbody_only_c256_convf_mf1.json"))

# ---- cosmology: chi(a), D(a), flat LCDM
a = onp.linspace(1e-3, 1.0, 20001)
E = onp.sqrt(OM / a ** 3 + 1 - OM)
chi = onp.array([0.0])
chi = 2997.92458 * onp.concatenate([[0.0], onp.cumsum(0.5 * (1 / (a[1:] ** 2 * E[1:]) + 1 / (a[:-1] ** 2 * E[:-1])) * onp.diff(a))])
chi = chi[-1] - chi                                # comoving distance to a, Mpc/h
I = onp.concatenate([[0.0], onp.cumsum(0.5 * (1 / (a[1:] * E[1:]) ** 3 + 1 / (a[:-1] * E[:-1]) ** 3) * onp.diff(a))])
D = 2.5 * OM * E * I; D = D / D[-1]
a_of_chi = lambda c: onp.interp(c, chi[::-1], a[::-1])
D_of_a = lambda x: onp.interp(x, a, D)
z_R = 1 / a_of_chi(R) - 1

# ---- geometry: tiles intersecting the full-sky cone (observer at a tile corner of the lattice)
n = int(onp.ceil(R / TILE)) + 1
ii = onp.arange(-n, n)
cx, cy, cz = onp.meshgrid(ii, ii, ii, indexing="ij")
lo = onp.stack([cx, cy, cz], -1) * TILE
hi = lo + TILE
near = onp.sqrt((onp.maximum(0, onp.maximum(lo, -hi)) ** 2).sum(-1))       # nearest distance of each tile to the observer
far = onp.sqrt((onp.maximum(onp.abs(lo), onp.abs(hi)) ** 2).sum(-1))
inside = near < R
n_tiles = int(inside.sum())
V_cone = 4 / 3 * onp.pi * (R / 1000) ** 3          # Gpc^3
V_box = (2 * R / 1000) ** 3
evolved_per_tile = ((TILE + 2 * (BUF + GH)) / TILE) ** 3       # particles evolved / core particles
# early stop (NOT implemented; scan runs all NP steps): a tile is only needed until its NEAREST point crosses (latest epoch)
NPst, A0 = 12, 0.1
frac_steps = onp.clip((D_of_a(a_of_chi(onp.minimum(near[inside], R))) - D_of_a(A0)) / (1 - D_of_a(A0)), 0, 1)
steps_needed = onp.ceil(NPst * frac_steps)
early_frac = float(steps_needed.sum() / (NPst * n_tiles))

# ---- ours: per C = 512 tile, FULL production model (measured): 7.4 s fwd, 12.3 s grad (CLAUDE.md / PM_CONVOLUTION_DESIGN), 68.7 GiB
T_FWD, T_GRAD = 7.4, 12.3
nb_scale = (576 / 336) ** 3                        # N-body only, scaled per evolved particle from the C = 256 + 32 measurement
ours = dict(n_tiles=n_tiles, gpu_s_fwd=n_tiles * T_FWD, gpu_s_grad=n_tiles * T_GRAD,
            gpu_s_fwd_nbody=n_tiles * nb1["t_nbody_forward"] * nb_scale, gpu_s_grad_nbody=n_tiles * nb1["t_nbody_gradient"] * nb_scale,
            peak_gib_per_gpu=68.7, min_gpus=1, comm_bytes=float((2 * R / (4 * DX)) ** 3 * 4 * 2),      # L0 coarse grid, fwd + adjoint
            early_stop_fraction=early_frac)
ours["gpu_s_grad_early"] = ours["gpu_s_grad"] * early_frac

# ---- periodic codes on the enclosing box
N_box = NPV * V_box


def fft_bytes_per_step(reverse):
    """bytes moved through all-to-alls per force evaluation: 4 FFTs (1 r2c + 3 c2r) x 2 transposes x the complex half-array."""
    half = (2 * R / DX) ** 3 / 2 * 8               # complex64, r2c half spectrum
    return 4 * 2 * half * (2 if reverse else 1)


per = {}
for tag, lab, bpp_fwd, bpp_grad in [("pmwd_m1_n16_nojit", "pmwd 1x, 16 steps", 300, 600), ("jaxpm_n16", "JaxPM 1x, 16 steps", 300, 1160),
                                    ("flowpm_m1_n16", "FlowPM 1x, 16 steps", None, None)]:
    r = runs.get(tag)
    if r is None:
        continue
    nst = int(r["nstep"])
    if tag.startswith("flowpm"):
        bpp_fwd = 300
        bpp_grad = (r.get("gpu_peak_grad_gib", 0) or 0) * 2 ** 30 / NPV or None
    gfwd, ggrad = r["t_forward"] * V_box, (r["t_grad"] * V_box if r.get("t_grad") else None)
    ngpu_fwd = int(onp.ceil(N_box * bpp_fwd / GPU_MEM))
    ngpu_grad = int(onp.ceil(N_box * bpp_grad / GPU_MEM)) if bpp_grad else None
    nodes = (ngpu_grad or ngpu_fwd) / 4
    comm_step_fwd = fft_bytes_per_step(False) / (nodes * NIC * BW_EFF)
    comm_step_grad = fft_bytes_per_step(True) / (nodes * NIC * BW_EFF)
    wall_fwd = gfwd / (4 * nodes) + nst * comm_step_fwd
    wall_grad = (ggrad / (4 * nodes) + nst * (comm_step_fwd + comm_step_grad)) if ggrad else None
    per[tag] = dict(label=lab, nstep=nst, gpu_s_fwd_compute=gfwd, gpu_s_grad_compute=ggrad, bytes_per_particle_fwd=bpp_fwd,
                    bytes_per_particle_grad=bpp_grad, min_gpus_fwd=ngpu_fwd, min_gpus_grad=ngpu_grad, nodes_used=nodes,
                    comm_s_per_step_fwd=comm_step_fwd, comm_s_per_step_grad=comm_step_grad, wall_fwd_s=wall_fwd, wall_grad_s=wall_grad,
                    gpu_s_fwd_total=wall_fwd * 4 * nodes, gpu_s_grad_total=(wall_grad * 4 * nodes if wall_grad else None),
                    alltoall_TB_per_step_grad=(fft_bytes_per_step(False) + fft_bytes_per_step(True)) / 1e12)

out = dict(R=R, z_R=float(z_R), dx=DX, V_cone_gpc3=V_cone, V_box_gpc3=V_box, particles_box=N_box, particles_cone_core=NPV * V_cone,
           ours=ours, periodic=per, assumptions=dict(BW_EFF=BW_EFF, NIC_per_node=NIC, bytes_per_particle="pmwd fwd/grad 300/600 B (bounded by the "
           "measured 512^3 fit on 80 GB), JaxPM grad 1160 B (measured), FlowPM from its job's peak", tile="C = 512 + 24 buffer + 8 ghost"))
(REPO / "results" / "lightcone_mosaic_cost_model.json").write_text(json.dumps(out, indent=1))
print(f"R = {R / 1000:.0f} Gpc/h full sky (z = {z_R:.2f}); dx = {DX:.3f} Mpc/h; cone {V_cone:.0f} Gpc^3, enclosing periodic box {V_box:.0f} Gpc^3 "
      f"({N_box / 1e9:.0f} G particles)")
print(f"ours: {n_tiles} C = 512 tiles ({n_tiles * evolved_per_tile:.0f} Gpc^3-equivalent evolved incl. buffers), early-stop fraction {early_frac:.2f}")
print(f"| code | volume evolved | min A100s to hold | per-step all-to-all (grad) | GPU-s forward | GPU-s gradient |")
print(f"|---|---|---|---|---|---|")
print(f"| ours (mosaic, full model) | {n_tiles} tiles | 1 (68.7 GiB / tile) | none (L0 coarse grid once: {ours['comm_bytes'] / 1e9:.0f} GB) | "
      f"{ours['gpu_s_fwd']:.0f} | {ours['gpu_s_grad']:.0f} (early stop: {ours['gpu_s_grad_early']:.0f}) |")
for t, p in per.items():
    print(f"| {p['label']} | {V_box:.0f} Gpc^3 box | {p['min_gpus_grad'] or p['min_gpus_fwd']} | {p['alltoall_TB_per_step_grad']:.1f} TB "
          f"({p['comm_s_per_step_grad']:.2f} s at {p['nodes_used']:.0f} nodes) | {p['gpu_s_fwd_total']:.0f} | "
          f"{(p['gpu_s_grad_total'] or float('nan')):.0f} |")

# ---- variants: a partial-sky footprint (polar cap of FSKY), and the bytes / particle range for the periodic codes
FSKY = 14000 / 41253
cth = 1 - 2 * FSKY                                    # cap: cos(theta) >= cth about +z
ctr = (lo + hi) / 2
# a tile is needed if any part of it lies inside the cap and inside R: test its 27 sample points (corners, edges, centre)
off = onp.stack(onp.meshgrid(*[onp.array([0.0, 0.5, 1.0])] * 3, indexing="ij"), -1).reshape(-1, 3) * TILE
pts = lo[..., None, :] + off                          # (..., 27, 3)
rr = onp.linalg.norm(pts, axis=-1)
incap = ((pts[..., 2] >= cth * rr) & (rr < R)).any(-1) | (near == 0)
n_cap = int((incap & inside).sum())
print(f"\npartial sky f_sky = {FSKY:.2f} (14000 deg^2 cap) to R: ours {n_cap} tiles ({n_cap / n_tiles:.2f} of full sky) -> GPU-s grad "
      f"{n_cap * T_GRAD:.0f} (early stop ~{n_cap * T_GRAD * early_frac:.0f}); the periodic box cannot shrink below the cap's bounding box")
# the cap's axis-aligned bounding box (the smallest periodic box that contains it; a 2R x 2R x (R - R cth) slab for a cap > hemisphere: here)
zmin = min(R * cth, 0.0)
bb = (2 * R) * (2 * R) * (R - zmin) / 1e9
print(f"  bounding periodic box of the cap: {bb:.0f} Gpc^3 (vs {V_box:.0f} full sky)")
for bpp in (150, 300, 600):
    ng = int(onp.ceil(N_box * bpp / GPU_MEM)); nodes = ng / 4
    print(f"  periodic, {bpp} B/particle: >= {ng} A100s ({nodes:.0f} nodes); all-to-all per step (fwd + reverse) "
          f"{(fft_bytes_per_step(False) + fft_bytes_per_step(True)) / (nodes * NIC * BW_EFF):.2f} s")
out["partial_sky"] = dict(f_sky=FSKY, ours_tiles=n_cap, ours_gpu_s_grad=n_cap * T_GRAD, bbox_gpc3=bb)
(REPO / "results" / "lightcone_mosaic_cost_model.json").write_text(json.dumps(out, indent=1))
