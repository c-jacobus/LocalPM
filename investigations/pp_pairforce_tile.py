"""The mesh pair force of the TILE'S OWN force operator, measured through the built model (2026-11-21, user: "try on the 2x mesh, document and
validate with memory and time needs"; DIFFPM_DESIGN.md section 16.8). pp_phase0_pairforce.py re-implements the convf operator; the 2x mesh in
the tile is the PYRAMID force (pyramid_sr.make_fast), which it does not cover. Here the measurement goes through `Mdl["lc"]["accel_mesh"]`
itself, by linearity: every particle except A and B is parked OUTSIDE the frame (deposit weight 0), and

    F_pair(A -> B) = accel_B(A inside) - accel_B(A parked)            (ghosts, B_k and B's self-force cancel exactly)

averaged over sub-cell placements and orientations (radial component), with the tail's effective G m from r >= 3 dx as in pp_phase0.
Writes the table pp.load_table reads: results/pp_pairforce_dx{DX}_mf{MF}.json (TT_CHECK=1: also prints the comparison with the
pp_phase0 table at the same spacing, the method's check at MF 1).
    CH_DX=0.1953125 LH_MF=2 python pp_pairforce_tile.py
"""
import json
import os
import time
from pathlib import Path

for _k, _v in (("LH_NCH", "1"), ("LH_NDEV", "1"), ("LH_TRACER", "none"), ("CH_GHOST", "16"), ("LH_NP", "2"), ("HYPPM_IC_LEVELS", "2"),
               ("LH_ALLOC", "platform"), ("LH_PP", "0")):
    os.environ.setdefault(_k, _v)
import numpy as onp  # noqa: E402
from hyppm.lightcone import lightcone_hmc_mosaic as LH  # noqa: E402
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
C, B = int(os.environ.get("TT_C", 96)), int(os.environ.get("TT_B", 16))
Mdl = LH.build(C, B)
LC = Mdl["lc"]
assert LC["accel_mesh"] is not None, "needs the convf / pyr force (open tile)"
DX, MF = LH.DX, int(LC["CH"]["MF"])
GDL, BOXLp = float(LC["frame_geo"]["GDL"]), LC["frame_geo"]["BOXLp"]
L, Lp, G, nwin = LC["L"], LC["Lp"], LC["G"], LC["nwin"]
n, ng = L ** 3, Lp ** 3 - L ** 3
DT = LH.DT
gpos = LC["R"]["ghost_pos"](jnp.zeros((ng, 3), DT), jnp.zeros((ng, 3), DT), 0)
Bk = jnp.zeros((nwin,) * 3, DT)
park = jnp.full((n, 3), -GDL - 50.0 * DX, DT)
acc = LC["accel_mesh"]


@jax.jit
def pair_force(pa, pb):
    x1 = park.at[0].set(pa).at[1].set(pb)
    x0 = park.at[1].set(pb)
    return acc(x1, gpos, Bk)[1] - acc(x0, gpos, Bk)[1]


rng = onp.random.default_rng(0)
centre = onp.full(3, 0.5 * BOXLp - GDL)                     # the frame's centre, in the local (lattice) frame
rs = onp.geomspace(0.1 * DX, float(os.environ.get("TT_RMAX", 5.0)) * DX, int(os.environ.get("TT_NR", 30)))
n_sub, n_orient = int(os.environ.get("TT_NSUB", 6)), int(os.environ.get("TT_NORIENT", 16))
rows = []
t0 = time.time()
for r in rs:
    vals, tr = [], []
    for i_sub in range(n_sub):
        off = rng.uniform(0, DX, size=3)
        for i_or in range(n_orient):
            if i_or == 0:
                u = onp.array([1.0, 0.0, 0.0])
            elif i_or == 1:
                u = onp.ones(3) / onp.sqrt(3)
            else:
                v = rng.normal(size=3); u = v / onp.linalg.norm(v)
            pa = centre + off
            fb = onp.asarray(pair_force(jnp.asarray(pa, DT), jnp.asarray(pa + u * r, DT)), onp.float64)
            vals.append(float(fb @ u)); tr.append(float(onp.linalg.norm(fb - (fb @ u) * u)))
    vals = onp.asarray(vals)
    rows.append(dict(r=float(r), r_over_dx=float(r / DX), F_PM_pair=float(vals.mean()), std=float(vals.std()),
                     transverse_rms=float(onp.sqrt(onp.mean(onp.square(tr)))), n=len(vals)))
    print(f"  r = {r:7.4f} ({r / DX:5.3f} dx)  F_PM_pair {vals.mean():+.5e}  scatter {vals.std():.1e}", flush=True)
r_arr = onp.asarray([z["r"] for z in rows]); f_arr = onp.asarray([z["F_PM_pair"] for z in rows])
tail = r_arr >= 3.0 * DX
gm_eff = float(onp.mean(-f_arr[tail] * r_arr[tail] ** 2))
gm_an = DX ** 3 / (4 * onp.pi)
print(f"[tt] MF {MF}: Gm_effective (r >= 3 dx) {gm_eff:.6e}, analytic dx^3 / 4 pi {gm_an:.6e} (ratio {gm_eff / gm_an:.4f}); {time.time() - t0:.0f} s", flush=True)
rec = dict(dx=DX, mf=MF, alpha=None, LP=Lp, gm_effective=gm_eff, gm_analytic=gm_an, rows=rows, n_sub=n_sub, n_orient=n_orient, C=C, B=B, G=G,
           force=("pyr" if MF == 2 else "convf"),
           note="F_PM_pair = radial force on B from a unit mass at A, measured through the built tile's accel_mesh (pp_pairforce_tile.py)")
out = REPO / "results" / f"pp_pairforce_dx{DX:.4f}_mf{MF}.json"
out.write_text(json.dumps(rec, indent=1))
print(f"[tt] wrote {out}", flush=True)
if os.environ.get("TT_CHECK") == "1":
    ref = json.load(open(REPO / "results" / f"pp_pairforce_dx{DX:.4f}.json"))
    rr = onp.asarray([z["r"] for z in ref["rows"]]); fr = onp.asarray([z["F_PM_pair"] for z in ref["rows"]])
    fi = onp.interp(r_arr, rr, fr)
    print("[tt] vs pp_phase0 (same spacing): F_tile / F_phase0 at r/dx " + " ".join(
        f"{x_:.2f}:{a_ / b_:.4f}" for x_, a_, b_ in zip(r_arr / DX, f_arr, fi) if x_ > 0.2), flush=True)
    print(f"[tt] gm ratio tile / phase0 {gm_eff / ref['gm_effective']:.5f}", flush=True)
