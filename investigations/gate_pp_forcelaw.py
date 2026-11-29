"""Force-law gate of the tile's TOTAL short-range force, mesh + P3M pair term (2026-11-21; DIFFPM_DESIGN.md section 16.8): the radial pair
force between two unit masses, measured through the built tile (`Mdl["lc"]` accel_mesh + pp_force, every other particle parked outside the
frame, as pp_pairforce_tile.py), against softened Newton -G m r / (r^2 + eps^2)^{3/2} with the ANALYTIC G m = dx^3 / 4 pi. Reports the
relative error per r band (averaged over placements and orientations) for the configuration in the environment (LH_MF, LH_PP).
    CH_DX=0.1953125 LH_MF=2 LH_PP=0.15:1.5 GF_TAG=mf2_pp15 python gate_pp_forcelaw.py   -> results/gate_pp_forcelaw.json
"""
import json
import os
from pathlib import Path

for _k, _v in (("LH_NCH", "1"), ("LH_NDEV", "1"), ("LH_TRACER", "none"), ("CH_GHOST", "16"), ("LH_NP", "2"), ("HYPPM_IC_LEVELS", "2"),
               ("LH_ALLOC", "platform")):
    os.environ.setdefault(_k, _v)
import numpy as onp  # noqa: E402
from hyppm.lightcone import lightcone_hmc_mosaic as LH  # noqa: E402
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
Mdl = LH.build(int(os.environ.get("GF_C", 96)), 16)
LC = Mdl["lc"]
DX = LH.DX
GDL, BOXLp = float(LC["frame_geo"]["GDL"]), LC["frame_geo"]["BOXLp"]
L, Lp, nwin = LC["L"], LC["Lp"], LC["nwin"]
n, ng = L ** 3, Lp ** 3 - L ** 3
DT = LH.DT
gpos = LC["R"]["ghost_pos"](jnp.zeros((ng, 3), DT), jnp.zeros((ng, 3), DT), 0)
Bk = jnp.zeros((nwin,) * 3, DT)
park = jnp.full((n, 3), -GDL - 50.0 * DX, DT)
pp = LC["pp_force"]
tot = (lambda x: LC["accel_mesh"](x, gpos, Bk) + pp(x)) if pp is not None else (lambda x: LC["accel_mesh"](x, gpos, Bk))


@jax.jit
def pair_force(pa, pb):
    x1 = park.at[0].set(pa).at[1].set(pb)
    x0 = park.at[1].set(pb)
    return tot(x1)[1] - tot(x0)[1]


eps = 0.15 * DX
gm = DX ** 3 / (4 * onp.pi)
rng = onp.random.default_rng(1)
centre = onp.full(3, 0.5 * BOXLp - GDL)
rs = onp.geomspace(0.2 * DX, 4.0 * DX, 24)
rel = []
for r in rs:
    v = []
    for i in range(48):
        u = rng.normal(size=3); u /= onp.linalg.norm(u)
        pa = centre + rng.uniform(0, DX, 3)
        fb = onp.asarray(pair_force(jnp.asarray(pa, DT), jnp.asarray(pa + u * r, DT)), onp.float64)
        v.append(fb @ u)
    fn = -gm * r / (r ** 2 + eps ** 2) ** 1.5
    rel.append(float(onp.mean(v) / fn - 1))
rel = onp.asarray(rel)
bands = {"0.2-1 dx": (0.2, 1.0), "1-1.5 dx": (1.0, 1.5), "1.5-2 dx": (1.5, 2.0), "2-4 dx": (2.0, 4.01)}
out = {b: float(onp.sqrt(onp.mean(rel[(rs / DX >= lo) & (rs / DX < hi)] ** 2))) for b, (lo, hi) in bands.items()}
tag = os.environ.get("GF_TAG", f"mf{LC['CH']['MF']}_pp{os.environ.get('LH_PP', '0')}")
print(f"[forcelaw] {tag}: rms |F / F_Newton - 1| " + "  ".join(f"[{b}] {v:.3f}" for b, v in out.items()) + f"; max over 0.2-4 dx {onp.abs(rel).max():.3f}", flush=True)
print("[forcelaw]   r/dx " + " ".join(f"{x:.2f}:{y:+.3f}" for x, y in zip(rs / DX, rel)), flush=True)
p = REPO / "results" / "gate_pp_forcelaw.json"
rec = json.loads(p.read_text()) if p.exists() else {}
rec[tag] = dict(dx=DX, mf=int(LC["CH"]["MF"]), lh_pp=os.environ.get("LH_PP", "0"), rms_by_band=out, max_rel=float(onp.abs(rel).max()),
                r_over_dx=(rs / DX).tolist(), rel=rel.tolist())
p.write_text(json.dumps(rec, indent=1))
