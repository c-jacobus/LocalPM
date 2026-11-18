"""In-loop PGD (positions + velocity, QH_PGDL=xv, steps 7-12) vs alpha, at the particle and halo level (2026-11-05, user: "show me impact on
individual particle displacement errors and HMF"). Quijote fiducial #0 z = 0, one C = 512 chunk, lattice-ordered final positions.
  * per-particle error |x_model - x_Gadget| (minimal image, same Lagrangian particle), all particles and by the TRUTH environment (field /
    members of truth FoF haloes in mass bins);
  * FoF (b = 0.2, the HC2 machinery, collapse_roc.build_fof_catalog_from_positions) on each model -> the HMF against the truth catalogue;
  * SO-style mass: particles inside the truth halo's R_200m around the truth centre, model / truth (pp_so_mass.counts) -- insensitive to the
    sub-cell linking that biases FoF counts (P3M_HALO_CORRECTION_DESIGN 10.9).
    python pgd_loop_halos.py fof TAG FILE      (one FoF, cached; run in parallel)
    python pgd_loop_halos.py analyse           -> results/pgd_loop_halos.json
"""
import json
import sys
import time
from pathlib import Path

import numpy as onp

sys.path.insert(0, str(Path(__file__).resolve().parent))
REPO = Path(__file__).resolve().parents[1]
RES, BOX = 512, 1000.0
DX = BOX / RES
MP = 2.7754e11 * 0.3175 * DX ** 3
P = Path("/pscratch/sd/c/cjacobus/hyppm_runs/pgd_loop/pos")
CACHE = Path("/pscratch/sd/c/cjacobus/hyppm_runs/halo_collapse")
TAGS = [("0", Path("/pscratch/sd/c/cjacobus/hyppm_runs/pp_phase0/state_fid512_base.npy"))] + \
       [(a, P / f"pos_xv_a{a}.npy") for a in ("0.005", "0.01", "0.015", "0.02", "0.03")]
FOFTAG = lambda a: "pp_fid512_base" if a == "0" else f"pgdl_xv_a{a}"
N_MIN = 15
M_EDGES = 10.0 ** onp.arange(13.0, 15.51, 0.25)
SO_BINS = [(1e13, 3e13), (3e13, 1e14), (1e14, 3e14), (3e14, 1e15), (1e15, 1e17)]


def load(f):
    a = onp.load(f, mmap_mode="r")
    return onp.mod(onp.asarray(a[..., :3], onp.float32).reshape(-1, 3), onp.float32(BOX))


def truth_pos():
    i = onp.arange(RES, dtype=onp.float32) * DX
    q = onp.stack(onp.meshgrid(i, i, i, indexing="ij"), -1).reshape(-1, 3)
    return onp.mod(q + onp.load("/pscratch/sd/c/cjacobus/Quijote/Training/fiducial_numpy/0/disp_z0.0.npy").reshape(-1, 3), onp.float32(BOX))


def gid_path(tag):
    return CACHE / f"fof_group_id_{tag}_res512_blink0.2.npy"


if sys.argv[1] == "fof":
    import collapse_roc as CR
    CR.build_fof_catalog_from_positions(load(Path(sys.argv[3])), tag=sys.argv[2])
    sys.exit(0)

import pp_so_mass as SO
t0 = time.time()
xT = truth_pos()
gT = onp.load(gid_path("quijote_true"))
sizeT = onp.bincount(gT)
nT = sizeT[gT]                                                     # truth halo size of each particle's group
env = {"field (not in a truth halo >= 15 p)": nT < N_MIN, "truth haloes 1e13-1e14": (nT >= 15) & (nT < 152),
       "truth haloes 1e14-1e15": (nT >= 152) & (nT < 1520), "truth haloes > 1e15": nT >= 1520}
# truth halo centres (periodic member mean) for the SO masses
idx = onp.nonzero(nT >= N_MIN)[0]; idx = idx[onp.argsort(gT[idx], kind="stable")]
hid, ps, pn = onp.unique(gT[idx], return_index=True, return_counts=True)
sp = xT[idx]; ref = sp[ps]
dd = sp - onp.repeat(ref, pn, 0); dd -= BOX * onp.round(dd / BOX)
cen = onp.mod(ref + onp.add.reduceat(dd, ps, 0) / pn[:, None], BOX).astype(onp.float32)
del dd, sp, idx
rad = SO.r200(pn)
cT = SO.counts(xT, cen, rad)
print(f"truth: {len(pn)} haloes >= {N_MIN} p; SO counts done ({time.time() - t0:.0f}s)", flush=True)


def hmf(sizes):
    m = sizes[sizes >= N_MIN] * MP
    return onp.histogram(m, M_EDGES)[0]


hT = hmf(sizeT)
rec = dict(m_p=MP, n_min=N_MIN, m_edges=M_EDGES.tolist(), so_bins=SO_BINS, hmf_truth=hT.tolist(), runs={})
for a, f in TAGS:
    x = load(f)
    d = x - xT; d -= BOX * onp.round(d / BOX)
    e = onp.sqrt((d * d).sum(-1)); del d
    r = dict(err={})
    for nm, msk in [("all", None)] + list(env.items()):
        v = e if msk is None else e[msk]
        r["err"][nm] = dict(n=int(v.size), median=float(onp.median(v)), p90=float(onp.percentile(v, 90)), p99=float(onp.percentile(v, 99)),
                            rms=float(onp.sqrt((v.astype(onp.float64) ** 2).mean())))
    r["err_hist"] = onp.histogram(onp.log10(onp.maximum(e, 1e-3)), onp.linspace(-2, 1.5, 71))[0].tolist()
    gM = onp.load(gid_path(FOFTAG(a)))
    r["hmf"] = hmf(onp.bincount(gM)).tolist()
    cM = SO.counts(x, cen, rad)
    Mt = pn * MP
    r["so"] = {f"{lo:.0e}-{hi:.0e}": float(onp.median(cM[(Mt >= lo) & (Mt < hi)] / onp.maximum(cT[(Mt >= lo) & (Mt < hi)], 1))) for lo, hi in SO_BINS}
    rec["runs"][a] = r
    print(f"alpha {a:6s} err median/p90/p99 all {r['err']['all']['median']:.2f}/{r['err']['all']['p90']:.2f}/{r['err']['all']['p99']:.2f} | "
          + " | ".join(f"{k[:22]} med {v['median']:.2f}" for k, v in r["err"].items() if k != "all")
          + " | HMF/truth " + " ".join(f"{m / max(t, 1):.2f}" for m, t in zip(r["hmf"], hT))
          + " | SO " + " ".join(f"{v:.3f}" for v in r["so"].values()) + f"  ({time.time() - t0:.0f}s)", flush=True)
    del x, e, gM, cM
(REPO / "results" / "pgd_loop_halos.json").write_text(json.dumps(rec, indent=1))
print("wrote results/pgd_loop_halos.json")
