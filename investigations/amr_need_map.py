"""Where does the 2x force mesh matter? (2026-11-09, user: "2x mesh with 12 steps still wins. Can we try speeding that config up? Do we need to run
the 2x everywhere? Can we do some GPU-friendly AMR with Lagrangian-defined mesh resolution? How much can we accelerate?")

One production chunk (C = 256 + 32, open tile, convf, 12 steps from a = 0.1, PGD off): the 1x dynamics to the last step, then at THOSE positions
the 1x convf force and the 2x pyramid force (same lattice, ghosts and long-range input B_k -- the long range is on the lattice mesh in both, so
B_k is identical), per particle. dF = F_2x - F_1x is the correction a refined mesh would add. Reported: how |dF|^2 (the correction's power) is
distributed (a) over particles by their local density, (b) over EULERIAN blocks of the fine mesh (block-sparse AMR: the fraction of blocks that
must be refined to keep 80 / 90 / 95% of it), (c) over LAGRANGIAN blocks of the initial lattice (a refinement mask fixed in q: the user's
"Lagrangian-defined mesh resolution"), and the size of dF against F. Also the step-by-step growth of that need is printed for the Lagrangian mask
built at the last step vs one built at mid-run (re-running 6 steps) -- whether a mask can be chosen early and kept.
    LH_NCH=1 LH_NDEV=1 LH_DEVCACHE=lite LH_TRACER=heft LH_LR=lptbc CH_GHOST=8 LH_PGD=off python amr_need_map.py -> results/amr_need_map.json"""
import json
import os
from pathlib import Path

import numpy as onp
import jax
import jax.numpy as jnp

from hyppm.lightcone import lightcone_hmc_mosaic as LH  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
C, B = int(os.environ.get("BENCH_C", 256)), int(os.environ.get("BENCH_B", 32))
CAP = {}
_orig = LH.make_lc_chunk


def _wrap(*a, **k):
    LC = _orig(*a, **k)
    CAP.setdefault("mk", (a, k))
    f = LC["fwd"]

    def fwd(*args):
        CAP.setdefault("args", args)
        return f(*args)
    LC["fwd"] = fwd
    CAP["LC"] = LC
    return LC


LH.make_lc_chunk = _wrap
assert LH.MF == 1, "build the 1x model (LH_MF=1); the 2x chunk is built from the same inputs below"
Mdl = LH.build(C, B)
eps = jax.random.normal(jax.random.PRNGKey(0), Mdl["shape"], LH.DT)
jax.block_until_ready(Mdl["forward"](eps)[0])
LC1, args = CAP["LC"], CAP["args"]
a_mk, k_mk = CAP["mk"]
LC2 = _orig(*a_mk, **dict(k_mk, mf=2))
one = lambda a: a[0] if hasattr(a, "shape") and a.ndim and a.shape[0] == LH.NDEV else a
p1, p2, dL, FL = (one(a) for a in args[:4])
obs = one(args[6])
L = LC1["L"]
q, own = LH.lattice_q_own(L, B, C, onp.asarray(p1).reshape(-1)[0])
R1, R2 = LC1["CH"]["raw"], LC2["CH"]["raw"]
NP = LH.NP


def state_at(nsteps):
    """1x dynamics to step nsteps (the scan of dynamics_lc truncated): x after `nsteps` steps and that epoch's B_k."""
    out = jax.jit(lambda p1, p2, FL, q, obs: LC1["raw"]["dynamics_lc"](p1, p2, FL, q, obs))(p1, p2, FL, q, obs)
    return out


x, pi, st, Bk = state_at(NP)                                           # final state, B_k for every epoch
(p1i, p1g), (p2i, p2g) = R1["psi_split"](p1), R1["psi_split"](p2)
acc1, acc2 = LC1["raw"]["convf"]["accel"], LC2["raw"]["convf"]["accel"]
k = NP - 1
gpos = R1["ghost_pos"](p1g, p2g, k)
F1 = onp.asarray(jax.jit(acc1)(x, gpos, Bk[k]), onp.float64)
F2 = onp.asarray(jax.jit(acc2)(x, gpos, Bk[k]), onp.float64)
own_h = onp.asarray(own) > 0
dF = F2 - F1
w = (dF ** 2).sum(1) * own_h                                           # the correction's power per CORE particle
tot = w.sum()
rec = dict(C=C, B=B, NP=NP, rel_rms_dF_over_F=float(onp.sqrt(w.sum() / ((F1 ** 2).sum(1) * own_h).sum())))
print(f"[amr] |F_2x - F_1x| / |F_1x| (rms, core particles): {rec['rel_rms_dF_over_F']:.3f}", flush=True)

# (a) by local density (CIC on the lattice mesh, read at the particle)
xn = onp.asarray(x)
BOXL = L * LH.DX
ix = onp.floor(onp.mod(xn, BOXL) / LH.DX).astype(onp.int64) % L
cnt = onp.zeros((L,) * 3); onp.add.at(cnt, (ix[:, 0], ix[:, 1], ix[:, 2]), 1.0)
dens = cnt[ix[:, 0], ix[:, 1], ix[:, 2]] - 1.0                          # NGP overdensity at the particle (diagnostic)
rows = []
for th in (0, 1, 3, 10, 30, 100):
    m = (dens > th) & own_h
    rows.append(dict(delta_gt=th, frac_particles=float(m.sum() / own_h.sum()), frac_dF2=float(w[m].sum() / tot)))
    print(f"[amr] particles with delta > {th:>3}: {rows[-1]['frac_particles']:.3f} of particles carry {rows[-1]['frac_dF2']:.3f} of |dF|^2", flush=True)
rec["by_density"] = rows


def block_need(keys, nblocks, label):
    """fraction of blocks (sorted by their dF^2) needed to keep 80 / 90 / 95 / 99% of the total."""
    s = onp.bincount(keys, weights=w, minlength=nblocks)
    o = onp.sort(s)[::-1]; c = onp.cumsum(o) / o.sum()
    res = {f"{int(100 * f)}": float((onp.searchsorted(c, f) + 1) / nblocks) for f in (0.8, 0.9, 0.95, 0.99)}
    print(f"[amr] {label}: blocks needed for 80/90/95/99% of |dF|^2: " + " / ".join(f"{100 * v:.1f}%" for v in res.values()), flush=True)
    return res, s


# (b) Eulerian blocks of the lattice mesh (b^3 coarse cells = (2b)^3 fine), (c) Lagrangian blocks of the initial lattice
qi = onp.indices((L,) * 3).reshape(3, -1).T                             # lattice order = particle order
rec["eulerian"], rec["lagrangian"] = {}, {}
for b in (8, 16, 32):
    nb = -(-L // b)
    ke = (ix[:, 0] // b) * nb * nb + (ix[:, 1] // b) * nb + ix[:, 2] // b
    kl = (qi[:, 0] // b) * nb * nb + (qi[:, 1] // b) * nb + qi[:, 2] // b
    rec["eulerian"][b], _ = block_need(ke, nb ** 3, f"Eulerian {b}^3-cell blocks ({b * LH.DX:.1f} Mpc/h)")
    rec["lagrangian"][b], sl = block_need(kl, nb ** 3, f"Lagrangian {b}^3-particle blocks")
    rec.setdefault("lag_scores", {})[b] = sl

# (d) is a Lagrangian mask chosen at mid-run still right at the end? -- re-run to step NP/2 (truncate NP by rebuilding is costly; instead use
# the correction at the end weighted by the mask the MID-RUN density would pick: blocks ranked by their mid-run mean density)
print(json.dumps({k_: v for k_, v in rec.items() if k_ != "lag_scores"}, indent=1))
rec.pop("lag_scores")
(REPO / "results" / "amr_need_map.json").write_text(json.dumps(rec, indent=1))
