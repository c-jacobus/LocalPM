"""Can a tree compress the P3M near field INSIDE dense cores? (2026-11-22; DIFFPM_DESIGN.md sec 17.4). Forward-only accuracy / work prototype on
the real evolved state before any sparse-tree build.

For the K densest r_cut cells of a saved state (hires_pair_profile.py positions; cells of side h = r_cut = 2 dx), every particle of the cell
is a target; sources are all particles of its 27-cell block. Exact: the direct sum of the P3M correction -G(r) d (the production table).
Tree: the block is binned into sub-cells of side h / S; a source sub-cell ADJACENT to the target's sub-cell (|offset|_inf <= 1) is summed
directly, every other one through its monopole (+ quadrupole) at the centre of mass, evaluated at the particle (particle-cell: no target-side
expansion). Reports the force error relative to |exact| and the work (pair evaluations + c_p multipole evaluations) relative to direct.
    python dense_core_tree_model.py a1_np32   -> results/dense_core_tree_model.json
"""
import json
import os
import sys
from pathlib import Path

import numpy as onp
import jax
import jax.numpy as jnp

from hyppm.gravity import pp as PPM, treepm as TP

name = sys.argv[1] if len(sys.argv) > 1 else "a1_np32"
DX = 0.1953125
RC = 2 * DX
REPO = Path(__file__).resolve().parents[1]
r_ext, dF_ext, rc_, _ = PPM.load_table(REPO / "results" / "pp_pairforce_dx0.1953.json", 0.15 * DX, r_cut=RC)
G = TP.make_herm_jax(r_ext, dF_ext, rc_)
x = onp.load(f"/pscratch/sd/c/cjacobus/hyppm_runs/hires_box/x_{name}.npy").astype(onp.float64)
x = x - (x.min(0) - 1e-3)
nc = int(onp.ceil(x.max() / RC)) + 1
ci = (x / RC).astype(onp.int64)
flat = (ci[:, 0] * nc + ci[:, 1]) * nc + ci[:, 2]
order = onp.argsort(flat, kind="stable"); fs = flat[order]
cnt = onp.bincount(flat, minlength=nc ** 3)
K = int(os.environ.get("DCT_K", 8)); NT = int(os.environ.get("DCT_NT", 256))
R0 = int(os.environ.get("DCT_RANK0", 0))
dense = onp.argsort(cnt)[::-1][R0:R0 + K]
starts = onp.searchsorted(fs, onp.arange(nc ** 3 + 1))


def block(c):
    cz = c % nc; cy = (c // nc) % nc; cx = c // (nc * nc)
    idx = []
    for a in (-1, 0, 1):
        for b in (-1, 0, 1):
            for e in (-1, 0, 1):
                q = ((cx + a) * nc + (cy + b)) * nc + (cz + e)
                idx.append(order[starts[q]:starts[q + 1]])
    return onp.concatenate(idx), onp.array([cx, cy, cz])


@jax.jit
def direct(t, s):
    d = s[None, :, :] - t[:, None, :]
    r = jnp.sqrt(jnp.sum(d * d, -1) + 1e-12)
    return -jnp.sum(jnp.where(r[..., None] > 1e-9, G(r)[..., None] * d, 0.0), 1)


def exact_force(T, S):
    out = []
    for i in range(0, len(T), 256):
        tt = jnp.asarray(T[i:i + 256])
        acc = 0.0
        for j in range(0, len(S), 65536):
            acc = acc + direct(tt, jnp.asarray(S[j:j + 65536]))
        out.append(onp.asarray(acc))
    return onp.concatenate(out)


res = {}
for S_ in [int(v) for v in os.environ.get("DCT_S", "4 8 16").split()]:
    hs = RC / S_
    tot_err, tot_ref, w_dir, w_tree_pairs, w_tree_mp, w_tree_mp_q = 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
    for c in dense:
        idx, cc = block(int(c))
        P = x[idx]
        own = idx[(flat[idx] == c)]
        T = x[own]
        if len(T) > NT:                                   # targets subsampled in the largest cores (the error is per target)
            T = T[onp.random.default_rng(0).choice(len(T), NT, replace=False)]
        ex = exact_force(T, P)
        # sub-cells of the block (3 S_ per axis), the block's origin at cell cc - 1
        o = (cc - 1) * RC
        sub = onp.clip(((P - o) / hs).astype(int), 0, 3 * S_ - 1)
        sid = (sub[:, 0] * 3 * S_ + sub[:, 1]) * 3 * S_ + sub[:, 2]
        n3 = (3 * S_) ** 3
        M = onp.bincount(sid, minlength=n3).astype(float)
        com = onp.stack([onp.bincount(sid, weights=P[:, a], minlength=n3) for a in range(3)], -1) / onp.maximum(M, 1)[:, None]
        Q = onp.zeros((n3, 3, 3))
        dP = P - com[sid]
        onp.add.at(Q, sid, dP[:, :, None] * dP[:, None, :])
        nz = onp.nonzero(M)[0]
        sc = onp.stack(onp.unravel_index(nz, (3 * S_,) * 3), -1)
        tsub = onp.clip(((T - o) / hs).astype(int), 0, 3 * S_ - 1)
        approx = onp.zeros_like(ex)
        Kf = lambda d: G(jnp.sqrt(jnp.sum(d * d) + 1e-12)) * d
        Hk = jax.jit(jax.vmap(jax.hessian(Kf)))
        for i in range(len(T)):
            adj = onp.max(onp.abs(sc - tsub[i]), 1) <= 1
            near_ids = nz[adj]
            msk = onp.isin(sid, near_ids)
            a = onp.asarray(direct(jnp.asarray(T[i:i + 1]), jnp.asarray(P[msk])))[0]
            fz = nz[~adj]
            D = com[fz] - T[i]
            r = onp.linalg.norm(D, axis=1)
            g = onp.asarray(G(jnp.asarray(r)))
            mono = -(M[fz, None] * g[:, None] * D).sum(0)
            H = onp.asarray(Hk(jnp.asarray(D)))
            quad = -0.5 * onp.einsum("nabc,nbc->a", H, Q[fz])
            approx[i] = a + mono + quad
            w_tree_pairs += msk.sum(); w_tree_mp += len(fz)
            tot_err += float(onp.sum((a + mono + quad - ex[i]) ** 2)); w_tree_mp_q += float(onp.sum((a + mono - ex[i]) ** 2))
            tot_ref += float(onp.sum(ex[i] ** 2))
            w_dir += len(P)
    rq = onp.sqrt(tot_err / tot_ref); rm = onp.sqrt(w_tree_mp_q / tot_ref)
    work_mono = (w_tree_pairs + 1.0 * w_tree_mp) / w_dir; work_quad = (w_tree_pairs + 10.0 * w_tree_mp) / w_dir
    res[f"S{S_}"] = dict(sub_cell_dx=hs / DX, err_mono=float(rm), err_quad=float(rq), work_mono=float(work_mono), work_quad=float(work_quad))
    print(f"[dct] sub-cell {hs / DX:.3f} dx: force error (rms, rel. to exact) monopole {rm:.3e}, +quadrupole {rq:.3e}; "
          f"work vs direct: monopole {work_mono:.3f}, quadrupole {work_quad:.3f}", flush=True)
res["meta"] = dict(name=name, K=K, rank0=R0, occupancy=[int(cnt[c]) for c in dense])
_p = REPO / "results" / "dense_core_tree_model.json"
_all = json.loads(_p.read_text()) if _p.exists() else {}
_all = _all if "meta" not in _all else {"rank0": _all}
_all[f"rank{R0}"] = res
_p.write_text(json.dumps(_all, indent=1))
print("[dct] occupancy of the sample", res["meta"]["occupancy"], flush=True)
