"""Unit gates of the TreePM far level (hyppm/gravity/treepm.py; 2026-11-22, DIFFPM_DESIGN.md sec 17).
  force : near (P3M kernel, cell h, table to R) + far (tree) against BRUTE-FORCE pair sums with the same G(r), on a clustered particle set
          (uniform background + Plummer blobs: dense cells), split by the same cell classification -> errors of each level separately.
  grad  : (CPU, float64) the far level's autodiff VJP against central differences along random directions.
    python gate_treepm.py force ; JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 python gate_treepm.py grad   -> results/gate_treepm.json
"""
import json
import os
import sys
from pathlib import Path

import numpy as onp
import jax
import jax.numpy as jnp

from hyppm.gravity import pp as PPM, treepm as TP

REPO = Path(__file__).resolve().parents[1]
RES = REPO / "results" / "gate_treepm.json"
DX = 1.953125
R = float(os.environ.get("TG_R", 5.0)) * DX
H = 2.0 * DX
r_ext, dF_ext, _, _ = PPM.load_table(REPO / "results" / os.environ.get("TG_TAB", "pp_pairforce_dx1.9531.json"), 0.15 * DX, r_cut=R, taper_frac=float(os.environ.get("TG_TAPER", 0.8)))


def particles(n_bg, blobs, box, seed=0):
    rng = onp.random.default_rng(seed)
    x = [rng.uniform(0.1 * box, 0.9 * box, (n_bg, 3))]
    for nb, rs in blobs:
        c = rng.uniform(0.3 * box, 0.7 * box, 3)
        u = rng.uniform(0, 1, nb); rr = rs / onp.sqrt(u ** (-2 / 3) - 1)          # Plummer radii
        rr = onp.minimum(rr, 6 * rs)
        v = rng.normal(size=(nb, 3)); v /= onp.linalg.norm(v, axis=1, keepdims=True)
        x.append(c + rr[:, None] * v)
    return onp.concatenate(x)


def brute(x, Gf, h, nc):
    """A_i = -sum_j G(r_ij) (x_j - x_i), split into near (|cell offset|_inf <= 1) and far."""
    ci = onp.clip((x / h).astype(int), 0, nc - 1)
    xj = jnp.asarray(x)
    cj = jnp.asarray(ci)
    near = onp.zeros_like(x); farr = onp.zeros_like(x)

    @jax.jit
    def blk(xi, cii):
        d = xj[None, :, :] - xi[:, None, :]
        r = jnp.sqrt(jnp.sum(d * d, -1) + 1e-12)
        g = jnp.where(r > 1e-9, Gf(r), 0.0)
        isnear = jnp.max(jnp.abs(cj[None, :, :] - cii[:, None, :]), -1) <= 1
        a = -(g[..., None] * d)
        return jnp.sum(jnp.where(isnear[..., None], a, 0.0), 1), jnp.sum(jnp.where(isnear[..., None], 0.0, a), 1)
    for i in range(0, x.shape[0], 512):
        a, b = blk(jnp.asarray(x[i:i + 512]), jnp.asarray(ci[i:i + 512]))
        near[i:i + 512], farr[i:i + 512] = onp.asarray(a), onp.asarray(b)
    return near, farr


def force():
    from hyppm.gravity import p3m as P3
    box = 40 * DX
    rec = json.loads(RES.read_text()) if RES.exists() else {}
    for name, blobs in (("uniform", []), ("clustered", [(3000, 0.6 * DX), (2000, 1.2 * DX), (1500, 0.3 * DX)])):
        x = particles(8000, blobs, box)
        nc = int(onp.ceil(box / H))
        Gf = TP.make_herm_jax(r_ext, dF_ext, R)
        bn, bf = brute(x, Gf, H, nc)
        w = jnp.ones(x.shape[0], jnp.float32)
        near = onp.asarray(P3.make_p3m(r_ext, dF_ext, R, box, cell=H)(jnp.asarray(x, jnp.float32), w), onp.float64)
        out = {}
        for quad in (False, True):
            far = onp.asarray(TP.make_tree(r_ext, dF_ext, R, box, H, quad=quad)(jnp.asarray(x, jnp.float32), w), onp.float64)
            tot_b = bn + bf
            nrm = onp.sqrt((tot_b ** 2).sum(1)).mean()
            e_far = onp.sqrt(((far - bf) ** 2).sum(1)).mean() / nrm
            e_near = onp.sqrt(((near - bn) ** 2).sum(1)).mean() / nrm
            rel_far = onp.sqrt(((far - bf) ** 2).sum() / (bf ** 2).sum())
            out[f"quad{int(quad)}"] = dict(err_far_over_total=float(e_far), err_near_over_total=float(e_near), far_rel=float(rel_far),
                                           far_share=float(onp.sqrt((bf ** 2).sum() / (tot_b ** 2).sum())))
            print(f"[treepm] {name} quad={quad}: |far - brute far| / |total| {e_far:.2e} (far alone rel {rel_far:.2e}); near vs brute "
                  f"{e_near:.2e}; far share of the correction {out[f'quad{int(quad)}']['far_share']:.3f}", flush=True)
        rec[f"force_{name}"] = out
    RES.write_text(json.dumps(rec, indent=1))


def grad():
    box = 24 * DX
    x = particles(600, [(400, 0.8 * DX)], box, seed=1)
    w = jnp.ones(x.shape[0], jnp.float64)
    far = TP.make_tree(r_ext, dF_ext, R, box, H, quad=os.environ.get("TG_QUAD", "0") == "1")
    ct = jnp.asarray(onp.random.default_rng(2).normal(size=x.shape))
    L = lambda xx: jnp.sum(far(xx, w) * ct)
    xj = jnp.asarray(x)
    g = onp.asarray(jax.grad(L)(xj))
    rows = []
    for j in range(3):
        v = onp.random.default_rng(10 + j).normal(size=x.shape); v /= onp.linalg.norm(v)
        an = float((g * v).sum())
        for hh in (1e-3, 1e-4):
            fd = float((L(xj + hh * v) - L(xj - hh * v)) / (2 * hh))
            rows.append(dict(dir=j, h=hh, analytic=an, fd=fd, rel=abs(fd - an) / abs(an)))
            print(f"[treepm] grad dir {j} h {hh:.0e}: analytic {an:+.8e} fd {fd:+.8e} rel {rows[-1]['rel']:.1e}", flush=True)
    rec = json.loads(RES.read_text()) if RES.exists() else {}
    rec["grad_far_f64"] = rows
    RES.write_text(json.dumps(rec, indent=1))


if __name__ == "__main__":
    force() if sys.argv[1] == "force" else grad()
