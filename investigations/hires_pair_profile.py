"""Where the P3M forward's time goes in a very-high-resolution box (2026-11-21; DIFFPM_DESIGN.md section 16.4).

  run   : the bench_hires_box tile (C = 512 at dx = CH_DX, snapshot to SN_A) forward with keep=True; saves the final particle positions
          (tile frame) to scratch.
  pairs : on those positions -- and on the 2LPT start positions -- the cell-list statistics that set the pair kernel's cost (cell =
          r_cut = 2 dx: occupancy, the sum over cells of n_c * (n in its 27-cell block) = the kernel's candidate pairs, the number of pairs
          actually inside r_cut) and the production kernel's time (hyppm/gravity/p3m.make_p3m, the LH_PP=1 table) forward and VJP.
    python hires_pair_profile.py run ; python hires_pair_profile.py pairs   -> results/hires_pair_profile.json
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as onp

MODE = sys.argv[1]
OUT = Path("/pscratch/sd/c/cjacobus/hyppm_runs/hires_box")
REPO = Path(__file__).resolve().parents[1]
RES = REPO / "results" / "hires_pair_profile.json"
for _k, _v in (("LH_NCH", "1"), ("LH_NDEV", "1"), ("LH_TRACER", "none"), ("CH_DX", "0.1953125"), ("CH_GHOST", "16"),
               ("HYPPM_IC_LEVELS", "2"), ("SN_A", "1.0"), ("CH_A_INI", "0.05")):
    os.environ.setdefault(_k, _v)
TAG = os.environ.get("HP_TAG", f"a{float(os.environ['SN_A']):g}_np{os.environ.get('LH_NP', '8')}")


def run():
    from hyppm.lightcone import snapshot_overrides
    snapshot_overrides.apply()
    from hyppm.lightcone import lightcone_hmc_mosaic as LH
    import jax
    Mdl = LH.build(int(os.environ.get("HB_C", 512)), int(os.environ.get("HB_B", 16)))
    eps = jax.random.normal(jax.random.PRNGKey(0), Mdl["shape"], LH.DT)
    g, m, (PHI, cache, *_r) = Mdl["forward"](eps, keep=True)
    x = cache[0][0]
    x = onp.asarray(jax.device_put(x, x.sharding.with_memory_kind("device")) if hasattr(x, "sharding") else x).reshape(-1, 3)
    OUT.mkdir(parents=True, exist_ok=True)
    onp.save(OUT / f"x_{TAG}.npy", x.astype(onp.float32))
    d = onp.asarray(m, onp.float64); d = d / d.mean() - 1
    print(f"[hp] {TAG}: {x.shape[0]} particles, extent {x.min(0)} .. {x.max(0)}; delta sigma {d.std():.2f} max {d.max():.0f}", flush=True)


def pairs():
    import jax
    import jax.numpy as jnp
    from hyppm.gravity import p3m as P3, pp as PPM
    dx = float(os.environ["CH_DX"])
    rc = 2.0 * dx
    tab = REPO / "results" / f"pp_pairforce_dx{dx:.4f}.json"
    r_ext, dF_ext, rc_, _ = PPM.load_table(tab, 0.15 * dx, r_cut=rc)
    rec = json.loads(RES.read_text()) if RES.exists() else {}
    for name in [s for s in os.environ.get("HP_SETS", TAG).split(",")]:
        x = onp.load(OUT / f"x_{name}.npy").astype(onp.float64)
        lo = x.min(0) - 1e-3
        xs = x - lo
        box = float(xs.max() + 1e-3)
        nc = int(onp.ceil(box / rc))
        ci = onp.minimum((xs / rc).astype(onp.int64), nc - 1)
        flat = (ci[:, 0] * nc + ci[:, 1]) * nc + ci[:, 2]
        cnt = onp.bincount(flat, minlength=nc ** 3).reshape((nc,) * 3).astype(onp.float64)
        blk = sum(onp.roll(cnt, (a, b, c), (0, 1, 2)) for a in (-1, 0, 1) for b in (-1, 0, 1) for c in (-1, 0, 1))
        cand = float((cnt * blk).sum())
        occ = cnt[cnt > 0]
        f = P3.make_p3m(r_ext, dF_ext, rc_, box)
        xj = jnp.asarray(xs, jnp.float32); w = jnp.ones(xs.shape[0], jnp.float32)
        F = jax.jit(f)
        a_ = F(xj, w); jax.block_until_ready(a_)
        t = time.time(); a_ = F(xj, w); jax.block_until_ready(a_); tf = time.time() - t
        V = jax.jit(lambda x_, g_: jax.vjp(lambda y: f(y, w), x_)[1](g_)[0])
        gg = jnp.ones_like(xj)
        v_ = V(xj, gg); jax.block_until_ready(v_)
        t = time.time(); v_ = V(xj, gg); jax.block_until_ready(v_); tv = time.time() - t
        r = dict(n=int(xs.shape[0]), cell_mpc=rc, nc=nc, occ_mean=float(cnt.mean()), occ_max=int(cnt.max()), occ_p99=float(onp.percentile(occ, 99)),
                 occ_p999=float(onp.percentile(occ, 99.9)), candidates_per_particle=cand / xs.shape[0],
                 frac_candidates_from_top1pct_cells=float((cnt * blk)[cnt >= onp.percentile(occ, 99)].sum() / cand),
                 t_kernel_fwd=tf, t_kernel_fwd_plus_vjp=tv, candidates_per_s=cand / tf)
        rec[name] = r
        print(f"[hp] {name}: occupancy mean {r['occ_mean']:.2f} p99 {r['occ_p99']:.0f} p99.9 {r['occ_p999']:.0f} max {r['occ_max']}; "
              f"candidates / particle {r['candidates_per_particle']:.0f} ({100 * r['frac_candidates_from_top1pct_cells']:.0f}% from the "
              f"top 1% cells); kernel fwd {tf:.3f} s ({cand / tf / 1e9:.1f} G candidates/s), fwd + vjp {tv:.3f} s", flush=True)
    RES.write_text(json.dumps(rec, indent=1))


if __name__ == "__main__":
    run() if MODE == "run" else pairs()
