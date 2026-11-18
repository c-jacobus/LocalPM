"""Phase 0 items 2 and 4 (P3M_HALO_CORRECTION_DESIGN.md sec 6) on a lattice-indexed z = 0 field (Quijote fiducial 512^3 truth,
disp_z0.0.npy, or a harness state dump): the pair census and the Lagrangian capture fraction, both weighted by |Delta_F(r)| of the
measured table, and the window's reach.

  (a) neighbours within r_cut per particle (N_CENTRES random centres, cKDTree on all RES^3 particles), split by the centre's CIC
      density and by its s3; the share of |Delta_F|-weighted pairs carried by pairs with BOTH partners above a window threshold
  (b) f_captured(w): the |Delta_F|-weighted fraction of those pairs whose Lagrangian index separation is within w (periodic)
  (c) the window: fraction of sites and of mass with s3 > t, delta > d

    PP_FIELD=truth|/path/state.npy  PP_EPS=0.3  python pp_phase0_census.py       (CPU for the tree, one GPU for s3 / CIC)
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as onp
from scipy.spatial import cKDTree

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from hyppm.gravity import pp as PPM   # noqa: E402

RES, BOX = 512, 1000.0
DX = BOX / RES
FIELD = os.environ.get("PP_FIELD", "truth")
EPS = float(os.environ.get("PP_EPS", 0.3))
RCUT = float(os.environ.get("PP_RCUT", 2.0)) * DX
N_CENTRES = int(os.environ.get("PP_NCENTRES", 400_000))
W_MAX = 6
QDIR = Path("/pscratch/sd/c/cjacobus/Quijote/Training/fiducial_numpy/0")


def main():
    t0 = time.time()
    r_ext, dF_ext, r_cut, cal = PPM.load_table(REPO / "results" / f"pp_pairforce_dx{DX:.4f}.json", EPS, r_cut=RCUT)
    q1 = onp.arange(RES, dtype=onp.float64) * DX
    if FIELD == "truth":
        disp = onp.load(QDIR / "disp_z0.0.npy")                              # (RES, RES, RES, 3) lattice-indexed
        x = onp.mod(disp.astype(onp.float64) + onp.stack(onp.meshgrid(q1, q1, q1, indexing="ij"), -1), BOX).astype(onp.float32)
        pi = None
        label = "quijote_truth"
    else:
        st = onp.load(FIELD, mmap_mode="r")
        x = onp.ascontiguousarray(st[..., :3]); pi = onp.ascontiguousarray(st[..., 3:])
        label = Path(FIELD).stem
    print(f"[census {label}] positions ready {time.time() - t0:.0f} s; eps {EPS}, r_cut {r_cut:.3f} Mpc/h ({r_cut / DX:.2f} dx)", flush=True)

    # ---- GPU: CIC density at the particles, s3 on the lattice
    import jax, jax.numpy as jnp
    from hyppm.paint_gather import scatter_multi_scan, gather_multi
    xg = jnp.asarray(x)
    xf = xg.reshape(-1, 3)
    cnt = scatter_multi_scan(xf, jnp.ones((xf.shape[0], 1), jnp.float32), RES, BOX, 2 ** 21, 2)[0].reshape((RES,) * 3)
    dens = onp.asarray(gather_multi(cnt[None], xf, RES, BOX, 2 ** 21, 2)[:, 0]).reshape(RES, RES, RES) - 1.0   # delta at the particle
    qg = jnp.stack(jnp.meshgrid(jnp.asarray(q1, jnp.float32), jnp.asarray(q1, jnp.float32), jnp.asarray(q1, jnp.float32), indexing="ij"), -1)
    psi = xg - qg
    psi = psi - BOX * jnp.round(psi / BOX)                                   # periodic box: minimum image on psi
    s3 = onp.asarray(PPM.s3_gate(qg + psi, qg, DX))
    del cnt, xg, xf, qg, psi
    frac = lambda m: float(onp.mean(m))
    print(f"[census] delta at particles: mean {dens.mean():+.3f}, frac(delta>10) {frac(dens > 10):.4f}, frac(delta>30) {frac(dens > 30):.4f}; "
          f"s3: frac(>0.5) {frac(s3 > 0.5):.4f}, frac(>0.1) {frac(s3 > 0.1):.4f}, mean {s3.mean():.4f}  ({time.time() - t0:.0f} s)", flush=True)

    # ---- CPU: the tree and the pair census on a random subsample of centres
    xf = x.reshape(-1, 3).astype(onp.float64)
    t1 = time.time()
    tree = cKDTree(xf, boxsize=BOX, leafsize=32, balanced_tree=False, compact_nodes=False)
    print(f"[census] cKDTree on {xf.shape[0]} particles: {time.time() - t1:.0f} s", flush=True)
    rng = onp.random.default_rng(1)
    cen = rng.choice(xf.shape[0], N_CENTRES, replace=False)
    t1 = time.time()
    nb = tree.query_ball_point(xf[cen], r_cut, workers=32, return_sorted=False)
    print(f"[census] ball queries: {time.time() - t1:.0f} s", flush=True)
    s3f, df = s3.reshape(-1), dens.reshape(-1)
    ci = onp.repeat(cen, [len(v) for v in nb])
    cj = onp.concatenate([onp.asarray(v, dtype=onp.int64) for v in nb])
    keep = ci != cj
    ci, cj = ci[keep], cj[keep]
    d = xf[cj] - xf[ci]
    d -= BOX * onp.round(d / BOX)
    r = onp.sqrt((d * d).sum(-1))
    wF = onp.abs(onp.interp(r, r_ext, dF_ext))
    n_pairs_per = len(ci) / N_CENTRES
    print(f"[census] neighbours within r_cut per particle: mean {n_pairs_per:.1f}; total pairs in the box ~ {n_pairs_per * RES ** 3 / 2:.3e}", flush=True)
    # Lagrangian separation (periodic index distance, Chebyshev)
    I = onp.stack(onp.unravel_index(ci, (RES,) * 3), -1); J = onp.stack(onp.unravel_index(cj, (RES,) * 3), -1)
    ds = onp.abs(I - J); ds = onp.minimum(ds, RES - ds); sinf = ds.max(-1)
    wsum = wF.sum()
    fcap = {int(w): float(wF[sinf <= w].sum() / wsum) for w in range(1, W_MAX + 1)}
    fcap_n = {int(w): float(onp.mean(sinf <= w)) for w in range(1, W_MAX + 1)}
    print("[census] f_captured(w), |Delta_F|-weighted: " + ", ".join(f"w={w}: {v:.3f}" for w, v in fcap.items()))
    print("[census] f_captured(w), by count:          " + ", ".join(f"w={w}: {v:.3f}" for w, v in fcap_n.items()))
    # by the centre's density / s3: where the pairs and the weighted force live
    out = dict(field=label, eps=EPS, r_cut=r_cut, n_centres=N_CENTRES, neighbours_per_particle=n_pairs_per,
               total_pairs_box=n_pairs_per * RES ** 3 / 2, f_captured_weighted=fcap, f_captured_count=fcap_n,
               frac_delta_gt_10=frac(dens > 10), frac_delta_gt_30=frac(dens > 30), frac_s3_gt_half=frac(s3 > 0.5), s3_mean=float(s3.mean()))
    dc, s3c = df[ci], s3f[ci]
    for name, v, cuts in (("delta", dc, (1, 3, 10, 30, 100)), ("s3", s3c, (0.01, 0.1, 0.3, 0.5, 0.9))):
        rows = []
        for t in cuts:
            m = v > t                                                        # centre above the cut
            mb = m & ((df[cj] if name == "delta" else s3f[cj]) > t)          # both partners above: what the symmetric window keeps
            rows.append(dict(cut=t, frac_sites=frac((df if name == "delta" else s3f) > t), frac_pairs=float(m.mean()),
                             frac_weighted=float(wF[m].sum() / wsum), frac_pairs_both=float(mb.mean()), frac_weighted_both=float(wF[mb].sum() / wsum)))
            print(f"[census] {name} > {t}: sites {rows[-1]['frac_sites']:.4f}, pairs(centre) {rows[-1]['frac_pairs']:.3f}, |dF|-weighted {rows[-1]['frac_weighted']:.3f}, "
                  f"pairs(both) {rows[-1]['frac_pairs_both']:.3f}, weighted(both) {rows[-1]['frac_weighted_both']:.3f}", flush=True)
        out[f"window_{name}"] = rows
    # neighbour-count distribution: who holds the pairs (the sum N_h^2 question)
    nn = onp.asarray([len(v) - 1 for v in nb])
    for pct in (50, 90, 99, 99.9):
        print(f"[census] neighbours per particle: p{pct} = {onp.percentile(nn, pct):.0f}", end=";")
    top = onp.sort(nn)[::-1]
    share = {f"top{p}pct_particles_share_of_pairs": float(top[: max(1, int(len(top) * p / 100))].sum() / top.sum()) for p in (1, 5, 10, 25)}
    print("\n[census] share of pairs held by the densest particles: " + ", ".join(f"{k} {v:.3f}" for k, v in share.items()))
    out.update(neighbour_percentiles={str(p): float(onp.percentile(nn, p)) for p in (50, 90, 99, 99.9)}, max_neighbours=int(nn.max()), **share)
    if pi is not None:
        out["pi_rms"] = float(onp.sqrt(onp.mean(pi ** 2)))
    (REPO / "results" / f"pp_census_{label}_eps{EPS}.json").write_text(json.dumps(out, indent=1))
    print(f"[census] wrote results/pp_census_{label}_eps{EPS}.json  ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
