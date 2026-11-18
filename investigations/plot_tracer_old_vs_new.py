"""REALISTIC_HALO_MODEL.md -- the old collapse ladder vs the new tracer on the SAME lightcone truth ICs (CPU).

Inputs: two `truth_fields_r0.npz` written by `lightcone_map_sharded.py` with LA_DIAG=truth (same geometry, same
block-keyed truth noise -> identical ICs and dynamics), one per tracer configuration. Figures (flat results/):
  * real space: mid-plane slabs through the observer (radial LOS) at native resolution and 8 Mpc/h, old | new |
    new - old, in units of each field's own mean (1 + delta_g), the observed sphere outlined;
  * Fourier space (observed sphere, apodised): P_0 of each, P_new/P_old, the cross-correlation r(k) between them,
    and the radial-LOS quadrupole P_2/P_0 (Yamamoto) of each.

    python plot_tracer_old_vs_new.py OLD_TAG NEW_TAG [LABEL]
"""
import json
import sys
from pathlib import Path

import numpy as onp
import scipy.fft as sf

RUNS = Path("/pscratch/sd/c/cjacobus/hyppm_runs")
RES = Path(__file__).resolve().parents[1] / "results"
DX = 1000.0 / 512
WK = 32
NE = onp.array([0.0126, 0.025, 0.04, 0.06, 0.09, 0.13, 0.18, 0.25, 0.35, 0.5, 0.7, 1.0, 1.4])
rf = lambda a: sf.rfftn(a, workers=WK)
irf = lambda a, s: sf.irfftn(a, s=s, workers=WK)


def load(tag):
    z = onp.load(RUNS / f"lightcone_map_sharded_{tag}" / "truth_fields_r0.npz")
    return {k: z[k] for k in z.files}


def smooth(f, R):
    k2 = sum(onp.meshgrid(*[(2 * onp.pi * (onp.fft.rfftfreq(n, DX) if i == 2 else onp.fft.fftfreq(n, DX))) ** 2
                            for i, n in enumerate(f.shape)], indexing="ij", sparse=True))
    return irf(rf(f) * onp.exp(-0.5 * k2 * R ** 2), f.shape)


def main(old_tag, new_tag, label="new tracer"):
    o, n = load(old_tag), load(new_tag)
    assert onp.allclose(o["dL"], n["dL"]), "different truth ICs: the comparison needs the same block-keyed noise"
    shape = tuple(int(v) for v in o["shape"])
    obs = o["obs"].astype(float)
    xs = [(onp.arange(s) + 0.5) * DX - c for s, c in zip(shape, obs)]
    r = onp.sqrt(xs[0][:, None, None] ** 2 + xs[1][None, :, None] ** 2 + xs[2][None, None, :] ** 2)
    R_obs = 0.5 * shape[0] * DX
    mask = r <= R_obs
    W = onp.where(r < 0.9 * R_obs, 1.0, onp.where(r < R_obs, onp.cos(0.5 * onp.pi * (r - 0.9 * R_obs) / (0.1 * R_obs)) ** 2, 0.0))
    go = o["g"].astype(onp.float64)
    gn = n["g"].astype(onp.float64)
    go, gn = go / go[mask].mean(), gn / gn[mask].mean()               # 1 + delta_g, each in its own mean
    out = dict(old=old_tag, new=new_tag)
    # ---- Fourier space
    kx = 2 * onp.pi * onp.fft.fftfreq(shape[0], DX)
    ky = 2 * onp.pi * onp.fft.fftfreq(shape[1], DX)
    kz = 2 * onp.pi * onp.fft.rfftfreq(shape[2], DX)
    K = onp.sqrt(kx[:, None, None] ** 2 + ky[None, :, None] ** 2 + kz[None, None, :] ** 2)
    wH = onp.full(len(kz), 2.0); wH[0] = 1.0; wH[-1] = 1.0
    wf = onp.broadcast_to(wH[None, None, :], K.shape)
    ib = onp.digitize(K, NE) - 1
    nb = len(NE) - 1
    ok = (ib >= 0) & (ib < nb)
    bc = lambda v: onp.bincount(ib[ok], (wf * v)[ok], nb)
    kk = onp.maximum(K, 1e-12)
    kh = [kx[:, None, None] / kk, ky[None, :, None] / kk, kz[None, None, :] / kk]
    rr = onp.maximum(r, 1e-3)
    xh = [xs[0][:, None, None] / rr, xs[1][None, :, None] / rr, xs[2][None, None, :] / rr]

    def mp(f):
        F = W * (f - 1.0)
        A0 = rf(F)
        A2 = onp.zeros_like(A0)
        for i in range(3):
            for j in range(i, 3):
                A2 += (1.0 if i == j else 2.0) * kh[i] * kh[j] * rf(xh[i] * xh[j] * F)
        return A0, A2
    A0o, A2o = mp(go)
    A0n, A2n = mp(gn)
    nm = bc(onp.ones(K.shape))
    P0o, P0n = bc(abs(A0o) ** 2) / nm, bc(abs(A0n) ** 2) / nm
    X = bc((A0o * A0n.conj()).real) / nm
    Q = lambda A0, A2: 2.5 * bc(((3 * A2 - A0) * A0.conj()).real) / nm / (bc(abs(A0) ** 2) / nm)
    out.update(k_edges=NE.tolist(), P0_old=P0o.tolist(), P0_new=P0n.tolist(), ratio=(P0n / P0o).tolist(),
               r=(X / onp.sqrt(P0o * P0n)).tolist(), Q_old=Q(A0o, A2o).tolist(), Q_new=Q(A0n, A2n).tolist())
    print("k      " + " ".join(f"{v:6.3f}" for v in onp.sqrt(NE[:-1] * NE[1:])))
    for key in ("ratio", "r", "Q_old", "Q_new"):
        print(f"{key:6s} " + " ".join(f"{v:+6.3f}" for v in out[key]))
    # ---- real-space statistics in the sphere
    for nm_, g in (("old", go), ("new", gn)):
        v = g[mask] - 1.0
        out[f"stats_{nm_}"] = dict(sigma=float(v.std()), skew=float(((v - v.mean()) ** 3).mean() / v.std() ** 3),
                                   max=float(v.max()), frac_gt10=float((v > 10).mean()))
        print(f"real-space {nm_}: " + json.dumps(out[f'stats_{nm_}']))
    (RES / f"tracer_old_vs_new_{new_tag}.json").write_text(json.dumps(out, indent=1))
    plot(go, gn, mask, out, shape, label, new_tag)


def plot(go, gn, mask, out, shape, label, tag):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    try:
        import cmocean
        cmap_d = cmocean.cm.balance
    except Exception:
        cmap_d = "RdBu_r"
    iz = shape[2] // 2
    ext = [0, shape[0] * DX, 0, shape[1] * DX]
    fig, ax = plt.subplots(3, 3, figsize=(17, 16))
    m2 = mask[:, :, iz]
    go_sl, gn_sl = go[:, :, iz - 2:iz + 3].mean(-1), gn[:, :, iz - 2:iz + 3].mean(-1)
    # zoom: 200 Mpc/h around the richest structure of the old field, at least 150 Mpc/h from the observer
    xs0 = (onp.arange(shape[0]) + 0.5) * DX - 0.5 * shape[0] * DX
    rr2 = onp.sqrt(xs0[:, None] ** 2 + xs0[None, :] ** 2)
    sc = onp.where(m2 & (rr2 > 150) & (rr2 < 0.8 * 0.5 * shape[0] * DX), smooth(go, 4.0)[:, :, iz], -1e9)
    cx, cy = onp.unravel_index(onp.argmax(sc), sc.shape)
    nz = int(200 / DX)
    x0, y0 = (int(onp.clip(c - nz // 2, 0, n - nz)) for c, n in ((cx, shape[0]), (cy, shape[1])))
    rows = [(0.0, onp.s_[:, :], ext, "native 1.95 Mpc/h"), (8.0, onp.s_[:, :], ext, "8 Mpc/h"),
            (0.0, onp.s_[x0:x0 + nz, y0:y0 + nz], [x0 * DX, (x0 + nz) * DX, y0 * DX, (y0 + nz) * DX], "native, 200 Mpc/h zoom")]
    for row, (R, sl, ex, lab) in enumerate(rows):
        o = (smooth(go, R)[:, :, iz - 2:iz + 3].mean(-1) if R else go_sl)[sl]
        nw = (smooth(gn, R)[:, :, iz - 2:iz + 3].mean(-1) if R else gn_sl)[sl]
        mm = m2[sl]
        vmax = float(onp.percentile(onp.abs(onp.concatenate([o[mm], nw[mm]]) - 1), 99.5))
        dmax = float(onp.percentile(onp.abs((nw - o)[mm]), 99.5)) or 1e-6
        for j, (f, ttl, vm) in enumerate(((o - 1, "old collapse ladder", vmax), (nw - 1, label, vmax),
                                          (nw - o, f"{label} - old  (own colour scale)", dmax))):
            im = ax[row, j].imshow(onp.where(mm, f, onp.nan).T, origin="lower", extent=ex, cmap=cmap_d,
                                   vmin=-vm, vmax=vm, interpolation="nearest")
            ax[row, j].set_title(f"{ttl}  ({lab})", fontsize=10)
            ax[row, j].set_xlabel(r"$x\ [h^{-1}{\rm Mpc}]$")
            plt.colorbar(im, ax=ax[row, j], fraction=0.046, label=r"$\delta_g$" if j < 2 else r"$\Delta\delta_g$")
        ax[row, 0].set_ylabel(r"$y\ [h^{-1}{\rm Mpc}]$  (LOS radial from the centre)")
    for j in range(3):
        from matplotlib.patches import Rectangle
        ax[0, j].add_patch(Rectangle((x0 * DX, y0 * DX), nz * DX, nz * DX, fill=False, ec="k", lw=1.2))
    fig.suptitle("lightcone truth galaxies, same ICs: mid-plane slab (10 Mpc/h thick) through the observer")
    fig.tight_layout()
    fig.savefig(RES / f"tracer_old_vs_new_slabs_{tag}.png", dpi=100)
    C1, C2 = "#2a78d6", "#eb6834"
    ed = onp.array(out["k_edges"]); kc = onp.sqrt(ed[:-1] * ed[1:])
    fig, ax = plt.subplots(1, 3, figsize=(17, 4.6))
    ax[0].loglog(kc, out["P0_old"], "-o", color=C1, lw=2, ms=4, label="old collapse ladder")
    ax[0].loglog(kc, out["P0_new"], "-o", color=C2, lw=2, ms=4, label=label)
    ax[0].set(xlabel="k [h/Mpc]", ylabel=r"$P_0$ (window-convolved, arb.)", title="monopole, observed sphere")
    ax[0].legend(frameon=False)
    ax[1].semilogx(kc, out["ratio"], "-o", color=C2, lw=2, ms=4, label=r"$P_{\rm new}/P_{\rm old}$")
    ax[1].semilogx(kc, out["r"], "-s", color=C1, lw=2, ms=4, label=r"cross-correlation $r(k)$")
    ax[1].axhline(1, color="0.6", lw=1)
    ax[1].set(xlabel="k [h/Mpc]", title="new vs old on the same ICs")
    ax[1].legend(frameon=False)
    ax[2].semilogx(kc, out["Q_old"], "-o", color=C1, lw=2, ms=4, label="old collapse ladder")
    ax[2].semilogx(kc, out["Q_new"], "-o", color=C2, lw=2, ms=4, label=label)
    ax[2].axhline(0, color="0.6", lw=1)
    ax[2].set(xlabel="k [h/Mpc]", ylabel=r"$P_2/P_0$", title="redshift-space quadrupole, radial LOS")
    ax[2].legend(frameon=False)
    for a in ax:
        a.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(RES / f"tracer_old_vs_new_fourier_{tag}.png", dpi=130)
    print(f"-> {RES / f'tracer_old_vs_new_slabs_{tag}.png'}, {RES / f'tracer_old_vs_new_fourier_{tag}.png'}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], *(sys.argv[3:4] or []))
