"""The P3M option (1x mesh + all-pairs P3M, hyppm/gravity/p3m.py) against the comparable 2x force mesh, on the Quijote fid512 matched-phase
box at z = 0 (2026-11-21, user: "Show me impact of the best version vs comparable 2x mesh on HMF T(k) and r(k)"; P3M_HALO_CORRECTION_DESIGN.md
sec 14). Three panels: the differential FoF mass function over Quijote's (b = 0.2, >= 15 particles; results/pp_hmf_fid512.json), the
transfer T(k) = sqrt(P_model / P_Quijote) and 1 - r(k), from each run's own density (delta_model_*_512.npy, the harness's analysis mesh)
against Quijote's delta_true_512 -- aggregated per k-bin (cross-power over sqrt of the powers).
    python plot_p3m_vs_2x.py   -> figures/p3m_vs_2x_mesh.{pdf,png}, results/p3m_vs_2x_mesh.json
"""
import json
from pathlib import Path

import numpy as onp

REPO = Path(__file__).resolve().parents[1]
D = Path("/pscratch/sd/c/cjacobus/hyppm_runs/quijote_hr_matched/fid512")
T_ = json.load(open(REPO / "results" / "run_times_p3m.json")) if (REPO / "results" / "run_times_p3m.json").exists() else {}
# label, delta file tag, hmf tag, colour, line style
RUNS = [("1x / 8 (production)", "b16_g16_np8_a0.1_convf_lp2_dpm", "ppfast_1x_prod", "0.6", "-"),
        ("2x / 16, a = 0.1 (production 2x)", "b16_g16_mf2_np16_a0.1_convf_lp2_dpm", "ppfast_2x_prod", "#5b8bd9", "-"),
        ("2x / 16, a = 0.05", "b16_g16_mf2_np16_a0.05_convf_lp2_dpm", "ppfast_2x_np16_a0.05", "#5b8bd9", (0, (4, 2))),
        ("2x / 24, a = 0.05", "b16_g16_mf2_np24_a0.05_convf_lp2_dpm", "ppfast_2x_np24_a0.05", "#5b8bd9", (0, (1.5, 1.5))),
        ("1x / 16 + P3M, a = 0.05", "b16_g16_np16_a0.05_convf_lp2_dpm_pplist_p3m_ppnonew3e0.2m1k0r2.0", "ppfast_p3m_np16_a0.05", "#c8102e", "-"),
        ("1x / 16 + P3M (eps 0.25 dx), a = 0.05", "b16_g16_np16_a0.05_convf_lp2_dpm_pplist_p3m_ppnonew3e0.48828125m1k0r2.0", "ppfast_p3m_np16_a0.05_e025", "#e07a1f", (0, (1.5, 1.5))),
        ("1x / 24 + P3M, a = 0.05", "b16_g16_np24_a0.05_convf_lp2_dpm_pplist_p3m_ppnonew3e0.2m1k0r2.0", "ppfast_p3m_np24_a0.05", "#c8102e", (0, (4, 2)))]
EDGES = onp.geomspace(0.02, 1.6, 26)


def spectra(a, b):
    n = a.shape[0]
    A, B = onp.fft.rfftn(a.astype(onp.float64)), onp.fft.rfftn(b.astype(onp.float64))
    k1 = 2 * onp.pi * onp.fft.fftfreq(n, 1000.0 / n); kz = 2 * onp.pi * onp.fft.rfftfreq(n, 1000.0 / n)
    K = onp.sqrt(k1[:, None, None] ** 2 + k1[None, :, None] ** 2 + kz[None, None, :] ** 2).ravel()
    w = onp.full((n, n, n // 2 + 1), 2.0); w[..., 0] = 1.0; w[..., -1] = 1.0
    w = w.ravel()
    idx = onp.digitize(K, EDGES) - 1
    ok = (idx >= 0) & (idx < len(EDGES) - 1)
    pab = onp.bincount(idx[ok], weights=(w * (A.ravel() * onp.conj(B.ravel())).real)[ok], minlength=len(EDGES) - 1)
    paa = onp.bincount(idx[ok], weights=(w * onp.abs(A.ravel()) ** 2)[ok], minlength=len(EDGES) - 1)
    pbb = onp.bincount(idx[ok], weights=(w * onp.abs(B.ravel()) ** 2)[ok], minlength=len(EDGES) - 1)
    return onp.sqrt(paa / pbb), pab / onp.sqrt(paa * pbb)


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from hyppm.plotting.style import prd_rc
    plt.rcParams.update(prd_rc())
    plt.rcParams.update({"axes.labelsize": 12, "axes.titlesize": 11, "legend.fontsize": 8.3, "xtick.direction": "in", "ytick.direction": "in",
                         "xtick.top": True, "ytick.right": True})
    H = json.load(open(REPO / "results" / "pp_hmf_fid512.json"))
    me = onp.asarray(H["meta"]["m_edges"]); mc = onp.sqrt(me[1:] * me[:-1])
    td = onp.asarray(H["truth"]["diff"], float)
    truth = onp.load(D / "delta_true_512.npy")
    kc = onp.sqrt(EDGES[1:] * EDGES[:-1])
    fig, ax = plt.subplots(1, 3, figsize=(15.0, 4.2), dpi=250, gridspec_kw=dict(wspace=0.3))
    out = dict(k=kc.tolist(), m=mc.tolist(), runs={})
    for lab, dtag, htag, col, ls in RUNS:
        f = D / f"delta_model_{dtag}_512.npy"
        if not f.exists() or htag not in H["models"]:
            print("missing", lab, f.exists(), htag in H["models"]); continue
        Tk, rk = spectra(onp.load(f), truth)
        md = onp.asarray(H["models"][htag]["diff"], float)
        ok = td > 30
        hr = onp.where(ok, md / onp.maximum(td, 1), onp.nan)
        ax[0].semilogx(mc[ok], hr[ok], color=col, ls=ls, lw=1.6, label=lab)
        ax[1].semilogx(kc, Tk, color=col, ls=ls, lw=1.6)
        ax[2].loglog(kc, 1 - rk, color=col, ls=ls, lw=1.6)
        out["runs"][lab] = dict(T=Tk.tolist(), one_minus_r=(1 - rk).tolist(), hmf_ratio=onp.nan_to_num(hr, nan=-1).tolist(), t_chunk=T_.get(lab))
    ax[0].axhline(1, color="k", alpha=0.35, lw=0.8); ax[1].axhline(1, color="k", alpha=0.35, lw=0.8)
    ax[0].set_xlabel(r"$M\ [h^{-1}M_\odot]$"); ax[0].set_ylabel(r"$n_{\rm model}/n_{\rm Quijote}$ (differential)"); ax[0].set_ylim(0.3, 1.25)
    ax[0].set_title("FoF mass function", loc="left")
    ax[1].set_xlabel(r"$k\ [h\,{\rm Mpc}^{-1}]$"); ax[1].set_ylabel(r"$T(k)=\sqrt{P/P_{\rm Quijote}}$"); ax[1].set_ylim(0.8, 1.02)
    ax[1].set_title("Transfer", loc="left")
    ax[2].set_xlabel(r"$k\ [h\,{\rm Mpc}^{-1}]$"); ax[2].set_ylabel(r"$1-r(k)$"); ax[2].set_title("Phases", loc="left")
    for a in ax:
        a.tick_params(which="both", direction="in", top=True, right=True)
    ax[0].legend(loc="lower right", frameon=False)
    for ext in ("pdf", "png"):
        plt.savefig(REPO / "figures" / f"p3m_vs_2x_mesh.{ext}", bbox_inches="tight", pad_inches=0.03)
    (REPO / "results" / "p3m_vs_2x_mesh.json").write_text(json.dumps(out, indent=1))
    print("saved figures/p3m_vs_2x_mesh.png")


if __name__ == "__main__":
    main()
