"""REALISTIC_HALO_MODEL.md S1 -- tracer diagnostics at a lightcone MAP endpoint (CPU only).

Reads `diag_r0.npz` written by `lightcone_map_sharded.py` with LA_DIAG=1 (the fitted galaxy field g_fit, the data d,
the model's own noiseless prior-draw galaxy field g_mock, the noise weights winv = 1/sigma on the footprint) and
measures, all in model units:

1. RESIDUAL chi^2/dof BY k BAND. h = winv (g_fit - d) on the footprint; for a correct model and noise, E|h_k|^2 = N_obs
   per mode before any fitting, and LOWER by the fitted fraction after. Values well below 1 at high k = the fit chases
   noise; well above 1 = the model cannot reach the data (or the noise model is wrong). Also reported: the UNFITTED
   prior draw against the data (no expectation of 1 -- independent fields -- but its high-k end tests the noise model)
   and a pure-noise null (must be 1: checks the estimator).
2. CLUSTERING AMPLITUDE IN RADIAL SHELLS (DESI_BGS_REAL_DATA_TEST option D's decider). Normalised-convolution smoothing
   inside each shell of the footprint, noise variance subtracted with a noise realisation through the same filter:
   b_data / b_model = sqrt(var_s(data) - var_s(noise)) / sqrt(var_s(mock) - var_s(noise)), the mock = g_mock + noise.
   Also the mean abundance per shell, fit vs data.
3. 3D REDSHIFT-SPACE QUADRUPOLE (option C's decider). Yamamoto with the local LOS from the observer:
   A_0 = F[W f], A_2 = sum_ij khat_i khat_j F[xhat_i xhat_j W f], P_2 = 5/2 <Re (3 A_2 - A_0) A_0*>; noise P_0, P_2 from a
   noise realisation subtracted. Reported as P_2/P_0 of the signal for data, the noisy mock, and the fit (noiseless,
   against the noiseless mock).

    python lc_tracer_diagnostics.py TAG          -> results/lc_tracer_diag_TAG.json, .png
"""
import json
import os
import sys
from pathlib import Path

import numpy as onp
import scipy.fft as sf

RUNS = Path("/pscratch/sd/c/cjacobus/hyppm_runs")
RES = Path(__file__).resolve().parents[1] / "results"
DX = 1000.0 / 512
WK = int(os.environ.get("DIAG_WORKERS", 32))
NE = onp.array([0.0251, 0.0578, 0.0933, 0.1327, 0.18, 0.25, 0.3049, 0.40, 0.50, 0.60, 0.7014, 1.0, 1.4])
rf = lambda a: sf.rfftn(a, workers=WK)
irf = lambda a, shp: sf.irfftn(a, s=shp, workers=WK)


def gaussian_filter(f, sig_cells, mode="wrap"):
    """periodic Gaussian smoothing by FFT (multithreaded; ndimage's single-threaded filter took ~20 min here)."""
    shp = f.shape
    k2 = sum(onp.meshgrid(*[(2 * onp.pi * (onp.fft.rfftfreq(n) if i == 2 else onp.fft.fftfreq(n))) ** 2
                            for i, n in enumerate(shp)], indexing="ij", sparse=True))
    return irf(rf(f.astype(onp.float32)) * onp.exp(-0.5 * k2 * sig_cells ** 2).astype(onp.float32), shp).astype(onp.float32)


def kgrid(shape):
    kx = 2 * onp.pi * onp.fft.fftfreq(shape[0], DX).astype(onp.float32)
    ky = 2 * onp.pi * onp.fft.fftfreq(shape[1], DX).astype(onp.float32)
    kz = 2 * onp.pi * onp.fft.rfftfreq(shape[2], DX).astype(onp.float32)
    wH = onp.full(len(kz), 2.0, onp.float32)
    wH[0] = 1.0
    if shape[2] % 2 == 0:
        wH[-1] = 1.0
    return kx, ky, kz, wH


def shell_sums(vals, kbin, wfull, n):
    return onp.bincount(kbin.ravel(), (wfull * vals).ravel(), n + 1)[:n]


def main(tag):
    rdir = RUNS / f"lightcone_map_sharded_{tag}"
    z = onp.load(rdir / "diag_r0.npz")
    g_fit, d, g_mock, winv = (z[k].astype(onp.float32) for k in ("g_fit", "d", "g_mock", "winv"))
    shape, obs, it = tuple(int(v) for v in z["shape"]), z["obs"].astype(onp.float64), int(z["it"])
    assert g_fit.shape == shape, "single-rank diag file expected"
    mask = winv > 0
    sig = onp.where(mask, 1.0 / onp.where(mask, winv, 1.0), 0.0).astype(onp.float32)
    nbar = onp.load(os.environ.get("LH_NBAR_MAP", "/pscratch/sd/c/cjacobus/desi_bgs_slab2x2x025_nbar.npy"),
                    mmap_mode="r").astype(onp.float32)
    gbar = onp.where(mask, nbar * DX ** 3 * sig ** 2, 0.0).astype(onp.float32)      # the driver's gbar_x
    rng = onp.random.default_rng(2026)
    noise2 = (rng.standard_normal(shape, dtype=onp.float32) * sig).astype(onp.float32)   # the model's (white) noise
    # the DATA's noise: Poisson points CIC-deposited without deconvolution or interlacing (make_desi_bgs_data.py), so
    # its power carries the aliased CIC factor C(k) = prod_i (1 - 2/3 sin^2(k_i dx / 2)); white noise filtered by sqrt(C)
    kx_, ky_, kz_, _ = kgrid(shape)
    s2 = lambda k: onp.sin(0.5 * k * DX) ** 2
    Ccic = ((1 - 2 / 3 * s2(kx_))[:, None, None] * (1 - 2 / 3 * s2(ky_))[None, :, None] * (1 - 2 / 3 * s2(kz_))[None, None, :]).astype(onp.float32)
    noise = onp.where(mask, irf(rf(rng.standard_normal(shape, dtype=onp.float32)) * onp.sqrt(Ccic), shape) * sig, 0.0).astype(onp.float32)
    N_obs = float(mask.sum())
    out = dict(tag=tag, iteration=it, N_obs=N_obs, shells_k=NE.tolist())
    print(f"[diag] {tag} it {it}: footprint {N_obs:.3e} cells; data mean / gbar {d[mask].sum() / gbar[mask].sum():.4f}; "
          f"fit {g_fit[mask].sum() / gbar[mask].sum():.4f}; prior-draw model {g_mock[mask].sum() / gbar[mask].sum():.4f}")
    out["mean_over_gbar"] = dict(data=float(d[mask].sum() / gbar[mask].sum()), fit=float(g_fit[mask].sum() / gbar[mask].sum()),
                                 mock=float(g_mock[mask].sum() / gbar[mask].sum()))

    kx, ky, kz, wH = kgrid(shape)
    K = onp.sqrt(kx[:, None, None] ** 2 + ky[None, :, None] ** 2 + kz[None, None, :] ** 2)
    nsh = len(NE) - 1
    kbin = onp.digitize(K, NE) - 1
    kbin = onp.where((kbin < 0) | (kbin >= nsh), nsh, kbin).astype(onp.int16)
    wfull = onp.broadcast_to(wH[None, None, :], K.shape)
    nmodes = shell_sums(onp.ones(K.shape, onp.float32), kbin, wfull, nsh)

    # ---- 1. residual chi^2 / dof by band
    def chi2(field):
        h = rf(onp.where(mask, winv * field, 0.0).astype(onp.float32))
        return shell_sums(onp.abs(h) ** 2, kbin, wfull, nsh) / nmodes / N_obs
    c_fit, c_draw, c_null = chi2(g_fit - d), chi2(g_mock - d), chi2(noise2)
    # the data's own noise in this metric is C(k) per mode, not 1: the reference a perfect fit leaves behind
    c_cic = chi2(noise)
    print("[chi2/dof] data-noise reference (CIC-aliased): " + " ".join(f"{v:.3f}" for v in c_cic))
    # the deterministic part of the data the fit should reach: the model's own mock fitted would leave the noise
    out["chi2_per_dof"] = dict(fit_minus_data=c_fit.tolist(), priordraw_minus_data=c_draw.tolist(), noise_null=c_null.tolist(),
                               data_noise_reference=c_cic.tolist(), fit_minus_data_over_ref=(c_fit / c_cic).tolist())
    print("[chi2/dof] shells " + " ".join(f"{v:.3f}" for v in NE[1:]))
    for lab, c in (("fit - data", c_fit), ("fit-data / ref", c_fit / c_cic), ("prior draw - data", c_draw), ("noise null", c_null)):
        print(f"  {lab:18s} " + " ".join(f"{v:6.3f}" for v in c))

    # ---- 2. radial shells: clustering amplitude and abundance
    xs = (onp.arange(shape[0]) + 0.5) * DX - obs[0]
    ys = (onp.arange(shape[1]) + 0.5) * DX - obs[1]
    zs = (onp.arange(shape[2]) + 0.5) * DX - obs[2]
    r = onp.sqrt(xs[:, None, None] ** 2 + ys[None, :, None] ** 2 + zs[None, None, :] ** 2).astype(onp.float32)
    rmin, rmax = float(r[mask].min()), float(r[mask].max())
    redges = onp.linspace(rmin, rmax + 1e-3, 6)
    rad = []
    for Rs in (20.0, 40.0):
        for lo, hi in zip(redges[:-1], redges[1:]):
            m_s = (mask & (r >= lo) & (r < hi)).astype(onp.float32)
            sw = gaussian_filter(m_s, Rs / DX, mode="wrap")
            inn = (m_s > 0) & (sw > 0.6)
            if inn.sum() < 1000:
                continue
            def smv(f):
                v = gaussian_filter(m_s * f, Rs / DX, mode="wrap")[inn] / sw[inn]
                return float(onp.var(v))
            gb = onp.where(mask, gbar, 1.0)
            v_d = smv(d / gb - 1.0)
            v_m = smv((g_mock + noise2) / gb - 1.0)
            v_f = smv(g_fit / gb - 1.0)
            v_n = smv(noise / gb)
            v_n2 = smv(noise2 / gb)
            row = dict(R_smooth=Rs, r_lo=float(lo), r_hi=float(hi), n_cells=int(inn.sum()),
                       b_data_over_b_model=float(onp.sqrt(max(v_d - v_n, 1e-12) / max(v_m - v_n2, 1e-12))),
                       b_fit_over_b_model=float(onp.sqrt(max(v_f, 1e-12) / max(v_m - v_n2, 1e-12))),
                       noise_frac_data=float(v_n / v_d),
                       mean_fit_over_data=float(g_fit[m_s > 0].sum() / d[m_s > 0].sum()),
                       mean_data_over_gbar=float(d[m_s > 0].sum() / gbar[m_s > 0].sum()))
            rad.append(row)
            print(f"[shell R_s={Rs:.0f}] r {lo:6.0f}-{hi:6.0f}: b_data/b_model {row['b_data_over_b_model']:.3f}  "
                  f"b_fit/b_model {row['b_fit_over_b_model']:.3f}  (noise {row['noise_frac_data']:.2f} of data var)  "
                  f"mean fit/data {row['mean_fit_over_data']:.3f}  data/gbar {row['mean_data_over_gbar']:.3f}")
    out["radial_shells"] = rad

    # ---- 3. Yamamoto quadrupole, local LOS
    sw = gaussian_filter(mask.astype(onp.float32), 25.0 / DX, mode="wrap")
    Wd = (onp.clip(sw, 0, 1) * mask).astype(onp.float32)
    rr = onp.maximum(r, 1e-3)
    xh = [(xs[:, None, None] / rr), (ys[None, :, None] / rr), (zs[None, None, :] / rr)]
    kk = onp.maximum(K, 1e-12)
    kh = [kx[:, None, None] / kk, ky[None, :, None] / kk, kz[None, None, :] / kk]

    def multipoles(f):
        F = (Wd * f).astype(onp.float32)
        A0 = rf(F)
        A2 = onp.zeros_like(A0)
        for i in range(3):
            for j in range(i, 3):
                fac = 1.0 if i == j else 2.0
                A2 += fac * (kh[i] * kh[j]) * rf((xh[i] * xh[j] * F).astype(onp.float32))
        P0 = shell_sums(onp.abs(A0) ** 2, kbin, wfull, nsh) / nmodes
        P2 = 2.5 * shell_sums(((3 * A2 - A0) * onp.conj(A0)).real, kbin, wfull, nsh) / nmodes
        return P0, P2
    mp = {}
    for lab, f in (("data", d - gbar), ("mock_noisy", g_mock + noise2 - gbar), ("noise", noise), ("noise2", noise2),
                   ("fit", g_fit - gbar), ("mock", g_mock - gbar)):
        mp[lab] = multipoles(f)
        print(f"  [multipoles] {lab} done")
    Q = {}
    for lab, nlab in (("data", "noise"), ("mock_noisy", "noise2"), ("fit", None), ("mock", None)):
        P0, P2 = mp[lab]
        if nlab:
            P0, P2 = P0 - mp[nlab][0], P2 - mp[nlab][1]
        Q[lab] = dict(P0=P0.tolist(), P2=P2.tolist(), Q=(P2 / onp.where(P0 > 0, P0, onp.nan)).tolist())
    out["quadrupole"] = Q
    out["noise_P"] = dict(P0=mp["noise"][0].tolist(), P2=mp["noise"][1].tolist())
    print("[P2/P0, signal] shells " + " ".join(f"{v:.3f}" for v in NE[1:]))
    for lab in Q:
        print(f"  {lab:11s} " + " ".join(f"{v:+6.3f}" for v in Q[lab]["Q"]))
    print("  P0 data/mock (signal) " + " ".join(f"{a / b:6.3f}" for a, b in zip(Q["data"]["P0"], Q["mock_noisy"]["P0"])))

    (RES / f"lc_tracer_diag_{tag}.json").write_text(json.dumps(out, indent=1))
    plot(out, tag)


def plot(out, tag):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    C1, C2, C3 = "#2a78d6", "#eb6834", "#1baf7a"
    kc = onp.sqrt(onp.array(out["shells_k"][:-1]) * onp.array(out["shells_k"][1:]))
    fig, ax = plt.subplots(1, 4, figsize=(19, 4.4))
    c = out["chi2_per_dof"]
    ax[0].semilogx(kc, c["fit_minus_data_over_ref"], "-o", color=C1, lw=2, ms=4, label="fit − data, ÷ data-noise level")
    ax[0].semilogx(kc, c["priordraw_minus_data"], "-o", color=C2, lw=2, ms=4, label="prior draw − data")
    ax[0].semilogx(kc, c["noise_null"], "-o", color=C3, lw=2, ms=4, label="noise null")
    ax[0].axhline(1.0, color="0.6", lw=1)
    ax[0].set_yscale("log")
    ax[0].set(xlabel="k [h/Mpc]", ylabel=r"$\chi^2$ / dof", title="whitened residual power by band")
    ax[0].legend(frameon=False)
    rows = [r_ for r_ in out["radial_shells"] if r_["R_smooth"] == 20.0]
    rc = [0.5 * (r_["r_lo"] + r_["r_hi"]) for r_ in rows]
    ax[1].plot(rc, [r_["b_data_over_b_model"] for r_ in rows], "-o", color=C1, lw=2, ms=5, label="data / model prior draw")
    ax[1].plot(rc, [r_["b_fit_over_b_model"] for r_ in rows], "-o", color=C2, lw=2, ms=5, label="fit / model prior draw")
    ax[1].plot(rc, [r_["mean_fit_over_data"] for r_ in rows], "--s", color=C3, lw=2, ms=5, label="mean abundance fit / data")
    ax[1].axhline(1.0, color="0.6", lw=1)
    ax[1].set(xlabel="distance r [Mpc/h]", ylabel="ratio", title="clustering amplitude in radial shells (20 Mpc/h)")
    ax[1].legend(frameon=False)
    Q = out["quadrupole"]
    kq = kc <= 0.45                                    # above, the data's signal power is ~0 (panel 4): ratio undefined
    ax[2].semilogx(kc[kq], onp.array(Q["data"]["Q"])[kq], "-o", color=C1, lw=2, ms=4, label="DESI data")
    ax[2].semilogx(kc[kq], onp.array(Q["mock_noisy"]["Q"])[kq], "-o", color=C2, lw=2, ms=4, label="model prior draw")
    ax[2].semilogx(kc[kq], onp.array(Q["fit"]["Q"])[kq], "-o", color=C3, lw=2, ms=4, label="MAP fit")
    rP = onp.array(Q["data"]["P0"]) / onp.array(Q["mock_noisy"]["P0"])
    ax[3].semilogx(kc, rP, "-o", color=C1, lw=2, ms=4, label="DESI data / model prior draw")
    ax[3].semilogx(kc, onp.array(Q["fit"]["P0"]) / onp.array(Q["mock"]["P0"]), "-o", color=C2, lw=2, ms=4, label="MAP fit / model prior draw")
    ax[3].axhline(1.0, color="0.6", lw=1)
    ax[3].axhline(0.0, color="0.6", lw=1)
    ax[3].set(xlabel="k [h/Mpc]", ylabel=r"$P_0$ ratio (noise subtracted)", title="monopole signal power vs the model")
    ax[3].legend(frameon=False)
    ax[2].axhline(0.0, color="0.6", lw=1)
    ax[2].set(xlabel="k [h/Mpc]", ylabel=r"$P_2 / P_0$ (noise subtracted)", title="redshift-space quadrupole, radial LOS")
    ax[2].legend(frameon=False)
    for a in ax:
        a.spines[["top", "right"]].set_visible(False)
    fig.suptitle(f"tracer diagnostics, {tag}, iteration {out['iteration']}")
    fig.tight_layout()
    fig.savefig(RES / f"lc_tracer_diag_{tag}.png", dpi=130)
    print(f"[diag] -> {RES / f'lc_tracer_diag_{tag}.png'}")


if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[2] == "plot":
        plot(json.loads((RES / f"lc_tracer_diag_{sys.argv[1]}.json").read_text()), sys.argv[1])
    else:
        main(sys.argv[1])
