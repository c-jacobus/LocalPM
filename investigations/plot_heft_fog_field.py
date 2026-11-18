"""SAMPLING_RESULTS 9.118 figure (user, 2026-11-13: "an image showing FoG methods impact at field level vs abacus"). Box ph3001 at its true phases and the
true cosmology, 512^3/Gpc, 12 steps, redshift space (LOS vertical): the Abacus HOD galaxies against HEFT with no LOS dispersion, the old Gaussian-mixture
FoG kernel (f_s 0.30, sigma 7 Mpc/h) and the potential-boosted width (D0 60, alpha 0.6), each with its own coefficients fitted to the data (k <= 0.4,
heft_res_convergence.py RC_SAVEFIELD). Row 1: a 10 Mpc/h slab through the richest structure, unblurred; row 2: an 80 Mpc/h zoom on it; row 3: model - data
through the real-space Gaussian the MAP's likelihood band uses (R = 3.75 Mpc/h), with its rms in the slab.
    python plot_heft_fog_field.py   -> figures/heft_fog_field.{png,pdf}"""
import sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hyppm.plotting import style as S          # noqa: E402
from hyppm.balance_cmaps import balance_blue   # noqa: E402
import cmocean                                  # noqa: E402
D = Path("/pscratch/sd/c/cjacobus/hyppm_runs/heft_resconv"); ROOT = Path(__file__).resolve().parents[1]; N, BOX = 256, 500.0; DX = BOX / N
F = {t: np.load(D / f"field_fogfield_{t}_ph3001.npz") for t in ("none", "mix", "pot")}
data = np.load("/pscratch/sd/c/cjacobus/hyppm_runs/abacus_heft_fixed_a1.0177/data_ph3001_sat_camb.npz")["data"].astype(float) - 1.0   # the RAW Abacus field (no Nyquist-plane processing)
COLS = [("Abacus HOD galaxies", data), ("HEFT, no LOS dispersion", F["none"]["model"]), ("HEFT + Gaussian-mixture FoG\n(old: $f_s$ 0.30, $\\sigma$ 7 Mpc/$h$)", F["mix"]["model"]),
        ("HEFT + potential-boosted width\n(default: $D_0$ 60, $\\alpha$ 0.6)", F["pot"]["model"])]
R_LIK = 3.75; SL = 5; ZOOM = 80.0
sm = gaussian_filter(data, 4.0 / DX, mode="wrap"); ix, iy, iz = np.unravel_index(np.argmax(sm), sm.shape)      # the richest structure (smoothed data peak)
roll = lambda a: np.roll(np.asarray(a, float), (N // 2 - ix, 0, N // 2 - iz), axis=(0, 1, 2))                  # periodic: centre it in (x, z)
data = roll(data); COLS = [(t, roll(m)) for t, m in COLS]; COLS[0] = (COLS[0][0], data); ix, iz = N // 2, N // 2
slab = lambda a: np.asarray(a)[:, iy - SL // 2: iy - SL // 2 + SL, :].mean(1)          # (x, z) plane through it, LOS = z
res_s = {k: slab(gaussian_filter(np.asarray(m, float) - data, R_LIK / DX, mode="wrap")) for k, (_, m) in zip(("data", "none", "mix", "pot"), COLS)}
cmap = balance_blue().to_mpl(); stretch = lambda a: np.arcsinh(a)
S.use_prd_style(0.8); fig, ax = plt.subplots(3, 4, figsize=(17, 13.2), gridspec_kw=dict(height_ratios=[1, 1, 1]))
lo, hi = np.arcsinh(-1.0), np.arcsinh(10.0); zx = int(round(ZOOM / DX)); x0 = int(np.clip(ix - zx // 2, 0, N - zx)); z0 = int(np.clip(iz - zx // 2, 0, N - zx))
rmax = np.percentile(np.abs(res_s["none"]), 99.5)
for j, (title, fld) in enumerate(COLS):
    sl = slab(fld)
    ax[0, j].imshow(stretch(sl).T, origin="lower", extent=[0, BOX, 0, BOX], cmap=cmap, vmin=lo, vmax=hi, interpolation="nearest")
    ax[0, j].add_patch(plt.Rectangle((x0 * DX, z0 * DX), zx * DX, zx * DX, fill=False, ec="w", lw=1.0)); ax[0, j].set_title(title, fontsize=10.5)
    ax[1, j].imshow(stretch(sl[x0:x0 + zx, z0:z0 + zx]).T, origin="lower", extent=[x0 * DX, (x0 + zx) * DX, z0 * DX, (z0 + zx) * DX], cmap=cmap, vmin=lo, vmax=hi, interpolation="nearest")
    if j == 0:
        ax[2, j].axis("off"); ax[2, j].text(0.5, 0.5, "model $-$ data,\nthrough the likelihood's\nreal-space Gaussian\n($R$ = 3.75 Mpc/$h$)\n\nrms in the slab:\n" +
                                             "\n".join(f"{lab}: {np.std(res_s[k]):.3f}" for k, lab in (("none", "no dispersion"), ("mix", "mixture kernel"), ("pot", "potential width"))),
                                             ha="center", va="center", fontsize=11, transform=ax[2, j].transAxes)
    else:
        k_ = ("none", "mix", "pot")[j - 1]
        ax[2, j].imshow(res_s[k_].T, origin="lower", extent=[0, BOX, 0, BOX], cmap=cmocean.cm.balance, vmin=-rmax, vmax=rmax, interpolation="nearest")
        ax[2, j].set_title(f"residual, rms {np.std(res_s[k_]):.3f}", fontsize=10)
for a_ in ax.ravel():
    a_.set_xticks([]); a_.set_yticks([])
ax[0, 0].set_ylabel(r"$z_{\rm LOS}$  (500 Mpc/$h$ slab)"); ax[1, 0].set_ylabel(r"$z_{\rm LOS}$  (80 Mpc/$h$ zoom)")
sm_ = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(lo, hi)); cb = fig.colorbar(sm_, ax=ax[:2, :].ravel().tolist(), fraction=0.015, pad=0.01)
tv = [-1, 0, 1, 3, 10]; cb.set_ticks(np.arcsinh(tv)); cb.set_ticklabels([str(v) for v in tv]); cb.set_label(r"$\delta_g$ (unblurred, asinh stretch)")
sr = plt.cm.ScalarMappable(cmap=cmocean.cm.balance, norm=plt.Normalize(-rmax, rmax)); cb2 = fig.colorbar(sr, ax=ax[2, 1:].tolist(), fraction=0.015, pad=0.01); cb2.set_label(r"$\Delta\delta_g$ (Gaussian $R$ 3.75)")
fig.suptitle("Redshift-space galaxies at field level, Abacus box ph3001 at its own phases (LOS vertical), 512$^3$/Gpc forward, 12 steps; coefficients fitted to $k\\leq0.4$\n"
             "slab 10 Mpc/$h$ thick, periodic, centred on the richest structure", fontsize=11)
for e in ("png", "pdf"):
    fig.savefig(ROOT / "figures" / f"heft_fog_field.{e}", dpi=130, bbox_inches="tight")
print(f"slab through y = {iy * DX:.0f} Mpc/h; zoom centre (x, z) = ({ix * DX:.0f}, {iz * DX:.0f}); residual rms none / mix / pot " + " / ".join(f"{np.std(res_s[k]):.4f}" for k in ("none", "mix", "pot")))
print("-> figures/heft_fog_field.{png,pdf}")
