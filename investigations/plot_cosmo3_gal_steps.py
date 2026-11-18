"""SAMPLING_RESULTS 9.86: the impact of each step of the galaxy field pipeline on ONE box (DM_PH, default ph3001), fixed phases, 1x, k <= 0.3:
(1) FoG-mixture HEFT, plain likelihood (bias marginalised, per-shell noise); (2) potential-width HEFT, plain; (3) + debiased band terms;
(4) (3) + parameter-space calibration (delta, C_extra from leave-one-out Laplace of THAT likelihood on the train boxes, excluding the box);
(5) SIMPLIFIED = (2) + parameter-space calibration (from the plain likelihood's own leave-one-out Laplace); (6) P0+P2 reference.
    python plot_cosmo3_gal_steps.py [BOX]   -> figures/cosmo3_gal_steps_ph{BOX}.{png,pdf}, results/cosmo3_gal_steps_ph{BOX}.json"""
import glob, json, re, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE.parent))
src = open(HERE / "plot_cosmo3_gal_calibrated.py").read().split("for T, lab in")[0]; ns = {"__file__": str(HERE / "plot_cosmo3_gal_calibrated.py")}; exec(src, ns)
R, TR, X_of, corner = ns["R"], ns["TR"], ns["X_of"], ns["corner"]; rng = np.random.default_rng(13); ROOT = HERE.parent
B = sys.argv[1] if len(sys.argv) > 1 else "3001"


def calib(lap_tag, exclude):
    S, Hi = [], []
    for f in sorted(glob.glob(str(R / f"laplace_ph*_{lap_tag}.npz"))):
        b = re.search(r"laplace_ph(\d+)_", f).group(1); z = np.load(f); w = np.linalg.eigvalsh(z["H"])
        if b in exclude or not np.all(w > 0) or w.min() / w.max() < 1e-4 or not np.any(z["shift"] != 0):
            continue
        S.append(z["shift"]); Hi.append(np.linalg.inv(z["H"]))
    S = np.array(S); C1 = np.cov(S.T); w, V = np.linalg.eigh(C1 - np.mean(Hi, 0)); return S.mean(0), (V * np.maximum(w, 0)) @ V.T + C1 / len(S), len(S)


def chain(tag):
    th = np.load(R / f"chain_{tag}.npz")["th"]; return th[len(th) // 2:]


def calibrated(th, lap_tag):
    dl, Ce, n = calib(lap_tag, {"3001", B}); return np.repeat(th, 4, 0) - dl + rng.multivariate_normal(np.zeros(3), Ce + 1e-30 * np.eye(3), 4 * len(th)), n


plain_tag = f"heftthr_abacus_k0.3_heftthr30_plain_ph{B}"; band_tag = "heftthr_abacus_k0.3_heftthr30_field30" + ("" if B == "3001" else ("loo" if B == "3013" else f"loo_ph{B}"))
steps = {}
if B == "3001" and (R / "chain_heft_abacus_k0.3_heft_noband.npz").exists():
    steps["(1) FoG mixture, plain"] = chain("heft_abacus_k0.3_heft_noband")
steps["(2) potential width, plain"] = chain(plain_tag)
steps["(3) + debiased band terms"] = chain(band_tag)
t4, n4 = calibrated(steps["(3) + debiased band terms"], "heftthr_abacus_k0.3_heftthr30_loo30"); steps[f"(4) (3) + parameter calibration (n={n4})"] = t4
t5, n5 = calibrated(steps["(2) potential width, plain"], "heftthr_abacus_k0.3_heftthr30_plainloo"); steps[f"(5) SIMPLIFIED: (2) + parameter calibration (n={n5})"] = t5
pk = R / f"chain_heftthr_pk_k0.3_ph{B}_pk30{'' if B == '3001' else 'loo'}.npz"
if pk.exists():
    steps["(6) $P_0+P_2$ only"] = chain(pk.stem[len("chain_"):])
series, out = {}, {}
for k_, th in steps.items():
    X = X_of(th); m, s_ = X.mean(0), X.std(0); series[k_] = X; out[k_] = dict(pull=((m - TR) / s_).tolist(), sd=s_.tolist())
    print(f"ph{B} {k_:52s} " + "  ".join(f"{nm} {(m[i] - TR[i]) / s_[i]:+5.1f}σ (±{s_[i]:.4f})" for i, nm in enumerate(("Ωm", "σ8", "h"))))
fig, _ = corner(series, names=[r"$\Omega_m$", r"$\sigma_8$", r"$h$"], truth=TR,
                title=rf"HEFT galaxies, Abacus ph{B}, true phases, 1x, $k\leq0.3$: the effect of each step of the field-level pipeline")
for ext in ("png", "pdf"):
    fig.savefig(ROOT / "figures" / f"cosmo3_gal_steps_ph{B}.{ext}", dpi=150)
json.dump(out, open(ROOT / "results" / f"cosmo3_gal_steps_ph{B}.json", "w"), indent=1); print("->", ROOT / "figures" / f"cosmo3_gal_steps_ph{B}.png")
