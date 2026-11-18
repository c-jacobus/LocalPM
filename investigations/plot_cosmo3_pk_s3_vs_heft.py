# SAMPLING_RESULTS 9.70 (user, 2026-11-03): the CURRENT STATUS of the S3-vs-HEFT comparison at the P(k) level (P0, P2 of the Abacus HOD 'sat' galaxies,
# k <= 0.3), as corner plots in (Omega_m, sigma_8, h), the P(k) counterpart of plot_cosmo3_field_s3_vs_heft.py. Three figures:
#   mockstack : the self-mock controls (216 mocks drawn from each tracer at the truth, 27 Gpc^3, the retired emulator machinery: truth known)
#   fixed     : Abacus, phases FIXED at each box's truth, 12 boxes, one forward per theta per box (the 9.66-9.68 instrument, no emulator)
#   stack     : Abacus, random phases, the 216-box stack through the emulator + the model-error covariance (RETIRED for cosmology, 9.68; context)
# Run from investigations/: python plot_cosmo3_pk_s3_vs_heft.py -> figures/cosmo3_pk_s3_vs_heft_{mockstack,fixed,stack}.{png,pdf}, results/cosmo3_pk_s3_vs_heft_status.json
import json, sys, numpy as np, matplotlib; matplotlib.use("Agg"); sys.path.insert(0, "..")
from scipy.interpolate import make_interp_spline
from hyppm.plotting.corner import corner
R = "/pscratch/sd/c/cjacobus/hyppm_runs"; TRUTH = [0.31522, 0.8079, 0.6736]; KC = 0.3
COL = ["#2a78d6", "#1a9e77", "#eb6834", "#6b4fbb"]          # blue, green, orange, purple: HEFT cool, S3 warm (passes the dataviz six checks, light surface)
CT = np.load(f"{R}/cosmo3_pk_sat/camb_table.npz"); AS_REF = 2.083e-9; sp8 = make_interp_spline(CT["W"], np.log(CT["s8"]), axis=0, k=3)
s8_of = lambda wm, h, lnA: float(np.exp(make_interp_spline(CT["H"], sp8(wm), axis=0, k=3)(h))) * np.exp(0.5 * (lnA - np.log(AS_REF * 1e10)))


def fixed(d, tag):
    """a fixedchain record: theta (omega_m, ln A_s, h[, kernel]); the first third discarded; sigma_8 from the CAMB table."""
    z = np.load(f"{R}/cosmo3_pk_sat_{d}/fixedscan/chain_{tag}_k{KC:g}.npz", allow_pickle=True); th = z["th"]; n = len(th); th = th[n // 3:]
    return np.stack([th[:, 0] / th[:, 2] ** 2, np.array([s8_of(t[0], t[2], t[1]) for t in th]), th[:, 2]], 1), n


def stack(d, target, suffix=""):
    """a cosmo3_pk stack chain file (4 chains x steps x ND): columns (Omega_m, ln sigma_8, h, ...); the first third discarded as the inference does."""
    A = np.load(f"{R}/cosmo3_pk_sat_{d}/chains{suffix}_{target}_free_k{KC:g}.npy")[:, :, :3]; A = A[:, A.shape[1] // 3:]
    keep = A[:, :, 2].mean(1) < 0.8              # 9.50's trap: one chain of a mixture stack settles in a spurious mode at Omega_m 0.23, h 0.85 (~110 in ln p below the main one); dropped as there
    if not keep.all():
        print(f"   {d}{suffix}/{target}: dropping chain(s) {np.where(~keep)[0].tolist()} at the h prior edge (per-chain Omega_m means {np.round(A[:, :, 0].mean(1), 3).tolist()})")
    P = A[keep].reshape(-1, 3)
    return np.stack([P[:, 0], np.exp(P[:, 1]), P[:, 2]], 1), int(keep.sum() * A.shape[1] * 3 // 2)


def figure(name, sets, title):
    S, rows = {}, []
    for label, (A, n) in sets.items():
        lab = label.format(n=n); S[lab] = A
        rows.append(dict(label=lab, n=n, Omega_m=[float(A[:, 0].mean()), float(A[:, 0].std())], sigma_8=[float(A[:, 1].mean()), float(A[:, 1].std())], h=[float(A[:, 2].mean()), float(A[:, 2].std())],
                         z=[float((A[:, i].mean() - TRUTH[i]) / A[:, i].std()) for i in range(3)]))
        print(f"{lab:66s} n {n:6d}  Om {A[:, 0].mean():.4f}+-{A[:, 0].std():.4f} ({rows[-1]['z'][0]:+.1f})  s8 {A[:, 1].mean():.4f}+-{A[:, 1].std():.4f} ({rows[-1]['z'][1]:+.1f})  h {A[:, 2].mean():.4f}+-{A[:, 2].std():.4f} ({rows[-1]['z'][2]:+.1f})")
    fig, _ = corner(S, names=[r"$\Omega_m$", r"$\sigma_8$", r"$h$"], truth=TRUTH, colors=COL[:len(S)], smooth=1.5, title=title)
    for e in ("png", "pdf"):
        fig.savefig(f"../figures/cosmo3_pk_s3_vs_heft_{name}.{e}", dpi=200)
    return rows


res = {}
print("--- self-mock controls, 216-mock stacks (27 Gpc^3), emulator; truth 0.3152 / 0.8079 / 0.6736")
res["mockstack"] = figure("mockstack", {
    "HEFT, mixture kernel (production), 216 self-mocks": stack("fog", "stackM216"),
    "HEFT, virial kick held, 216 self-mocks": stack("vir", "stackM216"),
    "S3 ladder, 216 self-mocks, seed 0": stack("s3", "stackM216"),
    "S3 ladder, 216 self-mocks, seed 1": stack("s3", "stackM216", "_s1"),
}, r"$P_0, P_2$, self-mock stacks (truth known), $k \leq 0.3$" + "\n" + "216 mocks per tracer, emulator (the retired instrument)")
print("--- Abacus, FIXED phases, 12 boxes, direct forward (the current instrument)")
res["fixed"] = figure("fixed", {
    "HEFT, calibrated kernel held, diagonal cov. ({n} states)": fixed("fogf", "fogf"),
    "HEFT, kernel sampled, full cov. ({n} states, running)": fixed("fogf", "kfree"),
    "S3 ladder, diagonal cov. ({n} states)": fixed("s3", "s3"),
    "S3 ladder, full cov. ({n} states, running)": fixed("s3", "s3full"),
}, r"$P_0, P_2$ of the Abacus HOD galaxies, $k \leq 0.3$" + "\n" + "phases FIXED at the truth, 12 boxes, one forward per $\\theta$ (no emulator)")
print("--- Abacus, random phases, 216-box stack, emulator + model-error covariance (retired for cosmology)")
res["stack"] = figure("stack", {
    "HEFT, mixture kernel + model-error cov.": stack("fog", "stackA216", "_merr"),
    "HEFT, calibrated kernel + model-error cov.": stack("fogf", "stackA216", "_merr"),
    "S3 ladder + model-error cov.": stack("s3", "stackA216", "_merr"),
}, r"$P_0, P_2$ of the Abacus HOD galaxies, $k \leq 0.3$" + "\n" + "random phases, 216-box stack, emulator (retired, 9.68)")
json.dump(res, open("../results/cosmo3_pk_s3_vs_heft_status.json", "w"), indent=1); print("-> figures/cosmo3_pk_s3_vs_heft_{mockstack,fixed,stack}.{png,pdf}, results/cosmo3_pk_s3_vs_heft_status.json")
