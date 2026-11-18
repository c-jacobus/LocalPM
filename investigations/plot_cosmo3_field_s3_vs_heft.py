# SAMPLING_RESULTS 9.70 (user, 2026-11-03): the CURRENT STATUS of the S3-vs-HEFT comparison at the FIELD level, as corner plots in (Omega_m, sigma_8, h):
# every free-phase 3-D field chain that exists for either tracer, on the self-mock (truth known) and on Abacus ph3001 sat. Unburned chains are
# drawn as they are and labelled with their length; the status table (n, means, U above the true phases') goes to results/ as JSON.
# Run from investigations/: python plot_cosmo3_field_s3_vs_heft.py  -> figures/cosmo3_field_s3_vs_heft_{mock5,ph3001}.{png,pdf}
import glob, json, sys, numpy as np, matplotlib; matplotlib.use("Agg"); sys.path.insert(0, ".."); from hyppm.plotting.corner import corner
R = "/pscratch/sd/c/cjacobus/hyppm_runs"; TRUTH = [0.31522, 0.8079, 0.6736]
COL = {"heft_a": "#2a78d6", "heft_b": "#1a9e77", "s3_a": "#eb6834", "s3_b": "#6b4fbb"}      # blue, green, orange, purple: the house SERIES order that passes the dataviz six checks (light surface)
U_TRUE = dict(mock5_heft=8403179.0, ph3001_heft_eh=8321406.9, ph3001_heft_camb=8302637.3, ph3001_s3=8398345.1, mock5_s3=8518585.0)   # 9.46, 7.56 h, 9.59 gate, 9.67


def load(tag, chains, part, free_only=True):
    """(samples (N, 3), n_traj, n_used, U_last50) pooled over chains; part = fraction of each chain kept from the end (1.0 = all)."""
    out, n, used, U = [], 0, 0, []
    for c in chains:
        f = f"{R}/cosmo3_{tag}/chain{c}/state.npz"
        h = json.loads(str(np.load(f, allow_pickle=True)["hist"])); h = [x for x in h if not (free_only and x.get("held"))]
        A = np.array([(x["Om"], x["s8"], x["th"][2]) for x in h]); k = int(len(A) * (1 - part)); out.append(A[k:]); n += len(A); used += len(A) - k; U += [x["U"] for x in h[-50:]]
    return np.concatenate(out), n, used, float(np.mean(U))


def status(sets, utrue, title, fname):
    S, rows = {}, []
    for label, (tag, chains, part, key) in sets.items():
        A, n, used, U = load(tag, chains, part); dU = U - U_TRUE[utrue[key]]
        lab = label.format(n=n, used=used); S[lab] = A
        rows.append(dict(label=lab, tag=tag, chains=list(chains), n_traj=n, n_used=used, Omega_m=[float(A[:, 0].mean()), float(A[:, 0].std())], sigma_8=[float(A[:, 1].mean()), float(A[:, 1].std())], h=[float(A[:, 2].mean()), float(A[:, 2].std())], U_last50_minus_U_true=dU))
        print(f"{lab:62s} n {n:5d} used {used:5d}  Om {A[:, 0].mean():.3f}+-{A[:, 0].std():.3f}  s8 {A[:, 1].mean():.3f}+-{A[:, 1].std():.3f}  h {A[:, 2].mean():.3f}+-{A[:, 2].std():.3f}  U - U(true phases) {dU:+9.0f}")
    fig, ax = corner(S, names=[r"$\Omega_m$", r"$\sigma_8$", r"$h$"], truth=TRUTH, colors=[COL[v[3]] for v in sets.values()], smooth=1.5, title=title, ticks=[None, np.arange(0.70, 0.951, 0.05), None])   # sigma_8 labels every 0.05: the automatic 0.025 step collides
    for e in ("png", "pdf"):
        fig.savefig(f"../figures/{fname}.{e}", dpi=200)
    return rows


res = {}
print("--- self-mock seed 5 (truth 0.3152 / 0.8079 / 0.6736)")
res["mock5"] = status({
    "HEFT, truth-free, 4 chains ({n} traj., last third)": ("mock5", (0, 1, 2, 3), 1 / 3, "heft_a"),
    "HEFT, truth start, 2 chains ({n} traj., 2nd half)": ("truemock5", (0, 1), 0.5, "heft_b"),
    "S3, truth-free, 1 chain ({n} traj., UNBURNED)": ("s3freemock5", (0,), 1.0, "s3_a"),
}, dict(heft_a="mock5_heft", heft_b="mock5_heft", s3_a="mock5_s3"), "self-mock, 500 Mpc$/h$: free-phase field chains", "cosmo3_field_s3_vs_heft_mock5")
print("--- Abacus ph3001 sat")
res["ph3001"] = status({
    "HEFT, truth start, EH, 2 chains ({n} traj., 2nd half)": ("true3001", (0, 1), 0.5, "heft_a"),
    "HEFT, truth start, CAMB, 4 chains ({n} traj., 2nd half)": ("truecamb3001", (0, 1, 2, 3), 0.5, "heft_b"),
    "S3, truth start, CAMB, 2 chains ({n} traj., UNBURNED)": ("s3true3001", (0, 1), 1.0, "s3_a"),
    "S3, truth-free, CAMB, 2 chains ({n} traj., UNBURNED)": ("s3free3001", (0, 2), 1.0, "s3_b"),
}, dict(heft_a="ph3001_heft_eh", heft_b="ph3001_heft_camb", s3_a="ph3001_s3", s3_b="ph3001_s3"), "Abacus ph3001 sat, 500 Mpc$/h$: free-phase field chains", "cosmo3_field_s3_vs_heft_ph3001")
json.dump(res, open("../results/cosmo3_field_s3_vs_heft_status.json", "w"), indent=1); print("-> figures/cosmo3_field_s3_vs_heft_{mock5,ph3001}.{png,pdf}, results/cosmo3_field_s3_vs_heft_status.json")
