"""How fast do a chain's PHASES move? (SAMPLING_RESULTS 9.180)

    python cosmo3_jdm_phase_mobility.py REF_RUN:chain RUN:chain [RUN:chain ...] [--other RUN:chain]

Per k band: 1 - r between RUN's saved state and REF_RUN's saved state (the state RUN was resumed from), the trajectories and leapfrog steps (gradients)
in between (from the chain files), and 1 - r per 1000 gradients. --other = an independent chain of the same data: its 1 - r with REF is the equilibrium
value (the posterior scatter) the displacement must reach. CPU only.
"""
import sys, json
from pathlib import Path
import numpy as np
a = sys.argv[1:]; oth = a[a.index("--other") + 1] if "--other" in a else None; runs = [x for i, x in enumerate(a) if not x.startswith("--") and (i == 0 or a[i - 1] != "--other")]
R = Path("/pscratch/sd/c/cjacobus/hyppm_runs"); n = 128; BOX = 500.0; ed = [0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4]
k1 = 2 * np.pi * np.fft.fftfreq(n, BOX / n); k3 = 2 * np.pi * np.fft.rfftfreq(n, BOX / n); K = np.sqrt(k1[:, None, None] ** 2 + k1[None, :, None] ** 2 + k3[None, None, :] ** 2)
W = np.full(K.shape, 2.0); W[..., 0] = 1; W[..., -1] = 1


def load(spec):
    run, c = spec.split(":"); jd = R / f"cosmo3_muse_{run}" / "jhmc"; z = np.load(jd / f"state_c{c}.npz"); rec = json.loads((jd / f"chain_c{c}.json").read_text())["rec"]
    return np.fft.rfftn(z["r"]), int(z["n"]), rec


def omr(X, Y):
    out = []
    for lo, hi in zip(ed[:-1], ed[1:]):
        m = (K >= lo) & (K < hi); out.append(1 - (W[m] * (X[m] * np.conj(Y[m])).real).sum() / np.sqrt((W[m] * abs(X[m]) ** 2).sum() * (W[m] * abs(Y[m]) ** 2).sum()))
    return np.array(out)


F0, n0, _ = load(runs[0]); print("bands", ed)
if oth:
    eq = omr(load(oth)[0], F0); print(f"{'equilibrium (independent chain)':34s} " + " ".join(f"{v:.4f}" for v in eq))
for spec in runs[1:]:
    F, n1, rec = load(spec); new = rec[n0:n1]; acc = np.mean([q["acc"] for q in new]) if new else np.nan; ng = sum(q.get("L", 0) for q in new); d = omr(F, F0)
    Y = np.array([[q["Om"], q["s8"], q["h"]] for q in rec[max(n0 - 1, 0):n1]])
    print(f"{spec:34s} " + " ".join(f"{v:.4f}" for v in d) + f"   {n1 - n0} trajectories, acc {acc:.2f}, steps {ng if ng else '?'}; theta net move {np.round(Y[-1] - Y[0], 4) if len(Y) > 1 else ''}")
    if oth:
        print(f"{'  fraction of equilibrium':34s} " + " ".join(f"{v:.4f}" for v in d / eq))
