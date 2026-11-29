"""Are a chain's PHASES at equilibrium? (SAMPLING_RESULTS 9.175)

    python cosmo3_jdm_phase_bands.py RUN [RUN ...] [--seed 1000]

For each saved chain state of each run (plain-coordinate runs: s = s0 + r; NOMAP runs: s = r), per k band: the power per mode of the whitened field s (a
posterior sample has 1 in every band) and, for a self-mock (--seed = the data seed, whose first normal draw is the true field), the correlation with the true
phases. CPU only. A power deficit at k 0.15-0.3 (the partially constrained shells) is the signature of a start that was not an equilibrium draw; the
cosmology compensates for it (sigma_8 low) for hundreds of trajectories.
"""
import sys
from pathlib import Path
import numpy as np
a = sys.argv[1:]; seed = int(a[a.index("--seed") + 1]) if "--seed" in a else None; runs = [x for i, x in enumerate(a) if not x.startswith("--") and (i == 0 or a[i - 1] != "--seed")]
R = Path("/pscratch/sd/c/cjacobus/hyppm_runs"); n = 128; BOX = 500.0; ed = [0, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.6, 1.0, 1.4]
k1 = 2 * np.pi * np.fft.fftfreq(n, BOX / n); k3 = 2 * np.pi * np.fft.rfftfreq(n, BOX / n); K = np.sqrt(k1[:, None, None] ** 2 + k1[None, :, None] ** 2 + k3[None, None, :] ** 2)
W = np.full(K.shape, 2.0); W[..., 0] = 1; W[..., -1] = 1; FT = np.fft.rfftn(np.random.default_rng(seed).standard_normal((n, n, n))) if seed is not None else None


def stats(s, lab):
    F = np.fft.rfftn(s); out = []
    for lo, hi in zip(ed[:-1], ed[1:]):
        m = (K >= lo) & (K < hi) & (K > 0); p = (W[m] * np.abs(F[m]) ** 2).sum()
        out.append((p / (W[m].sum() * n ** 3), (W[m] * (F[m] * np.conj(FT[m])).real).sum() / np.sqrt(p * (W[m] * np.abs(FT[m]) ** 2).sum()) if FT is not None else np.nan))
    print(f"{lab:36s} power per mode: " + " ".join(f"{p:.3f}" for p, _ in out) + ("  | r with the true phases: " + " ".join(f"{r:.3f}" for _, r in out) if FT is not None else ""))


print("bands k:", ed)
for run in runs:
    jd = R / f"cosmo3_muse_{run}" / "jhmc"; s0 = np.load(jd / "map_base.npz")["s"] if (jd / "map_base.npz").exists() else 0.0
    if not np.isscalar(s0):
        stats(s0, f"{run}: data MAP")
    for f in sorted(jd.glob("state_c*.npz")):
        z = np.load(f); stats(s0 + z["r"], f"{run} {f.stem[6:]} t={int(z['n'])}")
