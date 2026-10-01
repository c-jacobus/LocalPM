"""Compare every N_s arm on the same mock: does a continuous step-count path help?

All arms share the mock, the noise realization, the taper, the preconditioner (built at the final
model and band), the cold-start seed and the 240-iteration budget. They differ only in how `s`
and the fitted band move.
"""
import json
from pathlib import Path

import numpy as onp

ARMS = [
    ("fixed s=8 (control, no homotopy)", "smooth_ns_movie_fixed"),
    ("smooth s:1->8, 43 stops", "smooth_ns_movie"),
    ("  + L-BFGS history reset per stop", "smooth_ns_movie_reset"),
    ("  + 15 stops (9.6 iters/stop)", "smooth_ns_movie_slow15"),
    ("smooth s:1->8, k_max SLAVED to s", "smooth_ns_movie_tslaved_tslaved"),
]
R = Path("/pscratch/sd/c/cjacobus/hyppm_runs")


def main():
    D = {}
    for name, d in ARMS:
        p = R / d / "meta.json"
        if p.exists():
            D[d] = json.loads(p.read_text())
    ke = D["smooth_ns_movie_fixed"]["k_edges"]
    print("=== final per-shell cos(dphi) of the recovered INITIAL field ===")
    print(f"    {'shell [h/Mpc]':>15} " + "".join(
        f"{n[:26]:>28}" for n, d in ARMS if d in D))
    for s in range(5):
        print(f"    {ke[s]:6.3f}-{ke[s+1]:6.3f} " + "".join(
            f"{D[d]['meta'][-1]['cos'][s]:+28.4f}" for n, d in ARMS if d in D))
    print(f"\n    {'-lnP (final)':>15} " + "".join(
        f"{D[d]['meta'][-1]['nlp']:28.4e}" for n, d in ARMS if d in D))
    print(f"    {'wall [s]':>15} " + "".join(
        f"{D[d]['wall_s']:28.0f}" for n, d in ARMS if d in D))
    print(f"    {'schedule compiles':>15} " + "".join(
        f"{D[d]['n_compiles']:28d}" for n, d in ARMS if d in D))

    print("\n=== ringing check: first negative lobe of the fit slice's radial ACF ===")
    for name, d in ARMS:
        if d not in D:
            continue
        z = onp.load(R / d / "frames.npz")
        M = D[d]["meta"]
        img = z[f"f{len(M)-1}"]
        for tag, a in (("truth", z["truth"]), ("fit", img)):
            aa = a - a.mean()
            p = onp.abs(onp.fft.fft2(aa)) ** 2
            xi = onp.fft.fftshift(onp.real(onp.fft.ifft2(p)))
            xi = xi / xi.max()
            n = a.shape[0]
            y, x = onp.indices((n, n)) - n // 2
            r = onp.sqrt(x ** 2 + y ** 2).astype(int)
            nb = n // 2
            prof = (onp.bincount(r.ravel(), xi.ravel(), minlength=nb)
                    / onp.bincount(r.ravel(), minlength=nb))[:nb]
            j = int(onp.argmin(prof[1:])) + 1
            if tag == "fit":
                print(f"    {name:38s} lobe {prof[j]:+.4f} at r="
                      f"{j*D[d]['boxsize']/n:6.1f} Mpc/h   "
                      f"fit rms {img.std():7.3f} vs truth {z['truth'].std():.3f}")


if __name__ == "__main__":
    main()
