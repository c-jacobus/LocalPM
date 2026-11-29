"""How many Gaussians does the convolution force need? (2026-11-18; PM_CONVOLUTION_DESIGN.md "Kernel count")
Offline: the short-range kernel K_S(k) = (1 - exp(-k^2 sigma^2 / 2)) / k^2 and the far tail exp(-k^2 s0^2 / 2) / k^2 as sums of N
Gaussians with FREE widths and weights (nonlinear least squares, several starts), against the production sets (dictionary fit at
tol 1e-3; Gauss-Legendre 4 per octave). Error = (fit - target) k^2, i.e. relative to the full Newtonian 1/k^2 kernel: max and rms
over log-spaced k in the fitted band.   JAX_PLATFORMS=cpu python convf_kernel_count.py
"""
import json
import numpy as onp
from scipy.optimize import least_squares, nnls

DX, FC = 1.953125, 4


def free_fit(target, k, N, smin, smax, seeds=12):
    best = None
    rng = onp.random.default_rng(0)
    A = lambda s: onp.exp(-0.5 * k[:, None] ** 2 * s[None] ** 2) * k[:, None] ** 2
    t = target * k ** 2

    def res(u):
        s = onp.exp(u)
        try:
            w, _ = nnls(A(s), t, maxiter=2000)
        except RuntimeError:
            return t * 10.0
        return A(s) @ w - t
    for i in range(seeds):
        u0 = onp.sort(onp.log(smin) + (onp.log(smax) - onp.log(smin)) * ((onp.arange(N) + 0.5) / N if i == 0 else rng.random(N)))
        try:
            r = least_squares(res, u0, bounds=(onp.log(smin), onp.log(smax * 4)), xtol=1e-12, ftol=1e-12)
        except Exception:
            continue
        e = abs(r.fun).max()
        if best is None or e < best[0]:
            s = onp.exp(r.x)
            best = (e, onp.sqrt((r.fun ** 2).mean()), onp.sort(s), nnls(A(s), t, maxiter=2000)[0][onp.argsort(s)])
    return best


out = {}
for mesh, (h, sig) in dict(x1=(DX, 1.8 * FC * DX), x2=(DX / 2, 1.8 * FC * DX)).items():
    k = onp.geomspace(2 * onp.pi / 1000, 0.65 * onp.pi / h, 600)
    KS = (1 - onp.exp(-0.5 * k ** 2 * sig ** 2)) / k ** 2
    from hyppm.gravity.split import short_range_gsum as sg
    print(f"SHORT range, {mesh} mesh (h {h:.3f}, split sigma {sig:.2f} Mpc/h = {sig / h:.1f} h), band k <= {k[-1]:.2f}")
    for tol in (1e-3, 3e-3, 3e-2, 1e-1):
        _, info = sg.fit_kernel_potential(sig / (FC * h), h, tol=tol)
        s, c = onp.asarray(info["sigmas"]), onp.asarray(info["coeffs"])
        f = (c[None] * onp.exp(-0.5 * k[:, None] ** 2 * s[None] ** 2)).sum(1)
        for scale in (1.0,):
            e = (f - KS) * k ** 2
        # the dictionary fit's normalisation may differ from K_S by a constant: fit one overall factor
        a = (f * KS * k ** 4).sum() / (f * f * k ** 4).sum()
        e = (a * f - KS) * k ** 2
        print(f"  production dictionary, tol {tol:.0e}: {len(s)} terms, max {abs(e).max():.1e} rms {onp.sqrt((e ** 2).mean()):.1e} (norm {a:.4g})")
        out[f"{mesh}_dict_{tol:g}"] = dict(n=len(s), max=float(abs(e).max()), rms=float(onp.sqrt((e ** 2).mean())))
    for N in (2, 3, 4, 5, 6, 7):
        e, r, s, w = free_fit(KS, k, N, 0.6 * h, sig)
        print(f"  free fit, {N} terms: max {e:.1e} rms {r:.1e}; sigmas/h {onp.round(s / h, 2).tolist()}")
        out[f"{mesh}_free_{N}"] = dict(n=N, max=float(e), rms=float(r), sigmas_over_h=(s / h).tolist(), weights=w.tolist())
h = FC * DX
s0 = float(onp.sqrt((1.8 * h) ** 2 - (2 * DX) ** 2))
for nwin in (56, 152, 160):
    smax = nwin * h
    k = onp.geomspace(2 * onp.pi / (2 * smax), onp.pi / h, 600)
    T = onp.exp(-0.5 * k ** 2 * s0 ** 2) / k ** 2
    print(f"FAR tail, window {nwin} coarse cells ({smax:.0f} Mpc/h), k >= {k[0]:.4f}")
    from hyppm.gravity.split import multilevel_conv as MLC
    for ppo, nd in ((2, 2), (1, 3), (1, 2), (1, 1)):
        S, W = MLC.tail_gaussians(s0, smax, ppo, nd)
        e = ((W[None] * onp.exp(-0.5 * k[:, None] ** 2 * S[None] ** 2)).sum(1) - T) * k ** 2
        print(f"  Gauss-Legendre {ppo} x {nd} per octave: {len(S)} Gaussians, max {abs(e).max():.1e} rms {onp.sqrt((e ** 2).mean()):.1e}")
    for N in (4, 6, 8, 10, 12):
        e, r, s, w = free_fit(T, k, N, s0, smax)
        lev = onp.maximum(0, onp.floor(onp.log2(s / (2.5 * h)))).astype(int)
        print(f"  free fit, {N} terms: max {e:.1e} rms {r:.1e}; per level {onp.bincount(lev).tolist()}")
        out[f"far{nwin}_free_{N}"] = dict(n=N, max=float(e), rms=float(r), sigmas=s.tolist(), weights=w.tolist())
import os
json.dump(out, open("../results/convf_kernel_count.json.tmp", "w"), indent=1)
os.replace("../results/convf_kernel_count.json.tmp", "../results/convf_kernel_count.json")
