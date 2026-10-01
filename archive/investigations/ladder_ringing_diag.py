"""Quantify the Gibbs-like ringing that appears after a resolution transition.

MECHANISM (stated first, then measured). At a rung's exit the recovered `delta_L` is sharply
band-limited: the likelihood's taper removes support above `k_max*sqrt(w)`, and the PRIOR then
drives every unsupported mode to exactly zero. With the design's narrow taper (`Delta ln k` =
0.25-0.30, i.e. a factor 1.28-1.35 in k) that edge is very nearly a hard spectral cut. A hard
cut in k is a sinc convolution in real space -- textbook Gibbs -- with ringing wavelength
`2 pi / k_edge`. Prolongation preserves it exactly (it is an exact zero-pad), and the finer rung
then RESOLVES it, which is why it becomes visible right after a transition rather than before.

Predicted ringing wavelengths at this configuration:
    rung 0 exit: k_edge = 0.1005*sqrt(1.35) = 0.1168  ->  53.8 Mpc/h
    rung 1 exit: k_edge = 0.2011*sqrt(1.35) = 0.2336  ->  26.9 Mpc/h
    rung 2 exit: k_edge = 0.4021*sqrt(1.28) = 0.4553  ->  13.8 Mpc/h

METRIC: the depth of the first negative lobe of the slice's radial autocorrelation,
`min_r xi(r)/xi(0)` over `r > 0`, and the `r` at which it occurs. A smoothly-band-limited field
has a shallow lobe; a sinc-truncated one has a deep one at `r ~ 0.7 * 2pi/k_edge`. Reported
against the TRUTH's own value, which is the floor this can reach.
"""
import json
import sys
from pathlib import Path

import numpy as onp


def radial_acf(img):
    a = img - img.mean()
    p = onp.abs(onp.fft.fft2(a)) ** 2
    xi = onp.real(onp.fft.ifft2(p))
    xi = onp.fft.fftshift(xi) / xi.flat[0]
    n = img.shape[0]
    y, x = onp.indices((n, n)) - n // 2
    r = onp.sqrt(x ** 2 + y ** 2)
    nb = n // 2
    idx = onp.clip(r.astype(int), 0, nb - 1)
    prof = onp.bincount(idx.ravel(), xi.ravel(), minlength=nb) / onp.bincount(
        idx.ravel(), minlength=nb)
    return prof


def lobe(img, dx):
    prof = radial_acf(img)
    j = int(onp.argmin(prof[1:])) + 1
    return float(prof[j]), float(j * dx)


def main():
    for tag in sys.argv[1:]:
        src = Path(f"/pscratch/sd/c/cjacobus/hyppm_runs/ladder_rsd_movie"
                   f"{'' if tag == 'ladder' else '_' + tag}")
        if not (src / "meta.json").exists():
            print(f"\n=== {tag}: not present")
            continue
        meta = json.loads((src / "meta.json").read_text())
        M, z = meta["meta"], onp.load(src / "frames.npz")
        dx_f = meta["dx"]
        t_lobe, t_r = lobe(z["truth"], dx_f)
        print(f"\n=== {tag}  (taper dlnk={meta['rungs'][-1].get('taper_dlnk', '?')}, "
              f"rungs N_g={[r['n_g'] for r in meta['rungs']]}, "
              f"N_s={[r['n_s'] for r in meta['rungs']]})")
        print(f"    TRUTH  first negative ACF lobe = {t_lobe:+.4f} at r = {t_r:.1f} Mpc/h")
        bnds = [i for i in range(1, len(M)) if (M[i]["n_g"], M[i]["n_s"])
                != (M[i - 1]["n_g"], M[i - 1]["n_s"])]
        marks = [("rung 0 exit", bnds[0] - 1)] if bnds else []
        for bi, b in enumerate(bnds):
            marks += [(f"rung {bi+1} entry", b), (f"rung {bi+1} exit",
                                                  (bnds[bi + 1] - 1) if bi + 1 < len(bnds)
                                                  else len(M) - 1)]
        if not bnds:
            marks = [("exit", len(M) - 1)]
        seen = set()
        for name, i in marks:
            if i in seen or i < 0:
                continue
            seen.add(i)
            img = z[f"f{i}"]
            dxi = meta["boxsize"] / img.shape[0]
            lo, rr = lobe(img, dxi)
            print(f"    {name:14s} frame {i:4d}  N_g={M[i]['n_g']:3d} N_s={M[i]['n_s']}  "
                  f"lobe = {lo:+.4f} at r = {rr:5.1f} Mpc/h   "
                  f"(depth vs truth: {lo/t_lobe:5.2f}x)")


if __name__ == "__main__":
    main()
