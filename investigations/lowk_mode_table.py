"""Per-integer-wavevector `r` and `T` between a reconstruction and its truth.

Shell-averaged `r(k)` hides the thing that is actually broken in the chunked MAP: the damage is
confined to `(2,0,0)` and permutations (`lambda = 500` Mpc/h, exactly one period per 500 Mpc/h
core), which a linear-in-`k` shell binning dilutes with its neighbours -- and dilutes by a
DIFFERENT amount at different resolutions, because `k_max = k_Nyq/4` moves. This groups the
lowest modes by their integer wavevector signature `(|n_x|,|n_y|,|n_z|)` sorted descending, which
is the natural invariant of the cubic symmetry and is resolution-independent by construction.

Usage: python3 lowk_mode_table.py <truth.npy> <recon.npy> [boxsize] [nmax]
"""
import collections
import sys

import numpy as onp


def mode_table(truth, recon, boxsize=1000.0, nmax=3):
    res = truth.shape[0]
    A = onp.fft.rfftn(recon - recon.mean())
    B = onp.fft.rfftn(truth - truth.mean())
    n1 = onp.fft.fftfreq(res, d=1.0 / res).astype(int)
    n3 = onp.fft.rfftfreq(res, d=1.0 / res).astype(int)
    g = collections.defaultdict(lambda: [0.0, 0.0, 0.0, 0])
    for i, nx in enumerate(n1):
        if abs(nx) > nmax:
            continue
        for j, ny in enumerate(n1):
            if abs(ny) > nmax:
                continue
            for k, nz in enumerate(n3):
                if nz > nmax:
                    continue
                sig = tuple(sorted((abs(int(nx)), abs(int(ny)), int(nz)), reverse=True))
                if sig == (0, 0, 0):
                    continue
                a, b = A[i, j, k], B[i, j, k]
                e = g[sig]
                e[0] += abs(a) ** 2
                e[1] += abs(b) ** 2
                e[2] += (a * onp.conj(b)).real
                e[3] += 1
    rows = []
    for sig in sorted(g, key=lambda s: sum(x * x for x in s)):
        pa, pb, cx, n = g[sig]
        kk = 2 * onp.pi / boxsize * onp.sqrt(sum(x * x for x in sig))
        rows.append((sig, float(kk), float(2 * onp.pi / kk), n,
                     float(cx / onp.sqrt(max(pa * pb, 1e-300))),
                     float(onp.sqrt(pa / max(pb, 1e-300)))))
    return rows


def main():
    truth = onp.load(sys.argv[1]).astype(onp.float64)
    recon = onp.load(sys.argv[2]).astype(onp.float64)
    box = float(sys.argv[3]) if len(sys.argv) > 3 else 1000.0
    nmax = int(sys.argv[4]) if len(sys.argv) > 4 else 3
    print(f"{'(|n|)':>10} {'|k|':>9} {'lam Mpc':>9} {'modes':>6} {'r':>8} {'T':>8}")
    for sig, kk, lam, n, r, T in mode_table(truth, recon, box, nmax):
        flag = "   <-- core-commensurate axis mode" if sig == (2, 0, 0) else ""
        print(f"{str(sig):>10} {kk:9.5f} {lam:9.1f} {n:6d} {r:+8.4f} {T:8.4f}{flag}")


if __name__ == "__main__":
    main()
