"""Shell statistics for the IC gates, aggregated per shell BEFORE ratioing (CLAUDE.md
non-negotiable). Host-side numpy FFTs -- diagnostics only, never inside the synthesis."""
import numpy as onp


def _kgrid(n, h):
    k1 = 2 * onp.pi * onp.fft.fftfreq(n, d=h)
    kz = 2 * onp.pi * onp.fft.rfftfreq(n, d=h)
    K = onp.sqrt(k1[:, None, None] ** 2 + k1[None, :, None] ** 2 + kz[None, None, :] ** 2)
    w = onp.full(K.shape, 2.0)
    w[..., 0] = 1.0
    if n % 2 == 0:
        w[..., -1] = 1.0
    return K, w


def shell_stats(a, b, h, nbins=8, kmin=None, kmax=None, edges=None):
    """P_a/P_b, 1 - r(a, b), per log-spaced |k| shell. a, b: real 3D arrays, same shape (cubic)."""
    n = a.shape[0]
    K, w = _kgrid(n, h)
    fa, fb = onp.fft.rfftn(a), onp.fft.rfftn(b)
    if edges is None:
        kmin = kmin or 2 * onp.pi / (n * h)
        kmax = kmax or onp.pi / h
        edges = onp.geomspace(kmin * 0.999, kmax, nbins + 1)
    out = dict(k=[], n_modes=[], P_a_over_P_b=[], P_ratio=[], one_minus_r=[])
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (K >= lo) & (K < hi)
        if not m.any():
            continue
        Pa = (w[m] * abs(fa[m]) ** 2).sum()
        Pb = (w[m] * abs(fb[m]) ** 2).sum()
        X = (w[m] * (fa[m] * fb[m].conj()).real).sum()
        out["k"].append(float(onp.sqrt(lo * hi)))
        out["n_modes"].append(int(w[m].sum()))
        out["P_a_over_P_b"].append(float(Pa / Pb))
        out["P_ratio"].append(float(Pa / Pb))
        out["one_minus_r"].append(float(1 - X / onp.sqrt(Pa * Pb)))
    return out


def power_vs_target(a, h, target_fn, edges):
    """Shell-aggregated P_a / sum(target), target_fn(|k|) giving the expected |a_hat|^2 per mode."""
    n = a.shape[0]
    K, w = _kgrid(n, h)
    fa = onp.fft.rfftn(a)
    out = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (K >= lo) & (K < hi)
        out.append(float((w[m] * abs(fa[m]) ** 2).sum() / (w[m] * target_fn(K[m])).sum()))
    return out


def shell_stats_vec(a, b, h, nbins=8, edges=None):
    """shell_stats for vector fields (3, n, n, n): powers and cross-power summed over components
    before the ratio."""
    n = a.shape[1]
    K, w = _kgrid(n, h)
    fa = [onp.fft.rfftn(x) for x in a]
    fb = [onp.fft.rfftn(x) for x in b]
    if edges is None:
        edges = onp.geomspace(2 * onp.pi / (n * h) * 0.999, onp.pi / h, nbins + 1)
    out = dict(k=[], P_a_over_P_b=[], P_ratio=[], one_minus_r=[])
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (K >= lo) & (K < hi)
        if not m.any():
            continue
        Pa = sum((w[m] * abs(x[m]) ** 2).sum() for x in fa)
        Pb = sum((w[m] * abs(x[m]) ** 2).sum() for x in fb)
        X = sum((w[m] * (x[m] * y[m].conj()).real).sum() for x, y in zip(fa, fb))
        out["k"].append(float(onp.sqrt(lo * hi)))
        out["P_a_over_P_b"].append(float(Pa / Pb))
        out["P_ratio"].append(float(Pa / Pb))
        out["one_minus_r"].append(float(1 - X / onp.sqrt(Pa * Pb)))
    return out
