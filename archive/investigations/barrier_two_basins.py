"""Does the 1528-nat two-basin barrier survive at production scale? -- the faithful version.

A first attempt (`barrier_scan_production.py`) line-scanned between the TRUTH and the saved
cold-start chunked MAP and found `-lnP` monotonic between them. That is a real measurement, but
it is NOT the experiment `PHASE_RESULTS.md` ran at `RES=64 / BOX=200`: there, BOTH endpoints were
CONVERGED local minima, and the `1528` nats is the height of the hill between two minima. The
saved 16-iteration reconstruction is not a minimum -- its `-lnP` is still `~14x` the truth's, i.e.
the cold start had not finished descending. A scan from a non-stationary point measures the slope
it is still sitting on, not a barrier.

THIS script reproduces the original structure. Two MAP arms on the SAME data:

    arm C  cold start,  `s = 0`                 (what a real analysis has)
    arm T  truth start, `s = d2s(delta_L_true)` (the oracle basin)

both run to (near) convergence with the identical optimizer, then a line scan between the two
converged points, extended past both ends so each is confirmed to be a minimum ALONG the scan
direction rather than merely an endpoint of the segment.

Three reasons the `RES=64` number might not transfer, stated in advance:
`BOX=200` at `cs=c` is `43.7` box crossings against `8.74` at `L=1000`; the noise-to-signal ratio
per mode is different; and `RES=64` has `~64x` fewer modes than `RES=256`. A barrier measured in a
toy box should not be assumed to transfer in either direction.

Usage: TB_RES=256 TB_NP=8 TB_ITERS=120 python3 barrier_two_basins.py
"""
import gc
import json
import os
import time
from pathlib import Path

import numpy as onp

RES_G = int(os.environ.get("TB_RES", 256))
os.environ.setdefault("CI_RES", str(RES_G))
os.environ.setdefault("CI_BUF", os.environ.get("TB_BUF", "32"))
os.environ.setdefault("CI_NP", os.environ.get("TB_NP", "8"))
os.environ.setdefault("CI_CHUNK", "400000")
ITERS = int(os.environ.get("TB_ITERS", 120))
NT = int(os.environ.get("TB_NT", 25))

import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from hyppm.inference import heft_common as hc
import chunk_infer_parallel as CIP
from discodj import DiscoDJ

OUT = Path(os.environ.get("HYPPM_OUT", "../results"))
BOX, NC, BUF, NL = CIP.BOX, CIP.NC, CIP.BUF, CIP.NL


def main():
    t_all = time.time()
    ndev = jax.local_device_count()
    cosmo = (DiscoDJ(dim=3, res=4, boxsize=BOX, cosmo=hc.QUIJOTE_COSMO_KWARGS,
                     precision="double").with_timetables()).cosmo
    print(f"=== two-basin barrier test: {RES_G}^3 / {BOX:.0f} Mpc, {CIP.N_CHUNK**3} cores, "
          f"N_P={CIP.N_P}, {ndev} GPUs, {ITERS} iters/arm ===", flush=True)

    _d = onp.load(Path(hc.CACHE_DIR) / "chunk_infer" / f"dL_true_{RES_G}.npy")
    dL_true = jnp.asarray(_d * (0.05 / onp.std(_d)))
    del _d

    import whitened_fourier_coords as wfc
    s2d, d2s, _lp = wfc.build_whitening(RES_G, BOX)
    fwd_loc = CIP.make_local_forward(cosmo)
    origins = CIP.chunk_origins()

    data = onp.zeros((RES_G,) * 3)
    for o in origins:
        m = onp.asarray(jax.jit(fwd_loc)(CIP.extract_patch(dL_true, o)))
        data[o[0]:o[0] + NC, o[1]:o[1] + NC, o[2]:o[2] + NC] = \
            m[BUF:BUF + NC, BUF:BUF + NC, BUF:BUF + NC]
        del m
    rng = onp.random.default_rng(3)
    sigma = CIP.NOISE_FRAC * float(onp.std(data))
    data = data + sigma * rng.normal(size=(RES_G,) * 3)
    data_j = jnp.asarray(data)
    print(f"    mock rebuilt ({time.time()-t_all:.0f}s), sigma={sigma:.5g}", flush=True)

    def chunk_loss(dL_patch, data_core):
        core = fwd_loc(dL_patch)[BUF:BUF + NC, BUF:BUF + NC, BUF:BUF + NC]
        return 0.5 * jnp.sum((core - data_core) ** 2) / sigma ** 2

    vg = jax.pmap(jax.value_and_grad(chunk_loss), in_axes=(0, 0))
    fv = jax.pmap(chunk_loss, in_axes=(0, 0))

    def _groups(dL):
        for b0 in range(0, len(origins), ndev):
            grp = origins[b0:b0 + ndev]
            patches = jnp.stack([CIP.extract_patch(dL, o) for o in grp])
            cores = jnp.stack([jax.lax.dynamic_slice(data_j, (o[0], o[1], o[2]), (NC, NC, NC))
                               for o in grp])
            yield grp, patches, cores

    def value_only(s):
        dL = s2d(s)
        tot = 0.0
        for _grp, patches, cores in _groups(dL):
            tot += float(jnp.sum(fv(patches, cores)))
            del patches, cores
        return tot + 0.5 * float(jnp.sum((s - jnp.mean(s)) ** 2))

    def value_grad(s):
        dL = s2d(s)
        tot, g = 0.0, jnp.zeros((RES_G,) * 3)
        for grp, patches, cores in _groups(dL):
            f_i, g_i = vg(patches, cores)
            tot += float(jnp.sum(f_i))
            for j, o in enumerate(grp):
                ii = jnp.arange(o[0] - BUF, o[0] - BUF + NL) % RES_G
                jj = jnp.arange(o[1] - BUF, o[1] - BUF + NL) % RES_G
                kk = jnp.arange(o[2] - BUF, o[2] - BUF + NL) % RES_G
                I, J, K = jnp.meshgrid(ii, jj, kk, indexing="ij")
                g = g.at[I, J, K].add(g_i[j])
            del patches, cores, f_i, g_i
        _, vjp = jax.vjp(s2d, s)
        return tot + 0.5 * float(jnp.sum((s - jnp.mean(s)) ** 2)), \
            vjp(g)[0] + (s - jnp.mean(s))

    def descend(s0, tag):
        """Polak-Ribiere+ nonlinear CG with a growing/backtracking line search.

        Plain steepest descent was tried first and is far too slow here: the cold arm has to fall
        from `5.5e8` to `~1e7`, a factor `~55`, on a `16.8`-million-dimensional badly conditioned
        problem, and it was still descending steeply at the iteration budget. The barrier test is
        only meaningful if BOTH endpoints are at (or very near) minima -- a scan from a point that
        is still on a slope measures the slope, which is exactly how the first attempt at this
        measurement went wrong. CG restarts every 50 iterations.
        """
        s = s0
        f, g = value_grad(s)
        d = -g
        gg = float(jnp.vdot(g, g))
        lr = 0.1 * onp.sqrt(s.size) / (onp.sqrt(gg) + 1e-30)
        trace = [float(f)]
        t0 = time.time()
        for it in range(ITERS):
            ok = False
            for _ in range(12):
                st = s + lr * d
                ft, gt = value_grad(st)
                if ft < f:
                    s, f, ok = st, ft, True
                    gn, gg_new = gt, float(jnp.vdot(gt, gt))
                    lr *= 1.7
                    break
                lr *= 0.35
            if not ok:
                print(f"    [{tag}] line search failed at it {it}", flush=True)
                break
            beta = max(0.0, float(jnp.vdot(gn, gn - g)) / max(gg, 1e-300))
            if (it + 1) % 50 == 0:
                beta = 0.0
            d = -gn + beta * d
            if float(jnp.vdot(d, -gn)) <= 0:        # not a descent direction -> restart
                d = -gn
            g, gg = gn, gg_new
            trace.append(float(f))
            if it % 10 == 0 or it == ITERS - 1:
                rel = (trace[-11] - f) / abs(f) if len(trace) > 11 else float("nan")
                print(f"    [{tag}] it {it:4d}  -lnP={f:.6e}  |g|={onp.sqrt(gg):.3e}"
                      f"  drop/10it={rel:+.3e}  ({time.time()-t0:.0f}s)", flush=True)
            gc.collect()
        return s, float(f), trace

    s_true = d2s(dL_true)
    print(f"    -lnP(truth) = {value_only(s_true):.6e}", flush=True)

    ARM = os.environ.get("TB_ARM", "both")
    sc_path = OUT / f"barrier_arm_cold_{RES_G}.npz"
    st_path = OUT / f"barrier_arm_truth_{RES_G}.npz"
    if ARM in ("cold", "both"):
        sC, fC, trC = descend(jnp.zeros((RES_G,) * 3), "cold")
        onp.savez(sc_path, s=onp.asarray(sC), f=fC, trace=onp.array(trC))
    if ARM in ("truth", "both"):
        sT, fT, trT = descend(s_true, "truth")
        onp.savez(st_path, s=onp.asarray(sT), f=fT, trace=onp.array(trT))
    if ARM != "both":
        if ARM != "scan":
            print(f"    arm '{ARM}' done, {time.time()-t_all:.0f}s", flush=True)
            return
        zc = onp.load(sc_path); zt = onp.load(st_path)
        sC = jnp.asarray(zc["s"]); fC = float(zc["f"]); trC = zc["trace"].tolist()
        sT = jnp.asarray(zt["s"]); fT = float(zt["f"]); trT = zt["trace"].tolist()
    print(f"\n    converged: cold -lnP={fC:.6e}   truth-start -lnP={fT:.6e}   "
          f"(cold - truth = {fC-fT:+.4e})", flush=True)
    d_s = float(jnp.linalg.norm(sC - sT))
    print(f"    |s_cold - s_truthstart| = {d_s:.5g}  "
          f"(|s_truthstart| = {float(jnp.linalg.norm(sT)):.5g})", flush=True)

    ts = onp.unique(onp.round(onp.concatenate(
        [onp.linspace(-0.25, 1.25, NT), onp.array([0.0, 0.5, 1.0])]), 6))
    rows = []
    for t in ts:
        U = value_only((1.0 - t) * sT + t * sC)
        rows.append((float(t), float(U)))
        print(f"    t={t:+.4f}  -lnP={U:.6e}   (t=0 truth-basin, t=1 cold-basin)", flush=True)
        gc.collect()

    U = onp.array([r[1] for r in rows]); T = onp.array([r[0] for r in rows])
    iT = int(onp.argmin(onp.abs(T))); iC = int(onp.argmin(onp.abs(T - 1.0)))
    mid = (T > 0.02) & (T < 0.98)
    peak_t = float(T[mid][onp.argmax(U[mid])]); peak_U = float(onp.max(U[mid]))
    barrier = peak_U - max(U[iT], U[iC])
    inner = U[(T >= 0) & (T <= 1)]
    mono = bool(onp.all(onp.diff(inner) > 0) or onp.all(onp.diff(inner) < 0))
    print(f"\n    -lnP(truth basin) = {U[iT]:.6e}", flush=True)
    print(f"    -lnP(cold  basin) = {U[iC]:.6e}", flush=True)
    print(f"    peak between      = {peak_U:.6e} at t={peak_t:.3f}", flush=True)
    print(f"    BARRIER above the shallower minimum = {barrier:+.4e} nats", flush=True)
    print(f"    monotonic between the endpoints: {mono}  -> "
          f"{'ONE basin (no barrier)' if mono else 'TWO basins'}", flush=True)
    with open(OUT / f"barrier_two_basins_{RES_G}.json", "w") as fh:
        json.dump(dict(res=RES_G, box=BOX, n_p=CIP.N_P, buf=BUF, iters=ITERS, sigma=sigma,
                       u_truth_start=fT, u_cold=fC, u_at_truth=value_only(s_true),
                       dist_s=d_s, peak_t=peak_t, peak_u=peak_U,
                       barrier_nats=float(barrier), monotonic=mono,
                       trace_cold=trC, trace_truth=trT, scan=rows), fh, indent=1)
    onp.save(OUT / f"barrier_basin_cold_{RES_G}.npy", onp.asarray(s2d(sC)).astype(onp.float32))
    onp.save(OUT / f"barrier_basin_truth_{RES_G}.npy", onp.asarray(s2d(sT)).astype(onp.float32))
    print(f"    total {time.time()-t_all:.0f}s", flush=True)


if __name__ == "__main__":
    main()
