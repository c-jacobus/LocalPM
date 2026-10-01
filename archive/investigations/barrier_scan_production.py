"""Does the 1528-nat two-basin barrier survive at production scale?

`PHASE_RESULTS.md` measured it at RES=64 / BOX=200: a line scan between the truth-basin and
recon-basin minima found `-lnP` peaking `+1577` in between, i.e. two genuine local minima
separated by `1528` nats above the shallower one. That number carries a lot of weight in the
project's estimator conclusions -- `exp(-1528)` is why vanilla HMC cannot leave its starting
basin, which is why MAP-for-parameters is disqualified and why two chains give disjoint CIs.

**It has never been tested at production scale, and there are three reasons it might not
transfer.** BOX=200 at `cs=c` is 43.7 box crossings against 8.74 at L=1000, a different
noise-to-signal ratio per mode, and roughly 512x fewer modes at RES=64 than at RES=256. A barrier
measured in a toy box should not be assumed to transfer in either direction: if it is an artifact
of the small box, the project's largest correctness risk shrinks sharply; if it is not, it
constrains what can be published.

METHOD, matched to the original. Interpolate linearly between the two endpoints,
`delta(t) = (1-t) delta_A + t delta_B`, and evaluate the full `-lnP = chi2 + prior` at each `t`,
extending past both ends (`t < 0` and `t > 1`) to confirm both endpoints are real minima along
the direction rather than merely the ends of the segment. Because `s <-> delta_L` is linear, a
straight line in one is a straight line in the other, so the interpolation space does not matter.

Endpoint A is the TRUE field; endpoint B is the cold-start chunked MAP reconstruction from
`chunk_infer_parallel.py`. `chi2` is the same domain-decomposed likelihood the inference used.

Usage: BS_RES=256 python3 barrier_scan_production.py
"""
import gc
import json
import os
import time
from pathlib import Path

import numpy as onp

RES_G = int(os.environ.get("BS_RES", 256))
os.environ.setdefault("CI_RES", str(RES_G))
os.environ.setdefault("CI_BUF", os.environ.get("BS_BUF", "32"))
os.environ.setdefault("CI_NP", os.environ.get("BS_NP", "4"))
os.environ.setdefault("CI_CHUNK", "400000")

import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from hyppm.inference import heft_common as hc
import chunk_infer_parallel as CIP
from discodj import DiscoDJ

OUT = Path(os.environ.get("HYPPM_OUT", "../results"))
FRAMES = Path(os.environ.get("BS_FIELDS", str(OUT / "chunk_infer_frames")))
BOX = CIP.BOX
NC, BUF, NL = CIP.NC, CIP.BUF, CIP.NL


def main():
    t0 = time.time()
    ndev = jax.local_device_count()
    cosmo = (DiscoDJ(dim=3, res=4, boxsize=BOX, cosmo=hc.QUIJOTE_COSMO_KWARGS,
                     precision="double").with_timetables()).cosmo
    dL_true = jnp.asarray(onp.load(FRAMES / "dL_true.npy").astype(onp.float64))
    dL_rec = jnp.asarray(onp.load(FRAMES / "dL_final.npy").astype(onp.float64))
    print(f"=== barrier scan at production scale: {RES_G}^3 / {BOX:.0f} Mpc, "
          f"{CIP.N_CHUNK**3} cores of {NC*CIP.DX:.0f} Mpc, {ndev} GPUs ===", flush=True)
    print(f"    endpoints: truth and cold-start chunked MAP; "
          f"|d| = {float(jnp.linalg.norm(dL_rec - dL_true)):.5g}", flush=True)

    import whitened_fourier_coords as wfc
    s2d, d2s, _lp = wfc.build_whitening(RES_G, BOX)
    fwd_loc = CIP.make_local_forward(cosmo)
    origins = CIP.chunk_origins()

    # rebuild the SAME mock the inference used: same seed, same noise realisation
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
    print(f"    mock rebuilt ({time.time()-t0:.0f}s), sigma={sigma:.5g}", flush=True)

    def chunk_chi2(dL_patch, data_core):
        core = fwd_loc(dL_patch)[BUF:BUF + NC, BUF:BUF + NC, BUF:BUF + NC]
        return 0.5 * jnp.sum((core - data_core) ** 2) / sigma ** 2

    pm = jax.pmap(chunk_chi2, in_axes=(0, 0))

    def neglogp(dL):
        tot = 0.0
        for b0 in range(0, len(origins), ndev):
            grp = origins[b0:b0 + ndev]
            patches = jnp.stack([CIP.extract_patch(dL, o) for o in grp])
            cores = jnp.stack([jax.lax.dynamic_slice(data_j, (o[0], o[1], o[2]),
                                                     (NC, NC, NC)) for o in grp])
            tot += float(jnp.sum(pm(patches, cores)))
            del patches, cores
        s = d2s(dL)
        return tot + 0.5 * float(jnp.sum((s - jnp.mean(s)) ** 2))

    nt = int(os.environ.get("BS_NT", 31))
    ts = onp.concatenate([onp.linspace(-0.25, 1.25, nt), onp.array([0.0, 0.5, 1.0])])
    ts = onp.unique(onp.round(ts, 6))
    rows = []
    U0 = None
    for t in ts:
        dL = (1.0 - t) * dL_true + t * dL_rec
        U = neglogp(dL)
        if abs(t) < 1e-9:
            U0 = U
        rows.append((float(t), float(U)))
        print(f"    t={t:+.4f}   -lnP={U:.6e}"
              + (f"   dU={U - U0:+.2f}" if U0 is not None else ""), flush=True)
        del dL
        gc.collect()

    U = onp.array([r[1] for r in rows])
    T = onp.array([r[0] for r in rows])
    i_truth = int(onp.argmin(onp.abs(T - 0.0)))
    i_rec = int(onp.argmin(onp.abs(T - 1.0)))
    between = (T > 0.02) & (T < 0.98)
    peak_i = int(onp.argmax(U[between])) if between.any() else -1
    peak_t = float(T[between][peak_i]) if between.any() else float("nan")
    peak_U = float(U[between][peak_i]) if between.any() else float("nan")
    shallower = max(U[i_truth], U[i_rec])
    barrier = peak_U - shallower
    print(f"\n    -lnP(truth) = {U[i_truth]:.6e}", flush=True)
    print(f"    -lnP(recon) = {U[i_rec]:.6e}   (recon - truth = {U[i_rec]-U[i_truth]:+.2f} nats)",
          flush=True)
    print(f"    peak between = {peak_U:.6e} at t={peak_t:.3f}", flush=True)
    print(f"    BARRIER above the shallower endpoint = {barrier:+.2f} nats", flush=True)
    mono = bool(onp.all(onp.diff(U[(T >= 0) & (T <= 1)]) > 0) or
                onp.all(onp.diff(U[(T >= 0) & (T <= 1)]) < 0))
    print(f"    monotonic between the endpoints: {mono}"
          f"   -> {'ONE basin (no barrier)' if mono else 'two basins'}", flush=True)
    with open(OUT / f"barrier_scan_{RES_G}.json", "w") as fh:
        json.dump(dict(res=RES_G, box=BOX, n_p=CIP.N_P, buf=BUF, sigma=sigma,
                       u_truth=float(U[i_truth]), u_recon=float(U[i_rec]),
                       peak_t=peak_t, peak_u=peak_U, barrier_nats=float(barrier),
                       monotonic=mono, scan=rows), fh, indent=1)
    print(f"    total {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
