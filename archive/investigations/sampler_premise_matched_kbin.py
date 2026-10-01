"""Task B follow-up: converts the confounded RES=16-vs-RES=64 tau_int_ratio comparison into a
controlled one. The round-10 RES=16 rerun and the RES=64 granularity run both average tau_int
over 5 k-bins spanning `k_F` to that RUN's OWN `k_Nyq` -- but `k_Nyq` scales with resolution at
fixed `BOXSIZE`, so the two "mean over 5 bins" numbers average over DIFFERENT physical k ranges,
not the same one (RES=64's own k_Nyq is 4x RES=16's). This reruns RES=64's arm R + arm L (4^3
blocks only -- the expensive 8^3 arm was already shown impractical, see RESULTS.md) with the SAME
already-tuned step size (3e-4, from the prior run's own pilot), and additionally reduces tau_int
over k-bins restricted to k<=k_Nyq(RES=16) (~0.503), matching the RES=16 run's own physical range,
so the two numbers are now comparable.
"""
import functools
import json
import time
from pathlib import Path

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from discodj.core.grids import get_fourier_grid

from hyppm.inference.sampler_premise_forward import get_forward
from hyppm.inference.sampler_premise_posterior import make_log_posterior
from sampler_premise_hmc import run_chain_full, run_chain_blocks, make_block_masks

RESULTS_DIR = Path("/global/u1/c/cjacobus/LocalPM/results")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

RES = 64
RES_16 = 16  # the OTHER resolution's own k_Nyq sets the matched upper bin edge
BOXSIZE = 100.0
N_P = 4
K_F = 2 * onp.pi / BOXSIZE
K_NYQ_16 = onp.pi * RES_16 / BOXSIZE  # ~0.5027 -- the physical range the RES=16 run's own 5 bins
                                     # already cover exactly (its own Nyquist)

N_ITERS_R = 300
N_SWEEPS_L = 25
BURN_FRAC = 0.2
N_LEAP = 3
STEP = 3.0e-4  # reused directly from the prior run's own pilot (same problem/noise setup)


def build_problem(noise_frac, seed=0):
    key = jax.random.PRNGKey(seed)
    key, k1, k2 = jax.random.split(key, 3)
    forward = get_forward(RES, BOXSIZE, N_P)
    delta_true = jax.random.normal(k1, (RES, RES, RES), dtype=jnp.float64) * 0.05
    data_clean = forward(delta_true)
    noise_std = noise_frac * float(jnp.std(data_clean))
    data = data_clean + noise_std * jax.random.normal(k2, data_clean.shape, dtype=jnp.float64)
    log_post, log_prior, log_lik, _ = make_log_posterior(RES, BOXSIZE, N_P, data, noise_std)
    return log_post, delta_true, data, noise_std, key


def kbin_power_trace(xs, boxsize=BOXSIZE, n_bins=5, k_hi=None):
    """Same as the other scripts' own helper, but with an explicit upper edge -- so the SAME
    RES=64 chain can be reduced BOTH ways (native k_Nyq(64), and matched to k_Nyq(16))."""
    res = xs.shape[-1]
    k_vecs = get_fourier_grid((res,) * 3, boxsize=boxsize, sparse_k_vecs=True, full=False,
                             relative=False, dtype_num=64, with_jax=False)["k_vecs"]
    kmag = onp.sqrt(sum(k ** 2 for k in onp.broadcast_arrays(*k_vecs)))
    k_nyq_native = onp.pi * res / boxsize
    edges = onp.linspace(K_F, k_hi if k_hi is not None else k_nyq_native, n_bins + 1)
    centers = 0.5 * (edges[:-1] + edges[1:])
    fxs = onp.fft.rfftn(onp.asarray(xs), axes=(1, 2, 3))
    power_modes = onp.abs(fxs) ** 2
    binned = onp.zeros((xs.shape[0], n_bins))
    for b in range(n_bins):
        m = (kmag >= edges[b]) & (kmag < edges[b + 1])
        if m.sum() > 0:
            binned[:, b] = power_modes[:, m].mean(axis=1)
    return centers, binned


def integrated_autocorr_time(x, c=5.0):
    x = onp.asarray(x, dtype=onp.float64)
    n = x.size
    x = x - x.mean()
    if onp.allclose(x, 0):
        return 1.0
    f = onp.fft.fft(x, n=2 * n)
    acf = onp.fft.ifft(f * onp.conj(f))[:n].real
    acf /= acf[0]
    taus = 2.0 * onp.cumsum(acf) - 1.0
    window = onp.arange(1, n + 1)
    valid = window < c * taus
    idx = onp.argmax(~valid) if onp.any(~valid) else n - 1
    idx = max(idx, 1)
    return float(max(taus[idx], 0.5))


def tau_int_both_ways(xs, burn_frac=BURN_FRAC):
    n0 = int(burn_frac * xs.shape[0])
    kc_native, pw_native = kbin_power_trace(xs[n0:])
    tau_native = [integrated_autocorr_time(pw_native[:, b]) for b in range(pw_native.shape[1])]
    kc_matched, pw_matched = kbin_power_trace(xs[n0:], k_hi=K_NYQ_16)
    tau_matched = [integrated_autocorr_time(pw_matched[:, b]) for b in range(pw_matched.shape[1])]
    return (kc_native.tolist(), tau_native), (kc_matched.tolist(), tau_matched)


def main():
    t0 = time.time()
    print(f"=== Matched-k-bin re-reduction, RES={RES} vs RES_16={RES_16} (k_Nyq_16={K_NYQ_16:.4f}) ===",
         flush=True)
    log_post, delta_true, data, noise_std, key = build_problem(noise_frac=0.3)
    x0 = delta_true
    print(f"noise_std={noise_std:.4e}  log_post(x0=true)={float(log_post(x0)):.1f}", flush=True)

    keyR = jax.random.fold_in(key, 1)
    fnR = jax.jit(functools.partial(run_chain_full, log_post_fn=log_post, n_leap=N_LEAP,
                                    n_iters=N_ITERS_R))
    t1 = time.time()
    xsR, accsR, logpsR = fnR(keyR, x0, step_size=STEP)
    xsR.block_until_ready()
    print(f"Arm R done, wall={time.time() - t1:.1f}s accept={float(jnp.mean(accsR.astype(jnp.float64))):.3f}",
         flush=True)
    (kc_n, tauR_native), (kc_m, tauR_matched) = tau_int_both_ways(onp.asarray(xsR))
    print(f"  tau_int native (k_Nyq_64): {tauR_native}", flush=True)
    print(f"  tau_int matched (k<=k_Nyq_16): {tauR_matched}", flush=True)

    keyL = jax.random.fold_in(key, 11)
    masks = make_block_masks(RES, 4)
    fnL = jax.jit(functools.partial(run_chain_blocks, log_post_fn=log_post, n_leap=N_LEAP,
                                    n_sweeps=N_SWEEPS_L, masks=masks))
    t1 = time.time()
    xsL, accsL, logpsL = fnL(keyL, x0, step_size=STEP)
    xsL.block_until_ready()
    print(f"Arm L (4^3) done, wall={time.time() - t1:.1f}s accept={float(jnp.mean(accsL)):.3f}",
         flush=True)
    (_, tauL_native), (_, tauL_matched) = tau_int_both_ways(onp.asarray(xsL))
    print(f"  tau_int native (k_Nyq_64): {tauL_native}", flush=True)
    print(f"  tau_int matched (k<=k_Nyq_16): {tauL_matched}", flush=True)

    import statistics as st
    ratio_native = st.mean(tauL_native) / st.mean(tauR_native)
    ratio_matched = st.mean(tauL_matched) / st.mean(tauR_matched)
    print(f"\ntau_int_ratio (native, k_Nyq_64 bins): {ratio_native:.4f}", flush=True)
    print(f"tau_int_ratio (MATCHED, k<=k_Nyq_16 bins): {ratio_matched:.4f}", flush=True)
    print(f"(for reference, RES=16's own L_4 tau_int_ratio was 0.257 -- round-10 rerun, same "
         f"k<=k_Nyq_16 range by construction, since that run's own bins already stop at ITS "
         f"native k_Nyq)", flush=True)

    result = {"res": RES, "res_16": RES_16, "k_nyq_16": K_NYQ_16, "step": STEP,
             "R_native": {"k_centers": kc_n, "tau_int": tauR_native},
             "R_matched": {"k_centers": kc_m, "tau_int": tauR_matched},
             "L4_native": {"tau_int": tauL_native}, "L4_matched": {"tau_int": tauL_matched},
             "tau_int_ratio_native": ratio_native, "tau_int_ratio_matched": ratio_matched,
             "reference_res16_L4_ratio": 0.257}
    with open(RESULTS_DIR / "sampler_premise_matched_kbin.json", "w") as f:
        json.dump(result, f, indent=2)
    print(f"\ntotal wall time: {time.time() - t0:.1f}s", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
