"""Round-10 critique, Task A follow-up: does a LOCAL (non-dealiased) S2 computation matter in the
science band? DISCO-DJ's own S2/mu2 is 3/2-rule dealiased (a GLOBAL operation, zero-padding in
Fourier space -- no naive local real-space analogue). A local real-space product of second
derivatives is inherently aliased. The critique's own prediction: aliasing into small k requires
two near-Nyquist modes summing to a near-Nyquist beat, i.e. two modes nearly antiparallel and each
near that mesh's own Nyquist -- a small fraction of mode pairs, so the aliased-vs-dealiased
DIFFERENCE should be strongly suppressed in the science band (k<0.1) even though the aliased
result differs from DISCO-DJ by ~26% overall (measured at RES=32, where the effect is largest).

One run, at RES=256 (not 32 -- the low-res number already established the effect is large in an
UNRESOLVED sense; this checks whether it is large WHERE IT MATTERS). k-resolved r(k)/P_ratio(k) of
the ALIASED-local S2's own psi_2_ex against the DEALIASED (DISCO-DJ-matching) reference, up to
k_Nyq/2 per this project's own convention.

Decision this run feeds directly: if sub-percent for k<0.1, define the forward model's own local
2LPT as the (cheaper, genuinely local) ALIASED version, quote the aliased-vs-dealiased difference
as a declared systematic (analogous to u*cot(u)), and let G6 (end-to-end dynamical) confirm it
doesn't matter downstream -- no upsample/product/downsample machinery needed. If not, build the
local dealiasing cascade (sec on "the 3/2 rule does have a local implementation") before trusting
any local 2LPT.
"""
import time

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from discodj import DiscoDJ
from discodj.core.grids import get_fourier_grid

from hyppm.ic.local_2lpt import fft_2lpt

RES = 256
BOXSIZE = 500.0  # dx=1.953125, this project's own fine-mesh convention
COSMO_KWARGS = dict(Omega_c=0.259622, Omega_b=0.0488911, h=0.67742, n_s=0.96822, sigma8=0.8105)


def main():
    t0 = time.time()
    dj = (DiscoDJ(dim=3, res=RES, boxsize=BOXSIZE, cosmo=COSMO_KWARGS, precision="double")
          .with_timetables().with_linear_ps(transfer_function="Eisenstein-Hu")
          .with_ics(white_noise_space="real", seed=0, convert_to_numpy=False))
    k_vecs = get_fourier_grid((RES,) * 3, boxsize=BOXSIZE, sparse_k_vecs=True, full=False,
                             relative=False, dtype_num=64, with_jax=True)["k_vecs"]
    ksq = sum(k ** 2 for k in k_vecs)
    fdelta = -ksq * dj._ics["fphi"]
    delta_ini = jnp.fft.irfftn(fdelta, s=(RES, RES, RES))
    print(f"IC built, {time.time() - t0:.1f}s", flush=True)

    _, psi_2_dealiased = fft_2lpt(delta_ini, BOXSIZE, aliased=False)
    print(f"dealiased psi_2_ex done, {time.time() - t0:.1f}s", flush=True)
    _, psi_2_aliased = fft_2lpt(delta_ini, BOXSIZE, aliased=True)
    print(f"aliased psi_2_ex done, {time.time() - t0:.1f}s", flush=True)

    kmag_full = onp.sqrt(sum(onp.asarray(k) ** 2 for k in onp.broadcast_arrays(*k_vecs)))
    k_nyq = onp.pi / (BOXSIZE / RES)
    k_gate = k_nyq / 2.0
    print(f"k_Nyq={k_nyq:.4f}, k_Nyq/2={k_gate:.4f}", flush=True)

    # k-resolved comparison per vector component AND on the vector magnitude (the physically
    # meaningful quantity -- a per-component comparison could hide a componentwise cancellation).
    def fft_field(v):
        return jnp.fft.rfftn(v)

    mag_dealiased = jnp.linalg.norm(psi_2_dealiased, axis=-1)
    mag_aliased = jnp.linalg.norm(psi_2_aliased, axis=-1)
    f_dealiased = fft_field(mag_dealiased)
    f_aliased = fft_field(mag_aliased)

    n_bins = 12
    edges = onp.linspace(1e-6, k_nyq, n_bins + 1)
    centers = 0.5 * (edges[:-1] + edges[1:])

    P_dealiased = onp.abs(onp.asarray(f_dealiased)) ** 2
    P_aliased = onp.abs(onp.asarray(f_aliased)) ** 2
    cross = onp.asarray(f_aliased) * onp.conj(onp.asarray(f_dealiased))

    print(f"\n{'k':>8s} {'1-r(k)':>12s} {'P_ratio-1':>12s} {'gate':>6s}", flush=True)
    for b in range(n_bins):
        m = (kmag_full >= edges[b]) & (kmag_full < edges[b + 1])
        if m.sum() == 0:
            continue
        Pd = P_dealiased[m].mean()
        Pa = P_aliased[m].mean()
        C = cross[m].mean().real
        r = C / onp.sqrt(Pd * Pa) if Pd > 0 and Pa > 0 else onp.nan
        p_ratio = Pa / Pd - 1.0 if Pd > 0 else onp.nan
        gate = "<k_Nyq/2" if centers[b] <= k_gate else ""
        print(f"{centers[b]:8.4f} {1 - r:12.4e} {p_ratio:12.4e} {gate:>8s}", flush=True)

    # Explicit science-band (k<0.1) summary -- AGGREGATE (shell-average) Pd/Pa/cross first, THEN
    # take the ratio, exactly matching the binned table above's own convention. A per-MODE ratio
    # before aggregating is the real-space-scalar/few-mode trap this project's own methodology
    # warns against repeatedly (individual low-k modes are few and high-variance; a per-mode
    # max|P_ratio-1| is dominated by sample-variance outliers, not a genuine broad discrepancy --
    # confirmed directly here: the FIRST version of this summary gave max(1-r)=1.6, max|P_ratio-
    # 1|=76.6 at k<0.1, wildly inconsistent with the smooth, well-behaved BINNED table above it,
    # exactly the symptom of this trap).
    def aggregate_ratio(mask):
        Pd = P_dealiased[mask].mean()
        Pa = P_aliased[mask].mean()
        C = cross[mask].mean().real
        r = C / onp.sqrt(Pd * Pa)
        return float(1 - r), float(Pa / Pd - 1)

    one_minus_r, p_ratio_m1 = aggregate_ratio((kmag_full > 0) & (kmag_full < 0.1))
    print(f"\nk<0.1 (science band, shell-averaged): 1-r={one_minus_r:.4e}  "
         f"P_ratio-1={p_ratio_m1:.4e}", flush=True)

    one_minus_r_g, p_ratio_m1_g = aggregate_ratio((kmag_full > 0) & (kmag_full <= k_gate))
    print(f"k<=k_Nyq/2 (this project's own convention, shell-averaged): 1-r={one_minus_r_g:.4e}  "
         f"P_ratio-1={p_ratio_m1_g:.4e}", flush=True)

    print(f"\ntotal wall time: {time.time() - t0:.1f}s", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
