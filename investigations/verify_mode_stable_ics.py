"""Verify DISCO-DJ's own built-in mechanism for cross-resolution-consistent initial conditions
before trusting it for a real multiscale comparison: `with_ics(white_noise_space="fourier",
k_order_fourier="stable", enforce_mode_stability=True)`. Per `discodj/ics/grf.py`'s own docstring,
"stable" ordering sorts Fourier modes from large to small scales in a way that's "stable when
increasing resolution" -- mode #i is the SAME physical k-mode regardless of resolution -- but this
needs a sequentially-consistent RNG too, which is what `enforce_mode_stability=True` switches to
(numpy's legacy RandomState, a genuine sequential stream, instead of JAX's own counter-based PRNG,
which grf.py explicitly warns has "no sequential equivalence guarantee").

First attempt compared DISCO-DJ's own internal `fphi` (Fourier-space potential) directly across
resolutions and found a large, but perfectly explicable, mismatch: `fphi` carries a resolution-
dependent normalization (`norm_fac = (res/boxsize)**dim`) baked in by `generate_grf_core`, so
comparing it raw is comparing apples designed to look different, not a real inconsistency. This
version compares the actual DENSITY CONTRAST FIELD in real space instead (`dj.get_delta_from_phi`),
downsampling the higher-resolution field to the lower one's own grid via a direct Fourier
truncation + smaller inverse transform (no DISCO-DJ-internal normalization convention involved).
"""
import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from discodj import DiscoDJ

BOXSIZE = 1000.0
SEED = 0
COSMO_KWARGS = dict(Omega_c=0.259622, Omega_b=0.0488911, h=0.67742, n_s=0.96822, sigma8=0.8105)


def build_delta(res):
    dj = DiscoDJ(dim=3, res=res, boxsize=BOXSIZE, cosmo=COSMO_KWARGS, precision="double")
    dj = (dj.with_timetables().with_linear_ps(transfer_function="Eisenstein-Hu")
            .with_ics(white_noise_space="fourier", k_order_fourier="stable",
                     enforce_mode_stability=True, seed=SEED, convert_to_numpy=False))
    fphi = dj._ics["fphi"]
    phi = jnp.fft.irfftn(fphi, s=(res, res, res))
    delta = dj.get_delta_from_phi(phi)
    return onp.asarray(delta)


def downsample_via_fourier_truncation(field_fine, res_coarse):
    """Truncate field_fine's own Fourier representation to res_coarse's own k-range, then
    inverse-transform directly at that smaller size -- the standard, normalization-safe way to
    get "the same low-k content on a coarser grid" without any resolution-dependent convention
    baked into an intermediate representation."""
    f = onp.fft.rfftn(field_fine)
    nyq = res_coarse // 2
    # last axis (rfft): keep [0, nyq]; other two axes: keep [0, nyq] and [-nyq+1, -1] (negative freqs)
    f_trunc = onp.zeros((res_coarse, res_coarse, nyq + 1), dtype=f.dtype)
    pos = onp.arange(0, nyq + 1)
    neg = onp.arange(-(nyq - 1), 0)
    idx_full = onp.concatenate([pos, neg + res_coarse])  # indices into the coarse-grid axis
    idx_src_full = onp.concatenate([pos, neg + field_fine.shape[0]])  # matching indices into the fine grid
    f_trunc[onp.ix_(idx_full, idx_full, onp.arange(nyq + 1))] = f[onp.ix_(idx_src_full, idx_src_full, onp.arange(nyq + 1))]
    return onp.fft.irfftn(f_trunc, s=(res_coarse, res_coarse, res_coarse))


def main():
    res_a, res_b = 64, 96
    print(f"=== Building delta at res={res_a} and res={res_b}, same seed, stable+mode-stable ICs ===")
    delta_a = build_delta(res_a)
    delta_b = build_delta(res_b)

    delta_b_downsampled = downsample_via_fourier_truncation(delta_b, res_a)

    diff = delta_a - delta_b_downsampled
    rel = float(onp.linalg.norm(diff) / onp.linalg.norm(delta_a))
    corr = float(onp.corrcoef(delta_a.ravel(), delta_b_downsampled.ravel())[0, 1])
    print(f"rel diff (delta_a vs downsampled delta_b) = {rel:.4e}")
    print(f"pearson correlation = {corr:.6f}")
    print(f"std(delta_a)={delta_a.std():.4f}  std(delta_b_downsampled)={delta_b_downsampled.std():.4f}")

    # Also compare a FEW individual low-k Fourier modes directly, for a cleaner diagnostic
    fa = onp.fft.rfftn(delta_a)
    fb_ds = onp.fft.rfftn(delta_b_downsampled)
    print("\nA few individual low-k mode comparisons (delta_a vs downsampled delta_b):")
    for (kx, ky, kz) in [(1, 0, 0), (0, 1, 0), (2, 1, 0), (3, 2, 1)]:
        va, vb = fa[kx, ky, kz], fb_ds[kx, ky, kz]
        print(f"  k=({kx},{ky},{kz}): a={va:.4e}  b_downsampled={vb:.4e}  ratio={abs(va)/max(abs(vb),1e-30):.4f}")


if __name__ == "__main__":
    main()
