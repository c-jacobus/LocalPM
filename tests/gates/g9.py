"""Gate G9 -- cost (FFT_FREE_IC_LPT.md sec 4/G9). Tests P9 (per-chunk wall clock 50-100 ms at
~554^3 on one H100; this node has A100-40GB, so the number is reported as measured on A100).

Measured, float32, warm (compile excluded), median of repeats:
  * fine synthesis of one chunk: 1 Gpc/h core (512^3 at h = 1.953) + the operator's own halo,
    delta + Psi, both 1D-pass implementations ("slices" = production, "xla_conv" = cuDNN);
  * the coarse level per (1 Gpc/h)^3: coif3 restriction F = 4, the multigrid + kernel operator for
    delta and phi, dual prolongation, fine-grid derivative -- run on a 1 Gpc/h periodic box;
  * compiled peak temp memory of the fine chunk (XLA memory_analysis).
Strong/weak multi-GPU scaling of the coarse level is not measured (no sharded coarse level exists
yet); recorded as not done.

    CUDA_VISIBLE_DEVICES=0 python tests/gates/g9.py
"""
import os
import sys
import time

import numpy as onp
import jax
import jax.numpy as jnp

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from hyppm.ic import gauss_fit as gf, sepconv as sc, multilevel as ml, restriction as rs, synthesis as sy  # noqa
from hyppm.ic.ledger import record  # noqa: E402

CORE = int(os.environ.get("G9_CORE", 512))
REPS = 5


def timeit(f, *a):
    out = f(*a)
    jax.block_until_ready(out)
    ts = []
    for _ in range(REPS):
        t = time.perf_counter()
        jax.block_until_ready(f(*a))
        ts.append(time.perf_counter() - t)
    return float(onp.median(ts))


def main():
    pk = gf.load_pk()
    fd, fp = gf.fits_from_ledger(0.25, key="G1_profile")
    spec = sc.make_spec(fd, fp)
    H = spec.halo
    n_in = CORE + 2 * H
    out = dict(core=CORE, halo=H, n_in=n_in, passes=spec.n_passes,
               sigmas=list(spec.sigmas))
    eps = jax.random.normal(jax.random.PRNGKey(0), (n_in,) * 3, jnp.float32)
    for impl in ["slices", "xla_conv"]:
        orig = sc.conv1d_valid
        sc.conv1d_valid = (lambda x, t, a, impl=None, _o=orig, _i=impl: _o(x, t, a, impl=_i))
        f = jax.jit(lambda e: sc.synthesize_fine(e, spec, H))
        try:
            mem = f.lower(eps).compile().memory_analysis()
            tmp = getattr(mem, "temp_size_in_bytes", None)
            t = timeit(f, eps)
            out[f"fine_{impl}"] = dict(seconds=t, temp_GiB=(tmp / 2 ** 30 if tmp else None))
            print(f"fine chunk {n_in}^3 -> {CORE}^3, {impl}: {1e3 * t:.1f} ms, temp "
                  f"{tmp / 2 ** 30 if tmp else float('nan'):.2f} GiB", flush=True)
        except Exception as e:  # noqa: BLE001
            out[f"fine_{impl}"] = dict(error=str(e)[:300])
            print(impl, "failed:", str(e)[:200], flush=True)
        sc.conv1d_valid = orig
        del f
    # coarse level for one (1 Gpc/h)^3 periodic box
    cd = ml.fit_coarse("delta", fd, fp, pk, rmax=200.0, dr=6.0, k_max=onp.pi / (4 * spec.h),
                       screen_min=5.0, poles_per_decade=3, corner_weight=0.3)
    cp = ml.fit_coarse("phi", fd, fp, pk, rmax=200.0, dr=6.0, k_max=onp.pi / (4 * spec.h),
                       screen_min=5.0, poles_per_decade=3, corner_weight=0.3)
    n = 512
    e = jax.random.normal(jax.random.PRNGKey(1), (n,) * 3, jnp.float32)
    dtaps = sy.deriv_taps(spec.h, 0.5 * onp.pi / spec.h)
    R = jax.jit(lambda x: rs.restrict(x, "coif3", 2))
    elo = R(e)
    Cd = jax.jit(lambda x: ml.apply_coarse(x, cd, 16))
    Cp = jax.jit(lambda x: ml.apply_coarse(x, cp, 16))
    Pr = jax.jit(lambda c: rs.prolong_dual(c, "coif3", 2, (n,) * 3))
    D = jax.jit(lambda u: jnp.stack([sy.periodic_deriv(u, dtaps, a) for a in range(3)]))
    conv_only = jax.jit(lambda x: ml.conv_kernel_periodic(x - x.mean(), cd.kernel))
    tr = timeit(R, e)
    tcd = timeit(Cd, elo)
    tcp = timeit(Cp, elo)
    tconv = timeit(conv_only, elo)
    phic = Pr(Cp(elo))
    tp = timeit(Pr, elo)
    td = timeit(D, phic)
    out["coarse_per_Gpc3"] = dict(restrict=tr, coarse_delta=tcd, coarse_phi=tcp,
                                  kernel_conv_one_field=tconv, prolong_one_field=tp,
                                  derivative_3comp=td,
                                  total=tr + tcd + tcp + 2 * tp + td,
                                  poles=len(cd.poles), n_cycles=16, kernel=list(cd.kernel.shape))
    print("coarse per (1 Gpc/h)^3:", {k: (round(1e3 * v, 1) if isinstance(v, float) else v)
                                     for k, v in out["coarse_per_Gpc3"].items()}, "(ms)", flush=True)
    record("G9", dict(prediction="P9: per-chunk wall clock 50-100 ms at 554^3 on one H100",
                      device=str(jax.devices()[0].device_kind), dtype="float32", measured=out,
                      not_done="multi-GPU strong/weak scaling of the coarse level"))


if __name__ == "__main__":
    main()
