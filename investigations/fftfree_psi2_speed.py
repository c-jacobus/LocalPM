"""psi_2 coarse Poisson at production settings (user plan, step B): dense K_B with 16 V-cycles (the
N3 benchmark's psi2 stage, 1.48 s) against the Tucker rank-12 kernel with 12 V-cycles (what the
delta/phi coarse level already uses). Reports warm time per variant, the compiled temporary size
(the 16.6 GiB allocation that needs XLA_PYTHON_CLIENT_ALLOCATOR=platform), a stage breakdown, and
accuracy: the variant against the dense one, and both against the exact FFT psi_2 on the same S2.

1 Gpc/h, 512^3, float32, the FFT-free S2 of the production chunk's noise (PRNGKey 0).

    CUDA_VISIBLE_DEVICES=0 XLA_PYTHON_CLIENT_ALLOCATOR=platform python investigations/fftfree_psi2_speed.py
"""
import json
import os
import sys
import time

import numpy as onp
import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from hyppm.ic import gauss_fit as gf, sepconv as sc, multilevel as ml, synthesis as sy, lpt2, restriction as rs  # noqa
from hyppm.ic.metrics import shell_stats_vec  # noqa: E402

RES, BOX = 512, 1000.0
DX = BOX / RES
REPO = os.path.join(os.path.dirname(__file__), "..")


def timed(f, *a, reps=3):
    r = jax.block_until_ready(f(*a))
    ts = []
    for _ in range(reps):
        t = time.perf_counter()
        r = jax.block_until_ready(f(*a))
        ts.append(time.perf_counter() - t)
    return r, float(onp.median(ts))


def temp_gib(f, *a):
    try:
        return f.lower(*a).compile().memory_analysis().temp_size_in_bytes / 2 ** 30
    except Exception:  # noqa: BLE001
        return float("nan")


def exact_psi2(S2):
    """psi_2_ex = grad(phi2), phi2 = -S2/k^2, spectral (host, float64)."""
    k1 = 2 * onp.pi * onp.fft.fftfreq(RES, d=DX)
    kz = 2 * onp.pi * onp.fft.rfftfreq(RES, d=DX)
    KX, KY, KZ = k1[:, None, None], k1[None, :, None], kz[None, None, :]
    K2 = KX ** 2 + KY ** 2 + KZ ** 2
    f = onp.fft.rfftn(S2.astype(onp.float64))
    phi = onp.where(K2 > 0, f / onp.where(K2 > 0, K2, 1), 0)      # -S2/k^2 * (-1): +S2/k^2 ...
    # DISCO-DJ convention: phi2 = -S2/k^2 in the sense grad^2 phi2 = S2 -> phi2_hat = -S2_hat/k^2
    phi = -phi
    return onp.stack([onp.fft.irfftn(1j * Kc * phi, s=S2.shape) for Kc in (KX, KY, KZ)])


def main():
    pk = gf.load_pk()
    fd, fp = gf.fits_from_ledger(0.25, key="G1_profile")
    spec = sc.make_spec(fd, fp)
    co = dict(rmax=200.0, dr=6.0, screen_min=5.0, poles_per_decade=3, corner_weight=0.3,
              k_max=onp.pi / (4 * DX))
    cd = ml.fit_coarse("delta", fd, fp, pk, **co)
    cp = ml.fit_coarse("phi", fd, fp, pk, **co)
    f2 = lpt2.fit_poisson(DX)
    pspec = lpt2.poisson_spec(f2)
    c2 = lpt2.fit_poisson_coarse(f2, pk)
    ttaps = lpt2.tidal_taps(DX)
    dtaps = sy.deriv_taps(DX, 0.5 * onp.pi / DX)
    eps = jax.random.normal(jax.random.PRNGKey(0), (RES,) * 3, jnp.float64).astype(jnp.float32)
    fine = jax.jit(lambda e: sc.synthesize_periodic(e, spec, fields=("psi",))["psi"])(eps)
    lo = jax.jit(lambda e: rs.restrict(e, "coif3", 2))(eps)
    cpl = jax.jit(lambda x: ml.apply_coarse(x, cp, 12, kernel_rank=12))(lo)
    phic = jax.jit(lambda c: rs.prolong_dual(c, "coif3", 2, (RES,) * 3))(cpl)
    psi1 = fine + jnp.stack([sy.periodic_deriv(phic, dtaps, a) for a in range(3)])
    del fine, lo, cpl, phic, eps
    S2 = jax.jit(lambda p: lpt2.s2_from_tidal(lpt2.tidal_from_psi(p, ttaps)))(psi1)
    del psi1
    S2 = jax.block_until_ready(S2)
    ref = exact_psi2(onp.asarray(S2))
    out = {}
    variants = {"dense_ncyc16": dict(n_cycles=16, kernel_rank=None),
                "tucker12_ncyc12": dict(n_cycles=12, kernel_rank=12),
                "tucker12_ncyc16": dict(n_cycles=16, kernel_rank=12),
                "dense_ncyc12": dict(n_cycles=12, kernel_rank=None)}
    res = {}
    for name, kw in variants.items():
        f = jax.jit(lambda s, kw=kw: lpt2.psi2_periodic(s, pspec, c2, dtaps, **kw))
        tg = temp_gib(f, S2)
        r, t = timed(f, S2)
        res[name] = onp.asarray(r, onp.float64)
        st = shell_stats_vec(res[name], ref, DX, nbins=12)
        out[name] = dict(time_s=t, temp_gib=tg,
                         vs_exact_max_dP=float(max(abs(onp.array(st["P_ratio"]) - 1)[:10])),
                         vs_exact_max_1mr=float(max(st["one_minus_r"][:10])))
        print(f"{name:16s} {t:.3f} s, temp {tg:.2f} GiB | vs exact FFT psi2 (k <= 0.65 kNyq-ish): "
              f"|dP| {out[name]['vs_exact_max_dP']:.1e}, 1-r {out[name]['vs_exact_max_1mr']:.1e}", flush=True)
    base = res["dense_ncyc16"]
    for name in variants:
        out[name]["rel_rms_vs_dense16"] = float(onp.sqrt(((res[name] - base) ** 2).mean() / (base ** 2).mean()))
    # stage breakdown for the tucker12_ncyc12 variant
    Sm = S2 - jnp.mean(S2)
    stages = {
        "fine_dog": jax.jit(lambda s: sc.synthesize_periodic(s, pspec, fields=("psi",))["psi"]),
        "restrict": jax.jit(lambda s: rs.restrict(s, "coif3", 2)),
    }
    _, stages_t = {}, {}
    _, stages_t["fine_dog"] = timed(stages["fine_dog"], Sm)
    slo, stages_t["restrict"] = timed(stages["restrict"], Sm)
    for nm, kw in (("coarse_dense16", dict(n_cycles=16)), ("coarse_tucker12_12", dict(n_cycles=12, kernel_rank=12))):
        c, stages_t[nm] = timed(jax.jit(lambda x, kw=kw: ml.apply_coarse(x, c2, **kw)), slo)
    cf, stages_t["prolong"] = timed(jax.jit(lambda c: rs.prolong_dual(c, "coif3", 2, (RES,) * 3)), c)
    _, stages_t["deriv"] = timed(jax.jit(lambda u: jnp.stack([sy.periodic_deriv(u, dtaps, a) for a in range(3)])), cf)
    print("stages (s):", {k: round(v, 3) for k, v in stages_t.items()}, flush=True)
    out["stages_s"] = stages_t
    for name in variants:
        print(f"{name}: rel rms vs dense16 {out[name]['rel_rms_vs_dense16']:.1e}")
    with open(f"{REPO}/results/ic_gate_psi2_speed.json", "w") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
