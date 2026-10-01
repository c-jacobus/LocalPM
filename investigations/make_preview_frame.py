"""Build a single converged RES=128 frame for the 2x2 figure, from an already-finished run's
saved final field -- so the layout can be critiqued at the real configuration without waiting
for a live run to write its output.

Reconstructs the truth and the fit at that run's final `(s, k_max)`, computes the k-binned
P(k) ratio and r(k) for both the late-time and the initial field with the SAME shell-aggregate-
then-ratio convention the runner uses, and writes a one-frame `meta.json`/`frames.npz` pair that
`heft_smooth_ns_render2.py` consumes unchanged.
"""
import json
import sys
from pathlib import Path

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from hyppm.inference import heft_common as hc
from hyppm.inference.heft_prior import build_whitening_heft
from hyppm.inference.heft_p3_1_bias_vs_phase import ARMS
from hyppm.inference.heft_p3_1_map_improve import hermitian_weight
from heft_smooth_ns_movie import make_forward_at_s, BOX, RES, TRUE_BIAS, TRUE_DISP
from discodj.core.grids import get_fourier_grid

SRC = Path(sys.argv[1])
OUT = Path(sys.argv[2])
N_S = float(sys.argv[3]) if len(sys.argv) > 3 else 8.0
K_MAX = float(sys.argv[4]) if len(sys.argv) > 4 else None


def main():
    src_meta = json.loads((SRC / "meta.json").read_text())
    z = onp.load(SRC / "frames.npz")
    x_fin = jnp.asarray(z["x_final"])
    n_bar = src_meta["n_bar"]
    k_max = K_MAX if K_MAX is not None else src_meta["k_max"]
    dx = BOX / RES
    lam = onp.pi / (2 * dx)

    cosmo = hc.build_cosmo()
    fwd = make_forward_at_s(cosmo, RES, BOX, hc.A_INI, 1.0, lam, src_meta["n_q"], int(N_S))
    s2x, x2s, log_prior, draw = build_whitening_heft(RES, BOX, hc.QUIJOTE_COSMO_KWARGS)
    x_true = s2x(draw(onp.random.default_rng(0))).at[0, 0, 0].set(0.0)
    s_true = x2s(x_true)
    d_clean, d_clean_real = jax.lax.stop_gradient(
        fwd(s_true, TRUE_BIAS, TRUE_DISP, N_S, with_real=True))
    noise_var = 1.0 / (n_bar * dx ** 3)
    d_target = d_clean + jnp.asarray(onp.random.default_rng(12345).normal(
        scale=onp.sqrt(noise_var), size=d_clean.shape))
    f3s, f3r = jax.lax.stop_gradient(
        fwd(x2s(x_fin), TRUE_BIAS, TRUE_DISP, N_S, with_real=True))
    fit3, fit3r = onp.asarray(f3s), onp.asarray(f3r)

    kv = get_fourier_grid((RES,) * 3, boxsize=BOX, sparse_k_vecs=True, full=False,
                          relative=False, dtype_num=64, with_jax=False)["k_vecs"]
    kmag = onp.sqrt(sum(k ** 2 for k in onp.broadcast_arrays(*kv)))
    w_H = hermitian_weight((RES, RES, RES // 2 + 1))
    k_corner = onp.pi * RES / BOX
    edges = onp.geomspace(2 * onp.pi / BOX * 0.999, onp.sqrt(3.0) * k_corner * 1.001, 23)
    idx = onp.digitize(kmag.ravel(), edges) - 1
    ok = (idx >= 0) & (idx < len(edges) - 1)
    wi, ii = w_H.ravel()[ok], idx[ok]
    nb = onp.bincount(ii, weights=wi, minlength=len(edges) - 1)
    cen = onp.sqrt(edges[:-1] * edges[1:])

    def ratios(a, b):
        pa = onp.bincount(ii, weights=wi * onp.abs(a) ** 2, minlength=len(edges) - 1)
        pb = onp.bincount(ii, weights=wi * onp.abs(b) ** 2, minlength=len(edges) - 1)
        xr = onp.bincount(ii, weights=wi * onp.real(a * onp.conj(b)), minlength=len(edges) - 1)
        g = (nb > 0) & (pa > 0) & (pb > 0)
        return (onp.where(g, pa / onp.where(pb > 0, pb, 1), onp.nan),
                onp.where(g, xr / onp.sqrt(onp.where(g, pa * pb, 1)), onp.nan))

    pr_l, r_l = ratios(onp.fft.rfftn(fit3).ravel()[ok],
                       onp.fft.rfftn(onp.asarray(d_clean)).ravel()[ok])
    pr_i, r_i = ratios(onp.asarray(x2s(x_fin)).ravel()[ok], onp.asarray(s_true).ravel()[ok])

    def cl(v):
        return [None if not onp.isfinite(q) else float(q) for q in v]

    OUT.mkdir(parents=True, exist_ok=True)
    zc = yc = RES // 2
    onp.savez_compressed(OUT / "frames.npz",
                         truth=onp.asarray(d_clean)[:, :, zc].astype(onp.float32),
                         data=onp.asarray(d_target)[:, :, zc].astype(onp.float32),
                         f0=fit3[:, :, zc].astype(onp.float32),
                         truth_real=onp.asarray(d_clean_real)[:, :, zc].astype(onp.float32),
                         g0=fit3r[:, :, zc].astype(onp.float32),
                         truth_los=onp.asarray(d_clean)[:, yc, :].astype(onp.float32),
                         truth_real_los=onp.asarray(d_clean_real)[:, yc, :].astype(onp.float32),
                         h0=fit3[:, yc, :].astype(onp.float32),
                         j0=fit3r[:, yc, :].astype(onp.float32))
    m = dict(src_meta)
    m["k_corner"] = float(k_corner)
    m["kb_cen"] = [float(v) for v in cen]
    m["meta"] = [{"it": len(z.files), "s": float(N_S), "n_g": RES, "k_max": float(k_max),
                  "n_s": float(N_S), "nlp": float(src_meta["meta"][-1]["nlp"]),
                  "cos": src_meta["meta"][-1]["cos"], "med": src_meta["meta"][-1]["med"],
                  "pk_late": cl(pr_l), "r_late": cl(r_l),
                  "pk_ini": cl(pr_i), "r_ini": cl(r_i)}]
    (OUT / "meta.json").write_text(json.dumps(m, indent=1))
    print(f"wrote {OUT}  (1 frame, s={N_S}, k_max={k_max:.4f})")
    print(f"  late-time r(k): " + " ".join(
        f"{v:.2f}" for v in r_l[onp.isfinite(r_l)][:12]))
    print(f"  initial   r(k): " + " ".join(
        f"{v:.2f}" for v in r_i[onp.isfinite(r_i)][:12]))


if __name__ == "__main__":
    main()
