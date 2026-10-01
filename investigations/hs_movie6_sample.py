"""Two sample frames for the 6-panel movie, built with the runner's own snapshot code before the
movie run finishes: the prior-draw START at s = 1 (halos not yet formed), and the FINAL iterate of
the finished `tslavedfull` run. Writes a run-directory in the runner's exact frames/meta format,
so `hs_collapse_anneal_movie6.py` renders it unchanged."""
import json
from pathlib import Path

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
from discodj.core.grids import get_fourier_grid

from hyppm.inference import heft_common as hc
from hyppm.inference.heft_prior import build_whitening_heft
from hyppm.inference.heft_p3_1_map import rAcosdphi_by_kshell
from hyppm.inference.heft_p3_1_map_improve import smoothstep_taper
from hyppm.inference.ladder_schedule import kmax_for_ngrid
from hyppm.tracer import hs_collapse_anneal as A

OUT = Path("/pscratch/sd/c/cjacobus/hyppm_runs/hs_collapse_anneal_movie6_sample")
SRC = Path("/pscratch/sd/c/cjacobus/hyppm_runs/hs_collapse_anneal_tslavedfull")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    RES, BOX = A.RES, A.BOX
    dx = BOX / RES
    cosmo = hc.build_cosmo()
    B, tau, masses, bvec, sig_los, gamma = A.load_collapse_config()
    fwd = A.make_collapse_forward_at_s(cosmo, RES, BOX, hc.A_INI, 1.0, 8, B, tau, sig_los)
    s2x, x2s, log_prior, draw = build_whitening_heft(RES, BOX, hc.QUIJOTE_COSMO_KWARGS)
    x_true = s2x(draw(onp.random.default_rng(0))).at[0, 0, 0].set(0.0)
    s_true = x2s(x_true)
    kv = get_fourier_grid((RES,) * 3, boxsize=BOX, sparse_k_vecs=True, full=False,
                          relative=False, dtype_num=64, with_jax=False)["k_vecs"]
    kmag = onp.sqrt(sum(k ** 2 for k in onp.broadcast_arrays(*kv)))
    k_edges = onp.geomspace(2 * onp.pi / BOX, onp.pi * RES / BOX * 1.001, 6)
    k_cap = float(kmax_for_ngrid(RES, BOX))
    k_corner = onp.pi * RES / BOX
    noise_var = 1.0 / (3.0e-4 * dx ** 3)
    d_clean, rho_m = jax.lax.stop_gradient(fwd(s_true, bvec, None, 8.0, with_matter=True))
    d_target = d_clean + jnp.asarray(onp.random.default_rng(12345).normal(
        scale=onp.sqrt(noise_var), size=d_clean.shape))
    D_data, D_clean = jnp.fft.rfftn(d_target), jnp.fft.rfftn(d_clean)
    yc = RES // 2
    Y0, Y1 = yc - 2, yc + 3

    def slabxz(a):
        return onp.asarray(a)[:, Y0:Y1, :].mean(axis=1).astype(onp.float32)

    def smooth(fh, km):
        return jnp.fft.irfftn(fh * jnp.asarray(smoothstep_taper(kmag, km, 6.0)),
                              s=(RES, RES, RES))

    x0 = s2x(draw(onp.random.default_rng(7))).at[0, 0, 0].set(0.0)
    xf = jnp.asarray(onp.load(SRC / "frames.npz")["x_final"])
    frames = [("start (prior draw)", -1, x0, 1.0, k_cap / 8.0),
              ("final, tslavedfull", 199, xf, 8.0, k_corner)]
    store, meta = {}, []
    for i, (lab, it, xx, s, km) in enumerate(frames):
        f3s, rho_s = jax.lax.stop_gradient(fwd(x2s(xx), bvec, None, s, with_matter=True))
        store[f"six_ic{i}"] = slabxz(jnp.fft.irfftn(x2s(xx), s=(RES,) * 3))
        store[f"six_dm{i}"] = slabxz(rho_s)
        store[f"six_graw{i}"] = slabxz(f3s)
        store[f"six_gsm{i}"] = slabxz(smooth(jnp.fft.rfftn(f3s), km))
        store[f"six_dsm{i}"] = slabxz(smooth(D_data, km))
        store[f"six_tsm{i}"] = slabxz(smooth(D_clean, km))
        tbl = rAcosdphi_by_kshell(x2s(xx), s_true, kmag, k_edges)
        meta.append({"it": it, "s": s, "k_max": km, "cos": [float(t[5]) for t in tbl],
                     "label": lab})
        print(f"  {lab}: s={s} k_max={km:.4f}  cos=" + " ".join(f"{t[5]:+.3f}" for t in tbl),
              flush=True)
    onp.savez_compressed(OUT / "frames.npz",
                         six_truth_ic=slabxz(jnp.fft.irfftn(s_true, s=(RES,) * 3)),
                         six_truth_dm=slabxz(rho_m), **store)
    (OUT / "meta.json").write_text(json.dumps(
        {"boxsize": BOX, "dx": dx, "mode": "sample frames", "k_edges": list(map(float, k_edges)),
         "meta": meta}, indent=1))
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
