"""Phase 0 item 3 + the per-evaluation cost (P3M_HALO_CORRECTION_DESIGN.md secs 3.2, 5): on a harness state dump (lattice-indexed
(RES, RES, RES, 6): x, pi at z = 0), evaluate the stencil correction dA for several softenings and report
  * the impulse ratio beta_n |dA| / |pi| over the windowed set for M = 1, 2, 4, 8 sub-kicks (b_m = beta_n / M), at the last step's
    beta and at step K+1's;
  * momentum conservation of the windowed stencil (|sum dA| / sum |dA|);
  * the compiled time of one dA evaluation and of its VJP (autodiff, checkpointed offset body) at this lattice size, and at a
    C = 256 + 24 chunk's L = 304 and a C = 512 + 24 chunk's L = 560 on the same positions (crops), float32.

    PP_STATE=/path/state.npy PP_EPS_LIST=0.15,0.3,0.6 python pp_phase0_impulse.py
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as onp
import jax
import jax.numpy as jnp

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from hyppm.gravity import pp as PPM   # noqa: E402

RES, BOX = 512, 1000.0
DX = BOX / RES
STATE = os.environ["PP_STATE"]
EPSL = [float(v) for v in os.environ.get("PP_EPS_LIST", "0.15,0.3,0.6").split(",")]
W = int(os.environ.get("PP_W", 3))
RCUT = float(os.environ.get("PP_RCUT", 2.0)) * DX
BETA = [float(v) for v in os.environ.get("PP_BETA", "3.1664,1.6193,0.9852,0.6637,0.4785,0.3622,0.2846,0.2304,0.1911,0.1621,0.1401,0.1234").split(",")]
K = int(os.environ.get("PP_K", 6))


def main():
    st = onp.load(STATE, mmap_mode="r")
    x = onp.ascontiguousarray(st[..., :3]).astype(onp.float32)
    pi = onp.ascontiguousarray(st[..., 3:]).astype(onp.float32)
    q1 = onp.arange(RES, dtype=onp.float32) * DX
    qg = onp.stack(onp.meshgrid(q1, q1, q1, indexing="ij"), -1)
    psi = x - qg
    psi -= BOX * onp.round(psi / BOX)
    xu = (qg + psi)                                                         # unwrapped positions: the open-frame form the stencil needs
    OFFS = PPM.offsets_for_width(W)
    xg = jnp.asarray(xu)
    s3 = PPM.s3_gate(xg, jnp.asarray(qg), DX)
    s3h = onp.asarray(s3)
    from hyppm.paint_gather import scatter_multi_scan, gather_multi
    xf = jnp.asarray(onp.mod(x, BOX).reshape(-1, 3))
    cnt = scatter_multi_scan(xf, jnp.ones((xf.shape[0], 1), jnp.float32), RES, BOX, 2 ** 21, 2)[0].reshape((RES,) * 3)
    dens = onp.asarray(gather_multi(cnt[None], xf, RES, BOX, 2 ** 21, 2)[:, 0]).reshape(RES, RES, RES) - 1.0
    del cnt, xf
    wdens = jnp.asarray(onp.asarray(PPM.density_window(jnp.asarray(dens), 3.0, 10.0)))      # the production window (dens 3-10)
    s3 = wdens
    pin = onp.sqrt((pi ** 2).sum(-1))
    sel = dens > 10.0
    print(f"[impulse] {STATE}: |pi| rms {onp.sqrt((pin ** 2).mean()):.3f}, median {onp.median(pin):.3f}; windowed (delta > 10) sites {sel.mean():.4f}, "
          f"their |pi| median {onp.median(pin[sel]):.3f}; s3 > 0.1 sites {onp.mean(s3h > 0.1):.4f}", flush=True)
    out = dict(state=STATE, w=W, r_cut=RCUT, pi_rms=float(onp.sqrt((pin ** 2).mean())), eps=[])
    f = jax.jit(lambda xg_, wg, r, d: PPM.stencil_force(xg_, wg, OFFS, r, d))
    for eps in EPSL:
        r_ext, dF_ext, r_cut, _ = PPM.load_table(REPO / "results" / f"pp_pairforce_dx{DX:.4f}.json", eps, r_cut=RCUT)
        t0 = time.time(); dA = f(xg, s3, jnp.asarray(r_ext, jnp.float32), jnp.asarray(dF_ext, jnp.float32)); dA.block_until_ready(); t_first = time.time() - t0
        t0 = time.time(); dA = f(xg, s3, jnp.asarray(r_ext, jnp.float32), jnp.asarray(dF_ext, jnp.float32)); dA.block_until_ready(); t_eval = time.time() - t0
        a = onp.asarray(dA)
        an = onp.sqrt((a ** 2).sum(-1))
        mom = float(onp.abs(a.reshape(-1, 3).sum(0)).max() / onp.abs(a).sum())
        rec = dict(eps=eps, t_eval_s=t_eval, t_first_s=t_first, momentum_ratio=mom,
                   dA_p999=float(onp.percentile(an[sel], 99.9)), dA_max=float(an.max()), dA_median_sel=float(onp.median(an[sel])))
        print(f"[impulse] eps {eps:.2f}: dA eval {t_eval:.2f} s (first {t_first:.1f}); |sum dA| / sum|dA| {mom:.1e}; |dA| over s3 > 0.5: median {rec['dA_median_sel']:.3e}, "
              f"p99.9 {rec['dA_p999']:.3e}, max {rec['dA_max']:.3e}", flush=True)
        for n_, label in ((len(BETA) - 1, "last step"), (K, f"step {K + 1}")):
            for Mm in (1, 2, 4, 8):
                b = BETA[n_] / Mm
                rec[f"impulse_{label.replace(' ', '_')}_M{Mm}_p999"] = float(b * rec["dA_p999"] / onp.median(pin[sel]))
                rec[f"impulse_{label.replace(' ', '_')}_M{Mm}_max"] = float(b * rec["dA_max"] / onp.median(pin[sel]))
            print(f"           {label} (beta {BETA[n_]:.3f}): kick p99.9 / median|pi| at M = 1/2/4/8: "
                  + " / ".join(f"{BETA[n_] / Mm * rec['dA_p999'] / onp.median(pin[sel]):.2f}" for Mm in (1, 2, 4, 8))
                  + f";  max: " + " / ".join(f"{BETA[n_] / Mm * rec['dA_max'] / onp.median(pin[sel]):.1f}" for Mm in (1, 2, 4, 8)), flush=True)
        out["eps"].append(rec)
    # ---- cost: forward and VJP at the chunk lattice sizes (float32), checkpointed scan body for the VJP
    r_ext, dF_ext, _, _ = PPM.load_table(REPO / "results" / f"pp_pairforce_dx{DX:.4f}.json", 0.3, r_cut=RCUT)
    rj, dj = jnp.asarray(r_ext, jnp.float32), jnp.asarray(dF_ext, jnp.float32)
    out["cost"] = []
    for Lc in (304, 512, 560):
        if Lc <= RES:
            xc = xg[:Lc, :Lc, :Lc]; wc = s3[:Lc, :Lc, :Lc]
        else:
            xc = jnp.pad(xg, ((0, Lc - RES),) * 3 + ((0, 0),), mode="wrap") + jnp.concatenate([jnp.zeros((RES, Lc, Lc, 3)), jnp.full((Lc - RES, Lc, Lc, 3), BOX)]) * jnp.array([1., 0., 0.])
            xc = xc.at[:, RES:, :, 1].add(BOX).at[:, :, RES:, 2].add(BOX)
            wc = jnp.pad(s3, ((0, Lc - RES),) * 3, mode="wrap")
        fwd = jax.jit(lambda a, b: PPM.stencil_force(a, b, OFFS, rj, dj, checkpoint=True))
        loss = jax.jit(lambda a, b: jnp.sum(PPM.stencil_force(a, b, OFFS, rj, dj, checkpoint=True) ** 2))
        vjp = jax.jit(jax.grad(loss, argnums=(0, 1)))
        for fn, name in ((fwd, "forward"), (vjp, "vjp")):
            r_ = fn(xc, wc); jax.block_until_ready(r_)
            t0 = time.time(); r_ = fn(xc, wc); jax.block_until_ready(r_); t = time.time() - t0
            ms = jax.devices()[0].memory_stats() or {}
            out["cost"].append(dict(L=Lc, what=name, t_s=t, peak_gib=ms.get("peak_bytes_in_use", 0) / 2 ** 30))
            print(f"[cost] L = {Lc} ({Lc ** 3 / 1e6:.0f}M particles), w = {W}: {name} {t:.2f} s (GPU peak {out['cost'][-1]['peak_gib']:.1f} GiB)", flush=True)
            del r_
    (REPO / "results" / f"pp_impulse_{Path(STATE).stem}.json").write_text(json.dumps(out, indent=1))
    print(f"[impulse] wrote results/pp_impulse_{Path(STATE).stem}.json")


if __name__ == "__main__":
    main()
