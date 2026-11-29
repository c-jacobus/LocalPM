"""Gate + timing of the Eulerian cell-list pair correction (hyppm/gravity/pp_list.py), 2026-11-02: against a brute-force O(N^2) pair
sum (pure JAX, float64) on a clustered random configuration -- the exact Eulerian reference -- for the forward, the VJP (vs autodiff
of the brute force) and momentum; then the time on the model's own z = 0 state of the fid512 run (Phase 0's QH_SAVE_STATE file,
176M particles, the real pair distribution) with the halo window, and the stencil kernel on the same state for the ratio.
    cd investigations && python gate_pp_list.py -> results/gate_pp_list.json
"""
import json
import os
import time
from pathlib import Path

import numpy as onp
import jax
import jax.numpy as jnp

from hyppm.gravity import pp as PPM
from hyppm.gravity import pp_list as PPL0
from hyppm.gravity import pp_cluster as PPC
PPL = PPC if os.environ.get("PP_IMPL", "list") == "cluster" else PPL0
IMPL = os.environ.get("PP_IMPL", "list")
from hyppm.gravity import pp_pallas as PPK

REPO = Path(__file__).resolve().parents[1]
DX, EPS = 1000.0 / 512, 0.6
r_ext, dF_ext, r_cut, _ = PPM.load_table(REPO / "results" / "pp_pairforce_dx1.9531.json", EPS, r_cut=2.0 * DX)
rec = dict(eps=EPS, r_cut=r_cut, impl=IMPL)


def brute(x, w, r_uni, tab, fl2):
    d = x[None, :, :] - x[:, None, :]                              # (N, N, 3): j - i
    r = jnp.sqrt(jnp.sum(d * d, -1) + fl2)
    f = jnp.interp(r, r_uni, tab)
    coef = (w[:, None] * w[None, :]) * f / r
    return -jnp.sum(coef[..., None] * d, axis=1)


def stats(a, b):
    a = onp.asarray(a, onp.float64); b = onp.asarray(b, onp.float64)
    sc = onp.sqrt((b ** 2).mean())
    return dict(max_abs=float(onp.abs(a - b).max()), rms_rel=float(onp.sqrt(((a - b) ** 2).mean()) / sc), max_rel=float(onp.abs(a - b).max() / onp.abs(b).max()))


# ---- correctness: N = 6000 particles in a 40 Mpc/h box, 1/2 of them in 6 tight clumps
jax.config.update("jax_enable_x64", True)
N, BOX = 6000, 40.0
k1, k2, k3, k4 = jax.random.split(jax.random.PRNGKey(0), 4)
x = jax.random.uniform(k1, (N, 3), jnp.float64) * BOX
cen = jax.random.uniform(k2, (6, 3), jnp.float64) * BOX
idx = jax.random.randint(k3, (N // 2,), 0, 6)
x = x.at[: N // 2].set(cen[idx] + jax.random.normal(k4, (N // 2, 3), jnp.float64) * 1.5)
x = jnp.clip(x, 0.0, BOX - 1e-6)
w = PPM.density_window(jax.random.uniform(jax.random.PRNGKey(9), (N,), jnp.float64) * 20.0, 3.0, 10.0)
F = PPL.make_list_force(r_ext, dF_ext, r_cut, BOX)
r_uni = jnp.asarray(onp.arange(F.table.shape[0]) * F.dr)
tabj = jnp.asarray(F.table, jnp.float64)
ref = brute(x, w, r_uni, tabj, PPM.NUMERICAL_FLOOR ** 2)
out = F(jnp.asarray(x, jnp.float32), jnp.asarray(w, jnp.float32))
jax.block_until_ready((ref, out))
rec["fwd_vs_brute"] = stats(out, ref)
rec["momentum"] = [float(abs(onp.asarray(out)[:, c].sum()) / onp.abs(onp.asarray(out)[:, c]).sum()) for c in range(3)]
rec["pairs_within_rcut"] = float(((jnp.sqrt(jnp.sum((x[None] - x[:, None]) ** 2, -1)) < r_cut).sum() - N) / 2)
print("forward vs brute force (f64):", rec["fwd_vs_brute"], "| momentum", rec["momentum"], "| pairs", rec["pairs_within_rcut"], flush=True)
g = jax.random.normal(jax.random.PRNGKey(3), (N, 3), jnp.float64) * 1e-3
_, vb = jax.vjp(lambda xx, ww: brute(xx, ww, r_uni, tabj, PPM.NUMERICAL_FLOOR ** 2), x, w)
gx_ref, gw_ref = vb(g)
_, vk = jax.vjp(F, jnp.asarray(x, jnp.float32), jnp.asarray(w, jnp.float32))
gx_k, gw_k = vk(jnp.asarray(g, jnp.float32))
act = onp.asarray(w) > 0
rec["vjp_x_vs_brute"] = stats(gx_k, gx_ref); rec["vjp_x_vs_brute_active"] = stats(onp.asarray(gx_k)[act], onp.asarray(gx_ref)[act])
rec["vjp_w_vs_brute_active"] = stats(onp.asarray(gw_k)[act], onp.asarray(gw_ref)[act])
rec["inactive_outputs_zero"] = bool((onp.asarray(out)[~act] == 0).all() and (onp.asarray(gx_k)[~act] == 0).all() and (onp.asarray(gw_k)[~act] == 0).all())
rec["active_frac"] = float(act.mean())
print("VJP x vs brute-force autodiff: all", rec["vjp_x_vs_brute"], "| active", rec["vjp_x_vs_brute_active"], "| VJP w active:", rec["vjp_w_vs_brute_active"],
      "| inactive outputs zero:", rec["inactive_outputs_zero"], f"(active frac {rec['active_frac']:.2f})", flush=True)
jax.config.update("jax_enable_x64", False)

# ---- timing on the model's own z = 0 state (lattice-indexed (L, L, L, 3) chunk-frame positions)
ST = Path(os.environ.get("PP_STATE", "/pscratch/sd/c/cjacobus/hyppm_runs/pp_phase0/state_fid512_base.npy"))
if ST.exists() and os.environ.get("PP_LIST_TIMING", "1") == "1":
    st = onp.load(ST, mmap_mode="r")                               # (L, L, L, 6): lattice-indexed x (3) and pi (3), QH_SAVE_STATE
    xg = onp.asarray(st[..., :3], onp.float32).reshape(-1, 3)
    Lp = int(round(xg.shape[0] ** (1 / 3)))
    lo = onp.floor(xg.min(0)); xg = xg - lo                        # the frame origin is immaterial here; keep the cube [0, box)
    box = float(onp.ceil(xg.max()) + 1.0)
    print(f"state: L = {Lp}, frame offset {lo}, box {box:.1f} Mpc/h ({box / DX:.1f} cells)", flush=True)
    # the halo window from the CIC density of these particles on a lattice-spaced mesh (same recipe as the harness's dens gate)
    from hyppm.lightcone import chunk_hmc_mosaic as M
    Lm = int(onp.ceil(box / DX)); box = Lm * DX
    xx = jnp.asarray(onp.clip(xg, 0, box - 1e-3))
    cnt = M.scatter_multi_scan(xx, jnp.ones((xx.shape[0], 1), jnp.float32), Lm, box, 2 ** 21, 2)[0].reshape((Lm,) * 3)
    dens = M.gather_multi(cnt[None], xx, Lm, box, 2 ** 21, 2)[:, 0] * (Lm ** 3 / xx.shape[0]) - 1.0
    w = PPM.density_window(dens, 3.0, 10.0)
    frac = float((w > 0).mean())
    Fl = PPL.make_list_force(r_ext, dF_ext, r_cut, box)
    Fs = PPK.make_stencil(PPM.offsets_for_width(3), r_ext, dF_ext, r_cut)
    def warm(f, *a, rep=3):
        o = f(*a); jax.block_until_ready(o); best = 1e9
        for _ in range(rep):
            t0 = time.time(); o = f(*a); jax.block_until_ready(o); best = min(best, time.time() - t0)
        return best, o
    tb, _ = warm(jax.jit(lambda xx_, ww: (PPL.build(xx_, ww, box, r_cut)["perm_i"] if IMPL == "cluster" else PPL.build(xx_, ww, box, Fl.cell)["perm"])), xx, w)
    tl, dl = warm(jax.jit(Fl), xx, w)
    ts, ds = warm(jax.jit(Fs), xx.reshape(Lp, Lp, Lp, 3), w.reshape(Lp, Lp, Lp))
    gg = jax.random.normal(jax.random.PRNGKey(2), xx.shape, jnp.float32) * 1e-3
    tlv, _ = warm(jax.jit(lambda a, b, c: jax.vjp(Fl, a, b)[1](c)), xx, w, gg, rep=2)
    dl, ds = onp.asarray(dl), onp.asarray(ds).reshape(-1, 3)
    if IMPL == "cluster":                                         # the same pairs as the old list kernel: equal to float32 summation order
        Fo = PPL0.make_list_force(r_ext, dF_ext, r_cut, box)
        to, do = warm(jax.jit(Fo), xx, w, rep=1)
        do = onp.asarray(do)
        rec["vs_old_list"] = dict(t_old_list_forward=to, max_abs=float(onp.abs(dl - do).max()), rms_rel=float(onp.sqrt(((dl - do) ** 2).sum(-1).mean() / (do ** 2).sum(-1).mean())))
        print("vs the old list kernel on the state:", rec["vs_old_list"], flush=True)
    rec["state"] = dict(file=str(ST), L=Lp, particles=int(xx.shape[0]), window_frac=frac, t_build_sort=tb, t_list_forward=tl, t_list_vjp=tlv,
                        t_stencil_w3_forward=ts, rms_dA_list=float(onp.sqrt((dl ** 2).sum(-1).mean())), rms_dA_stencil=float(onp.sqrt((ds ** 2).sum(-1).mean())),
                        list_minus_stencil_rms=float(onp.sqrt(((dl - ds) ** 2).sum(-1).mean())))
    print(f"z=0 state L={Lp}: window frac {frac:.3f}; list build {tb:.3f} s, list forward {tl:.3f} s (VJP {tlv:.3f}), stencil w=3 {ts:.3f} s; "
          f"rms |dA| list {rec['state']['rms_dA_list']:.4f} vs stencil {rec['state']['rms_dA_stencil']:.4f}, rms(list - stencil) {rec['state']['list_minus_stencil_rms']:.4f}", flush=True)
else:
    print("no saved state at", ST)
_out = REPO / "results" / ("gate_pp_list.json" if IMPL == "list" else f"gate_pp_{IMPL}.json")
json.dump(rec, open(_out, "w"), indent=1)
print("wrote", _out)
