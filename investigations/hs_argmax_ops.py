"""Argmax-labelled collapse operators: the causal test for what drives the HOD penalty.

Section 49.4 decomposed the level-to-mass mapping width exactly, `sqrt(0.316^2 + 0.205^2) = 0.377`
against `0.375`: `0.205` dex is each cell's OWN first-crossing distribution spread over adjacent
levels, and `0.316` is cells of one level sitting in halos of different mass. It then ATTRIBUTED
the collapse-only HOD penalty (`1.85x`) to that width -- sec 42's argument, never tested.

This tests it. Each Lagrangian cell's TOTAL production weight `W(x) = sum_l p_l peak_l` is moved,
whole, onto that cell's single most-probable level; nothing else changes -- same cells, same
positions (`raw`, `q + Psi`), same deposit, same contrast convention as `build_collapse_operators`.
Only the within-cell spread over levels is removed. Weight per cell is conserved EXACTLY, and that
is asserted.

Registered before the fit: removing the `0.205` piece takes the mixing variance from `0.375^2` to
`0.316^2`, i.e. removes 29% of it. If the HOD excess over free coefficients is driven by mixing
variance, it should fall by roughly that fraction. If it collapses toward 1, the within-cell spread
was the whole story; if it does not move, the penalty has another source.

This construction is a DIAGNOSTIC and lives outside the differentiated path: argmax is a discrete
assignment, which is exactly why it cannot be the production model.

Env: HS_REAL (default 2).
"""
import json, os, sys, time
from pathlib import Path

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from hyppm.tracer import halo_surrogate as hs
from hyppm.inference import heft_common as hc
import hs_seed
from hs_s2_headtohead import deposit, as_contrast, RES, BOX, DX, CORE_LEVELS, LAM_FRAC, MOMENT

REAL = int(os.environ.get("HS_REAL", 2))
OUT = Path(__file__).resolve().parent.parent / "results"
CACHE = Path("/pscratch/sd/c/cjacobus/hyppm_runs/halo_surrogate")


def log(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def main():
    t0 = time.time()
    log(f"=== argmax-labelled collapse operators (seed {REAL}, SC, raw, peak sharp 1) ===")
    s0 = json.load(open(OUT / "HS_S0_GATES_res128.json"))
    c2 = s0["C2b level variances (statistical)"]["rows"]
    S_l = {int(r["level"]): float(r["S"]) for r in c2}
    S_un = {int(r["level"]): float(r["S_unres"]) for r in c2}
    pooled = float(json.load(open(OUT / f"HS_C1_S1_res{RES}_model_exact.json"))["C1"]["sigma_B"])
    tau = {l: float(onp.sqrt(pooled**2 + S_un[l])) for l in S_l}
    lad = hs.build_ladder(DX, RES)
    B = {l: float(v) for l, v in zip(sorted(S_l), hs.barrier_config([S_l[l] for l in sorted(S_l)]))}
    lv = list(CORE_LEVELS)

    N = RES ** 3
    W0 = onp.zeros(N)
    best_w = onp.zeros(N)
    best_l = onp.full(N, -1, dtype=onp.int16)
    soft_tot = {}
    dj = jnp.asarray(hs_seed.build_delta_L(REAL), dtype=jnp.float32)
    tot = hs.survival_totals(dj, lad, B, tau)
    for L, p_l, d_l in hs.first_crossing_iter(dj, lad, B, tau, tot):
        if L.index not in lv:
            del p_l, d_l
            continue
        dxl = lad.dx_at(L.n_dec)
        # exactly collapse_site_iter's production weight
        p64 = (p_l * hs.peak_weight(d_l, dxl, mode="hessian", sharp=1.0)).astype(jnp.float64)
        w = onp.asarray(p64 if not L.n_dec else hs.prolong(p64, L.n_dec) / (8.0 ** L.n_dec)).ravel()
        soft_tot[L.index] = float(w.sum())
        W0 += w
        up = w > best_w
        best_w[up] = w[up]
        best_l[up] = L.index
        del p_l, d_l, p64, w
    del dj, tot, best_w
    log(f"weights accumulated, {time.time()-t0:.0f}s")

    psi = hs_seed.load_psi(REAL)
    q1 = onp.arange(RES) * DX
    pos = onp.empty((RES, RES, RES, 3), dtype=onp.float64)
    for i in range(3):
        sh = [1, 1, 1]
        sh[i] = RES
        pos[..., i] = (q1.reshape(sh) + psi[..., i]) % BOX
    pos = pos.reshape(-1, 3)
    del psi

    ops, am_tot = {}, {}
    for l in lv:
        w = onp.where(best_l == l, W0, 0.0)
        am_tot[l] = float(w.sum())
        ops[f"C_{l}"] = as_contrast(deposit(pos, w))
        log(f"  level {l:>2d}: soft sum {soft_tot[l]:.4e}  argmax sum {am_tot[l]:.4e}  "
            f"ratio {am_tot[l]/max(soft_tot[l],1e-30):.3f}")
        del w
    s_soft, s_am = sum(soft_tot.values()), sum(am_tot.values())
    dev = abs(s_am / s_soft - 1)
    log(f"[conservation] total soft {s_soft:.6e}  argmax {s_am:.6e}  rel dev {dev:.2e}")
    assert dev < 1e-10, "argmax relabelling must conserve each cell's total weight"

    tag = f"_real{REAL}_raw_pwhessian_sc_argmax"
    p = CACHE / f"s2_ops_res{RES}_lam{LAM_FRAC}_{MOMENT}{tag}.npz"
    onp.savez(p, **ops)
    json.dump(dict(soft_total={str(k): v for k, v in soft_tot.items()},
                   argmax_total={str(k): v for k, v in am_tot.items()},
                   conservation_rel_dev=dev,
                   meta=dict(seed=REAL, weight="p_l*peak_weight(sharp=1)", positions="raw",
                             wall_seconds=time.time() - t0)),
              open(OUT / f"HS_ARGMAX_OPS_real{REAL}.json", "w"), indent=1)
    log(f"=== done in {time.time()-t0:.0f}s | wrote {p} ===")


if __name__ == "__main__":
    sys.exit(main())
