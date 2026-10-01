"""Option A on the open-BC chunked forward: retune `tau` to the chunk's OWN lowest Dirichlet
mode, and truncate the field-substep budget to a FIXED e-fold count per BullFrog step.

WHY. `driver.subcycle_counts` sets `m_n = Delta_eta_n / deta_CFL`, i.e. the substep budget is
the cosmological elapsed conformal time, not any convergence requirement. With
`tau = 2 cs k_F(ghost box)` every mode decays at `cs k_F`, so `N` e-folds cost `N/(2 pi)` box
crossings per step -- and `N_P = 8` supplies 1.09 crossings, i.e. the budget is exactly consumed
with zero slack (this is why `budget_frac = 0.2` cost 63x in science-band phase on the periodic
whole box). But an OPEN chunk's transient modes satisfy homogeneous Dirichlet conditions on the
local mesh, whose lowest eigenmode is `k_min = sqrt(3) pi / L_eff`, with `L_eff = (NL + 1) dx`,
NOT the ghost box's `k_F`. Damping critically at `k_min` instead raises every mode's decay rate
by `k_min / k_F`, and a FIXED e-fold count then replaces the elapsed-time budget outright --
this is the cheapest possible probe of "the field only needs to relax the chunk, not the
super-box", before any structural (screened-split) change. The growth-scaled warm start
(`run_chunk`'s default) is what makes a short budget viable: it leaves only the NONLINEAR part
of the inter-step change for the truncated solve to relax.

WHAT IS MEASURED. Forward only, all 8 chunks of the `chunk_infer_openbc.py` geometry, assembled
to the WHOLE periodic box (standing rule: never a single core against a crop). Every variant is
compared k-resolved (shell-aggregate FIRST, then ratio -- standing rule) against
  (i)  V0, today's model: default `tau`, full CFL budget -- the model the anneal differentiates;
  (ii) a monolithic periodic `driver.run_no_split` at the same mesh/IC/operators -- the
       "chunking floor", so a variant's distance from V0 can be judged against how far V0
       itself already sits from a monolithic solve.
Plus per-chunk wall time (median over chunks 2..8; chunk 1 carries the compile).

Usage (one idle GPU; do NOT share a GPU with a production arm):
    CUDA_VISIBLE_DEVICES=3 OA_RES=256 python3 option_a_tau_truncation.py
    OA_EFOLDS=7,5,3.5,2.5,1.5   OA_CONTROL_M=1   OA_MONO=1   (defaults)
"""
import dataclasses
import json
import os
import time
from pathlib import Path

RES = int(os.environ.get("OA_RES", 256))
os.environ.setdefault("CO_RES", str(RES))
os.environ.setdefault("CO_BUF", os.environ.get("OA_BUF", "32"))
os.environ.setdefault("CO_NP", os.environ.get("OA_NP", "8"))

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from hyppm.inference import heft_common as hc
import chunk_infer_openbc as CO
from hyppm import bullfrog, chunked, driver, hyperbolic, calibration as cal
from hyppm.paint_gather import scatter_multi_scan
from hyppm.ic.local_2lpt import fft_2lpt_psi1
from discodj import DiscoDJ

EFOLDS = [float(v) for v in os.environ.get("OA_EFOLDS", "7,5,3.5,2.5,1.5").split(",")]
CONTROL_M = bool(int(os.environ.get("OA_CONTROL_M", "1")))   # default tau, truncated m
RUN_MONO = bool(int(os.environ.get("OA_MONO", "1")))
SAVE_FIELDS = bool(int(os.environ.get("OA_SAVE", "1")))
OUT = Path(os.environ.get("HYPPM_OUT", "../results"))
OUT.mkdir(parents=True, exist_ok=True)
FIELDS = Path("/pscratch/sd/c/cjacobus/hyppm_runs/option_a")
FIELDS.mkdir(parents=True, exist_ok=True)

BOX, NC, NL, BUF, DX, N_P = CO.BOX, CO.NC, CO.NL, CO.BUF, CO.DX, CO.N_P
RES_GH, DX_GH, CS, A_INI = CO.RES_GH, CO.DX_GH, CO.CS, CO.A_INI
K_NYQ = onp.pi * RES / BOX


def kbin_compare(A, B, kmag, edges, min_modes=8):
    """Shell-averaged r(k) and P_A/P_B, aggregating power and cross-power FIRST within each bin."""
    FA = onp.fft.rfftn(A - A.mean())
    FB = onp.fft.rfftn(B - B.mean())
    kc, r, pr, nm = [], [], [], []
    for i in range(len(edges) - 1):
        m = (kmag >= edges[i]) & (kmag < edges[i + 1])
        n = int(m.sum())
        if n < min_modes:
            continue
        pa = float(onp.sum(onp.abs(FA[m]) ** 2))
        pb = float(onp.sum(onp.abs(FB[m]) ** 2))
        cx = float(onp.sum((FA[m] * onp.conj(FB[m])).real))
        kc.append(float(onp.mean(kmag[m])))
        r.append(cx / onp.sqrt(max(pa * pb, 1e-300)))
        pr.append(pa / max(pb, 1e-300))
        nm.append(n)
    return onp.array(kc), onp.array(r), onp.array(pr), onp.array(nm)


def band_summary(kc, r, pr):
    out = {}
    for kmax in (0.1, 0.3, 0.6):
        sel = kc <= kmax
        if sel.any():
            out[f"max_1mr_k{kmax}"] = float(onp.max(1.0 - r[sel]))
            out[f"max_absdP_k{kmax}"] = float(onp.max(onp.abs(pr[sel] - 1.0)))
    return out


def assembled_forward(cosmo, P, G, q_loc, q_gh, origins, sched, tau, label):
    """All 8 chunks, sequential on the one visible device; returns (1+delta on RES^3, per-chunk s)."""
    n = NL ** 3
    ones = jnp.ones((n, 1), dtype=jnp.float64)
    field = onp.zeros((RES,) * 3)
    times = []
    for idx, o in enumerate(origins):
        t0 = time.time()
        lo_x, lo_y, lo_z = (v - BUF for v in o)
        x, _a, _b, _c = chunked.run_chunk(
            cosmo, q_loc, CO.extract(P, o).reshape(-1, 3), jnp.zeros((n, 3)),
            q_gh, G.reshape(-1, 3), jnp.zeros((RES_GH ** 3, 3)),
            NL, CO.BOX_L, DX, RES_GH, BOX, DX_GH,
            lo_x, lo_x + NL, lo_y, lo_y + NL, lo_z, lo_z + NL,
            A_INI, 1.0, N_P, cs=CS, shell_width=CO.SHELL,
            chunk_size_local=CO.CHUNK_LOCAL, chunk_size_ghost=None, n_chunks_ghost=1,
            apply_correction=CO.APPLY_CORR, correction_coeffs=CO.CORR,
            warmstart_step0=CO.WS0, warmstart_per_step=0, use_checkpoint=False,
            schedule=sched, tau=tau)
        mesh = scatter_multi_scan(x, ones, NL, CO.BOX_L, CO.CHUNK_LOCAL)[0]
        core = onp.asarray((mesh / (n / NL ** 3))[BUF:BUF + NC, BUF:BUF + NC, BUF:BUF + NC])
        jax.block_until_ready(core)
        field[o[0]:o[0] + NC, o[1]:o[1] + NC, o[2]:o[2] + NC] = core
        times.append(time.time() - t0)
        del x, mesh, core
        print(f"      [{label}] chunk {idx+1}/8  {times[-1]:6.1f}s", flush=True)
    return field, times


def main():
    t_all = time.time()
    cosmo = (DiscoDJ(dim=3, res=4, boxsize=BOX, cosmo=hc.QUIJOTE_COSMO_KWARGS,
                     precision="double").with_timetables()).cosmo
    print(f"=== Option A (tau retune + fixed e-fold truncation), open-BC chunked forward ===",
          flush=True)
    print(f"    {RES}^3 / {BOX:.0f} Mpc/h, 8 cores of {NC*DX:.0f} Mpc/h "
          f"(+{BUF} buf = {BUF*DX:.1f} Mpc/h -> NL={NL}), ghost {RES_GH}^3, N_P={N_P}, "
          f"warmstart0={CO.WS0}, shell={CO.SHELL}, devices={jax.devices()}", flush=True)

    # ---- IC, with the standing absolute-amplitude check on the HOST array
    _d = onp.load(CO.CACHE / f"dL_true_{RES}.npy")
    _ptp = CO.CACHE / f"p_target_{RES}_{int(BOX)}.npy"
    _p_tgt = onp.load(_ptp) if _ptp.exists() else None
    cal.assert_linear_amplitude(_d, BOX, hc.QUIJOTE_COSMO_KWARGS["sigma8"], label="truth delta_L",
                                raise_on_fail=False, p_target_grid=_p_tgt)
    dL = jnp.asarray(_d)
    del _d
    P = fft_2lpt_psi1(dL, BOX)                                   # global Zel'dovich psi1
    G = fft_2lpt_psi1(CO.fourier_truncate(dL, RES_GH), BOX)      # ghost channel, decimated
    del dL
    origins = CO.chunk_origins()
    q_loc, q_gh = CO.q_local_flat(), CO.q_ghost_flat()

    # ---- the two damping scales and the substep arithmetic
    k_f_ghost = 2 * onp.pi / BOX
    L_eff = (NL + 1) * DX
    k_min = onp.sqrt(3.0) * onp.pi / L_eff
    tau_0 = float(hyperbolic.critical_damping(CS, k_f_ghost))
    tau_A = float(hyperbolic.critical_damping(CS, k_min))
    deta = float(hyperbolic.max_stable_deta(DX, CS, safety=0.9))
    base = bullfrog.resolve(cosmo, A_INI, 1.0, N_P, DX, CS)
    m_full = list(base.m_n)
    ef_full_tau0 = [m * d * tau_0 / 2 for m, d in zip(base.m_n, base.deta_n)]
    ef_full_tauA = [m * d * tau_A / 2 for m, d in zip(base.m_n, base.deta_n)]
    print(f"    k_F(ghost)={k_f_ghost:.6f}  k_min(local Dirichlet)={k_min:.6f}  "
          f"ratio={k_min/k_f_ghost:.3f}", flush=True)
    print(f"    tau_0={tau_0:.6f}  tau_A={tau_A:.6f}  deta_CFL={deta:.4f} Mpc/h", flush=True)
    print(f"    full budget m_n={m_full} (sum {sum(m_full)}), e-folds/step at tau_0: "
          f"{min(ef_full_tau0):.2f}-{max(ef_full_tau0):.2f}, at tau_A: "
          f"{min(ef_full_tauA):.2f}-{max(ef_full_tauA):.2f}", flush=True)

    def fixed_schedule(m):
        return dataclasses.replace(base, m_n=tuple(int(m) for _ in range(N_P)),
                                   deta_n=tuple(float(deta) for _ in range(N_P)))

    variants = [("V0 tau_0, full budget", tau_0, base, "full")]
    variants.append(("V1 tau_A, full budget", tau_A, base, "full"))
    for ef in EFOLDS:
        m = int(onp.ceil(2 * ef / (tau_A * deta)))
        variants.append((f"tau_A, {ef:g} e-folds (m={m})", tau_A, fixed_schedule(m), m))
    if CONTROL_M and len(EFOLDS) >= 2:
        ef = EFOLDS[1]
        m = int(onp.ceil(2 * ef / (tau_A * deta)))
        variants.append((f"CTRL tau_0, m={m} ({m*deta*tau_0/2:.2f} e-folds at tau_0)",
                         tau_0, fixed_schedule(m), m))

    # ---- k-binning on the whole box
    kmag = CO.kmag_of(RES, BOX)
    edges = onp.geomspace(1.5 * k_f_ghost, K_NYQ, 22)

    results = dict(res=RES, box=BOX, nc=NC, nl=NL, buf=BUF, n_p=N_P, res_ghost=RES_GH,
                   warmstart0=CO.WS0, shell=CO.SHELL, k_f_ghost=k_f_ghost, k_min=k_min,
                   tau_0=tau_0, tau_A=tau_A, deta_cfl=deta, m_full=m_full,
                   efolds_full_tau0=ef_full_tau0, efolds_full_tauA=ef_full_tauA,
                   variants=[])
    fields = {}
    for label, tau, sched, m in variants:
        print(f"\n    --- {label}: tau={tau:.6f}, m_n={list(sched.m_n)}, "
              f"substeps/forward={sum(sched.m_n)} (+{CO.WS0} warm-start) ---", flush=True)
        field, times = assembled_forward(cosmo, P, G, q_loc, q_gh, origins, sched, tau, label)
        fields[label] = field
        rec = dict(label=label, tau=tau, m_n=list(sched.m_n), substeps=int(sum(sched.m_n)),
                   efolds_per_step=[float(mm * dd * tau / 2) for mm, dd in
                                    zip(sched.m_n, sched.deta_n)],
                   chunk_times=times, t_median_warm=float(onp.median(times[1:])),
                   mean_1pd=float(field.mean()), std=float(field.std()))
        if SAVE_FIELDS:
            tag = label.split()[0] if label.startswith("V") else f"m{m}_{tau:.5f}".replace(".", "p")
            onp.save(FIELDS / f"field_{RES}_{tag}.npy", field.astype(onp.float32))
        results["variants"].append(rec)
        print(f"      median warm chunk time {rec['t_median_warm']:.1f}s  "
              f"std(1+d)={rec['std']:.4f}", flush=True)

    # ---- monolithic periodic reference at the same mesh, IC, and operators
    if RUN_MONO:
        t0 = time.time()
        c = jnp.arange(RES, dtype=jnp.float64) * DX
        q_glob = jnp.stack(jnp.meshgrid(c, c, c, indexing="ij"), axis=-1).reshape(-1, 3)
        out = driver.run_no_split(cosmo, q_glob, P.reshape(-1, 3), jnp.zeros((RES ** 3, 3)),
                                  BOX, RES, A_INI, 1.0, N_P, cs=CS, k_split_hint=k_f_ghost,
                                  check_momentum=False, warm_start_predictor="growth_scaled")
        ones_g = jnp.ones((RES ** 3, 1), dtype=jnp.float64)
        mesh = scatter_multi_scan(jnp.asarray(out["pos"]), ones_g, RES, BOX, RES ** 3 // 16)[0]
        mono = onp.asarray(mesh)
        del out, mesh, q_glob
        print(f"\n    monolithic periodic run_no_split: {time.time()-t0:.1f}s  "
              f"std(1+d)={mono.std():.4f}", flush=True)
        if SAVE_FIELDS:
            onp.save(FIELDS / f"field_{RES}_mono.npy", mono.astype(onp.float32))
        results["mono_time"] = time.time() - t0

    # ---- comparisons
    V0 = fields[variants[0][0]]
    print("\n    ================ k-resolved comparison, whole box ================", flush=True)
    hdr = (f"    {'variant':44s} {'subst':>6s} {'t_chunk':>8s} | vs V0: {'1-r k<.1':>9s} "
           f"{'|dP| k<.1':>9s} {'1-r k<.3':>9s} {'|dP| k<.3':>9s} {'1-r k<.6':>9s} {'|dP| k<.6':>9s}")
    print(hdr, flush=True)
    for rec, (label, tau, sched, m) in zip(results["variants"], variants):
        kc, r, pr, nm = kbin_compare(fields[label], V0, kmag, edges)
        s = band_summary(kc, r, pr)
        rec["vs_V0"] = dict(k=kc.tolist(), r=r.tolist(), p_ratio=pr.tolist(), n_modes=nm.tolist(),
                            **s)
        print(f"    {label:44s} {rec['substeps']:6d} {rec['t_median_warm']:7.1f}s | "
              f"{s.get('max_1mr_k0.1', float('nan')):9.2e} {s.get('max_absdP_k0.1', float('nan')):9.2e} "
              f"{s.get('max_1mr_k0.3', float('nan')):9.2e} {s.get('max_absdP_k0.3', float('nan')):9.2e} "
              f"{s.get('max_1mr_k0.6', float('nan')):9.2e} {s.get('max_absdP_k0.6', float('nan')):9.2e}",
              flush=True)
        if RUN_MONO:
            kc2, r2, pr2, nm2 = kbin_compare(fields[label], mono, kmag, edges)
            s2 = band_summary(kc2, r2, pr2)
            rec["vs_mono"] = dict(k=kc2.tolist(), r=r2.tolist(), p_ratio=pr2.tolist(),
                                  n_modes=nm2.tolist(), **s2)
    if RUN_MONO:
        print("\n    --- every variant against the MONOLITHIC periodic solve (the chunking floor) ---",
              flush=True)
        for rec in results["variants"]:
            s2 = rec["vs_mono"]
            print(f"    {rec['label']:44s} | {s2['max_1mr_k0.1']:9.2e} {s2['max_absdP_k0.1']:9.2e} "
                  f"{s2['max_1mr_k0.3']:9.2e} {s2['max_absdP_k0.3']:9.2e} "
                  f"{s2['max_1mr_k0.6']:9.2e} {s2['max_absdP_k0.6']:9.2e}", flush=True)
        print("\n    per-bin r(k) / P_ratio vs V0 (rows: k; cols: variants 1..):", flush=True)
        kc0 = results["variants"][1]["vs_V0"]["k"]
        for i, k in enumerate(kc0):
            row = " ".join(f"{v['vs_V0']['r'][i]:.5f}/{v['vs_V0']['p_ratio'][i]:.4f}"
                           for v in results["variants"][1:])
            print(f"      k={k:.4f}  {row}", flush=True)

    results["total_time"] = time.time() - t_all
    with open(OUT / f"option_a_tau_truncation_{RES}.json", "w") as fh:
        json.dump(results, fh, indent=1)
    print(f"\n    wrote {OUT / f'option_a_tau_truncation_{RES}.json'}   total {results['total_time']:.0f}s",
          flush=True)


if __name__ == "__main__":
    main()
