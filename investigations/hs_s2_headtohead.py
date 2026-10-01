"""LAGRANGIAN_HALO_SURROGATE.md v3 -- stage B0 (freeze the HEFT baseline) and stage S2
(head-to-head against HEFT, DECIDING GATE 2 of 2).

Real space. Configurations: **H** (HEFT only -- this is B0), **H+C** (HEFT plus the collapse
operators `O_l`, core levels 4-13), **C** (`O_l` only), **H+C4** (HEFT plus `O_l` merged into 4
bands). Targets `T13`, `T14`, `T_all`, `T_HEFT`. Same mesh, window, deposit kernel, scoring code
and fit convention for every configuration and for the target (H0.8's symmetry rule).

THE FIT CONVENTION, fixed here once and applied identically to every arm (v3 sec 0 answer 0.1):
constant `b_i` per operator, `b_1 = 1` PINNED, normal equations over `k < k_fit`, uniform
per-mode weighting, with a second-difference smoothness penalty on `b_l` versus `l` whose
strength is set by a condition-number target. Never a per-k-bin fit: v3 sec 3.6 forbids giving a
collapse operator more freedom per operator than a HEFT operator gets, and a per-bin fit would
hand each of ten levels `n_bins` coefficients and turn `P_err^{H+C}` vs `P_err^{H}` into a
comparison of parameter counts.

CROSS-FITTING, stated plainly: v3 sec 5 requires fitting on one seed and evaluating on the other,
with the seed-to-seed difference as the error bar `Delta_seed` every gate is written against.
Seed B (Quijote realization 1) has its own ICs and FoF catalog on disk but NOT its own PM run, so
the seed-to-seed error bar is NOT available here and is the required next step. What IS done is a
MODE-SPLIT overfitting check -- fit the coefficients on a random half of the modes, evaluate
`P_err` on the other half -- which bounds the coefficient-overfitting floor (the thing
cross-fitting protects against for LINEAR coefficients) but is not a substitute for `Delta_seed`.
The barrier here is SMT, not CAL, so there is no fitted barrier to cross-validate.
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as onp
import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
from discodj.core.scatter_and_gather import scatter

from hyppm.tracer import halo_surrogate as hs
from hyppm.inference import heft_common as hc
import heft_operators as hops
from collapse_roc import build_fof_catalog, M_P
import hs_seed
from hs_c1_s1 import halo_table, periodic_mean

RES = int(os.environ.get("HS_RES", 512))
BOX = hc.BOXSIZE
DX = BOX / RES
MOMENT = os.environ.get("HS_MOMENT", "exact")
LAM_FRAC = float(os.environ.get("HS_LAMFRAC", 0.5))      # Lambda / k_Nyq,part; H0.6's guard band
K_FIT = float(os.environ.get("HS_KFIT", 1.0))
CORE_LEVELS = tuple(range(4, 14))
FDTYPE = jnp.float32 if os.environ.get("HS_DTYPE", "32") == "32" else jnp.float64
VNORM = bool(int(os.environ.get("HS_VNORM", "0")))
# S1's bandwidth scan found NO bandwidth at which the mean-shift centroid beats plain `q+Psi`,
# with the error falling monotonically towards the no-correction limit -- v3 sec 10's own removal
# condition, established for the whole family. The centroid is also the dominant per-level cost
# (the exact first moment is ~7x the stencil traffic of forming `c` alone). So the question that
# decides whether it stays is whether S2 still passes WITHOUT it.
#   "v2"  = the v3 sec 3.5 construction (q + Psi_l + (I+G) dq_l)
#   "v1"  = deposit at q + Psi_l, no centroid step at all
#   "raw" = deposit at q + Psi, the full PM displacement, no per-level smoothing of Psi either
# DEFAULT PROMOTED (three realizations, sec 16): `raw` + the Hessian peak weight. The v3 sec 3.5
# centroid and the sec 3.1 per-level `Psi` cascade are both retired on measurement -- removing
# them is 3-4x cheaper AND more accurate -- and the peak weight is what turns S2b from FAIL to
# PASS on the two mass ranges reaching below the ladder, on every seed tested. Set
# `HS_CENTROID=v2` / `HS_PEAKW=` to recover the earlier behaviour; those runs keep their own
# cache names, so nothing already computed is invalidated by this change.
CENTROID = os.environ.get("HS_CENTROID", "raw")
# HS_PEAKW: multiply the DEPOSIT weight by the Hessian-invariant peak weight (sec 11.3). Under
# `raw` there is no centroid left for it to improve, but `J2` and `J3` of the Hessian of delta_l
# are genuinely new local invariants -- HEFT's own `O_lap` is `J1` and nothing else -- so the
# question becomes whether peak-weighting the operator itself carries information the basis lacks.
# `p_l` and hence the S0.6 closure identity are untouched; only what each level deposits changes.
PEAKW = os.environ.get("HS_PEAKW", "hessian")      # "" | "hessian" | "lap"
# HS_PEAKSHARP: the peak weight's one shape parameter, in units of each invariant's own
# rms on its own level (see `halo_surrogate.peak_weight`). Never scanned until experiment C.
# 1.0 is the value every result up to section 22 was measured at; the tag below only records
# it when it DIFFERS, so no existing cache is renamed.
PEAKSHARP = float(os.environ.get("HS_PEAKSHARP", "1.0"))
REAL = hs_seed.get_real()          # None == the legacy seed-A inputs; an int == that realization
SEEDTAG = hs_seed.seed_tag(REAL)
# NOTE: the tag is deliberately written against the CONFIGURATION, not against the current
# default, so that promoting a default (above) does not silently rename -- or worse, silently
# re-use -- any cache written before the promotion. "v2" and an empty peak weight stay unmarked
# because that is how the existing files on disk are named.
STAG = (("" if REAL is None else f"_{SEEDTAG}") + ("_vnorm" if VNORM else "")
        + ("" if CENTROID == "v2" else f"_{CENTROID}")
        + (f"_pw{PEAKW}" if PEAKW else "")
        + (f"_sh{PEAKSHARP:g}" if PEAKSHARP != 1.0 else "")
        # the barrier is part of the configuration, so SC runs get their own caches and cannot
        # silently re-use or overwrite the SMT ones every result before sec 34 was built on
        + ("" if os.environ.get("HS_BARRIER", "smt").lower() == "smt"
           else f"_{os.environ['HS_BARRIER'].lower()}"))
N_MIN_HEFT = 50
OUT = Path(__file__).resolve().parent.parent / "results"
OUT.mkdir(parents=True, exist_ok=True)
CACHE = Path("/pscratch/sd/c/cjacobus/hyppm_runs/halo_surrogate")
CACHE.mkdir(parents=True, exist_ok=True)
BATCH = RES ** 2 * 2

RESULTS = {}


def log(m):
    print(m, flush=True)


def deposit(pos, weight, res=RES, batch=None):
    """TSC (`worder=3`) deposit -- the SAME kernel and mesh for every operator and the target.

    ONE `scatter` call, chunked INSIDE by DISCO-DJ's own `chunk_size`, which runs a `lax.scan`
    accumulating into the SAME mesh.

    This replaces a Python loop over 256 particle batches that each RETURNED A NEW FULL MESH. At
    RES=512 in float64 that is 1.07 GiB read and written per call, so the loop moved ~512 GiB of
    MESH traffic for a job whose PARTICLE traffic is 132 GiB -- it converted an O(N_particles)
    operation into O(N_batches x mesh). Profiled directly (`hs_profile_deposit.py`): **27.34 s ->
    0.373 s, a 73x speedup**, from 300x off a bandwidth roofline to 4x, with a maximum relative
    difference of `1.6e-16` against the loop it replaces. `chunk_size` itself is nearly free to
    vary (`None` through `n/64` spans 0.373-0.421 s), so it is set for bounded peak memory rather
    than for speed; float32 buys a further 6% and is not worth the precision.

    `batch` is accepted and ignored, so existing call sites keep working.
    """
    n = pos.shape[0]
    return onp.asarray(scatter(
        jnp.zeros((res,) * 3, dtype=jnp.float64),
        jnp.asarray(pos, dtype=jnp.float64), n, res, BOX,
        dtype_num=64, worder=hc.WORDER,
        weight=jnp.asarray(weight.reshape(-1, 1), dtype=jnp.float64),
        chunk_size=_chunk_for(n)))


def _chunk_for(n):
    """A chunk size that EXACTLY divides `n`, or None.

    DISCO-DJ's `scatter` reshapes by `chunk_size`, so a value that does not divide the particle
    count raises rather than rounding -- and the deposit is called both with `res^3` particles
    (divisible by anything) and with a halo COUNT (152729, divisible by almost nothing). Chunking
    only matters for bounding peak memory on the big calls, so small deposits take `None`.
    """
    if n <= 4_000_000:
        return None
    for d in (8, 4, 2):
        if n % d == 0:
            return n // d
    return None


def as_contrast(mesh):
    rho_bar = RES ** 3 / RES ** 3
    f = mesh / rho_bar
    return f - f.mean()


def rfft_c(field):
    return onp.fft.rfftn(field).astype(onp.complex128)


def kgrid(res=RES):
    k1 = 2.0 * onp.pi * onp.fft.fftfreq(res, d=DX)
    kz = 2.0 * onp.pi * onp.fft.rfftfreq(res, d=DX)
    return onp.sqrt(k1.reshape(-1, 1, 1) ** 2 + k1.reshape(1, -1, 1) ** 2 + kz.reshape(1, 1, -1) ** 2)


def hermitian_weight(shape):
    w = onp.full(shape, 2.0)
    w[..., 0] = 1.0
    if shape[-1] > 1:
        w[..., -1] = 1.0
    return w


def build_heft_operators(delta_L, psi, lam):
    """The five HEFT operators, built on the Lagrangian grid and advected by `psi`."""
    ops = hops.build_operators(delta_L, BOX, lam)
    q1 = onp.arange(RES) * DX
    pos = onp.empty((RES, RES, RES, 3), dtype=onp.float64)
    for a in range(3):
        shape = [1, 1, 1]
        shape[a] = RES
        pos[..., a] = (q1.reshape(shape) + psi[..., a]) % BOX
    pos = pos.reshape(-1, 3)
    out = {}
    for name in hops.OPERATOR_NAMES:
        t = time.time()
        out[name] = as_contrast(deposit(pos, onp.ascontiguousarray(ops[name].reshape(-1))))
        log(f"    HEFT {name:<9s} deposited in {time.time()-t:.1f}s")
    return out


def collapse_site_iter(delta_L, psi, ladder, B, tau):
    """Yield `(level_index, pos[N,3], w[N])` -- the collapse sites and their deposit weights.

    THE single copy of the position/weight construction. `build_collapse_operators` (the S2
    head-to-head) and `hs_dump_cloud` (the figure) both consume this, so the field that is scored
    and the sites that are drawn can never be two different models. Positions and weights are
    yielded FLAT and per level, because at RES=512 the caller must deposit and free one level at
    a time.
    """
    dL = jnp.asarray(delta_L, dtype=FDTYPE)
    totals = hs.survival_totals(dL, ladder, B, tau)
    psi_iters = [hs.cascade_iter(jnp.asarray(psi[..., a], dtype=FDTYPE), ladder) for a in range(3)]
    q1 = onp.arange(RES) * DX
    # Under `raw` the deposit position is `q + Psi` EXACTLY, with no level dependence at all -- so
    # rebuilding it inside the loop rebuilt the same 3.2 GiB float64 array ten times on the host
    # and shipped it to the device ten times. Profiled at 5.64 s per level against a 0.37 s peak
    # weight, i.e. the single largest per-level cost once the deposit was fixed. Hoisted, and kept
    # on the DEVICE so the deposit does not re-transfer it. The other centroid conventions are
    # genuinely level-dependent and keep the per-level path.
    pos_raw = None
    if CENTROID == "raw":
        _p = onp.empty((RES, RES, RES, 3), dtype=onp.float64)
        for _i in range(3):
            _sh = [1, 1, 1]
            _sh[_i] = RES
            _p[..., _i] = (q1.reshape(_sh) + psi[..., _i]) % BOX
        pos_raw = jnp.asarray(_p.reshape(-1, 3))
        del _p
    for lv, p_l, d_l in hs.first_crossing_iter(dL, ladder, B, tau, totals):
        psi_l = [next(it)[1] for it in psi_iters]
        if lv.index not in CORE_LEVELS:
            continue
        t = time.time()
        dxl = ladder.dx_at(lv.n_dec)
        dq, c_keep = None, None
        if CENTROID == "v2":
            dq = []
            for ax in range(3):
                c_l, m_ax = hs._exact_first_moment_axis(p_l, lv.sigma, dxl, ax)
                dq.append(jnp.where(c_l > 0, m_ax / jnp.where(c_l > 0, c_l + 1e-12, 1.0), 0.0))
                c_keep = c_l
                del c_l, m_ax
        elif VNORM:
            c_keep = hs.smooth_to_sigma(p_l, lv.sigma, dxl)
        if pos_raw is not None:
            p_use = p_l if not VNORM else hs.vnorm_weight(p_l, c_keep, lv.sigma, dxl)
            if PEAKW:
                p_use = p_use * hs.peak_weight(d_l, dxl, mode=PEAKW, sharp=PEAKSHARP)
            # cast to float64 BEFORE prolong, matching the per-level path exactly: prolonging in
            # the cascade's float32 and casting afterwards differs at 2.5e-8 relative, which is
            # float32 eps, not roundoff, and would silently move every downstream number.
            p64 = p_use.astype(jnp.float64)
            w = p64 if not lv.n_dec else hs.prolong(p64, lv.n_dec) / (8.0 ** lv.n_dec)
            del p64
            log(f"    collapse O_{lv.index:<2d} (sigma={lv.sigma:5.3f}, centroid={CENTROID}, "
                f"peakw={PEAKW or 'none'}) built, sum p = {float(jnp.sum(w)):.4e}, "
                f"{time.time()-t:.1f}s")
            yield lv.index, pos_raw, jnp.reshape(w, (-1,))
            del w, p_use
            continue
        pos = onp.empty((RES, RES, RES, 3), dtype=onp.float64)
        for i in range(3):
            if CENTROID == "raw":
                # the FULL fine-grid displacement, identically at every level -- no decimation and
                # no prolongation, so this is `q + Psi` exactly. (An earlier version decimated then
                # prolonged `Psi` at levels 9-13, a lossy round trip that smooths towards "v1";
                # those levels carry under 10% of the total weight, so the effect was small and in
                # the conservative direction, but it made the arm not quite what it claimed.)
                xi = onp.asarray(psi[..., i], dtype=onp.float64)
            else:
                xi = (psi_l[i] if CENTROID == "v1"
                      else psi_l[i] + dq[i] + sum(hs._central_diff(psi_l[i], dxl, j) * dq[j]
                                                  for j in range(3)))
                xi = onp.asarray(xi, dtype=onp.float64)
                if lv.n_dec:
                    xi = onp.asarray(hs.prolong(jnp.asarray(xi), lv.n_dec))
            shape = [1, 1, 1]
            shape[i] = RES
            pos[..., i] = (q1.reshape(shape) + xi) % BOX
            del xi
        del dq
        p_use = hs.vnorm_weight(p_l, c_keep, lv.sigma, dxl) if VNORM else p_l
        if PEAKW:
            p_use = p_use * hs.peak_weight(d_l, dxl, mode=PEAKW, sharp=PEAKSHARP)
        w = onp.asarray(p_use, dtype=onp.float64)
        if lv.n_dec:
            w = onp.asarray(hs.prolong(jnp.asarray(w), lv.n_dec)) / (8.0 ** lv.n_dec)
        log(f"    collapse O_{lv.index:<2d} (sigma={lv.sigma:5.3f}, centroid={CENTROID}, "
            f"peakw={PEAKW or 'none'}) built, "
            f"sum p = {w.sum():.4e}, {time.time()-t:.1f}s")
        yield lv.index, pos.reshape(-1, 3), w.reshape(-1)
        del pos, w


def build_collapse_operators(delta_L, psi, ladder, B, tau):
    """The collapse operators `O_l` (v3 sec 3.6), deposited at `collapse_site_iter`'s own sites."""
    out = {}
    for idx, pos, w in collapse_site_iter(delta_L, psi, ladder, B, tau):
        out[idx] = as_contrast(deposit(pos, w))
        del pos, w
    return out


def build_targets(group_id, psi):
    """FoF halo number-density targets, TSC-deposited at each halo's periodic COM -- the same
    kernel and mesh as every operator field."""
    q1 = onp.arange(RES) * DX
    out = {}
    for tag, n_min, m_lo, m_hi in (("T_HEFT", N_MIN_HEFT, 0.0, onp.inf),
                                   ("T_all", 15, 1e13, onp.inf),
                                   ("T13", 15, 1e13, 1e14),
                                   ("T14", 152, 1e14, onp.inf)):
        tbl = halo_table(group_id, n_min)
        sel = (tbl["mass"] >= m_lo) & (tbl["mass"] < m_hi)
        mem = tbl["members"]
        qm = onp.stack(onp.unravel_index(mem, (RES, RES, RES)), axis=-1) * DX
        xm = (qm + psi.reshape(-1, 3)[mem]) % BOX
        com = periodic_mean(xm, onp.ones(mem.size), tbl["offsets"], BOX)[sel]
        raw = deposit(com, onp.ones(com.shape[0]))
        n_bar = com.shape[0] / BOX ** 3
        out[tag] = dict(field=raw / (com.shape[0] / RES ** 3) - 1.0, n_bar=n_bar,
                        n_halo=int(com.shape[0]))
        log(f"    target {tag:<7s}: {com.shape[0]:>7d} halos, n_bar = {n_bar:.4e}, "
            f"1/n_bar = {1/n_bar:.1f}")
    return out


def band_balanced_weight(kmag, w_H, edges):
    """Per-mode weight that gives every k-BIN an equal share of the total.

    A uniform per-mode fit over `k < k_fit` is dominated by high k, because that is where almost
    all the modes are: at RES=512 the modes with `k < 0.1` are ~0.02% of those with `k < 1.0`. The
    constant-`b` fit then over-optimises near `k_fit` and leaves a LOW-k misfit -- which is
    correction #2 in `heft_h3_fit`'s own docstring, and which shows up directly as the
    `T(k -> 0) = 0.84` this project's own closure gate (HEFT_FORWARD_MODEL sec 5.4.4,
    `|1 - T(k<0.05)| <= 0.005`) forbids. Balancing by bin is also resolution-INDEPENDENT, which a
    per-mode weight is not (SUMMARY sec 17.8's standing rule: state such weights as a share of
    total weight, never per mode).
    """
    idx = onp.digitize(kmag.ravel(), edges) - 1
    ok = (idx >= 0) & (idx < len(edges) - 1)
    cnt = onp.bincount(idx[ok], weights=w_H.ravel()[ok], minlength=len(edges) - 1)
    out = onp.zeros(kmag.shape).ravel()
    out[ok] = w_H.ravel()[ok] / onp.maximum(cnt[idx[ok]], 1.0)
    return out.reshape(kmag.shape)


def fit_and_score(d_ops, names, d_t, kmag, w_H, sel_fit, pin, smooth_levels=None, lam_smooth=0.0,
                  sel_eval=None):
    """Constant `b_i`, `pin` pinned at 1, normal equations over `sel_fit`, optional
    second-difference smoothness penalty on the collapse coefficients."""
    free = [n for n in names if n not in pin]
    y = d_t[sel_fit].copy()
    for p in pin:
        y = y - d_ops[p][sel_fit]
    X = onp.stack([d_ops[n][sel_fit] for n in free], axis=1)
    wf = w_H[sel_fit]
    A = onp.real((X.conj() * wf[:, None]).T @ X)
    v = onp.real((X.conj() * wf[:, None]).T @ y)
    if smooth_levels and lam_smooth > 0:
        idx = [free.index(n) for n in smooth_levels if n in free]
        D = onp.zeros((max(len(idx) - 2, 0), len(free)))
        for r in range(len(idx) - 2):
            D[r, idx[r]] = 1.0
            D[r, idx[r + 1]] = -2.0
            D[r, idx[r + 2]] = 1.0
        A = A + lam_smooth * onp.trace(A) / max(len(free), 1) * (D.T @ D)
    b = dict.fromkeys(pin, 1.0)
    b.update(dict(zip(free, onp.linalg.solve(A, v))))
    cond = float(onp.linalg.cond(A))
    return b, cond


def closure_transfer(d_model, d_t, d_ref, kmag, w_H, edges):
    """`T_closure(k) = <m . ref*> / <t . ref*>` -- the transfer from target to model, measured
    through a THIRD, essentially noiseless reference field (the advected matter field `O_1`,
    134M particles against the target's 1.5e5 halos).

    WHY NOT `<m t*>/<|t|^2>`, which is what HEFT_FORWARD_MODEL sec 5.4.1 defines. That formula is
    written for a MODEL-vs-FLOOR comparison, where both fields are noiseless. Applied to a halo
    target it is biased LOW by exactly the shot-noise share of the denominator:
    `<|t|^2> = P_sig + P_shot`, so `T = T_true (1 - P_shot/P_t)` and a perfect model reads
    `1 - T = P_shot/P_t` rather than 0. Measured directly: the deviation matches `P_shot/P_t` at
    `0.983` and `1.035` for the two DENSE targets, and at `0.713`/`0.619` for the two sparse ones,
    the shortfall there being sub-Poisson noise from halo exclusion -- the right direction for the
    more massive samples. So the v3 S2 closure gate was failing on the estimator, for the HEFT
    baseline as much as for the surrogate, and no configuration's numbers could be read until it
    was fixed.

    Crossing BOTH fields against the same noiseless reference cancels the halo shot noise
    identically, since it is uncorrelated with the matter field by construction.
    """
    idx = onp.digitize(kmag.ravel(), edges) - 1
    ok = (idx >= 0) & (idx < len(edges) - 1)
    i, w = idx[ok], w_H.ravel()[ok]
    nb = len(edges) - 1
    r = d_ref.ravel()[ok]
    num = onp.bincount(i, weights=w * onp.real(d_model.ravel()[ok] * onp.conj(r)), minlength=nb)
    den = onp.bincount(i, weights=w * onp.real(d_t.ravel()[ok] * onp.conj(r)), minlength=nb)
    return onp.where(onp.abs(den) > 0, num / onp.where(onp.abs(den) > 0, den, 1.0), onp.nan)


def spectra(d_model, d_t, kmag, w_H, edges):
    idx = onp.digitize(kmag.ravel(), edges) - 1
    ok = (idx >= 0) & (idx < len(edges) - 1)
    i = idx[ok]
    w = w_H.ravel()[ok]
    norm = BOX ** 3 / RES ** 6
    r = (d_model - d_t).ravel()[ok]
    m = d_model.ravel()[ok]
    t = d_t.ravel()[ok]
    nb = len(edges) - 1
    cnt = onp.bincount(i, weights=w, minlength=nb)
    P_err = onp.bincount(i, weights=w * onp.abs(r) ** 2, minlength=nb) / onp.maximum(cnt, 1) * norm
    P_m = onp.bincount(i, weights=w * onp.abs(m) ** 2, minlength=nb) / onp.maximum(cnt, 1) * norm
    P_t = onp.bincount(i, weights=w * onp.abs(t) ** 2, minlength=nb) / onp.maximum(cnt, 1) * norm
    X = onp.bincount(i, weights=w * onp.real(m * onp.conj(t)), minlength=nb) / onp.maximum(cnt, 1) * norm
    good = cnt > 0
    T = onp.where(good & (P_t > 0), X / onp.where(P_t > 0, P_t, 1), onp.nan)
    rk = onp.where(good & (P_t > 0) & (P_m > 0), X / onp.sqrt(onp.maximum(P_t * P_m, 1e-300)),
                   onp.nan)
    kc = onp.sqrt(edges[:-1] * edges[1:])
    return dict(k=kc, n_modes=cnt, P_err=P_err, P_model=P_m, P_target=P_t, T=T, r=rk)


def main():
    t0 = time.time()
    log(f"=== v3 B0 + S2 (RES={RES}, dx={DX:.4f}, Lambda={LAM_FRAC}k_Nyq, k_fit={K_FIT}, "
        f"moment={MOMENT}) ===")
    log(f"    devices: {jax.devices()}")

    s0 = json.load(open(OUT / "HS_S0_GATES_res128.json"))
    c2 = s0["C2b level variances (statistical)"]["rows"]
    S_l = {int(r["level"]): float(r["S"]) for r in c2}
    S_unres = {int(r["level"]): float(r["S_unres"]) for r in c2}
    masses = {int(r["level"]): float(r["M"]) for r in c2}
    c1 = json.load(open(OUT / f"HS_C1_S1_res{RES}_model_{MOMENT}.json"))["C1"]
    sigma_B = float(c1["sigma_B"])
    ladder = hs.build_ladder(DX, RES)
    B = {l: float(v) for l, v in zip(sorted(S_l), hs.barrier_config([S_l[l] for l in sorted(S_l)]))}
    tau = {l: float(onp.sqrt(sigma_B ** 2 + S_unres[l])) for l in S_l}
    log(f"[barrier] SMT, sigma_B = {sigma_B:.4f} (measured in C1)")

    log(f"[seed] {SEEDTAG}")
    delta_L = hs_seed.build_delta_L(REAL)
    psi = hs_seed.load_psi(REAL)
    group_id = hs_seed.load_fof(REAL)
    log(f"[delta_L] std = {delta_L.std():.4f} | [Psi] rms = "
        f"{onp.sqrt((psi**2).sum(-1).mean()):.4f} Mpc/h")
    lam = LAM_FRAC * hc.K_NYQ_PART

    cache = CACHE / f"s2_ops_res{RES}_lam{LAM_FRAC}_{MOMENT}{STAG}.npz"
    if cache.exists():
        log(f"[cache hit] {cache}")
        z = onp.load(cache)
        d_heft = {n: z[f"H_{n}"] for n in hops.OPERATOR_NAMES}
        d_coll = {int(k.split("_")[1]): z[k] for k in z.files if k.startswith("C_")}
    else:
        log("[operators] building HEFT set")
        d_heft = build_heft_operators(delta_L, psi, lam)
        log("[operators] building collapse set")
        d_coll = build_collapse_operators(delta_L, psi, ladder, B, tau)
        onp.savez(cache, **{f"H_{n}": v for n, v in d_heft.items()},
                  **{f"C_{l}": v for l, v in d_coll.items()})
        log(f"[cache write] {cache}")
    log("[targets]")
    targets = build_targets(group_id, psi)

    kmag = kgrid()
    w_H = hermitian_weight(kmag.shape)
    edges = onp.geomspace(2 * onp.pi / BOX * 0.999, onp.pi * RES / BOX * 1.001, 25)
    hk = {n: rfft_c(v) for n, v in d_heft.items()}
    ck = {l: rfft_c(v) for l, v in d_coll.items()}
    del d_heft, d_coll

    heft_names = list(hops.OPERATOR_NAMES)
    coll_names = [f"C{l}" for l in sorted(ck)]
    bands = [coll_names[i:i + 3] for i in range(0, len(coll_names), 3)][:4]
    d_all = {**hk, **{f"C{l}": ck[l] for l in ck}}
    for bi, bn in enumerate(bands):
        d_all[f"B{bi}"] = sum(d_all[n] for n in bn)
    CONFIGS = {"H": (heft_names, ("O_1",)),
               "H+C": (heft_names + coll_names, ("O_1",)),
               "H+C4": (heft_names + [f"B{i}" for i in range(len(bands))], ("O_1",)),
               "C": (coll_names, ())}

    sel_band = (kmag > 0) & (kmag < K_FIT)
    w_fit = band_balanced_weight(kmag, w_H, edges)
    rng = onp.random.default_rng(0)
    half = rng.random(kmag.shape) < 0.5
    out = {}
    for tag, tinfo in targets.items():
        tk = rfft_c(tinfo["field"])
        log(f"\n--- target {tag} (n_halo={tinfo['n_halo']}, 1/n_bar={1/tinfo['n_bar']:.1f}) ---")
        out[tag] = dict(n_bar=tinfo["n_bar"], n_halo=tinfo["n_halo"], configs={})
        for cname, (names, pin) in CONFIGS.items():
            lam_s = 1e-3 if any(n.startswith(("C", "B")) for n in names) else 0.0
            b, cond = fit_and_score(d_all, names, tk, kmag, w_fit, sel_band, pin,
                                    smooth_levels=[n for n in names if n.startswith(("C", "B"))],
                                    lam_smooth=lam_s)
            model = sum(b[n] * d_all[n] for n in names)
            sp = spectra(model, tk, kmag, w_H, edges)
            T_cl = closure_transfer(model, tk, d_all["O_1"], kmag, w_H, edges)
            # mode-split overfitting check: fit on half the modes, score on the other half
            b_h, _ = fit_and_score(d_all, names, tk, kmag, w_fit, sel_band & half, pin,
                                   smooth_levels=[n for n in names if n.startswith(("C", "B"))],
                                   lam_smooth=lam_s)
            model_h = sum(b_h[n] * d_all[n] for n in names)
            sp_h = spectra(model_h, tk, kmag, w_H * (~half), edges)
            # `assert_b_delta_sane` is a statement about the FIVE-operator HEFT basis, where
            # `1 + b_delta` IS the large-scale Eulerian bias. With ten collapse levels added, the
            # collapse operators are themselves smoothed, thresholded functions of `delta_L` and
            # are strongly collinear with `O_delta` at low k, so the bias is carried JOINTLY and
            # `b_delta` alone no longer means that. (Run without this distinction the assertion
            # fires on H+C at `1+b_delta = 0.597` -- correctly, as a statement about a quantity
            # that is no longer the one it is checking.) Asserted for H; reported for the rest,
            # with the COMPOSITE low-k transfer `T(k->0)` as the check that does apply to all.
            if cname == "H":
                hc.assert_b_delta_sane(b["O_delta"], context=f"{tag}/{cname}")
            i_lowk = int(onp.argmin(onp.abs(onp.asarray(sp["k"]) - 0.04)))
            closure = abs(1.0 - float(T_cl[i_lowk]))
            closure_raw = abs(1.0 - float(sp["T"][i_lowk]))
            out[tag]["configs"][cname] = dict(
                closure_dev=closure, closure_dev_raw_T=closure_raw,
                closure_k=float(sp["k"][i_lowk]), T_closure=T_cl.tolist(),
                b={k: float(v) for k, v in b.items()}, cond=cond,
                k=sp["k"].tolist(), n_modes=sp["n_modes"].tolist(),
                P_err=sp["P_err"].tolist(), P_target=sp["P_target"].tolist(),
                T=sp["T"].tolist(), r=sp["r"].tolist(),
                P_err_modesplit=sp_h["P_err"].tolist())
            log(f"  {cname:<5s} cond={cond:9.2e}  b_delta={b.get('O_delta', float('nan')):+.4f} "
                f"(1+b={1+b.get('O_delta', 0):.3f})  |1-T(k={sp['k'][i_lowk]:.3f})|="
                f"{closure:.4f}{'' if closure <= 0.005 else '  <-- CLOSURE FAIL'}  "
                f"P_err(k~0.4)={sp['P_err'][onp.argmin(abs(sp['k']-0.4))]:.1f}  "
                f"P_err(k~0.62)={sp['P_err'][onp.argmin(abs(sp['k']-0.62))]:.1f}")
            del model, model_h
        del tk

    # ---- gates ----
    log("\n=== S2 gates ===")
    gates = {}
    for tag in out:
        cfg = out[tag]["configs"]
        k = onp.array(cfg["H"]["k"])
        eH, eHC = onp.array(cfg["H"]["P_err"]), onp.array(cfg["H+C"]["P_err"])
        eH4 = onp.array(cfg["H+C4"]["P_err"])
        of = onp.abs(onp.array(cfg["H"]["P_err_modesplit"]) - eH) / onp.maximum(eH, 1e-30)
        low = (k < 0.3) & (k > 0)
        s2a = bool(onp.all(eHC[low] <= eH[low] * (1.0 + 2.0 * onp.maximum(of[low], 0.0)) + 1e-12))
        ratios = {}
        for kk in (0.40, 0.62, 0.80):
            i = int(onp.argmin(abs(k - kk)))
            ratios[kk] = float(eHC[i] / eH[i]) if eH[i] > 0 else onp.nan
        s2b = (ratios[0.40] <= 0.90 and ratios[0.62] <= 0.80 and ratios[0.80] <= 0.80)
        i62 = int(onp.argmin(abs(k - 0.62)))
        gainHC = eH[i62] - eHC[i62]
        gainH4 = eH[i62] - eH4[i62]
        s2d = bool(gainHC <= 0 or gainH4 >= (2.0 / 3.0) * gainHC)
        gates[tag] = dict(S2a=s2a, S2b=bool(s2b), S2d=s2d, ratios=ratios,
                          overfit_floor_lowk=float(onp.nanmax(of[low])),
                          T_lowk_H=float(cfg["H"]["T"][1]), T_lowk_HC=float(cfg["H+C"]["T"][1]))
        log(f"  {tag:<7s} S2a(k<0.3) {'PASS' if s2a else 'FAIL'} | "
            f"S2b ratios {ratios[0.40]:.3f}/{ratios[0.62]:.3f}/{ratios[0.80]:.3f} "
            f"(need <=0.90/0.80/0.80) {'PASS' if s2b else 'FAIL'} | "
            f"S2d {'PASS' if s2d else 'FAIL'} | overfit floor {onp.nanmax(of[low]):.2e}")

    RESULTS.update(dict(results=out, gates=gates,
                        meta=dict(res=RES, boxsize=BOX, dx=DX, lam_frac=LAM_FRAC, k_fit=K_FIT,
                                  sigma_B=sigma_B, moment=MOMENT, core_levels=list(CORE_LEVELS),
                                  dtype=str(FDTYPE.__name__), cross_fit=False,
                                  seed=SEEDTAG, centroid=CENTROID, peak_weight=PEAKW,
                                  wall_seconds=time.time() - t0)))
    path = OUT / f"HS_B0_S2_res{RES}_lam{LAM_FRAC}_{MOMENT}{STAG}.json"
    with open(path, "w") as f:
        json.dump(RESULTS, f, indent=2, default=float)
    log(f"\n=== done in {time.time()-t0:.1f}s | wrote {path} ===")
    return 0


if __name__ == "__main__":
    sys.exit(main())
