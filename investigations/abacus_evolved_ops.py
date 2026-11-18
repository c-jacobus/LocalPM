"""HEFT operators from the EVOLVED Lagrangian displacement (REALISTIC_HALO_MODEL.md, 2026-10-30 session).

Question: HEFT today is a function of the invariants of the LINEAR field at q, carried to x by the N-body. Does a
function of the invariants of the evolved deformation tensor F_ij = d psi_i / d q_j (all LPT orders + shell crossing)
predict the galaxy field better, on the same forward, out of sample?

Protocol = `abacus_tracer_validation.py` (7.5 / 7.20): AbacusSummit small boxes, Abacus's own ICs truncated to 256^3,
Zel'dovich ICs -> BullFrog PM (run_no_split_at_s, s = 8) to z = 0.2, redshift space along z, CompaSO HOD targets
(bgs: central-dominated; sat: f_sat 0.29). Coefficients fit on TRAIN boxes at k <= 0.4, scored on TEST boxes per shell:
P_err / P_shot and r(k). The cached 7.5 fields hold no positions, so stage `build` reruns that forward (CPU, float32 as
before) and saves the state; stage `ops` builds BOTH arms with ONE functional of a displacement field:

    psi -> F_ij = d_j psi_i (spectral, periodic validation box), D = -sym(F); O_delta = tr D, O_delta2 = (tr D)^2,
           O_s2 = (2/3) I1^2 - 2 I2(D), O_lap = lap tr D                 (the 7.5 HEFT basis when psi = psi_ZA)
    extras (evolved only): I3(D), omega^2 = |antisym F|^2 (Lagrangian vorticity: zero at every LPT order),
           s3 = the archived deformation.py collapse indicator on A = I + F, mu = 1/sqrt(J^2 + eps^2) (J = det A)

applied to psi_ZA D(z)/D(1) (arm L) and to the evolved psi (arm E), each after the same Lagrangian filter W(k):
sharp-k at Lambda = k_Nyq/2 (HEFT's), or a Gaussian of R = 2 / 4 / 6 Mpc/h. Arm L at `lam` must reproduce the cached
HEFT fields up to the forward's float32 roundoff on a different device: that is the nesting check.

    JAX_PLATFORMS=cpu python abacus_evolved_ops.py build PH        -> $SCRATCH/hyppm_runs/abacus_evolved_ops/ph{PH}_state.npz
    JAX_PLATFORMS=cpu python abacus_evolved_ops.py ops PH          -> ph{PH}_ops.npz (deposited operator fields)
    python abacus_evolved_ops.py fit TRAIN TEST                    -> results/abacus_tracer_val_evolved.{json,png}

CPU only by design (2026-10-30: four production Omega_m chains occupied the node's GPUs; CLAUDE.md forbids GPU work
beside them). Absolute checks (CLAUDE.md READ FIRST) are the harness's own: sigma_8 vs the band-limited prediction,
evolved skewness vs the cosmology floor, both asserted in `build`.
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as onp

sys.path.insert(0, str(Path(__file__).resolve().parent))
import abacus_tracer_validation as AV          # noqa: E402  (enables x64)
import jax                                      # noqa: E402
import jax.numpy as jnp                         # noqa: E402

OUT2 = Path("/pscratch/sd/c/cjacobus/hyppm_runs/abacus_evolved_ops")
RES, BOX, DX = AV.RES, AV.BOX, AV.DX
LAM = 0.5 * onp.pi / DX                                  # k_Nyq / 2, the 7.5 HEFT cut
SPECS = {"lam": ("sharpk", LAM), "g2": ("gauss", 2.0), "g4": ("gauss", 4.0), "g6": ("gauss", 6.0)}
BASE = ("O_delta", "O_delta2", "O_s2", "O_lap")
EXTRA = ("O_I3", "O_om2", "O_s3", "O_mu")
log = AV.log


# ============================================================================== stage 1: the 7.5 forward, state saved
def build(ph):
    from discodj import DiscoDJ
    from hyppm import hyperbolic, calibration
    from hyppm.ic.local_2lpt import fft_2lpt_psi1
    from hyppm.inference import heft_common as hc
    from hyppm.inference.heft_rsd_forward import build_q_grid
    from hyppm.inference.heft_common import wrap_pm_diff
    from hyppm.paint import deposit_plain
    from hyppm.run_no_split_smooth import run_no_split_at_s
    OUT2.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    dj = DiscoDJ(dim=3, res=RES, boxsize=BOX, cosmo=AV.COSMO, precision="double").with_timetables() \
        .with_linear_ps(transfer_function="Eisenstein-Hu")
    cosmo = dj.cosmo
    a_ic = 1.0 / 100.0
    dL = AV.load_ic(ph) * float(cosmo.Dplus(1.0)) / float(cosmo.Dplus(a_ic))
    kx, ky, kz = AV.kgrid()
    kmag = onp.sqrt(kx ** 2 + ky ** 2 + kz ** 2)
    p_t = onp.asarray(dj.evaluate_linear_ps(1.0, jnp.asarray(onp.where(kmag > 0, kmag, 1.0))))
    p_t = onp.where(kmag > 0, p_t, 0.0)
    s8 = float(calibration.sigma_R(dL, BOX, 8.0))
    s8e = float(calibration.expected_sigma_R(p_t, BOX, 8.0))
    log(f"[ph{ph}] sigma_8(delta_L) {s8:.4f}, band-limited expected {s8e:.4f} (ratio {s8 / s8e:.3f})  ({time.time() - t0:.0f}s)")
    assert 0.85 < s8 / s8e < 1.15, "IC amplitude miscalibrated"
    q = build_q_grid(RES, BOX).reshape(-1, 3)
    psi1 = fft_2lpt_psi1(jnp.asarray(dL), BOX).reshape(-1, 3)          # unit growth
    tau = float(hyperbolic.critical_damping(1.0, 2 * 2 * onp.pi / BOX))
    log(f"[ph{ph}] ICs ready, running the PM on {jax.devices()[0].platform}  ({time.time() - t0:.0f}s)")
    out = run_no_split_at_s(cosmo, q, psi1, 0.0, BOX, RES, hc.A_INI, AV.A_END, 8, cs=1.0, tau=tau, dtype_num=32,
                            worder=AV.WORDER, n_max=8)
    psi = onp.asarray(wrap_pm_diff(out["pos"] - q, BOX))
    x = (onp.asarray(q) + psi) % BOX
    vpar = onp.asarray(out["pi"])[:, 2] * float(AV.A_END * cosmo.Dplusda(AV.A_END))
    s = x.copy()
    s[:, 2] = (s[:, 2] + vpar) % BOX
    log(f"[ph{ph}] PM done  ({time.time() - t0:.0f}s)")
    m = onp.asarray(deposit_plain(jnp.asarray(x), jnp.ones((len(x), 1)), RES, BOX, worder=AV.WORDER))
    dm = m / m.mean() - 1
    sk = float(((dm - dm.mean()) ** 3).mean() / dm.std() ** 3)
    floor = float(calibration.floor_from_target(p_t, BOX)) * float(cosmo.Dplus(AV.A_END) / cosmo.Dplus(1.0))
    log(f"[ph{ph}] evolved matter z={AV.Z}: sigma {dm.std():.3f} skew {sk:+.2f} max {dm.max():.0f} "
        f"(cosmology floor {floor:.2f})  ({time.time() - t0:.0f}s)")
    assert sk > floor, "evolved field not nonlinear"
    Dz = float(cosmo.Dplus(AV.A_END) / cosmo.Dplus(1.0))
    meta = dict(phase=ph, sigma8=s8, sigma8_expected=s8e, skew=sk, skew_floor=floor, D_z=Dz,
                platform=jax.devices()[0].platform, sigma_psi_ev=float(psi.std()), sigma_psi_za=float(psi1.std()) * Dz)
    onp.savez(OUT2 / f"ph{ph}_state{AV.RTAG}.npz", meta=json.dumps(meta), psi_ev=psi.astype(onp.float32),
              psi_za=(onp.asarray(psi1) * Dz).astype(onp.float32), pi=onp.asarray(out["pi"]).astype(onp.float32),
              s=s.astype(onp.float32), dL=dL.astype(onp.float32))
    log(f"[ph{ph}] saved {OUT2 / f'ph{ph}_state{AV.RTAG}.npz'}  ({time.time() - t0:.0f}s)")


# ============================================================================== stage 2: operators of a displacement
def _filter(kmag, spec):
    kind, val = SPECS[spec]
    if kind == "sharpk":
        return (kmag <= val).astype(onp.float64)
    return onp.exp(-0.5 * (kmag * val) ** 2)


def ops_from_psi(psi, W, extras):
    """psi (RES, RES, RES, 3) real; W (RES, RES, RES/2+1) Lagrangian filter. Returns dict of mean-subtracted operator
    fields (O_delta kept as is, like heft_operators.build_operators)."""
    kx, ky, kz = AV.kgrid()
    kv = [kx, ky, kz]
    k2 = kx ** 2 + ky ** 2 + kz ** 2
    pk = [onp.fft.rfftn(psi[..., i].astype(onp.float64)) * W for i in range(3)]
    F = {}
    for i in range(3):
        for j in range(3):
            F[(i, j)] = onp.fft.irfftn(1j * kv[j] * pk[i], s=(RES,) * 3)     # F_ij = d_j psi_i
    D = {(i, j): -0.5 * (F[(i, j)] + F[(j, i)]) for i in range(3) for j in range(i, 3)}
    I1 = D[(0, 0)] + D[(1, 1)] + D[(2, 2)]                                   # = -div psi = delta at linear order
    I2 = (D[(0, 0)] * D[(1, 1)] - D[(0, 1)] ** 2 + D[(0, 0)] * D[(2, 2)] - D[(0, 2)] ** 2
          + D[(1, 1)] * D[(2, 2)] - D[(1, 2)] ** 2)
    s2 = (2.0 / 3.0) * I1 ** 2 - 2.0 * I2
    lap = onp.fft.irfftn(-k2 * onp.fft.rfftn(I1), s=(RES,) * 3)
    o = dict(O_delta=I1, O_delta2=I1 ** 2 - onp.mean(I1 ** 2), O_s2=s2 - onp.mean(s2), O_lap=lap)
    stats = dict(sigma_delta=float(I1.std()), min_delta=float(I1.min()), max_delta=float(I1.max()))
    if extras:
        I3 = (D[(0, 0)] * (D[(1, 1)] * D[(2, 2)] - D[(1, 2)] ** 2) - D[(0, 1)] * (D[(0, 1)] * D[(2, 2)] - D[(1, 2)] * D[(0, 2)])
              + D[(0, 2)] * (D[(0, 1)] * D[(1, 2)] - D[(1, 1)] * D[(0, 2)]))
        om2 = sum((0.5 * (F[(i, j)] - F[(j, i)])) ** 2 for i in range(3) for j in range(i + 1, 3))
        # archived deformation.py: invariants of A = I + F, s3 = sig(-I1/e) sig(I2/e) sig(-I3/e), e = 0.3
        a = {(i, j): F[(i, j)] + (1.0 if i == j else 0.0) for i in range(3) for j in range(3)}
        A1 = a[(0, 0)] + a[(1, 1)] + a[(2, 2)]
        A2 = (a[(0, 0)] * a[(1, 1)] - a[(0, 1)] * a[(1, 0)] + a[(0, 0)] * a[(2, 2)] - a[(0, 2)] * a[(2, 0)]
              + a[(1, 1)] * a[(2, 2)] - a[(1, 2)] * a[(2, 1)])
        J = (a[(0, 0)] * (a[(1, 1)] * a[(2, 2)] - a[(1, 2)] * a[(2, 1)]) - a[(0, 1)] * (a[(1, 0)] * a[(2, 2)] - a[(1, 2)] * a[(2, 0)])
             + a[(0, 2)] * (a[(1, 0)] * a[(2, 1)] - a[(1, 1)] * a[(2, 0)]))
        sig = lambda u: 1.0 / (1.0 + onp.exp(-onp.clip(u, -60, 60)))
        s3 = sig(-A1 / 0.3) * sig(A2 / 0.3) * sig(-J / 0.3)
        mu = 1.0 / onp.sqrt(J ** 2 + 0.1 ** 2)
        o.update(O_I3=I3 - I3.mean(), O_om2=om2 - om2.mean(), O_s3=s3 - s3.mean(), O_mu=mu - mu.mean())
        stats.update(J_neg_frac=float((J < 0).mean()), J_min=float(J.min()), mean_s3=float(s3.mean()),
                     sigma_om=float(onp.sqrt(om2.mean())), mean_mu=float(mu.mean()))
    return o, stats


def ops(ph):
    from hyppm.paint import deposit_plain
    t0 = time.time()
    z = onp.load(OUT2 / f"ph{ph}_state{AV.RTAG}.npz")
    meta = json.loads(str(z["meta"]))
    s = jnp.asarray(z["s"].astype(onp.float64))
    psi_ev = z["psi_ev"].reshape((RES,) * 3 + (3,))
    psi_za = z["psi_za"].reshape((RES,) * 3 + (3,))
    kx, ky, kz = AV.kgrid()
    kmag = onp.sqrt(kx ** 2 + ky ** 2 + kz ** 2)
    dep = lambda w: onp.asarray(deposit_plain(s, jnp.asarray(onp.asarray(w, onp.float64).reshape(-1, 1)), RES, BOX,
                                              worder=AV.WORDER)).astype(onp.float32)
    fields = {"O_1_cpu": dep(onp.ones(RES ** 3))}
    log(f"[ph{ph}] O_1 deposited ({time.time() - t0:.0f}s)")
    stats = {}
    for spec in SPECS:
        W = _filter(kmag, spec)
        for arm, psi in (("L", psi_za), ("E", psi_ev)):
            o, st = ops_from_psi(psi, W, extras=(arm == "E"))
            stats[f"{arm}{spec}"] = st
            for nm, f in o.items():
                fields[f"{arm}{spec}_{nm}"] = dep(f.reshape(-1))
            log(f"[ph{ph}] {arm}{spec}: " + " ".join(f"{k} {v:.4g}" for k, v in st.items()) + f"  ({time.time() - t0:.0f}s)")
    meta["ops_stats"] = stats
    onp.savez(OUT2 / f"ph{ph}_ops.npz", meta=json.dumps(meta), **fields)
    log(f"[ph{ph}] saved {OUT2 / f'ph{ph}_ops.npz'} ({len(fields)} fields)  ({time.time() - t0:.0f}s)")


# ============================================================================== stage 3: the 7.5 fit on the new basis
def box_modes(ph, names):
    """AV.box_modes, loading lazily from the 7.5 cache AND this script's ops file (the cache's 4 GB s4 file untouched)."""
    z0 = onp.load(AV.OUT / f"ph{ph}.npz")
    z1 = onp.load(OUT2 / f"ph{ph}_ops.npz")
    kx, ky, kz = AV.kgrid()
    kmag = onp.sqrt(kx ** 2 + ky ** 2 + kz ** 2)
    wH = onp.full(kz.shape[-1], 2.0)
    wH[0] = 1.0
    wH[-1] = 1.0
    wH = onp.broadcast_to(wH[None, None, :], kmag.shape)
    sel = (kmag > 0) & (kmag <= AV.K_SC)
    F = {}
    for n in names:
        f = (z1[n] if n in z1.files else z0[n]).astype(onp.float64)
        if n.startswith("T_"):
            F[n + "_N"] = float(f.sum())
            f = f / f.mean() - 1.0
        F[n] = onp.fft.rfftn(f)[sel] / RES ** 3
    s2 = lambda k: onp.sin(0.5 * k * DX) ** 2
    cic = lambda k: 1 - 2.0 / 3.0 * s2(k)
    F["_k"], F["_w"], F["_ctsc"] = kmag[sel], wH[sel], (cic(kx) * cic(ky) * cic(kz))[sel]
    F["_meta"] = json.loads(str(z0["meta"]))
    return F


def models():
    one = lambda names: [[(n, 1.0)] for n in names]
    m = {}
    m["HEFT"] = one(["H_" + n for n in ("O_1", "O_delta", "O_delta2", "O_s2", "O_lap")])        # 7.5 cache (GPU forward)
    m["SC fixed (production)"] = [[(f"C{l}_old", 1.0) for l in AV.LEV]]
    B = AV.hats(3)
    m["S3: 3 hats x cen/sat + O_1"] = ([[(f"C{l}_cen", B[j, i]) for i, l in enumerate(AV.LEV) if B[j, i] > 0] for j in range(3)]
                                       + [[(f"C{l}_sat", B[j, i]) for i, l in enumerate(AV.LEV) if B[j, i] > 0] for j in range(3)]
                                       + [[("O_1_rsd", 1.0)]])
    for sp in SPECS:
        L = [f"L{sp}_{n}" for n in BASE]
        E = [f"E{sp}_{n}" for n in BASE]
        X = [f"E{sp}_{n}" for n in EXTRA]
        m[f"HEFT rebuilt [{sp}]"] = one(["O_1_cpu"] + L)
        m[f"EVOLVED [{sp}]"] = one(["O_1_cpu"] + E)
        m[f"EVOLVED +4 [{sp}]"] = one(["O_1_cpu"] + E + X)
        m[f"HEFT + EV(delta, s2) +4 [{sp}]"] = one(["O_1_cpu"] + L + [f"E{sp}_O_delta", f"E{sp}_O_s2"] + X)
        m[f"HEFT +4 [{sp}]"] = one(["O_1_cpu"] + L + X)
        for x in EXTRA:                                             # ablation: one evolved invariant at a time on HEFT
            m[f"HEFT + {x[2:]} [{sp}]"] = one(["O_1_cpu"] + L + [f"E{sp}_{x}"])
        m[f"HEFT + s3 + mu [{sp}]"] = one(["O_1_cpu"] + L + [f"E{sp}_O_s3", f"E{sp}_O_mu"])
        m[f"HEFT + om2 + I3 [{sp}]"] = one(["O_1_cpu"] + L + [f"E{sp}_O_om2", f"E{sp}_O_I3"])
    return m


def fit(train, test):
    AV.box_modes = box_modes
    AV.models = models
    os.environ.setdefault("AV_TAG", "_evolved")
    AV.fit(train, test)


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "build":
        build(sys.argv[2])
    elif cmd == "ops":
        ops(sys.argv[2])
    elif cmd == "fit":
        fit(sys.argv[2].split(","), sys.argv[3].split(","))
    else:
        raise SystemExit(__doc__)
