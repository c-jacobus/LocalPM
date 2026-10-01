"""Write the estimator down explicitly, and demonstrate both halves at production scale.

Three facts in the record jointly determine the estimator, and the consequence had not been
drawn:

  1. the posterior MEAN is worse than the MODE in phase (shell-1 `r`: `0.998 -> 0.802`,
     `SUMMARY.md:792`);
  2. `-lnP` is ANTI-correlated with parameter accuracy over the relevant range (Spearman
     `-0.446`, `p = 0.014`; the better-fitting arm has the worse worst-parameter pull in `25/30`,
     `PHASE_RESULTS.md:170`);
  3. marginalizing the `b_i` is CLOSED-FORM, because they enter the model linearly
     (`SUMMARY.md:783`, `heft_p3_1_marginalize_b.py`).

(1) and (2) together say: do NOT use one estimator for both deliverables. A quantity that is
best at the mode (the field, for reconstruction) and a quantity that is systematically WORSE where
`-lnP` is better (the parameters, for cosmology) cannot be read off the same point estimate.
(3) says the parameter half is cheaper than assumed.

THE MODEL, and why the linearity is exact here. The forward model applies the HEFT weight as a
PER-PARTICLE weight at the final deposit only:

    model(delta_L, b)  =  sum_c  b_c * X_c(delta_L),     X_c = scatter( x(delta_L), O_c(delta_L) )

so it is exactly, not approximately, linear in `b` at fixed `delta_L` -- the dynamics `x(delta_L)`
and the operators `O_c(delta_L)` do not involve `b` at all. With a Gaussian likelihood the `b`
integral is therefore exact in closed form, with no expansion and no approximation.

WHAT THIS SCRIPT MEASURES, and none of it existed before at this scale. Everything to date on the
estimator is at `RES=64 / BOX=200`. Here the same algebra runs on the production `256^3 / 1 Gpc`
chunked configuration, at TWO field points:

  * at the TRUE field -- the calibration case: `b_hat` must recover the input `BIAS`;
  * at the chunked-MAP field (`dL_final.npy`, the cold-start reconstruction that reached
    `eta = 1.0000` mid-band) -- the Neyman-Scott case: the field is profiled, not marginalized,
    so `b_hat` is biased and this measures by how much, in sigma, at production scale.

The noise is real-space and white, so `W = 1/sigma^2 I` and the whole normal-equations step is a
real-space contraction -- no FFT. That matters beyond convenience: the estimator as written
composes with the aperiodic/lightcone geometry the project is building toward.

Usage: ET_RES=256 python3 estimator_two_deliverables.py
"""
import json
import os
import time
from pathlib import Path

import numpy as onp

RES_G = int(os.environ.get("ET_RES", 256))
os.environ.setdefault("CI_RES", str(RES_G))
os.environ.setdefault("CI_BUF", os.environ.get("ET_BUF", "32"))
os.environ.setdefault("CI_NP", os.environ.get("ET_NP", "4"))
os.environ.setdefault("CI_CHUNK", "400000")

import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from hyppm.inference import heft_common as hc
import chunk_infer_parallel as CIP
from hyppm import driver, hyperbolic
from hyppm.operators import gradient
from hyppm.paint_gather import gather_multi, scatter_multi_scan
from hyppm.inference.heft_operators_jax import build_operators_jax, OPERATOR_NAMES
from hyppm.ic.local_2lpt import fft_2lpt_psi1
from discodj import DiscoDJ

OUT = Path(os.environ.get("HYPPM_OUT", "../results"))
BOX, NC, BUF, NL, DX, BOX_L = CIP.BOX, CIP.NC, CIP.BUF, CIP.NL, CIP.DX, CIP.BOX_L
DT = CIP.DT
NCH = len(OPERATOR_NAMES)
B_TRUE = onp.array([CIP.BIAS[nm] for nm in OPERATOR_NAMES])


def make_channel_forward(cosmo):
    """`CIP.make_local_forward`, but deposits the five HEFT channels SEPARATELY.

    Identical dynamics -- same schedule, same substep counts, same scatter/gather -- so the
    channel meshes sum (with `BIAS`) to exactly what `CIP`'s own forward returns. The only change
    is that the final deposit carries a `(n, 5)` weight instead of a `(n, 1)` one, which
    `scatter_multi_scan` already supports natively.
    """
    dx = DX
    tau = float(hyperbolic.critical_damping(CIP.CS, 2 * 2 * onp.pi / BOX_L))
    lam_filt = onp.pi / (2 * dx)
    _s = driver.bullfrog_schedule(cosmo, CIP.A_INI, 1.0, CIP.N_P, dtype_num=64)
    _m, _d = driver.subcycle_counts(cosmo, _s["all_a"], dx, CIP.CS)
    sch = {k: [float(v) for v in _s[k]] for k in ("alpha", "beta", "ddrift1", "ddrift2")}
    m_n, deta_n = [int(v) for v in _m], [float(v) for v in _d]
    n = NL ** 3

    def build_q():
        i = jnp.arange(NL, dtype=jnp.float64) * dx
        return jnp.stack(jnp.meshgrid(i, i, i, indexing="ij"), axis=-1).reshape(-1, 3)

    def fwd(dL_loc):
        ops = build_operators_jax(dL_loc, BOX_L, lam_filt)
        W = jnp.stack([ops[nm].reshape(-1) for nm in OPERATOR_NAMES], axis=1).astype(DT)
        del ops
        psi1 = fft_2lpt_psi1(dL_loc, BOX_L).reshape(-1, 3)
        x, pi = driver.initial_state(cosmo, build_q(), psi1, 0.0, CIP.A_INI)
        x, pi = x.astype(DT), pi.astype(DT)
        del psi1
        phi = jnp.zeros((NL,) * 3, dtype=DT)
        phi_prev = phi

        def step(i, x, pi, phi, phi_prev):
            x_mid = x + DT(sch["ddrift1"][i]) * pi
            d = scatter_multi_scan(x_mid, jnp.ones((n, 1), dtype=DT), NL, BOX_L, CIP.CHUNK)[0]
            d = d / (n / NL ** 3) - 1.0
            phi, phi_prev = driver.field_subcycle(phi, phi_prev, d, dx, deta_n[i], CIP.CS, tau,
                                                  m_n[i])
            acc = jnp.stack([-gradient(phi, dx, axis=a) for a in range(3)], axis=0)
            A = gather_multi(acc, x_mid, NL, BOX_L, CIP.CHUNK)
            pi = DT(sch["alpha"][i]) * pi + DT(sch["beta"][i]) * A
            return x_mid + DT(sch["ddrift2"][i]) * pi, pi, phi, phi_prev

        for i in range(CIP.N_P):
            x, pi, phi, phi_prev = step(i, x, pi, phi, phi_prev)
        mesh = scatter_multi_scan(x, W, NL, BOX_L, CIP.CHUNK)
        return mesh.astype(jnp.float64) / (n / NL ** 3)

    return fwd


def channel_cores(fwd_ch, dL_global, origins):
    """The five channel maps on every core, assembled into `(5, RES_G^3)` global arrays."""
    X = onp.zeros((NCH,) + (RES_G,) * 3)
    f = jax.jit(fwd_ch)
    for o in origins:
        m = onp.asarray(f(CIP.extract_patch(dL_global, o)))
        X[:, o[0]:o[0] + NC, o[1]:o[1] + NC, o[2]:o[2] + NC] = \
            m[:, BUF:BUF + NC, BUF:BUF + NC, BUF:BUF + NC]
        del m
    return X


def normal_equations(X, y, sigma):
    """`A = X^T W X`, `Atb = X^T W y` for white real-space noise, `W = I/sigma^2`."""
    Xf = X.reshape(NCH, -1)
    A = (Xf @ Xf.T) / sigma ** 2
    Atb = (Xf @ y.reshape(-1)) / sigma ** 2
    return A, Atb


def marginalize_b(A, Atb, mu_p, Sigma_p):
    """Exact Gaussian marginal over `b`. Mirrors `heft_p3_1_marginalize_b.marginalize_b`."""
    P = onp.linalg.inv(Sigma_p)
    b_hat = onp.linalg.solve(A, Atb)
    A_post = A + P
    cov_post = onp.linalg.inv(A_post)
    b_post = cov_post @ (A @ b_hat + P @ mu_p)
    c = b_hat @ A @ b_hat + mu_p @ P @ mu_p - b_post @ A_post @ b_post
    _s, logdet = onp.linalg.slogdet(onp.eye(A.shape[0]) + Sigma_p @ A)
    return dict(b_hat=b_hat, b_post=b_post, cov_post=cov_post,
                volume_term=float(-0.5 * logdet), quad_term=float(-0.5 * c))


def report(tag, A, Atb, sigma_y):
    b_hat = onp.linalg.solve(A, Atb)
    C = onp.linalg.inv(A)
    sd = onp.sqrt(onp.diag(C))
    pull = (b_hat - B_TRUE) / sd
    corr = C / onp.outer(sd, sd)
    print(f"\n  --- {tag} ---", flush=True)
    print("    param        truth      b_hat       sd         pull", flush=True)
    for i, nm in enumerate(OPERATOR_NAMES):
        print(f"    {nm:10s} {B_TRUE[i]:8.4f}  {b_hat[i]:9.4f}  {sd[i]:9.3e}  "
              f"{pull[i]:+9.2f}", flush=True)
    print(f"    cond(A) = {onp.linalg.cond(A):.4g}   max |pull| = {onp.max(onp.abs(pull)):.2f}",
          flush=True)
    print("    correlation matrix of b_hat:", flush=True)
    for i, nm in enumerate(OPERATOR_NAMES):
        print("      " + f"{nm:10s}" + " ".join(f"{corr[i, j]:+6.3f}" for j in range(NCH)),
              flush=True)
    return dict(b_hat=b_hat.tolist(), sd=sd.tolist(), pull=pull.tolist(),
                cond=float(onp.linalg.cond(A)), corr=corr.tolist())


def main():
    t0 = time.time()
    cosmo = (DiscoDJ(dim=3, res=4, boxsize=BOX, cosmo=hc.QUIJOTE_COSMO_KWARGS,
                     precision="double").with_timetables()).cosmo
    origins = CIP.chunk_origins()
    fwd_ch = make_channel_forward(cosmo)
    print(f"=== the estimator, at production scale: {RES_G}^3 / {BOX:.0f} Mpc, "
          f"{CIP.N_CHUNK**3} cores of {NC*DX:.0f} Mpc ===", flush=True)

    src = Path(os.environ.get("ET_FIELDS", str(OUT / "barrier256")))
    dL_true = jnp.asarray(onp.load(src / "dL_true.npy").astype(onp.float64))
    dL_map = jnp.asarray(onp.load(src / "dL_final.npy").astype(onp.float64))

    # channel maps at the TRUE field, and with them the mock the inference actually used
    X_true = channel_cores(fwd_ch, dL_true, origins)
    model_clean = onp.tensordot(B_TRUE, X_true, axes=1)
    rng = onp.random.default_rng(3)
    sigma = CIP.NOISE_FRAC * float(onp.std(model_clean))
    y = model_clean + sigma * rng.normal(size=(RES_G,) * 3)
    print(f"    channel maps at truth ({time.time()-t0:.0f}s), sigma={sigma:.5g}", flush=True)

    # the sum of the channels must reproduce CIP's own single-channel forward exactly
    chk = onp.asarray(jax.jit(CIP.make_local_forward(cosmo))(
        CIP.extract_patch(dL_true, origins[0])))[BUF:BUF + NC, BUF:BUF + NC, BUF:BUF + NC]
    ref = model_clean[0:NC, 0:NC, 0:NC]
    rel = float(onp.max(onp.abs(chk - ref)) / onp.max(onp.abs(ref)))
    print(f"    CHECK linearity/consistency: sum_c b_c X_c vs CIP forward -> {rel:.3e}", flush=True)

    A_t, Atb_t = normal_equations(X_true, y, sigma)
    res_truth = report("b at the TRUE field (calibration: must recover BIAS)", A_t, Atb_t, sigma)
    del X_true

    X_map = channel_cores(fwd_ch, dL_map, origins)
    A_m, Atb_m = normal_equations(X_map, y, sigma)
    res_map = report("b at the chunked-MAP field (profiled -- the Neyman-Scott case)",
                     A_m, Atb_m, sigma)

    # the marginal: what the volume term profiling omits is actually worth here
    marg = {}
    for width, lab in ((1.0, "weak"), (10.0, "very weak")):
        Sig = onp.diag((width * onp.maximum(onp.abs(B_TRUE), 0.1)) ** 2)
        for tag, (A_, Atb_) in (("truth", (A_t, Atb_t)), ("map", (A_m, Atb_m))):
            m = marginalize_b(A_, Atb_, onp.zeros(NCH), Sig)
            marg[f"{tag}_{lab}"] = {k: (v.tolist() if hasattr(v, "tolist") else v)
                                    for k, v in m.items()}
            print(f"    marginal ({tag}, {lab} prior): volume term "
                  f"{m['volume_term']:+.2f} nats, |b_post - b_hat| = "
                  f"{onp.linalg.norm(m['b_post'] - m['b_hat']):.3e}", flush=True)

    out = dict(res=RES_G, box=BOX, n_chunk=CIP.N_CHUNK ** 3, buf=BUF, n_p=CIP.N_P,
               sigma=sigma, names=list(OPERATOR_NAMES), b_true=B_TRUE.tolist(),
               linearity_check=rel, at_truth=res_truth, at_map=res_map, marginal=marg)
    with open(OUT / f"estimator_two_deliverables_{RES_G}.json", "w") as fh:
        json.dump(out, fh, indent=1)
    print(f"\n    wrote {OUT}/estimator_two_deliverables_{RES_G}.json  "
          f"({time.time()-t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
