"""GRAVITY_SPLIT_SOLVER.md G1 -- L0 multigrid with isolated boundaries (hyppm/mg.py +
hyppm/gravity/split/long_range.py). P1: convergence factor <= 0.1 per V-cycle; n_V <= 4 cold with
n_DC = 2 meets the criterion; dot-product <= 1e-6 (fp32).

1. Convergence factor: asymptotic residual ratio per V-cycle, homogeneous Dirichlet, random rhs,
   7-point operator, weighted Jacobi (the IC setting) vs symmetric red-black Gauss-Seidel.
2. n_V, n_DC by the known-limit criterion: algebraic error <= 0.1 x discretisation error, on the
   FORCE (4th-order central gradient), for a Gaussian blob of width sigma = alpha h_lo (alpha = 1.8):
   the long-range source is G_sigma-smoothed, so its content lives at k <~ 1/sigma. The blob's
   isolated potential is analytic, phi = -M erf(r / (sqrt 2 sigma)) / (4 pi r). Discretisation
   error = converged 4th-order discrete solution vs analytic; algebraic = (n_V, n_DC) vs converged.
   Blob at 4 sub-cell offsets.
3. Dot-product test of the full isolated chain rho -> phi (multipole boundary + solve), fp64 and
   fp32: (<u, S v> - <S^T u, v>) / (|u| |S v|).
4. Timing: forward and forward+VJP at n = 127, 255, 767 (1, 2, 6 Gpc/h at h_lo = 7.8125), fp32,
   plus the number of kernels in the compiled module (fusions + custom calls).

    CUDA_VISIBLE_DEVICES=0 python investigations/gravity_split_g1.py
"""
import json
import os
import sys
import time

import numpy as onp
import jax
import jax.numpy as jnp
from scipy.special import erf

jax.config.update("jax_enable_x64", True)
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from hyppm import mg  # noqa: E402
from hyppm.gravity.split import long_range as lr  # noqa: E402

REPO = os.path.join(os.path.dirname(__file__), "..")
H_LO = 1000.0 / 512 * 4          # 7.8125, the IC L0 spacing
ALPHA = 1.8
SIGMA = ALPHA * H_LO


def conv_factor(n=127, smoother="rbgs", cycles=8):
    f = jax.random.normal(jax.random.PRNGKey(0), (n,) * 3, jnp.float64)
    A = lambda u: -mg.apply_stencil(u, H_LO, mg.TAPS_2ND, "dirichlet")
    res = []
    for c in range(1, cycles + 1):
        u = jax.jit(lambda r, c=c: mg.mg_apply(r, 0.0, H_LO, mg.TAPS_2ND, c, "dirichlet", smoother=smoother))(f)
        res.append(float(jnp.linalg.norm(f - A(u)) / jnp.linalg.norm(f)))
    return res


def grad4(u, h):
    """4th-order central gradient, interior (zero outside is irrelevant: the blob is far inside)."""
    c = (1.0 / 12, -8.0 / 12, 0.0, 8.0 / 12, -1.0 / 12)
    out = []
    for a in range(3):
        g = sum(cj * jnp.roll(u, -(j - 2), a) for j, cj in enumerate(c))
        out.append(g / h)
    return jnp.stack(out)


def blob(n, offset):
    x = (onp.arange(n) + 1.0) * H_LO
    c = 0.5 * (n + 1) * H_LO + onp.asarray(offset) * H_LO
    X, Y, Z = onp.meshgrid(x, x, x, indexing="ij")
    r = onp.sqrt((X - c[0]) ** 2 + (Y - c[1]) ** 2 + (Z - c[2]) ** 2)
    rho = onp.exp(-r ** 2 / (2 * SIGMA ** 2)) / (2 * onp.pi * SIGMA ** 2) ** 1.5    # unit mass
    rs = onp.where(r > 0, r, 1e-9)
    phi = -erf(rs / (onp.sqrt(2) * SIGMA)) / (4 * onp.pi * rs)
    phi = onp.where(r > 0, phi, -onp.sqrt(2 / onp.pi) / (4 * onp.pi * SIGMA))
    return rho, phi, r


def criterion(n=127):
    rows = []
    for off in ((0, 0, 0), (0.5, 0, 0), (0.5, 0.5, 0), (0.37, 0.21, 0.13)):
        rho, phi_ex, r = blob(n, off)
        rho_j = jnp.asarray(rho)
        conv = lr.solve_isolated(rho_j, H_LO, n_v=30, n_dc=12)
        g_ex = grad4(jnp.asarray(phi_ex), H_LO)
        g_cv = grad4(conv, H_LO)
        m = (r > 2 * H_LO) & (r < 6 * SIGMA)                    # force region, away from the stencil edge
        nrm = float(jnp.sqrt(jnp.mean(jnp.sum(g_ex ** 2, 0)[m])))
        disc = float(jnp.sqrt(jnp.mean(jnp.sum((g_cv - g_ex) ** 2, 0)[m]))) / nrm
        c7 = lr.solve_isolated(rho_j, H_LO, n_v=30, n_dc=0)
        disc7 = float(jnp.sqrt(jnp.mean(jnp.sum((grad4(c7, H_LO) - g_ex) ** 2, 0)[m]))) / nrm
        alg = {}
        for nv in (1, 2, 3, 4, 6):
            for ndc in (0, 1, 2, 3):
                u = lr.solve_isolated(rho_j, H_LO, n_v=nv, n_dc=ndc)
                ref = conv if ndc > 0 else c7
                alg[f"{nv},{ndc}"] = float(jnp.sqrt(jnp.mean(jnp.sum((grad4(u, H_LO) - grad4(ref, H_LO)) ** 2, 0)[m]))) / nrm
        rows.append(dict(offset=list(off), disc_4th=disc, disc_7pt=disc7, alg=alg))
        print(f"offset {off}: force discretisation error 4th-order {disc:.2e}, 7-point {disc7:.2e}; "
              f"algebraic (n_V,n_DC): " + " ".join(f"{k}:{v:.1e}" for k, v in alg.items() if k.endswith(",2") or k.endswith(",0")),
              flush=True)
    return rows


def dot_test(n=63, dtype=jnp.float64):
    k1, k2 = jax.random.split(jax.random.PRNGKey(3))
    v = jax.random.normal(k1, (n,) * 3, jnp.float64).astype(dtype)
    u = jax.random.normal(k2, (n,) * 3, jnp.float64).astype(dtype)
    S = lambda r: lr.solve_isolated(r, H_LO, n_v=4, n_dc=2)
    Sv, vjp = jax.vjp(S, v)
    (STu,) = vjp(u)
    return float(abs(jnp.vdot(u, Sv) - jnp.vdot(STu, v)) / (jnp.linalg.norm(u) * jnp.linalg.norm(Sv)))


def timing(n, n_v, n_dc):
    rho = jax.random.normal(jax.random.PRNGKey(5), (n,) * 3, jnp.float32)
    f = jax.jit(lambda r: lr.solve_isolated(r, H_LO, n_v=n_v, n_dc=n_dc))
    g = jax.jit(jax.grad(lambda r: jnp.sum(lr.solve_isolated(r, H_LO, n_v=n_v, n_dc=n_dc) * r)))

    def t(fn):
        jax.block_until_ready(fn(rho))
        ts = []
        for _ in range(3):
            t0 = time.perf_counter()
            jax.block_until_ready(fn(rho))
            ts.append(time.perf_counter() - t0)
        return float(onp.median(ts))
    txt = f.lower(rho).compile().as_text()
    kernels = txt.count(" fusion(") + txt.count("custom-call(")
    return dict(n=n, box_gpc=n * H_LO / 1000, forward_s=t(f), grad_s=t(g), kernels_forward_hlo=kernels)


def main():
    out = {}
    for sm in ("jacobi", "rbgs"):
        r = conv_factor(smoother=sm)
        rho_c = r[-1] / r[-2]
        out[f"conv_{sm}"] = dict(residuals=r, factor=rho_c)
        print(f"{sm}: residual per cycle " + " ".join(f"{v:.1e}" for v in r) + f" -> factor {rho_c:.3f}", flush=True)
    prev = f"{REPO}/results/g1_multigrid.json"
    if os.environ.get("G1_SKIP_CRITERION") and os.path.exists(prev):
        out["criterion"] = json.load(open(prev))["criterion"]
    else:
        out["criterion"] = criterion()
        os.makedirs(f"{REPO}/results", exist_ok=True)
        json.dump(dict(criterion=out["criterion"]), open(prev, "w"))
    worst_disc = max(r["disc_4th"] for r in out["criterion"])
    ok = sorted((int(k.split(",")[0]), int(k.split(",")[1])) for k in out["criterion"][0]["alg"]
                if int(k.split(",")[1]) > 0 and max(r["alg"][k] for r in out["criterion"]) <= 0.1 * worst_disc)
    out["choice"] = dict(worst_disc_4th=worst_disc, passing=ok, chosen=(ok[0] if ok else None))
    print(f"criterion (alg <= 0.1 disc = {0.1 * worst_disc:.1e}): passing (n_V, n_DC) {ok}", flush=True)
    out["dot"] = dict(f64=dot_test(dtype=jnp.float64), f32=dot_test(dtype=jnp.float32))
    print(f"dot-product test: f64 {out['dot']['f64']:.1e}, f32 {out['dot']['f32']:.1e}", flush=True)
    nv, ndc = out["choice"]["chosen"] or (4, 2)
    print(f"f32 dtype preserved: {lr.solve_isolated(jnp.ones((15,) * 3, jnp.float32), H_LO, 2, 2).dtype}", flush=True)
    out["timing"] = []
    for n in (127, 255, 767):
        try:
            tm = timing(n, nv, ndc)
        except Exception as ex:  # noqa: BLE001
            tm = dict(n=n, error=str(ex)[:200])
        out["timing"].append(tm)
        print("timing", tm, flush=True)
    os.makedirs(f"{REPO}/results", exist_ok=True)
    with open(f"{REPO}/results/g1_multigrid.json", "w") as fo:
        json.dump(out, fo, indent=1)


if __name__ == "__main__":
    main()
