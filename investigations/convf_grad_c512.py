"""Forward + GRADIENT of one 1 Gpc/h chunk (C = 512 + 24, 8-cell 2LPT ghosts, open BCs, 1x mesh, 12 steps from a = 0.1) at the
production spacing (Quijote fiducial 512^3, dx = 1.95), on ONE GPU, with the mosaic's gradient structure (2026-10-23):
reversible adjoint scanned backwards (chunk_hmc_mosaic.back's scheme), per-step VJP of the acceleration w.r.t. the midpoint
positions, the long-range input AND the ghost shell; cotangents carried to the psi_1 / psi_2 windows (ghosts via ghost_pos, the
interior via initial_state, and for convf the per-epoch 2LPT reference B_k).

    MODE=lpt   : production (2LPT long range PW_k -> force window, chunk acc with the all-fine open short range)
    MODE=convf : evolved long range by convolution + multilevel short range, one deposit, one 3-channel gather

Scalar J = <gx, x_final> + <gp, pi_final> (fixed random seeds). Reports: compiled forward / gradient time, GPU peak, the
reversibility residual (reconstructed initial state vs the true one), and a central finite-difference check of <dJ/dpsi, v>.
    CUDA_VISIBLE_DEVICES=0 MODE=convf python convf_grad_c512.py   -> results/convf_grad_c512_{MODE}.json
"""
import json, os, sys, time
from pathlib import Path
import numpy as onp
os.environ.setdefault("QH_RES", "512")
os.environ.setdefault("QH_DIR", "/pscratch/sd/c/cjacobus/Quijote/fiducial_harness")
os.environ.setdefault("QH_C", os.environ.get("CG_C", "512"))
sys.argv = [sys.argv[0], "run", "fid512"]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import quijote_hr_matched_forward as H                     # noqa: E402
import jax                                                  # noqa: E402
import jax.numpy as jnp                                     # noqa: E402
from hyppm import forcesplit                                # noqa: E402
from hyppm.lightcone import chunk_hmc_mosaic as M           # noqa: E402
from hyppm.lightcone.lightcone_hmc_mosaic import HCW, HF4   # noqa: E402
from hyppm.gravity.split import multilevel_conv as MLC      # noqa: E402

MODE = os.environ.get("MODE", "convf")
REPO = Path(__file__).resolve().parents[1]
RES, DX, BOX = H.RES, H.DX, H.BOX
C, B, G, FCL = int(os.environ.get("CG_C", 512)), 24, 8, 4
cosmo = H.build_cosmo(H.cosmo_params())
M.DX = DX
M.N_P = 12
NP, A_INI = 12, M.A_INI
sched = M.schedule(cosmo, NP)
a_tab = onp.geomspace(A_INI, M.A_END, 4000)
D_tab = onp.asarray([float(cosmo.Dplus(a)) for a in a_tab])
src = []
for n_ in range(NP):
    Ds = float(sched["all_D"][n_] + sched["ddrift1"][n_])
    src.append((Ds, float(forcesplit.growth_E(cosmo, float(onp.interp(Ds, D_tab, a_tab))))))
CH = M.make_chunk(C, B, cosmo, sched, src, G=G, MF=1)
R, L, Lp = CH["raw"], CH["L"], CH["Lp"]
DT = M.DT
nwin = Lp // FCL + 2 * HCW
O = H.OUT
psi1 = onp.load(O / "psi1_512.npy", mmap_mode="r"); psi2 = onp.load(O / "psi2_512.npy", mmap_mode="r")


def win(f, Lw, off):
    ix = [(-off + onp.arange(Lw)) % RES for _ in range(3)]
    return onp.ascontiguousarray(f[onp.ix_(*ix)].reshape(-1, 3))


P1W = jnp.asarray(win(psi1, Lp, B + G)); P2W = jnp.asarray(win(psi2, Lp, B + G))
Q = jnp.asarray(CH["q_host"]) if os.environ.get("CG_QGRAPH") != "1" else jnp.zeros((1, 3), M.DT)
# ---- the per-epoch global 2LPT potential (the IC-stage part; production's PW_k), on the coarse 128^3 grid, its chunk window
t0 = time.time()


def _setup_pws():                                       # arrays and jitted closures die with this frame (they held ~5 GiB)
    qg = jnp.asarray(onp.stack(onp.meshgrid(*[onp.arange(RES) * DX] * 3, indexing="ij"), -1).reshape(-1, 3), DT)
    a1 = jnp.asarray(onp.asarray(psi1).reshape(-1, 3)); a2 = jnp.asarray(onp.asarray(psi2).reshape(-1, 3))
    dep_g = jax.jit(lambda de, qg, a1, a2: M.scatter_multi_scan(jnp.mod(qg + de[0] * a1 + de[1] * a2, BOX), jnp.ones((RES ** 3, 1), DT), RES, BOX,
                                                                2 ** 21)[0].reshape((RES,) * 3))
    phi = jax.jit(lambda d: M.lr.long_range_l0_potential_periodic(d, DX, F=FCL, alpha=1.8, order=5, n_v=2, n_dc=2))
    o = (-B - G) // FCL - HCW
    ic = [(o + onp.arange(nwin)) % (RES // FCL) for _ in range(3)]
    return onp.stack([onp.asarray(phi(dep_g(jnp.asarray(de, DT), qg, a1, a2) - 1.0))[onp.ix_(*ic)] for de in src])


PWS = jnp.asarray(_setup_pws(), DT)
jax.clear_caches()
import gc; gc.collect()
print(f"[setup] per-epoch 2LPT potentials (IC stage): {time.time() - t0:.0f} s", flush=True)
S0W = FCL * HCW - HF4
CONSTS = jnp.asarray(R["consts"], DT)
SRC = jnp.asarray(src, DT)


def fwin(w):
    fine = M.lr.prolong_lagrange(w, FCL, 5)[S0W:S0W + Lp + 2 * HF4, S0W:S0W + Lp + 2 * HF4, S0W:S0W + Lp + 2 * HF4]
    return (-M.lr.grad4_fine(fine, DX)[:, HF4:-HF4, HF4:-HF4, HF4:-HF4]).astype(DT)


if MODE == "lpt":
    def prep(p1, p2, p1g, p2g, pws, q):                 # per-epoch long-range input: the coarse potential windows (12 x 3 x 576^3
        return pws                                      # force windows would be 29 GB; the force window is built per step)

    def accel(x_mid, gpos, w):
        return R["acc"](x_mid, fwin(w), gpos)
else:
    NF, PADF = FCL * nwin, FCL * HCW
    SIG_A = 2.0 * DX
    Sg, Wg = MLC.tail_gaussians(float(onp.sqrt((1.8 * FCL * DX) ** 2 - SIG_A ** 2)), nwin * FCL * DX)
    far, _ = MLC.make(nwin, FCL * DX, Sg, Wg)
    sd, _ = M.sg.fit_kernel_potential(1.8, DX)
    _, si = M.sg.make_open_multilevel(sd, Lp)
    pot, der = si["potential"], si["deriv"]
    GDL, GDF, BOXL, BOXF = G * DX, (G + PADF) * DX, Lp * DX, NF * DX
    chs = 2 ** 21

    def dep_nf(xl, gpos):
        xm = xl + GDF
        ins = jnp.all((xm >= 0.0) & (xm < BOXF), axis=-1)
        pos = jnp.concatenate([jnp.where(ins[:, None], xm, 0.5 * BOXF), gpos + PADF * DX])
        w = jnp.concatenate([ins.astype(DT), jnp.ones(gpos.shape[0], DT)])[:, None]
        return M.scatter_multi_scan(pos, w, NF, BOXF, chs, M.PM_ORDER)[0].reshape((NF,) * 3)

    def RS_raw(m):
        return M.lr.restrict_lagrange(M.lr.gaussian_fine(m, SIG_A, DX), FCL, 5)
    # subtract a FIXED uniform background (1 on the lattice + ghost cells) before the far convolution: in exact arithmetic it cancels
    # between the evolved term and B_k, but in float32 the far field of ~1 per cell over a 600 Mpc/h window is ~1e5 larger than the
    # difference and the scatter's nondeterministic summation order became force noise (reversibility 1e-3, noisy FD)
    _M0 = jnp.zeros((NF,) * 3, DT).at[PADF:PADF + Lp, PADF:PADF + Lp, PADF:PADF + Lp].set(1.0)
    R0 = RS_raw(_M0)
    del _M0

    def RS(m):
        return RS_raw(m) - R0

    def lr_comp(w, a):
        fine = M.lr.prolong_lagrange(w, FCL, 5)[S0W:S0W + Lp + 2 * HF4, S0W:S0W + Lp + 2 * HF4, S0W:S0W + Lp + 2 * HF4]
        c = (1.0 / 12, -8.0 / 12, 0.0, 8.0 / 12, -1.0 / 12)
        g = sum(cj * jnp.roll(fine, -(j - 2), a) for j, cj in enumerate(c) if cj != 0.0) / DX
        return (-g[HF4:-HF4, HF4:-HF4, HF4:-HF4]).astype(DT)

    def prep(p1, p2, p1g, p2g, pws, q):                 # B_k = PW_k - far(RS(2LPT lattice + ghosts at epoch k))
        def bk(args):
            pw, k = args
            de = SRC[k]
            return pw - far(RS(dep_nf((q + de[0] * p1 + de[1] * p2).astype(DT), R["ghost_pos"](p1g, p2g, k)))).astype(DT)
        # remat per epoch: the backward recomputes each epoch's deposit + RS + far instead of storing all 12 (146 GiB at C = 512)
        return jax.lax.map(jax.checkpoint(bk), (pws, jnp.arange(NP, dtype=jnp.int32)))

    # ---- the mesh pipeline m (NF^3), B (nwin^3) -> F (3, Lp^3) is AFFINE; its linear part has an explicit transpose built from
    # the forward pieces (short-range potential symmetric, derivative antisymmetric, far self-adjoint, restriction^T = prolongation
    # / F^3, the force window's transpose by the same rules) -- a custom VJP with no residuals, like production's force_open_potential.
    # Autodiff through the shifted-slice sums materialised chains of padded copies: 16.8 GiB for one step's VJP at C = 256.
    C4 = (1.0 / 12, -8.0 / 12, 0.0, 8.0 / 12, -1.0 / 12)
    NFINE = FCL * nwin

    def D4(f, a):                                        # periodic 4th-order derivative (rolls); its transpose is -D4
        return sum(cj * jnp.roll(f, -(j - 2), a) for j, cj in enumerate(C4) if cj != 0.0) / DX

    E = Lp + 2 * HF4

    def field_lin(m, Bk):
        u = pot(m[PADF:PADF + Lp, PADF:PADF + Lp, PADF:PADF + Lp].astype(DT))
        w = Bk + far(RS_raw(m)).astype(DT)
        fine = M.lr.prolong_lagrange(w, FCL, 5)[S0W:S0W + E, S0W:S0W + E, S0W:S0W + E]
        return jnp.stack([der(u, a).astype(DT) - D4(fine, a)[HF4:-HF4, HF4:-HF4, HF4:-HF4].astype(DT) for a in range(3)])

    def field_lin_T(G):
        # short range: pot^T = pot, der^T = -der, crop^T = embed
        us = pot(sum(-der(G[a], a) for a in range(3)).astype(DT))
        m_sr = jnp.zeros((NF,) * 3, DT).at[PADF:PADF + Lp, PADF:PADF + Lp, PADF:PADF + Lp].set(us)
        # long range: (-crop_HF4 D4 crop_S0W prolong)^T = F^3 restrict embed_S0W D4 embed_HF4
        Ge = sum(D4(jnp.zeros((E,) * 3, DT).at[HF4:-HF4, HF4:-HF4, HF4:-HF4].set(G[a]), a) for a in range(3))
        fb = jnp.zeros((NFINE,) * 3, DT).at[S0W:S0W + E, S0W:S0W + E, S0W:S0W + E].set(Ge)
        wb = (FCL ** 3) * M.lr.restrict_lagrange(fb, FCL, 5)
        rb = far(wb).astype(DT)
        m_lr = M.lr.gaussian_fine(M.lr.prolong_lagrange(rb, FCL, 5) / FCL ** 3, SIG_A, DX).astype(DT)
        return m_sr + m_lr, wb

    @jax.custom_vjp
    def field(m, Bk):
        return field_lin(m, Bk)
    field.defvjp(lambda m, Bk: (field_lin(m, Bk), None), lambda _r, G: field_lin_T(G))

    def M1():                                           # built in-graph (a baked NF^3 constant costs ~0.9 GiB at C = 512)
        return jnp.zeros((NF,) * 3, DT).at[PADF:PADF + Lp, PADF:PADF + Lp, PADF:PADF + Lp].set(1.0)

    def accel(x_mid, gpos, Bk):
        m = dep_nf(x_mid, gpos)
        F = field(m - M1(), Bk)                     # background off BEFORE the pipeline (float32: no large cancellation)
        xm = x_mid + GDL
        inside = jnp.all((xm >= 0.0) & (xm < BOXL), axis=-1)
        pos = jnp.where(inside[:, None], xm, 0.5 * BOXL)
        return M.gather_multi(F, pos, Lp, BOXL, chs, M.PM_ORDER) * inside[:, None].astype(DT)
    # dot-product test of the explicit transpose
    _k = jax.random.PRNGKey(3)
    _m = jax.random.normal(_k, (NF,) * 3, DT); _B = jax.random.normal(jax.random.PRNGKey(4), (nwin,) * 3, DT)
    _G = jax.random.normal(jax.random.PRNGKey(5), (3, Lp, Lp, Lp), DT)
    _l = float(jnp.sum(_G.astype(jnp.float64) * jax.jit(field_lin)(_m, _B)))
    _mT, _BT = jax.jit(field_lin_T)(_G)
    _r = float(jnp.sum(_mT.astype(jnp.float64) * _m) + jnp.sum(_BT.astype(jnp.float64) * _B))
    print(f"[{MODE}] field transpose dot-product test: <G, F(m,B)> {_l:.6e} vs <F^T G, (m,B)> {_r:.6e}: rel {abs(_l - _r) / abs(_l):.2e}", flush=True)
    del _m, _B, _G, _mT, _BT


# float32 initial state: driver.initial_state multiplies by float64 JAX scalars from the cosmology tables, which promoted x0, pi0 and
# their cotangents to float64 (f64[n, 3] buffers in the gradient). Same formula with Python-float coefficients.
_Di = float(M.driver.growth_D(cosmo, A_INI)); _Ei = float(M.driver.growth_E(cosmo, A_INI))
_dEdD = float(cosmo.get_interpolated_property(A_INI, "a", "D2plusda") / cosmo.Dplusda(A_INI))
QGRAPH = os.environ.get("CG_QGRAPH") == "1"


def init32(q, p1, p2):
    return (q + _Di * p1 + _Ei * p2).astype(DT), (p1 + _dEdD * p2).astype(DT)


def lattice():
    ax = jnp.arange(L, dtype=DT) * DX
    return jnp.stack(jnp.meshgrid(ax, ax, ax, indexing="ij"), -1).reshape(-1, 3)


def forward(p1w, p2w, pws, q):
    q = lattice() if QGRAPH else q
    (p1, p1g), (p2, p2g) = R["psi_split"](p1w), R["psi_split"](p2w)
    LR = prep(p1, p2, p1g, p2g, pws, q)
    x, pi = init32(q, p1, p2)

    def body(carry, xs):
        x, pi = carry
        c, lr_k, k = xs
        x_mid = x + c[0] * pi
        pi1 = c[2] * pi + c[3] * accel(x_mid, R["ghost_pos"](p1g, p2g, k), lr_k)
        return (x_mid + c[1] * pi1, pi1), None
    (x, pi), _ = jax.lax.scan(body, (x, pi), (CONSTS, LR, jnp.arange(NP, dtype=jnp.int32)))
    return x, pi


def gradient(p1w, p2w, pws, gx, gp, q):
    q = lattice() if QGRAPH else q
    """dJ/d(p1w, p2w, pws) by the reversible adjoint: re-run the forward (final state), then scan the steps backwards,
    reconstructing each step's state exactly as chunk_hmc_mosaic.back does."""
    (p1, p1g), (p2, p2g) = R["psi_split"](p1w), R["psi_split"](p2w)
    LR, prep_vjp = jax.vjp(lambda a, b, c, d, e: prep(a, b, c, d, e, q), p1, p2, p1g, p2g, pws)
    (x0, pi0), is_vjp = jax.vjp(lambda a, b: init32(q, a, b), p1, p2)

    def fbody(carry, xs):
        x, pi = carry
        c, lr_k, k = xs
        x_mid = x + c[0] * pi
        pi1 = c[2] * pi + c[3] * accel(x_mid, R["ghost_pos"](p1g, p2g, k), lr_k)
        return (x_mid + c[1] * pi1, pi1), None
    ks = jnp.arange(NP, dtype=jnp.int32)
    (x, pi), _ = jax.lax.scan(fbody, (x0, pi0), (CONSTS, LR, ks))

    def bbody(carry, xs):
        x, pi, xb, pib, g1g, g2g = carry
        c, lr_k, k = xs
        d1, d2, al, be = c[0], c[1], c[2], c[3]
        x_mid = x - d2 * pi
        gpos = R["ghost_pos"](p1g, p2g, k)
        A_, vjp = jax.vjp(accel, x_mid, gpos, lr_k)
        pi0_ = (pi - be * A_) / al
        x0_ = x_mid - d1 * pi0_
        pib1 = pib + d2 * xb
        gx_, gg, gl = vjp(pib1)
        xb_mid = xb + be * gx_
        gg = be * gg
        return (x0_, pi0_, xb_mid, al * pib1 + d1 * xb_mid, g1g + SRC[k, 0] * gg, g2g + SRC[k, 1] * gg), be * gl
    init = (x, pi, gx, gp, jnp.zeros_like(p1g), jnp.zeros_like(p2g))
    (xr, pir, xb, pib, g1g, g2g), gLR = jax.lax.scan(bbody, init, (CONSTS, LR, ks), reverse=True)
    g1, g2 = is_vjp((xb, pib))
    a1, a2, a1g, a2g, apw = prep_vjp(gLR)
    rev = jnp.sqrt(jnp.mean((xr - x0) ** 2))
    return R["psi_merge"](g1 + a1, g1g + a1g), R["psi_merge"](g2 + a2, g2g + a2g), apw, rev


rng = onp.random.default_rng(7)
n = L ** 3
GX = jnp.asarray(rng.standard_normal((n, 3)), DT); GP = jnp.asarray(rng.standard_normal((n, 3)), DT) * 0.1
fwd_j = jax.jit(forward)
# donation: the cotangent seeds become the backward carries and the psi-window gradients can alias the psi inputs
grad_j = jax.jit(gradient, donate_argnums=(0, 1, 3, 4)) if os.environ.get('CG_DONATE') == '1' else jax.jit(gradient)
_cp = (lambda a: jnp.array(a, copy=True)) if os.environ.get('CG_DONATE') == '1' else (lambda a: a)
dev = jax.devices()[0]


def peak():
    try:
        return (dev.memory_stats() or {}).get("peak_bytes_in_use", 0) / 2 ** 30
    except Exception:
        return float("nan")


t0 = time.time(); out = fwd_j(P1W, P2W, PWS, Q); jax.block_until_ready(out); tf_c = time.time() - t0
t0 = time.time(); out = fwd_j(P1W, P2W, PWS, Q); jax.block_until_ready(out); tf = time.time() - t0
print(f"[{MODE}] forward: first call {tf_c:.1f} s, compiled {tf:.2f} s; GPU peak so far {peak():.2f} GiB", flush=True)
try:
    ma = grad_j.lower(P1W, P2W, PWS, GX, GP, Q).compile().memory_analysis()
    need = (ma.temp_size_in_bytes + ma.argument_size_in_bytes + ma.output_size_in_bytes - ma.alias_size_in_bytes) / 2 ** 30
    print(f"[{MODE}] gradient memory analysis (compile time): temp {ma.temp_size_in_bytes / 2 ** 30:.2f} GiB + args "
          f"{ma.argument_size_in_bytes / 2 ** 30:.2f} + outputs {ma.output_size_in_bytes / 2 ** 30:.2f} - aliased {ma.alias_size_in_bytes / 2 ** 30:.2f} = {need:.2f} GiB", flush=True)
    fa = fwd_j.lower(P1W, P2W, PWS, Q).compile().memory_analysis()
    print(f"[{MODE}] forward memory analysis: temp {fa.temp_size_in_bytes / 2 ** 30:.2f} GiB + args {fa.argument_size_in_bytes / 2 ** 30:.2f} "
          f"+ outputs {fa.output_size_in_bytes / 2 ** 30:.2f}", flush=True)
except Exception as e:
    need = float("nan"); print(f"[{MODE}] memory analysis failed: {e}", flush=True)
t0 = time.time(); gr = grad_j(_cp(P1W), _cp(P2W), PWS, _cp(GX), _cp(GP), Q); jax.block_until_ready(gr); tg_c = time.time() - t0
t0 = time.time(); gr = grad_j(_cp(P1W), _cp(P2W), PWS, _cp(GX), _cp(GP), Q); jax.block_until_ready(gr); tg = time.time() - t0
pk = peak()
print(f"[{MODE}] gradient: first call {tg_c:.1f} s, compiled {tg:.2f} s; GPU peak {pk:.2f} GiB; reversibility residual "
      f"rms {float(gr[3]):.2e} Mpc/h", flush=True)
# ---- finite-difference check of <dJ/dpsi_1, v> (central, two step sizes)
v = jnp.asarray(rng.standard_normal(P1W.shape), DT)
ad = float(jnp.sum(gr[0].astype(jnp.float64) * v.astype(jnp.float64)))
def Jof(f):
    return float(jnp.sum(GX.astype(jnp.float64) * f[0]) + jnp.sum(GP.astype(jnp.float64) * f[1]))
J0a, J0b = Jof(fwd_j(P1W, P2W, PWS, Q)), Jof(fwd_j(P1W, P2W, PWS, Q))
print(f"[{MODE}] determinism: J twice {J0a:.9e} {J0b:.9e} diff {J0a - J0b:.3e}", flush=True)
fd = {}
for eps in (0.02, 0.01, 0.005):
    fp = fwd_j(P1W + eps * v, P2W, PWS, Q); fm = fwd_j(P1W - eps * v, P2W, PWS, Q)
    Jp = float(jnp.sum(GX.astype(jnp.float64) * fp[0]) + jnp.sum(GP.astype(jnp.float64) * fp[1]))
    Jm = float(jnp.sum(GX.astype(jnp.float64) * fm[0]) + jnp.sum(GP.astype(jnp.float64) * fm[1]))
    fd[eps] = (Jp - Jm) / (2 * eps)
    print(f"[{MODE}] FD eps {eps}: {fd[eps]:.6e} vs adjoint {ad:.6e}: rel {abs(fd[eps] - ad) / abs(ad):.2e}", flush=True)
rec = dict(mode=MODE, C=C, B=B, G=G, L=L, Lp=Lp, n_particles=n, gpu=dev.device_kind, forward_compiled_s=tf, gradient_compiled_s=tg,
           forward_first_s=tf_c, gradient_first_s=tg_c, gpu_peak_GiB=pk, reversibility_rms_mpch=float(gr[3]),
           adjoint_dir=ad, fd={str(k): v_ for k, v_ in fd.items()})
rec["grad_need_GiB_compile"] = need
json.dump(rec, open(REPO / "results" / f"convf_grad_c{C}_{MODE}.json", "w"), indent=1)
