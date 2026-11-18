"""Periodic tile vs OPEN tile at the core (2026-10-22; user: "periodic sub boxes are absolutely not acceptable").

The lightcone chunk (`chunk_hmc_mosaic.make_chunk`) evolves its C core + B buffer cells of the Lagrangian lattice on a
PERIODIC L^3 local mesh: particles leaving the window wrap onto the far buffer, nothing flows in, and the short-range
Gaussian-sum force (alpha = 1.8: stencil reach 38 cells = 74 Mpc/h) is a periodic convolution on that mesh. This test asks
what that costs at the core against the SAME force computed on the whole periodic 1 Gpc/h box, and what a genuinely open
tile with a 2LPT ghost layer (sCOLA's "LPT buffer") would give instead. Everything is the production short range
(`short_range_gsum.fit_kernel_potential`, CIC deposits and gathers); the long range is not involved (it is the lptbc
question, gated separately).

State: one 512^3 / 1 Gpc/h box (dx = 1.953), white noise -> delta_L (absolute sigma_8 check) -> FFT 2LPT -> positions
at a = 1 (rms displacement ~6 Mpc/h per axis: the inflow / outflow the tiles must cope with). Truth F_true: the short-range
force on the whole periodic box. A window of C = 256 core + B buffer cells at the lattice origin; the force at the CORE
particles is computed as:
  periodic  production: window particles wrapped into the L^3 periodic local box
  open0     the naive open box: window particles on an L^3 mesh, zero beyond it (= mean density, no fluctuations), particles
            outside the mesh dropped, zero-padded convolution
  openLPT   open (L + 2G)^3 mesh: window particles + a G-cell ghost layer of outside lattice points at their 2LPT positions
            (here identical to the truth state, so this measures only the truncation beyond the ghost layer)
  openZA    openLPT with the ghosts at their Zel'dovich positions: a proxy for ghosts that are LPT-accurate while the
            interior is not (production: 2LPT ghosts, N-body interior)
Errors at the core particles: rms |F - F_true| over the global rms |F_true|, in shells of lattice distance from the nearest
core face, the net (mean) force error, the worst particle; and the warm cost of deposit + force + gather per variant.

    python lptbc_open_tile_test.py            -> results/lptbc_open_tile_test.json (+ a table on stdout)
Env: OT_RES (512), OT_C (256), OT_BS ("24,32"), OT_GS ("8,16"), OT_SEED (0).
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as onp

os.environ.setdefault("JAX_ENABLE_X64", "1")
import jax                                                  # noqa: E402
import jax.numpy as jnp                                     # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hyppm import driver, forcesplit                        # noqa: E402
from hyppm.ic import gauss_fit as gf, sepconv as sc         # noqa: E402
from hyppm.ic.local_2lpt import fft_2lpt                    # noqa: E402
from hyppm.gravity.split import short_range_gsum as sg      # noqa: E402
from hyppm.paint_gather import scatter_multi_scan, gather_multi   # noqa: E402
from hyppm.inference import heft_common as hc               # noqa: E402

REPO = Path(__file__).resolve().parents[1]
RES = int(os.environ.get("OT_RES", 512))
BOX = RES * (1000.0 / 512)
DX = BOX / RES
C = int(os.environ.get("OT_C", 256))
BS = [int(v) for v in os.environ.get("OT_BS", "24,32").split(",")]
GS = [int(v) for v in os.environ.get("OT_GS", "8,16").split(",")]
SEED = int(os.environ.get("OT_SEED", 0))
ORDER = 2                                                   # CIC, the production N-body mass assignment
CH = 2 ** 21
F32 = jnp.float32

(spec, dtaps), kinfo = sg.fit_kernel_potential(1.8, DX)
H, J = spec.halo, (len(dtaps) - 1) // 2
SD = (spec, dtaps)
print(f"[kernel] alpha 1.8: {kinfo['n_terms']} Gaussians, sigma_max {max(kinfo['sigmas']):.2f} Mpc/h, stencil halo {H} + "
      f"derivative {J} = reach {H + J} cells = {(H + J) * DX:.1f} Mpc/h", flush=True)


# ------------------------------------------------------------------------------------------------ the box and its state
def kgrid(n, d):
    k1 = 2 * onp.pi * onp.fft.fftfreq(n, d)
    kz = 2 * onp.pi * onp.fft.rfftfreq(n, d)
    return k1[:, None, None], k1[None, :, None], kz[None, None, :]


def linear_field():
    rng = onp.random.default_rng(SEED)
    eps = rng.standard_normal((RES,) * 3).astype(onp.float64)
    kx, ky, kz = kgrid(RES, DX)
    K = onp.sqrt(kx ** 2 + ky ** 2 + kz ** 2)
    pk = gf.load_pk()
    T = onp.where(K > 0, onp.sqrt(pk(onp.where(K > 0, K, 1.0)) / DX ** 3), 0.0)
    ek = onp.fft.rfftn(eps) * T
    dL = onp.fft.irfftn(ek, s=(RES,) * 3)
    # absolute check (CLAUDE.md READ FIRST): sigma_8 of THIS grid against its own band-limited expectation
    wH = onp.full(K.shape, 2.0); wH[..., 0] = 1.0; wH[..., -1] = 1.0
    x8 = K * 8.0
    W8 = onp.where(x8 > 1e-8, 3 * (onp.sin(x8) - x8 * onp.cos(x8)) / onp.where(x8 > 1e-8, x8, 1) ** 3, 1.0)
    N = RES ** 3
    Pk = onp.where(K > 0, pk(onp.where(K > 0, K, 1.0)), 0.0)
    s8_exp = float(onp.sqrt((wH * Pk * W8 ** 2).sum() / (N * DX ** 3)))
    s8 = float(onp.sqrt((wH * abs(ek) ** 2 * W8 ** 2).sum()) / N)
    print(f"[ic] std(delta_L) {dL.std():.4f}; sigma_8 {s8:.4f} vs band-limited expected {s8_exp:.4f} (ratio {s8 / s8_exp:.4f})",
          flush=True)
    assert 0.97 < s8 / s8_exp < 1.03, "linear field miscalibrated"
    return dL, dict(sigma8=s8, sigma8_expected=s8_exp)


def state_at_a1(dL):
    """2LPT (and Zel'dovich) positions at a = 1 on the DISCO-DJ lattice q = i dx (ij order), UNWRAPPED, float64."""
    cosmo = hc.build_cosmo()
    t = time.time()
    p1, p2 = fft_2lpt(jnp.asarray(dL), BOX)
    p1 = onp.asarray(p1, onp.float64).reshape(-1, 3)
    p2 = onp.asarray(p2, onp.float64).reshape(-1, 3)
    i = onp.arange(RES, dtype=onp.float64) * DX
    q = onp.stack(onp.meshgrid(i, i, i, indexing="ij"), -1).reshape(-1, 3)
    x2, _ = driver.initial_state(cosmo, jnp.asarray(q), jnp.asarray(p1), jnp.asarray(p2), 1.0)
    x2 = onp.asarray(x2, onp.float64)
    D1 = float(forcesplit.growth_D(cosmo, 1.0))
    xza = q + D1 * p1
    d = x2 - q
    print(f"[state] 2LPT at a = 1 in {time.time() - t:.1f} s: rms displacement per axis {d.std(axis=0).mean():.2f} Mpc/h "
          f"(max |d| {onp.abs(d).max():.1f}); D(1) = {D1:.4f}; |2LPT - ZA| rms {(x2 - xza).std(axis=0).mean():.2f} Mpc/h", flush=True)
    del p1, p2
    return q, x2, xza, dict(rms_disp=float(d.std(axis=0).mean()), rms_2lpt_minus_za=float((x2 - xza).std(axis=0).mean()))


# ------------------------------------------------------------------------------------------------ forces
def counts(pos, w, res, boxsize):
    """CIC counts (res^3) of weights w at positions pos (inside [0, boxsize) along every axis)."""
    return scatter_multi_scan(pos, w, res, boxsize, CH, ORDER)[0].reshape((res,) * 3)


def force_open(rho):
    """the production potential-form short-range force with ZERO padding instead of the periodic wrap: rho = 0 (mean
    density, no fluctuation) beyond the mesh. Mirrors short_range_gsum._pot_forward."""
    u = sc.synthesize_fine(jnp.pad(rho, H), spec, H, fields=("delta",))["delta"]
    out = []
    for a in range(3):
        pad = [(0, 0)] * 3
        pad[a] = (J, J)
        out.append(sc.conv1d_valid(jnp.pad(u, pad), dtaps, a))
    return jnp.stack(out)


@jax.jit
def truth_force(pos):
    """F_S on the whole periodic box, gathered at `pos` (wrapped), float32."""
    n = pos.shape[0]
    rho = counts(pos, jnp.ones((n, 1), F32), RES, BOX) * (RES ** 3 / n) - 1.0
    F = sg.force_periodic_potential(rho, SD)
    return gather_multi(F, pos, RES, BOX, CH, ORDER)


def make_periodic(L):
    BOXL = L * DX

    @jax.jit
    def f(pos_loc, core_loc):
        n = pos_loc.shape[0]
        rho = counts(pos_loc, jnp.ones((n, 1), F32), L, BOXL) - 1.0          # L^3 particles on an L^3 mesh: counts = 1 + delta
        F = sg.force_periodic_potential(rho, SD)
        return gather_multi(F, core_loc, L, BOXL, CH, ORDER)
    return f


def make_open(M):
    BOXM = M * DX

    @jax.jit
    def f(pos_m, q_m, w, core_m):
        rho = counts(pos_m, w, M, BOXM) - counts(q_m, w, M, BOXM)            # minus the lattice's own coverage: 0 where no lattice
        F = force_open(rho)
        return gather_multi(F, core_m, M, BOXM, CH, ORDER)
    return f


def timed(fn, *a, rep=3):
    o = jax.block_until_ready(fn(*a))
    best = 1e30
    for _ in range(rep):
        t = time.time(); o = jax.block_until_ready(fn(*a)); best = min(best, time.time() - t)
    return o, best


# ------------------------------------------------------------------------------------------------ the test
def main():
    dL, ic_rec = linear_field()
    q, x2, xza, st_rec = state_at_a1(dL)
    del dL
    idx = onp.arange(RES ** 3).reshape((RES,) * 3)
    pos_wrapped = jnp.asarray(onp.mod(x2, BOX), F32)
    t = time.time()
    Ft_all = onp.asarray(truth_force(pos_wrapped))
    print(f"[truth] whole-box short-range force: {time.time() - t:.1f} s (incl. compile); rms |F| {onp.sqrt((Ft_all ** 2).sum(1).mean()):.4g}",
          flush=True)
    del pos_wrapped
    Frms = float(onp.sqrt((Ft_all ** 2).sum(1).mean()))
    edges = [0, 4, 8, 16, 32, 64, 10 ** 9]
    rows = []

    def record(name, B, G, Fc, core_ids, dcore, cost, mesh):
        dF = Fc - Ft_all[core_ids]
        e = onp.sqrt((dF ** 2).sum(1))
        rec = dict(variant=name, B=B, G=G, mesh=mesh, cost_s=cost,
                   rms_rel=float(onp.sqrt((e ** 2).mean()) / Frms), max_rel=float(e.max() / Frms),
                   net_rel=float(onp.sqrt((dF.mean(0) ** 2).sum()) / Frms),
                   shells=[dict(d_lo=lo, d_hi=hi, rms_rel=float(onp.sqrt((e[(dcore >= lo) & (dcore < hi)] ** 2).mean()) / Frms))
                           for lo, hi in zip(edges[:-1], edges[1:]) if ((dcore >= lo) & (dcore < hi)).any()])
        rows.append(rec)
        print(f"  {name:9s} B {B:2d} G {G:2d} mesh {mesh:3d}^3  rms {rec['rms_rel']:.2e}  max {rec['max_rel']:.2e}  net {rec['net_rel']:.2e}  "
              + " ".join(f"[{s['d_lo']}-{min(s['d_hi'], 999)}) {s['rms_rel']:.1e}" for s in rec["shells"]) + f"  {cost:.3f} s", flush=True)

    for B in BS:
        L = C + 2 * B
        win = idx[:L, :L, :L].reshape(-1)                                         # the window's lattice ids
        core = idx[B:B + C, B:B + C, B:B + C].reshape(-1)
        ii, jj, kk = onp.meshgrid(onp.arange(C), onp.arange(C), onp.arange(C), indexing="ij")
        dcore = onp.minimum(onp.minimum(ii, C - 1 - ii), onp.minimum(onp.minimum(jj, C - 1 - jj), onp.minimum(kk, C - 1 - kk))).reshape(-1)
        print(f"[B = {B}] window L = {L} ({L * DX:.0f} Mpc/h), core {C}^3, {len(win) / 1e6:.1f} M window particles", flush=True)
        # periodic (production): everything wrapped into [0, L dx)
        xw = x2[win]
        f = make_periodic(L)
        Fc, cost = timed(f, jnp.asarray(onp.mod(xw, L * DX), F32), jnp.asarray(onp.mod(x2[core], L * DX), F32))
        record("periodic", B, 0, onp.asarray(Fc), core, dcore, cost, L)
        # open0: no ghosts, particles outside the L^3 mesh dropped (weight 0, parked inside)
        inside = ((xw >= 0) & (xw < L * DX)).all(1)
        w = jnp.asarray(inside[:, None].astype(onp.float32))
        pm = jnp.asarray(onp.where(inside[:, None], xw, 0.5 * L * DX), F32)
        f = make_open(L)
        Fc, cost = timed(f, pm, jnp.asarray(q[win], F32), w, jnp.asarray(x2[core], F32))
        record("open0", B, 0, onp.asarray(Fc), core, dcore, cost, L)
        print(f"    open0: {(~inside).sum()} of {len(win)} window particles left the mesh and were dropped", flush=True)
        for G in GS:
            M = L + 2 * G
            # the extended lattice region [-G, L + G)^3: window ids plus the ghost shell, taken modulo the periodic box
            r = onp.arange(-G, L + G)
            ext = idx[onp.ix_(r % RES, r % RES, r % RES)].reshape(-1)
            ghost = onp.ones(M ** 3, bool).reshape((M,) * 3)
            ghost[G:G + L, G:G + L, G:G + L] = False
            ghost = ghost.reshape(-1)
            # positions on the open mesh: origin at lattice index -G. Window particles at their true (2LPT) positions; ghosts at
            # 2LPT (openLPT) or ZA (openZA) positions. A lattice id reached through the periodic wrap gets its position shifted
            # by the box so that it sits next to the window, not a box away.
            qe = onp.stack(onp.meshgrid(r, r, r, indexing="ij"), -1).reshape(-1, 3) * DX   # exact lattice coords in the window frame
            shift = qe - q[ext]                                                      # 0 or +-BOX per axis (ids reached by the wrap)
            for name, xsrc in (("openLPT", x2), ("openZA", xza)):
                xe = onp.where(ghost[:, None], xsrc[ext] + shift, x2[ext] + shift) + G * DX
                qm = qe + G * DX
                inside = ((xe >= 0) & (xe < M * DX)).all(1)
                w = jnp.asarray(inside[:, None].astype(onp.float32))
                pm = jnp.asarray(onp.where(inside[:, None], xe, 0.5 * M * DX), F32)
                f = make_open(M)
                Fc, cost = timed(f, pm, jnp.asarray(qm, F32), w, jnp.asarray(x2[core] + G * DX, F32))
                record(name, B, G, onp.asarray(Fc), core, dcore, cost, M)
    rec = dict(res=RES, box=BOX, dx=DX, C=C, kernel=dict(halo=H, deriv=J, reach_cells=H + J, reach_mpc=(H + J) * DX,
               sigma_max=max(kinfo["sigmas"])), ic=ic_rec, state=st_rec, F_rms=Frms, rows=rows,
               gpu=jax.devices()[0].device_kind)
    (REPO / "results" / "lptbc_open_tile_test.json").write_text(json.dumps(rec, indent=1))
    print("wrote results/lptbc_open_tile_test.json", flush=True)


if __name__ == "__main__":
    main()
