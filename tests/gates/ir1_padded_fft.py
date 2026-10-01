"""IR1 -- is a zero-padded FFT on a survey-scale grid the right IR level? (user plan, step A.)

N4a found that Psi's coarse part needs 3.6e-3 even at a 750 Mpc/h margin: the displacement's
variance lives at k ~ 0.01-0.05, and a per-region operator cannot manufacture it. Proposed split
of the target:

    T = T S(k)  +  T (1 - S(k)),      S = exp(-(k / k_s)^2)

  * IR part, T S: white noise restricted (coif3) from h_lo = 7.8125 to h_IR = 31.25 Mpc/h,
    synthesised by ONE FFT over a survey domain D (the interior plus a margin M_IR), with the noise
    outside D set to zero and the grid zero-padded x2 (Hockney: open, not periodic, boundaries),
    then prolonged back to h_lo. The restriction/prolongation passband is divided out on the IR grid.
  * Remainder, T (1 - S): short-ranged by construction. Synthesised on a small periodic box, interior
    plus margin m, exactly as N4a tested the coarse operator.

Both parts use EXACT spectral operators here (test harness): this checks the architecture -- how
far each part reaches -- before any multigrid is refit to T (1 - S). Both act on the COARSE BAND
(T - R) only: the fine operator R is exactly local (finite stencils, G7) and carries the high k. A
first version applied the full T up to the coarse Nyquist; its sharp cube-edge cutoff rings as a
slowly decaying kernel and gave a k_s-independent 1-2% "remainder" error that production never has.

Truth: the full target applied to the same noise on a 3 Gpc/h periodic box (384^3 at h_lo). Interior:
the central 500 Mpc/h. Error measures as N4a: rms(difference)/rms(TOTAL field over the fine band),
Psi with and without its interior affine part.

Registered (user): the Psi interior error below 1e-3 at margin m <= 250 Mpc/h.

    python tests/gates/ir1_padded_fft.py          (CPU, a few minutes)
"""
import os
import sys

import numpy as onp

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from hyppm.ic import gauss_fit as gf, restriction as rs  # noqa: E402
from hyppm.ic.ledger import record  # noqa: E402

H_FINE = 1000.0 / 512
H_LO = 4 * H_FINE                 # 7.8125
F_IR = 4                          # h_lo -> h_IR, two coif3 levels
H_IR = F_IR * H_LO                # 31.25
N_REF = 384                       # 3 Gpc/h at h_lo
N_INT = 64                        # 500 Mpc/h interior
MARGINS = [16, 32, 64]            # remainder box margins, cells of h_lo: 125, 250, 500 Mpc/h
IR_MARGINS = [500.0, 1000.0]      # IR domain margin beyond the interior, Mpc/h
KS = [0.01, 0.02, 0.03, 0.05]


def kgrid(n, h):
    k1 = 2 * onp.pi * onp.fft.fftfreq(n, d=h)
    kz = 2 * onp.pi * onp.fft.rfftfreq(n, d=h)
    return k1[:, None, None], k1[None, :, None], kz[None, None, :]


_FITS = {}


def fine_fits():
    if not _FITS:
        _FITS["d"], _FITS["p"] = gf.fits_from_ledger(0.25, key="G1_profile")
    return _FITS["d"], _FITS["p"]


_SYM = {}


def coarse_band_symbols(n, h, pk):
    if (n, h) not in _SYM:
        _SYM[(n, h)] = _coarse_band_symbols(n, h, pk)
    return _SYM[(n, h)]


def _coarse_band_symbols(n, h, pk):
    """(delta, phi) symbols of the part the fine operator does NOT carry, (T - R), on the rfft
    lattice of an n^3 grid of spacing h, normalised for that grid: (T_fine - R)(h_fine/h)^{3/2}.
    This is what the production coarse level (and any IR level) must supply; R is exactly local."""
    fd, fp = fine_fits()
    KX, KY, KZ = kgrid(n, h)
    K = onp.sqrt(KX ** 2 + KY ** 2 + KZ ** 2)
    kv = onp.stack(onp.broadcast_arrays(KX, KY, KZ), -1)
    Ks = onp.where(K > 0, K, 1.0)
    kvs = onp.where(K[..., None] > 0, kv, 1e-9)
    td = onp.sqrt(pk(Ks) / H_FINE ** 3)
    sd = (td - gf.eval_R(kvs, fd)) * (H_FINE / h) ** 1.5
    sp = (td / Ks ** 2 - gf.eval_R(kvs, fp)) * (H_FINE / h) ** 1.5
    return onp.where(K > 0, sd, 0.0), onp.where(K > 0, sp, 0.0)


def apply_target(eps, h, pk, S=None, mode="delta", lowpass=None):
    """Exact spectral synthesis of the COARSE BAND (T - R) on a periodic grid: delta, or
    Psi = i k phi. S(|k|): multiplies the symbol; lowpass: extra per-k factor (e.g. passband
    deconvolution)."""
    n = eps.shape[0]
    KX, KY, KZ = kgrid(n, h)
    K = onp.sqrt(KX ** 2 + KY ** 2 + KZ ** 2)
    Ks = onp.where(K > 0, K, 1.0)
    sd, sp = coarse_band_symbols(n, h, pk)
    sym = sd if mode == "delta" else sp
    if S is not None:
        sym = sym * S(Ks)
    if lowpass is not None:
        sym = sym * lowpass
    fe = onp.fft.rfftn(eps)
    if mode == "delta":
        return onp.fft.irfftn(sym * fe, s=eps.shape)
    return onp.stack([onp.fft.irfftn(1j * Kc * sym * fe, s=eps.shape) for Kc in (KX, KY, KZ)])


def central(a, n_int):
    n = a.shape[-1]
    o = (n - n_int) // 2
    return a[(...,) + (slice(o, o + n_int),) * 3]


def remove_affine(dp, h):
    n = dp.shape[-1]
    ax = (onp.arange(n) - (n - 1) / 2) * h
    X, Y, Z = onp.meshgrid(ax, ax, ax, indexing="ij")
    A = onp.stack([onp.ones(X.size), X.ravel(), Y.ravel(), Z.ravel()], 1)
    return onp.stack([(c.ravel() - A @ onp.linalg.lstsq(A, c.ravel(), rcond=None)[0]).reshape(c.shape)
                      for c in dp])


def passband_3d(n, h):
    """|S_hat|^2 of the h_lo -> h_IR restriction, per axis product, on the IR grid's own k."""
    KX, KY, KZ = kgrid(n, h)
    pb = lambda k: rs.passband_1d(onp.abs(k), H_LO, "coif3", 2)
    return pb(KX) * pb(KY) * pb(KZ)


def ir_part(eps_lo, pk, S, mode, n_dom, pad=2):
    """IR field on the central n_dom^3 (h_lo cells) of eps_lo: noise outside the domain zeroed,
    restricted to h_IR, zero-padded by `pad`, one FFT, prolonged back. Returns the field on the
    domain (h_lo grid); pad = 1 means periodic on the domain itself."""
    e = central(eps_lo, n_dom)
    e_ir = onp.asarray(rs.restrict(e, "coif3", 2))
    m = e_ir.shape[0]
    big = onp.zeros((pad * m,) * 3)
    big[:m, :m, :m] = e_ir
    pbd = passband_3d(pad * m, H_IR)
    # restriction then dual prolongation multiplies a smooth mode by |S_hat(k)|^2: divide it out
    field = apply_target(big, H_IR, pk, S=S, mode=mode, lowpass=1.0 / onp.maximum(pbd, 1e-3))
    field = field[(...,) + (slice(0, m),) * 3]
    import jax
    jax.config.update("jax_enable_x64", True)
    P = lambda c: onp.asarray(rs.prolong_dual(c, "coif3", 2, (n_dom,) * 3))
    return P(field) if mode == "delta" else onp.stack([P(c) for c in field])


def main():
    pk = gf.load_pk()
    # total-field rms over the fine band (normalisation shared with N4a)
    k = onp.geomspace(1e-4, 0.65 * onp.pi / H_FINE, 4000)
    rms_d = onp.sqrt(onp.trapezoid(k ** 2 * pk(k), k) / (2 * onp.pi ** 2))
    rms_p = onp.sqrt(onp.trapezoid(pk(k), k) / (2 * onp.pi ** 2))
    rng = onp.random.default_rng(9)
    eps = rng.standard_normal((N_REF,) * 3)
    ref_d = central(apply_target(eps, H_LO, pk, mode="delta"), N_INT)
    ref_p = central(apply_target(eps, H_LO, pk, mode="psi"), N_INT)
    print(f"total rms: delta {rms_d:.3f}, |Psi| {rms_p:.2f}; interior-coarse rms: delta "
          f"{ref_d.std():.3f}, |Psi| {onp.sqrt((ref_p ** 2).sum(0).mean()):.2f}", flush=True)
    rows = []
    for ks in KS:
        S = lambda kk, ks=ks: onp.exp(-(kk / ks) ** 2)
        R1 = lambda kk, ks=ks: 1.0 - onp.exp(-(kk / ks) ** 2)
        # floor: IR part through restriction/prolongation, but on the full periodic 3 Gpc box
        ir_full_d = central(ir_part(eps, pk, S, "delta", N_REF, pad=1), N_INT)
        ir_full_p = central(ir_part(eps, pk, S, "psi", N_REF, pad=1), N_INT)
        ex_ir_p = central(apply_target(eps, H_LO, pk, S=S, mode="psi"), N_INT)
        ex_ir_d = central(apply_target(eps, H_LO, pk, S=S, mode="delta"), N_INT)
        floor = dict(delta=float(onp.sqrt(onp.mean((ir_full_d - ex_ir_d) ** 2)) / rms_d),
                     psi=float(onp.sqrt(onp.mean(((ir_full_p - ex_ir_p) ** 2).sum(0))) / rms_p))
        print(f"k_s {ks}: IR-path floor (restrict/prolong, periodic 3 Gpc) delta {floor['delta']:.1e} "
              f"Psi {floor['psi']:.1e}", flush=True)
        # remainder part per margin (periodic small box)
        rem = {}
        for mg in MARGINS:
            n = N_INT + 2 * mg
            e = central(eps, n)
            rem[mg] = (central(apply_target(e, H_LO, pk, S=R1, mode="delta"), N_INT),
                       central(apply_target(e, H_LO, pk, S=R1, mode="psi"), N_INT))
        # IR part per IR-domain margin, open (pad 2) and periodic-on-domain (pad 1)
        for Mir in IR_MARGINS:
            n_dom = N_INT + 2 * int(round(Mir / H_LO / 16)) * 16
            n_dom = min(n_dom, N_REF)
            for pad in (2, 1):
                ird = central(ir_part(eps, pk, S, "delta", n_dom, pad), N_INT)
                irp = central(ir_part(eps, pk, S, "psi", n_dom, pad), N_INT)
                for mg in MARGINS:
                    dd = rem[mg][0] + ird - ref_d
                    dp = rem[mg][1] + irp - ref_p
                    row = dict(k_s=ks, margin_mpc=mg * H_LO, ir_margin_mpc=(n_dom - N_INT) / 2 * H_LO,
                               ir_pad=pad,
                               delta=float(onp.sqrt(onp.mean(dd ** 2)) / rms_d),
                               psi=float(onp.sqrt(onp.mean((dp ** 2).sum(0))) / rms_p),
                               psi_noaffine=float(onp.sqrt(onp.mean((remove_affine(dp, H_LO) ** 2).sum(0))) / rms_p),
                               psi_ir_only=float(onp.sqrt(onp.mean(((irp - ex_ir_p) ** 2).sum(0))) / rms_p),
                               psi_rem_only=float(onp.sqrt(onp.mean(((rem[mg][1] - (ref_p - ex_ir_p)) ** 2).sum(0))) / rms_p),
                               floor=floor)
                    rows.append(row)
                    print(f"  k_s {ks:.2f} m {row['margin_mpc']:4.0f} IR margin {row['ir_margin_mpc']:5.0f} "
                          f"{'open' if pad == 2 else 'periodic'}: delta {row['delta']:.1e} Psi {row['psi']:.1e} "
                          f"(affine removed {row['psi_noaffine']:.1e}; IR part {row['psi_ir_only']:.1e}, "
                          f"remainder {row['psi_rem_only']:.1e})", flush=True)
    ok = [r for r in rows if r["psi"] < 1e-3 and r["delta"] < 1e-3 and r["margin_mpc"] <= 250]
    best = min(rows, key=lambda r: r["psi"] if r["margin_mpc"] <= 250 else 9)
    record("IR1", dict(prediction="Psi interior error < 1e-3 at margin <= 250 Mpc/h with an IR level "
                                  "(user)", harness="exact spectral operators; zero-padded FFT IR level",
                       config=dict(h_lo=H_LO, h_ir=H_IR, n_ref=N_REF, n_int=N_INT, margins=MARGINS,
                                   ir_margins=IR_MARGINS, k_s=KS, split="S = exp(-(k/k_s)^2)",
                                   rms_total=dict(delta=rms_d, psi=rms_p)),
                       rows=rows, passed=bool(ok), best_at_250=best))


if __name__ == "__main__":
    main()
