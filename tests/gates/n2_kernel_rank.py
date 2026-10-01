"""N2 -- low-rank separable forms of the coarse BAO kernel K_B (FFT_FREE_IC_RESULTS.md, G5/G9).

The 51^3 tabulated kernel costs 242 ms per field per (1 Gpc/h)^3 at 128^3 as a dense 3D convolution,
~52 s per field per pass at a 6 Gpc/h survey (768^3). Two separable forms:

  * Tucker / HOSVD (R, R, R): factor matrices U_i (51 x R) + core (R^3). Applying it costs
    R + R^2 + R^3 channel-passes of 51 taps if done naively -- reported for the decay, not the cost.
  * CP (canonical polyadic) rank R: K ~ sum_r l_r a_r (x) b_r (x) c_r. Applying it is 3R 1D passes of
    51 taps (the `sepconv` machinery) -- this is the form whose cost the plan's "3R x 51" refers to.

Error that matters: on the coarse SYMBOL relative to the total target T (F^{-3/2} T on the coarse
lattice), over the coarse Brillouin zone -- not on the kernel values. Measured by embedding the
kernel error in a periodic 128^3 coarse box and FFTing (test harness).

Pre-registered (user, before the run): P11 -- Tucker rank <= 24 suffices for 1e-3 on the coarse
symbol. Confidence 0.5.

    python tests/gates/n2_kernel_rank.py
"""
import os
import sys

import numpy as onp

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from hyppm.ic import gauss_fit as gf, multilevel as ml  # noqa: E402
from hyppm.ic.ledger import record  # noqa: E402

NB = 128        # periodic coarse test box for symbol errors (1 Gpc/h at h_lo = 7.8)
CO = dict(rmax=200.0, dr=6.0, screen_min=5.0, poles_per_decade=3, corner_weight=0.3)


def unfold(T, mode):
    return onp.moveaxis(T, mode, 0).reshape(T.shape[mode], -1)


def hosvd(T):
    U, S = [], []
    for m in range(3):
        u, s, _ = onp.linalg.svd(unfold(T, m), full_matrices=False)
        U.append(u)
        S.append(s)
    return U, S


def tucker_trunc(T, U, R):
    Ur = [u[:, :R] for u in U]
    core = onp.einsum("ijk,ia,jb,kc->abc", T, *Ur)
    return onp.einsum("abc,ia,jb,kc->ijk", core, *Ur)


def cp_als(T, R, n_iter=400, n_restarts=4, seed=0):
    """Plain CP-ALS with column normalisation; best of a few random restarts."""
    best = None
    n = T.shape[0]
    T0, T1, T2 = unfold(T, 0), unfold(T, 1), unfold(T, 2)
    for rs in range(n_restarts):
        rng = onp.random.default_rng(seed + rs)
        A, B, C = (rng.normal(size=(n, R)) for _ in range(3))
        for _ in range(n_iter):
            A = T0 @ onp.einsum("jr,kr->jkr", B, C).reshape(-1, R) @ onp.linalg.pinv((B.T @ B) * (C.T @ C))
            B = T1 @ onp.einsum("ir,kr->ikr", A, C).reshape(-1, R) @ onp.linalg.pinv((A.T @ A) * (C.T @ C))
            C = T2 @ onp.einsum("ir,jr->ijr", A, B).reshape(-1, R) @ onp.linalg.pinv((A.T @ A) * (B.T @ B))
        Kr = onp.einsum("ir,jr,kr->ijk", A, B, C)
        err = onp.linalg.norm(Kr - T) / onp.linalg.norm(T)
        if best is None or err < best[0]:
            best = (err, Kr)
    return best


def symbol_error(dK, spec, T_lat, mask):
    """max over the masked coarse lattice of |FFT of the kernel error| / (F^-1.5 T)."""
    Rc = (dK.shape[0] - 1) // 2
    box = onp.zeros((NB,) * 3)
    ax = onp.arange(-Rc, Rc + 1) % NB
    onp.add.at(box, onp.ix_(ax, ax, ax), dK)
    S = onp.abs(onp.fft.rfftn(box))
    return float((S / T_lat)[mask].max())


def main():
    pk = gf.load_pk()
    fd, fp = gf.fits_from_ledger(0.25, key="G1_profile")
    h = fd.h
    out = {}
    for kind in ["delta", "phi"]:
        spec = ml.fit_coarse(kind, fd, fp, pk, k_max=onp.pi / (4 * h), **CO)
        K = spec.kernel
        h_lo = spec.h_lo
        k1 = 2 * onp.pi * onp.fft.fftfreq(NB, d=h_lo)
        kz = 2 * onp.pi * onp.fft.rfftfreq(NB, d=h_lo)
        Kmag = onp.sqrt(k1[:, None, None] ** 2 + k1[None, :, None] ** 2 + kz[None, None, :] ** 2)
        Ks = onp.where(Kmag > 0, Kmag, 1.0)
        td, tp = gf.targets(Ks, h, pk)
        T_lat = (td if kind == "delta" else tp) * spec.F ** -1.5
        kNc = onp.pi / h_lo
        mask_sphere = (Kmag > 0) & (Kmag <= kNc)          # the fitted shells
        mask_zone = Kmag > 0                               # whole Brillouin zone
        # the kernel's own share of the symbol, for scale
        share = symbol_error(K, spec, T_lat, mask_sphere)
        U, S = hosvd(K)
        s0 = S[0] / S[0][0]
        row = dict(kernel_symbol_share=share, hosvd_sv_mode0=s0.tolist(), tucker={}, cp={})
        print(f"{kind}: |K_B symbol| / T up to {share:.2e} (sphere); HOSVD mode-0 singular values "
              f"(rel): " + " ".join(f"{v:.0e}" for v in s0[:30:3]), flush=True)
        for R in [4, 8, 12, 16, 20, 24, 32]:
            Kt = tucker_trunc(K, U, R)
            e_sph = symbol_error(Kt - K, spec, T_lat, mask_sphere)
            e_zone = symbol_error(Kt - K, spec, T_lat, mask_zone)
            row["tucker"][R] = dict(sym_err_sphere=e_sph, sym_err_zone=e_zone,
                                    kernel_rel_fro=float(onp.linalg.norm(Kt - K) / onp.linalg.norm(K)))
            print(f"  Tucker ({R},{R},{R}): symbol err / T  sphere {e_sph:.1e}  zone {e_zone:.1e}; "
                  f"kernel Frobenius {row['tucker'][R]['kernel_rel_fro']:.1e}", flush=True)
        for R in [4, 8, 16, 24, 32, 48, 64]:
            err, Kc = cp_als(K, R)
            e_sph = symbol_error(Kc - K, spec, T_lat, mask_sphere)
            e_zone = symbol_error(Kc - K, spec, T_lat, mask_zone)
            row["cp"][R] = dict(sym_err_sphere=e_sph, sym_err_zone=e_zone, kernel_rel_fro=float(err),
                                taps=3 * R * K.shape[0])
            print(f"  CP rank {R} ({3 * R} passes, {3 * R * K.shape[0]} taps vs {K.size} dense): "
                  f"symbol err / T  sphere {e_sph:.1e}  zone {e_zone:.1e}; kernel Frobenius {err:.1e}",
                  flush=True)
        out[kind] = row
    tuck_ok = {k: min([R for R, v in out[k]["tucker"].items() if v["sym_err_sphere"] < 1e-3],
                      default=None) for k in out}
    cp_ok = {k: min([R for R, v in out[k]["cp"].items() if v["sym_err_sphere"] < 1e-3],
                   default=None) for k in out}
    print("Tucker rank for 1e-3 on the symbol:", tuck_ok, " CP rank:", cp_ok)
    record("N2", dict(prediction="P11: Tucker rank <= 24 suffices for 1e-3 on the coarse symbol "
                                 "(user, confidence 0.5)",
                      results=out, tucker_rank_for_1em3=tuck_ok, cp_rank_for_1em3=cp_ok,
                      P11=all(v is not None and v <= 24 for v in tuck_ok.values())))


if __name__ == "__main__":
    main()
