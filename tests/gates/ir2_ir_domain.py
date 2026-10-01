"""IR2 -- how large must the IR level's own domain be? (follow-up to IR1.)

IR1 showed the coarse-band remainder (T - R)(1 - S) meets Psi < 1e-3 at a 250 Mpc/h chunk margin for
k_s >= 0.03, but the IR part (T - R) S carries an error set by the IR domain's OWN margin (4.6e-2
at 500 Mpc/h, 1.0e-2 at 1000), independent of k_s -- sources beyond the domain are missing. IR1's
3 Gpc/h truth box cannot probe margins beyond 1.25 Gpc/h, so this gate works on the IR grid alone.

Setup: white noise directly on an h = 31.25 Mpc/h grid (the IR level's own grid; the restriction/
prolongation floor was measured separately in IR1), truth = the IR target applied on a 16 Gpc/h
periodic box (512^3). Interior 500 Mpc/h. IR domains of margin M = 0.5-6 Gpc/h around it, noise
outside zeroed, synthesised open (zero-padded x2) and periodic-on-domain. Errors in units of the
TOTAL Psi rms (10.2 Mpc/h, as N4a/IR1): full, bulk (mean) removed, affine removed.

    python tests/gates/ir2_ir_domain.py      (CPU)
"""
import os
import sys

import numpy as onp

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from hyppm.ic import gauss_fit as gf  # noqa: E402
from hyppm.ic.ledger import record  # noqa: E402
import ir1_padded_fft as ir1  # noqa: E402

H = 31.25
N_REF = 512                        # 16 Gpc/h
N_INT = 16                         # 500 Mpc/h
M_MPC = [500, 1000, 2000, 3000, 4000, 6000]
KS = [0.02, 0.03]


def synth(eps, S, mode):
    return ir1.apply_target(eps, H, PK, S=S, mode=mode)


def main():
    global PK
    PK = gf.load_pk()
    k = onp.geomspace(1e-4, 0.65 * onp.pi / ir1.H_FINE, 4000)
    rms_p = onp.sqrt(onp.trapezoid(PK(k), k) / (2 * onp.pi ** 2))
    rms_d = onp.sqrt(onp.trapezoid(k ** 2 * PK(k), k) / (2 * onp.pi ** 2))
    eps = onp.random.default_rng(11).standard_normal((N_REF,) * 3)
    rows = []
    for ks in KS:
        S = lambda kk, ks=ks: onp.exp(-(kk / ks) ** 2)
        ref_p = ir1.central(synth(eps, S, "psi"), N_INT)
        ref_d = ir1.central(synth(eps, S, "delta"), N_INT)
        print(f"k_s {ks}: IR-part rms in the interior: |Psi| {onp.sqrt((ref_p ** 2).sum(0).mean()):.2f} "
              f"Mpc/h, delta {ref_d.std():.2e}", flush=True)
        for M in M_MPC:
            n_dom = N_INT + 2 * int(round(M / H))
            if n_dom > N_REF // 2 + N_INT:
                continue
            e = ir1.central(eps, n_dom)
            for pad in (2, 1):
                big = onp.zeros((pad * n_dom,) * 3)
                big[:n_dom, :n_dom, :n_dom] = e
                p = synth(big, S, "psi")[(...,) + (slice(0, n_dom),) * 3]
                d = synth(big, S, "delta")[(slice(0, n_dom),) * 3]
                o = (n_dom - N_INT) // 2
                sl = (slice(o, o + N_INT),) * 3
                dp = p[(...,) + sl] - ref_p
                dd = d[sl] - ref_d
                row = dict(k_s=ks, ir_margin_mpc=M, pad=pad,
                           psi=float(onp.sqrt((dp ** 2).sum(0).mean()) / rms_p),
                           psi_nobulk=float(onp.sqrt(((dp - dp.mean(axis=(1, 2, 3), keepdims=True)) ** 2).sum(0).mean()) / rms_p),
                           psi_noaffine=float(onp.sqrt((ir1.remove_affine(dp, H) ** 2).sum(0).mean()) / rms_p),
                           bulk_mpc=[float(v) for v in dp.mean(axis=(1, 2, 3))],
                           delta=float(onp.sqrt((dd ** 2).mean()) / rms_d))
                rows.append(row)
                print(f"  k_s {ks} M {M:5d} {'open' if pad == 2 else 'periodic'}: Psi {row['psi']:.1e} "
                      f"(bulk removed {row['psi_nobulk']:.1e}, affine removed {row['psi_noaffine']:.1e}); "
                      f"bulk error {onp.linalg.norm(row['bulk_mpc']):.3f} Mpc/h; delta {row['delta']:.1e}",
                      flush=True)
    record("IR2", dict(question="IR-domain margin for the IR level alone (h = 31.25, truth 16 Gpc/h)",
                       config=dict(h=H, n_ref=N_REF, n_int=N_INT, margins=M_MPC, k_s=KS,
                                   rms_total=dict(delta=rms_d, psi=rms_p)), rows=rows))


if __name__ == "__main__":
    main()
