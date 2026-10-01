"""Can the HEFT+RSD forward model's FFTs be removed for aperiodic / lightcone geometry -- and
does that need doing at all?

`PAINT_SPEED.md` sec 9 inventoried 14 FFTs per forward and established they cost ~nothing
(removing HEFT operator construction entirely moves a gradient by -1.2%). So this is not a speed
question. It is a GEOMETRY question: a periodic FFT cannot be used on the aperiodic, buffered,
lightcone domains this project's tiling architecture exists to serve.

This script measures three things, in the order that decides how much work the port is.

  A. THE COLLAPSE. Of the 14, 13 are notionally separate transforms but are not independent:
     `psi_1 = grad phi`, `D_ij = d_i d_j phi`, `O_lap = laplacian(delta)`, all from ONE
     potential `phi = inverse-laplacian(delta)`. If the derivative operators are taken as LOCAL
     finite differences of that one potential, the FFT count per forward drops from 14 to
     (1 Poisson solve) + (1 filter) + (1 likelihood taper), and the last two already have known
     local forms. Measured k-resolved, because the local derivatives carry the FD-vs-spectral
     systematic this project has characterised many times.

  B. THE PRICE OF THE ONE THAT IS LEFT. The remaining inverse Laplacian is the genuinely
     nonlocal one -- and this project ALREADY OWNS a local, FFT-free, validated solver for it:
     `hyperbolic.step` relaxation, which is what `run_no_split` does every BullFrog step. So the
     question is not "can it" but "how many substeps, and what does that cost against one FFT".

  C. WHETHER THE FILTER BLOCKS IT. The HEFT operators are defined on a SHARP-k-filtered field.
     A sharp-k mask is a sinc kernel -- maximally nonlocal. But `lam` is a DEFINITIONAL choice,
     not an approximation to something true, so the question is whether a local kernel at the
     same scale changes the operator basis enough to matter.
"""
import os
import time

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from hyppm.inference import heft_common as hc
from hyppm import driver, hyperbolic, operators
from hyppm.inference.heft_operators_jax import build_operators_jax, _fourier_grid_jax
from hyppm.ic.local_2lpt import fft_2lpt_psi1

RES = int(os.environ.get("LOC_RES", 128))
BOX = float(os.environ.get("LOC_BOX", 1000.0))
CS = 1.0


def kbin(a, b, kmag, kmax, nb=14):
    """Shell-aggregate FIRST, then ratio -- this project's standing rule."""
    ke = onp.logspace(onp.log10(2 * onp.pi / BOX), onp.log10(kmax), nb + 1)
    A, B = onp.asarray(a), onp.asarray(b)
    out = []
    for i in range(nb):
        m = (kmag >= ke[i]) & (kmag < ke[i + 1])
        if m.sum() < 6:
            continue
        pa = float(onp.sum(onp.abs(A[m]) ** 2)); pb = float(onp.sum(onp.abs(B[m]) ** 2))
        cx = float(onp.sum((A[m] * onp.conj(B[m])).real))
        out.append((0.5 * (ke[i] + ke[i + 1]), 1.0 - cx / onp.sqrt(pa * pb), pa / pb))
    return out


def lap_local(f, dx):
    return operators.apply_laplacian(f, dx)


def d1(f, dx, ax):
    return (jnp.roll(f, -1, ax) - jnp.roll(f, 1, ax)) / (2 * dx)


def d2_same(f, dx, ax):
    return (jnp.roll(f, -1, ax) - 2 * f + jnp.roll(f, 1, ax)) / dx ** 2


def main():
    dx = BOX / RES
    lam = onp.pi / (2 * dx)
    rng = onp.random.default_rng(3)
    kx, ky, kz, k2 = _fourier_grid_jax(RES, BOX)
    kmag = onp.asarray(jnp.sqrt(k2))
    k2s = jnp.where(k2 == 0.0, 1.0, k2)

    # a realistic linear field: white noise shaped to a CDM-like P(k)
    wh = jnp.fft.rfftn(jnp.asarray(rng.normal(size=(RES,) * 3)))
    shape = onp.where(kmag > 0, (kmag + 1e-30) ** (-1.5) * onp.exp(-(kmag / 1.2) ** 2), 0.0)
    dL = jnp.fft.irfftn(wh * jnp.asarray(shape), s=(RES,) * 3)
    dL = 0.05 * (dL - jnp.mean(dL)) / jnp.std(dL)
    dLk = jnp.fft.rfftn(dL).at[0, 0, 0].set(0.0)
    # the DC mode MUST be exactly zero here: `phi = -delta_k/k^2` leaves it undivided, so any
    # residual mean puts a large constant on `phi`, and a local second difference of a large
    # constant is pure catastrophic cancellation -- which is what a first version of this script
    # measured, and mistook for the tidal tensor being unrepresentable locally (1-r ~ 1).
    dLf_k = dLk * (kmag <= lam)
    # The comparison band MUST stop at the sharp-k filter cut. Above `lam` the FFT operators are
    # IDENTICALLY ZERO by construction while a local stencil is not, so a ratio there divides by
    # zero -- a first version of this script reported max|P_ratio-1|=3.4e5 from exactly that, and
    # it is not a defect in the local derivatives. Out-of-band leakage is reported separately
    # below, as its own quantity, because it is the real obstruction (section C).
    kmax = min(float(os.environ.get("LOC_KMAX", 0.3)), 0.95 * lam)

    print(f"=== FFT locality, RES={RES}, BOX={BOX:.0f}, dx={dx:.4f}, k_Nyq={onp.pi/dx:.3f}, "
          f"filter lam={lam:.3f}, band k<={kmax:.3f} ({kmax*dx/onp.pi:.2f} k_Nyq) ===\n")

    # ---------------------------------------------------------------- A. the collapse
    print("A. ONE potential + local derivatives vs 13 separate FFTs")
    # exact (spectral) potential of the FILTERED field, and of the unfiltered field
    phi_f = jnp.fft.irfftn(-dLf_k / k2s, s=(RES,) * 3)      # d_i d_j phi_f == k_i k_j / k^2 dLf
    phi_u = jnp.fft.irfftn(-dLk / k2s, s=(RES,) * 3)

    ops_fft = build_operators_jax(dL, BOX, lam)
    D_fft = {}
    kv = [kx, ky, kz]
    for i in range(3):
        for j in range(i, 3):
            D_fft[(i, j)] = jnp.fft.irfftn((kv[i] * kv[j] / k2s) * dLf_k, s=(RES,) * 3)

    # local second differences of the SAME potential
    D_loc = {}
    for i in range(3):
        for j in range(i, 3):
            D_loc[(i, j)] = (d2_same(phi_f, dx, i) if i == j
                             else d1(d1(phi_f, dx, i), dx, j))

    def s2_from(D):
        I1 = D[(0, 0)] + D[(1, 1)] + D[(2, 2)]
        I2 = (D[(0, 0)] * D[(1, 1)] - D[(0, 1)] ** 2 + D[(0, 0)] * D[(2, 2)] - D[(0, 2)] ** 2
              + D[(1, 1)] * D[(2, 2)] - D[(1, 2)] ** 2)
        return (2.0 / 3.0) * I1 ** 2 - 2.0 * I2

    for lbl, a, b in (("D_xx (tidal diag)", D_loc[(0, 0)], D_fft[(0, 0)]),
                      ("D_xy (tidal off-diag)", D_loc[(0, 1)], D_fft[(0, 1)]),
                      ("O_s2 (the operator)", s2_from(D_loc) - jnp.mean(s2_from(D_loc)),
                       ops_fft["O_s2"])):
        rows = kbin(onp.asarray(jnp.fft.rfftn(a)), onp.asarray(jnp.fft.rfftn(b)), kmag, kmax)
        w1r = max(abs(r[1]) for r in rows); wpr = max(abs(r[2] - 1) for r in rows)
        print(f"   {lbl:24s} k<=0.3:  max(1-r)={w1r:.2e}   max|P_ratio-1|={wpr:.4f}")

    # psi_1 from the SAME potential by a local gradient, vs the spectral fft_2lpt_psi1
    psi_fft = fft_2lpt_psi1(dL, BOX)
    psi_loc = jnp.stack([d1(phi_u, dx, a) for a in range(3)], axis=-1)
    sgn = float(jnp.sum(psi_loc[..., 0] * psi_fft[..., 0]))
    psi_loc = psi_loc * (1.0 if sgn > 0 else -1.0)
    rows = kbin(onp.asarray(jnp.fft.rfftn(psi_loc[..., 0])),
                onp.asarray(jnp.fft.rfftn(psi_fft[..., 0])), kmag, kmax)
    print(f"   {'psi_1 (x component)':24s} k<=0.3:  max(1-r)="
          f"{max(abs(r[1]) for r in rows):.2e}   max|P_ratio-1|="
          f"{max(abs(r[2]-1) for r in rows):.4f}")

    # O_lap is already exactly local
    o_lap_loc = lap_local(jnp.fft.irfftn(dLf_k, s=(RES,) * 3), dx)
    rows = kbin(onp.asarray(jnp.fft.rfftn(o_lap_loc)),
                onp.asarray(jnp.fft.rfftn(ops_fft["O_lap"])), kmag, kmax)
    print(f"   {'O_lap (already local)':24s} k<=0.3:  max(1-r)="
          f"{max(abs(r[1]) for r in rows):.2e}   max|P_ratio-1|="
          f"{max(abs(r[2]-1) for r in rows):.4f}")

    # ---------------------------------------------------------------- B. price of the solve
    print("\nB. the ONE remaining inverse Laplacian, solved by local relaxation")
    tau = float(hyperbolic.critical_damping(CS, 2 * 2 * onp.pi / BOX))
    deta = float(hyperbolic.max_stable_deta(dx, CS))
    src = dL - jnp.mean(dL)
    exact = driver.fft_poisson_solve(src, BOX)

    def relax(m):
        # `field_subcycle`'s `deta` is PER SUBSTEP (it hands it straight to `step_fn` every
        # scan iteration), not the interval to be divided by `m`. Passing `deta*m` here put the
        # recursion far past its own CFL bound and returned NaN at every m -- unconditional
        # leapfrog divergence, exactly as this project's sixteenth session already documented.
        phi = jnp.zeros_like(src)
        return driver.field_subcycle(phi, phi, src, dx, deta, CS, tau, int(m))[0]

    tf = None
    for _ in range(2):
        t0 = time.time(); r = driver.fft_poisson_solve(src, BOX); jax.block_until_ready(r)
        tf = time.time() - t0
    print(f"   one fft_poisson_solve: {tf*1e3:.1f} ms   (box crossings per substep-sweep: "
          f"cs*deta*m / L)")
    jrelax = jax.jit(relax, static_argnums=0)
    for m in (250, 500, 1000, 2000, 4000):
        phi = jrelax(m); jax.block_until_ready(phi)
        t0 = time.time(); phi = jrelax(m); jax.block_until_ready(phi); tr = time.time() - t0
        rows = kbin(onp.asarray(jnp.fft.rfftn(phi)), onp.asarray(jnp.fft.rfftn(exact)),
                    kmag, kmax)
        print(f"   relax m={m:5d} ({CS*deta*m/BOX:5.2f} box crossings): "
              f"max(1-r)={max(abs(r[1]) for r in rows):.2e}  "
              f"max|P_ratio-1|={max(abs(r[2]-1) for r in rows):.4f}  "
              f"{tr*1e3:8.1f} ms  ({tr/tf:6.1f}x one FFT solve)")

    # ---------------------------------------------------------------- C. the filter
    print("\nC. the sharp-k operator filter, replaced by a local kernel at the same scale")
    R_L = onp.pi / lam
    dLf_ref = onp.asarray(jnp.fft.rfftn(jnp.fft.irfftn(dLf_k, s=(RES,) * 3)))
    for lbl, kern in (("Gaussian R=pi/lam", onp.exp(-(kmag * R_L) ** 2 / 2.0)),
                      ("Gaussian R=pi/lam/sqrt(5)",
                       onp.exp(-(kmag * R_L / onp.sqrt(5.0)) ** 2 / 2.0)),
                      ("degree-3 poly in lambda_disc (radius-3 stencil)", None)):
        if kern is None:
            # the SUMMARY.md sec 16 form: a polynomial in the discrete Laplacian symbol, i.e. a
            # bounded real-space stencil of radius = degree. Fit to the sharp-k mask in-band.
            ld = onp.asarray(2.0 * (3.0 - onp.cos(onp.asarray(kx) * dx)
                                    - onp.cos(onp.asarray(ky) * dx)
                                    - onp.cos(onp.asarray(kz) * dx))) / dx ** 2
            tgt = (kmag <= lam).astype(float)
            V = onp.stack([ld.ravel() ** p for p in range(4)], axis=1)
            c, *_ = onp.linalg.lstsq(V, tgt.ravel(), rcond=None)
            kern = (V @ c).reshape(ld.shape)
        dLg = jnp.fft.irfftn(dLk * jnp.asarray(kern), s=(RES,) * 3)
        rows = kbin(onp.asarray(jnp.fft.rfftn(dLg)), dLf_ref, kmag, kmax)
        print(f"   {lbl:44s} vs sharp-k: max(1-r)={max(abs(r[1]) for r in rows):.2e}  "
              f"max|P_ratio-1|={max(abs(r[2]-1) for r in rows):.4f}")
    print("   (a local kernel is a DEFINITION change of the operator basis, not an error --"
          " what matters is only that the bias coefficients are refit against it.)")


if __name__ == "__main__":
    main()
