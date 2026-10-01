"""Direct test: given Abacus's own REAL initial density field (not a random realization we'd have
to reproduce bit-for-bit -- sidesteps the whole seed/RNG-matching problem entirely), can this
project's own `local_2lpt.fft_2lpt` reconstruct Abacus's own REAL displacement field?

Source data: `AbacusSummit_base_c000_ph000`'s own `ic_dens_N576.asdf` (density, real-space,
(576,576,576) grid) and `ic_disp_N576.asdf` (TOTAL 1st+2nd-order displacement, same grid) --
confirmed self-consistent at `z_init=99` (Abacus's own `GrowthTable` gives `D(99)/D(1) =
1.0/47.30480505646196 = 0.0211395...`, matching `ZD_Pk_sigma_ratio=0.02113950155394198` in the
file's own header EXACTLY -- i.e. `ic_dens` IS the density already scaled from the `CLASS_Redshift
=1.0` power spectrum down to `z_init=99`, not a z=1 or z=0 field).

Because `ic_dens` is ALREADY at `z_init=99` (not a unit-growth/z=0 reference field), feeding it
DIRECTLY into `fft_2lpt` needs NO additional growth-factor rescaling for the FIRST-ORDER
(Zel'dovich) term: `psi_1 = -grad(phi1)`, `nabla^2 phi1 = delta`, is linear in `delta`, so if
`delta` is already time-evolved to `z_init`, the resulting `psi_1` IS already the correctly-scaled
comoving displacement AT `z_init` -- no extra `D(z)` multiplication needed. This does NOT hold
exactly for the SECOND-order term (`S2` is QUADRATIC in `phi1`, so feeding a `z_init`-scaled
density gives `psi_2_ex` scaled by `D(z_init)^2`-relative-to-unit-growth, not by the TRUE 2LPT
growth factor `E(z_init)` -- these differ by the `-3/7` EdS coefficient and, for `exact_growth`,
by a genuinely different ODE solution -- flagged explicitly, not glossed over).
"""
import time

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

import abacusnbody.data.asdf as abasdf  # registers the blosc ASDF compressor plugin
import asdf

from discodj import DiscoDJ
from discodj.core.grids import get_fourier_grid
from hyppm import forcesplit

from hyppm.ic.local_2lpt import fft_2lpt

IC_DIR = "/global/cfs/cdirs/desi/public/cosmosim/AbacusSummit/ic/AbacusSummit_base_c000_ph000"
DENS_PATH = f"{IC_DIR}/ic_dens_N576.asdf"
DISP_PATH = f"{IC_DIR}/ic_disp_N576.asdf"


def load_abacus_ic():
    with asdf.open(DENS_PATH, lazy_load=False) as af:
        density = onp.asarray(af.tree["data"]["density"], dtype=onp.float64)
        header = dict(af.tree["header"])
    with asdf.open(DISP_PATH, lazy_load=False) as af:
        disp = onp.asarray(af.tree["data"]["displacements"], dtype=onp.float64)
    return density, disp, header


def aggregate_ratio(P_a, P_b, cross, mask):
    Pa = P_a[mask].mean()
    Pb = P_b[mask].mean()
    C = cross[mask].mean().real
    r = C / onp.sqrt(Pa * Pb) if Pa > 0 and Pb > 0 else onp.nan
    return float(1 - r), float(Pa / Pb - 1.0 if Pb > 0 else onp.nan)


def main():
    t0 = time.time()
    print("=== Loading Abacus's own real IC density + displacement (N=576) ===", flush=True)
    density, disp_abacus, header = load_abacus_ic()
    boxsize = float(header["BoxSize"])
    res = density.shape[0]
    print(f"density shape={density.shape} mean={density.mean():.3e} std={density.std():.4f}",
         flush=True)
    print(f"disp shape={disp_abacus.shape} mean={disp_abacus.mean():.3e} "
         f"std={disp_abacus.std():.4f}", flush=True)
    print(f"BoxSize={boxsize} InitialRedshift={header['InitialRedshift']} "
         f"CLASS_Redshift={header.get('CLASS_Redshift')}", flush=True)

    # Independent growth-factor cross-check: does DISCO-DJ's own background/growth integration,
    # given Abacus's own Omega_M (via omega_b+omega_cdm+omega_ncdm, h), reproduce Abacus's own
    # GrowthTable ratio D(99)/D(1)=0.0211395...? (omega_ncdm folded into Omega_c as a documented
    # small approximation -- DISCO-DJ's COSMO_KWARGS convention has no separate neutrino slot.)
    h = header["H0"] / 100.0
    omega_b, omega_cdm, omega_ncdm = header["omega_b"], header["omega_cdm"], header["omega_ncdm"]
    Omega_b = omega_b / h ** 2
    Omega_c = (omega_cdm + omega_ncdm) / h ** 2
    cosmo_kwargs = dict(Omega_c=Omega_c, Omega_b=Omega_b, h=h, n_s=header["n_s"], sigma8=0.8079)
    dj_cosmo = DiscoDJ(dim=3, res=64, boxsize=1000.0, cosmo=cosmo_kwargs,
                       precision="double").with_timetables().cosmo
    D_99 = float(dj_cosmo.Dplus(1.0 / (1.0 + 99.0)))
    D_1 = float(dj_cosmo.Dplus(1.0 / (1.0 + 1.0)))
    ratio_mine = D_99 / D_1
    ratio_abacus = header["GrowthTable"][99.0] and (1.0 / header["GrowthTable"][1.0])
    print(f"\ngrowth cross-check: D(99)/D(1) mine={ratio_mine:.6f}  "
         f"abacus={ratio_abacus:.6f}  ratio={ratio_mine / ratio_abacus:.6f}", flush=True)

    print("\n=== Computing psi_1/psi_2_ex from Abacus's OWN density via fft_2lpt ===", flush=True)
    print("  (aliased=True: the dealiased 3/2-rule padding to 864^3 OOMs on a single 40GB GPU at "
         "this resolution; using the aliased path instead -- its own ~6% k<0.1 gain-type bias vs "
         "dealiased is ALREADY separately measured and characterized this session, so this is a "
         "known, bounded approximation, not an unknown one)", flush=True)
    delta_ini = jnp.asarray(density)
    psi_1, psi_2_ex = fft_2lpt(delta_ini, boxsize, aliased=True)
    psi_1 = onp.asarray(psi_1)
    psi_2_ex = onp.asarray(psi_2_ex)
    psi_total = psi_1 + psi_2_ex
    print(f"psi_1 std={psi_1.std():.4f}  psi_2_ex std={psi_2_ex.std():.4f}  "
         f"psi_total std={psi_total.std():.4f}  (abacus disp std={disp_abacus.std():.4f})",
         flush=True)

    k_vecs = get_fourier_grid((res,) * 3, boxsize=boxsize, sparse_k_vecs=True, full=False,
                             relative=False, dtype_num=64, with_jax=True)["k_vecs"]
    kmag = onp.sqrt(sum(onp.asarray(k) ** 2 for k in onp.broadcast_arrays(*k_vecs)))
    k_nyq = onp.pi * res / boxsize
    print(f"\nres={res} boxsize={boxsize} dx={boxsize / res:.4f} k_Nyq={k_nyq:.4f}", flush=True)

    for label, mine in [("psi_1 (ZA only)", psi_1), ("psi_1+psi_2_ex (full 2LPT)", psi_total)]:
        f_mine = [onp.fft.rfftn(mine[..., ax]) for ax in range(3)]
        f_abacus = [onp.fft.rfftn(disp_abacus[..., ax]) for ax in range(3)]
        P_mine = sum(onp.abs(f) ** 2 for f in f_mine)
        P_abacus = sum(onp.abs(f) ** 2 for f in f_abacus)
        cross = sum(f_mine[ax] * onp.conj(f_abacus[ax]) for ax in range(3))
        print(f"\n--- {label} vs Abacus's own displacement ---", flush=True)
        for kt_label, mask in [
            ("k<0.1", (kmag > 0) & (kmag < 0.1)),
            ("k<0.3", (kmag > 0) & (kmag < 0.3)),
            ("k<=k_Nyq/2", (kmag > 0) & (kmag <= k_nyq / 2)),
        ]:
            r, p = aggregate_ratio(P_mine, P_abacus, cross, mask)
            print(f"  {kt_label}: 1-r={r:.4e}  P_ratio-1={p:.4e}", flush=True)

    print(f"\ntotal wall time: {time.time() - t0:.1f}s", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
