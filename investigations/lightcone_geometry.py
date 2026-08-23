"""Lightcone distance-redshift geometry for HYP-PM's own fiducial cosmology, built on a standard
cosmology module (astropy.cosmology) instead of a hand-rolled quad integration (contrast the
reference ML-surrogate project, /global/homes/c/cjacobus/KALEIDO/end_to_end_lightcone.py, which
hand-rolls `scipy.integrate.quad` against ITS OWN Quijote-fiducial Om/Ol -- a different cosmology
from this project's own COSMO_KWARGS, used throughout run_gpc_volume_v3.py etc).

Convention: astropy's FlatLambdaCDM is built with H0=100 km/s/Mpc (i.e. "h=1") so its own
comoving_distance() returns Mpc/h directly -- the same trick implicit in driver.HUBBLE_DISTANCE=
2997.92458 (=c/(100 km/s/Mpc) in Mpc/h, independent of the true h). Flat LCDM's background
expansion depends only on the TOTAL matter density Om0=Omega_c+Omega_b, not the split between
them, so baryons/CDM need not be modelled separately here.

r_to_z is a cubic-spline inverse of a dense z-table (matches the reference's own spline-inversion
approach, just sourced from astropy's forward relation instead of a hand-integrated one) --
built once, evaluated vectorized over arbitrary-shape distance arrays (needed at N-body particle
count scale, where a per-point root-find, e.g. astropy's own `z_at_value`, would be far too slow).
"""
import numpy as onp
from astropy.cosmology import FlatLambdaCDM
from scipy.interpolate import CubicSpline

# HYP-PM's own fiducial cosmology (run_gpc_volume_v3.py, matches CLAUDE.md throughout)
COSMO_KWARGS = dict(Omega_c=0.259622, Omega_b=0.0488911, h=0.67742, n_s=0.96822, sigma8=0.8105)

Z_TABLE_MAX = 30.0   # comfortably above any z needed for a 5x5x1 Gpc/h box's own farthest corner
N_Z_TABLE = 8000


def build_lightcone_geometry(omega_c=COSMO_KWARGS["Omega_c"], omega_b=COSMO_KWARGS["Omega_b"],
                             z_table_max=Z_TABLE_MAX, n_z_table=N_Z_TABLE):
    """Build (comoving_dist, r_to_z, astropy_cosmo) for the given (or default fiducial) cosmology.

    :return: dict with "comoving_dist" (vectorized z -> Mpc/h), "r_to_z" (vectorized Mpc/h -> z,
        cubic-spline inverse, clipped to the table's own r-range), "astropy_cosmo", "z_table",
        "r_table"
    """
    om0 = omega_c + omega_b
    astropy_cosmo = FlatLambdaCDM(H0=100.0, Om0=om0)

    z_table = onp.linspace(0.0, z_table_max, n_z_table)
    r_table = astropy_cosmo.comoving_distance(z_table).to("Mpc").value  # Mpc/h, per H0=100 convention

    z_of_r_spline = CubicSpline(r_table, z_table)
    r_max = float(r_table[-1])

    def comoving_dist(z):
        z = onp.asarray(z, dtype=onp.float64)
        return astropy_cosmo.comoving_distance(z).to("Mpc").value

    def r_to_z(r):
        r = onp.clip(onp.asarray(r, dtype=onp.float64), 0.0, r_max)
        return onp.clip(z_of_r_spline(r), 0.0, None)

    return {
        "comoving_dist": comoving_dist, "r_to_z": r_to_z, "astropy_cosmo": astropy_cosmo,
        "z_table": z_table, "r_table": r_table, "r_max": r_max,
    }


if __name__ == "__main__":
    geo = build_lightcone_geometry()
    comoving_dist, r_to_z = geo["comoving_dist"], geo["r_to_z"]

    print(f"Fiducial cosmology: Om0={COSMO_KWARGS['Omega_c']+COSMO_KWARGS['Omega_b']:.6f}")
    for z in [0.0, 0.1, 0.5, 1.0, 2.0, 3.0]:
        r = comoving_dist(z)
        print(f"  z={z:.2f}  ->  r={r:9.3f} Mpc/h")

    print("\nRound-trip check (comoving_dist -> r_to_z):")
    z_probe = onp.array([0.05, 0.2, 0.5, 1.0, 1.5, 2.0, 2.5])
    r_probe = comoving_dist(z_probe)
    z_back = r_to_z(r_probe)
    max_err = onp.max(onp.abs(z_back - z_probe))
    print(f"  z_probe   = {z_probe}")
    print(f"  z_roundtrip = {onp.round(z_back, 6)}")
    print(f"  max abs error = {max_err:.3e}")
    assert max_err < 1e-4, f"round-trip error too large: {max_err}"

    # Sanity vs the reference project's OWN (different, Quijote-fiducial) cosmology, just to make
    # sure the two aren't wildly inconsistent in scale (not expected to match exactly -- different
    # Om0: ours 0.3085 vs Quijote's 0.3175).
    from scipy import integrate
    Om_quijote, Ol_quijote = 0.3175, 0.6825
    C_OVER_H0 = 2997.92458

    def ref_comoving_dist(z):
        integral, _ = integrate.quad(lambda x: 1.0 / onp.sqrt(Om_quijote * (1 + x) ** 3 + Ol_quijote), 0, z)
        return C_OVER_H0 * integral

    print("\nCross-check vs reference project's own hand-rolled quad integration (different Om0):")
    for z in [0.5, 1.0, 2.0, 3.0]:
        print(f"  z={z:.2f}  ours(astropy)={comoving_dist(z):9.3f}  "
             f"reference(quad, Quijote Om0)={ref_comoving_dist(z):9.3f} Mpc/h")

    # Far-corner distance for the 5x5x1 Gpc/h layout, observer at global origin
    r_far_corner_3d = float(onp.sqrt(5000.0 ** 2 + 5000.0 ** 2 + 1000.0 ** 2))
    r_far_corner_2d = float(onp.sqrt(5000.0 ** 2 + 5000.0 ** 2))
    print(f"\n5x5x1 Gpc/h far-corner distance: 3D={r_far_corner_3d:.1f} Mpc/h "
         f"(z={float(r_to_z(r_far_corner_3d)):.4f}), "
         f"xy-only={r_far_corner_2d:.1f} Mpc/h (z={float(r_to_z(r_far_corner_2d)):.4f})")
    r_corner_chunk_3d = float(onp.sqrt(3 * 1000.0 ** 2))
    print(f"corner-chunk (0,0) far corner: 3D={r_corner_chunk_3d:.1f} Mpc/h "
         f"(z={float(r_to_z(r_corner_chunk_3d)):.4f})")
    print("DONE")
