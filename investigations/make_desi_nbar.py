"""A DESI DR1-like expected galaxy density n_bar(x) [(h/Mpc)^3] on the lightcone driver's global cell grid
(`lightcone_map_sharded.py`, LH_NBAR_MAP), built the way ATLAS's cg_wiener builds N_ran (fields.py: a separable
selection C(ra, dec) p(R) / R^2):

* angular completeness C_t(pix): ATLAS's `{BGS,LRG}_Angular_Map.npy` (the randoms' WEIGHT summed per HEALPix
  pixel, nside 512, RING, equatorial ICRS), normalised to its 99th percentile over the footprint;
* absolute radial density n_t(R): the DR1 clustering catalogs (both caps, WEIGHT) histogrammed in comoving R
  [Mpc/h, astropy Planck18 x h, ATLAS's convention], divided by the effective area sum(C/C_ref) Omega_pix and
  R^2 dR -- smoothed over 20 Mpc/h;
* n_bar(x) = sum_t n_t(R) C_t(pix(x)) / C_ref_t.  Tracers whose radial range the box reaches: BGS_BRIGHT-21.5
  and LRG (ELG starts at 1.9 Gpc/h).

Grid: the driver's (NCH C, NCH C, NZ C) cells of dx = 1000/512 Mpc/h; axes = equatorial Cartesian
(x = R cos d cos a, y = R cos d sin a, z = R sin d); the observer at the driver's observer point (the box centre
in x, y; LH_OBSZ of the z extent). A slab with a thin z is the EQUATORIAL plane, as ATLAS's slices (Dec = 0).

    python make_desi_nbar.py NCH NZ C OUT.npy
"""
import sys

import numpy as onp
import fitsio
import healpy as hp
from astropy.cosmology import Planck18
from scipy.ndimage import gaussian_filter1d

ATLAS = "/global/homes/c/cjacobus/ATLAS"
LSS = "/global/cfs/cdirs/desi/public/dr1/survey/catalogs/dr1/LSS/iron/LSScats/v1.5"
TRACERS = {"BGS_BRIGHT-21.5": "BGS", "LRG": "LRG"}
H = Planck18.h
DX = 1000.0 / 512
NSIDE = 512


def radial_table(zgrid=onp.linspace(0.0, 2.0, 4001)):
    return zgrid, Planck18.comoving_distance(zgrid).value * H


def n_of_R(prefix, amap, dR=2.0, Rmax=3200.0):
    zg, Rg = radial_table()
    edges = onp.arange(0.0, Rmax + dR, dR)
    counts = onp.zeros(len(edges) - 1)
    for cap in ("NGC", "SGC"):
        d = fitsio.read(f"{LSS}/{prefix}_{cap}_clustering.dat.fits", columns=["Z", "WEIGHT"])
        R = onp.interp(d["Z"], zg, Rg)
        counts += onp.histogram(R, edges, weights=d["WEIGHT"])[0]
    good = amap > 0
    c_ref = onp.percentile(amap[good], 99.0)
    area = onp.sum(onp.minimum(amap / c_ref, 1.0)) * hp.nside2pixarea(NSIDE)          # sr, completeness-weighted
    Rc = 0.5 * (edges[1:] + edges[:-1])
    n = counts / (area * Rc ** 2 * dR)
    n = gaussian_filter1d(n, 20.0 / dR)
    return Rc, n, c_ref, area


def main(nch, nz, C, out, obsz=0.5):
    shape = (nch * C, nch * C, nz * C)
    obs = onp.array([0.5 * shape[0] * DX, 0.5 * shape[1] * DX, obsz * shape[2] * DX])
    ax = [(onp.arange(n) + 0.5) * DX - o for n, o in zip(shape, obs)]
    nbar = onp.zeros(shape, onp.float32)
    for prefix, short in TRACERS.items():
        amap = onp.load(f"{ATLAS}/{short}_Angular_Map.npy")
        Rc, n, c_ref, area = n_of_R(prefix, amap)
        comp = onp.minimum(amap / c_ref, 1.0).astype(onp.float32)
        print(f"{prefix}: effective area {area * (180 / onp.pi) ** 2:.0f} deg^2; n(R) peak {n.max():.2e} (h/Mpc)^3 "
              f"at R = {Rc[onp.argmax(n)]:.0f} Mpc/h", flush=True)
        for k in range(shape[2]):                       # plane by plane (memory)
            X, Y = onp.meshgrid(ax[0], ax[1], indexing="ij")
            Z = onp.full_like(X, ax[2][k])
            R = onp.sqrt(X ** 2 + Y ** 2 + Z ** 2)
            theta = onp.arccos(onp.clip(Z / onp.maximum(R, 1e-9), -1, 1))        # colatitude = 90 - Dec
            phi = onp.mod(onp.arctan2(Y, X), 2 * onp.pi)                           # RA
            pix = hp.ang2pix(NSIDE, theta, phi)                                     # RING
            nbar[:, :, k] += (onp.interp(R, Rc, n, right=0.0) * comp[pix]).astype(onp.float32)
    onp.save(out, nbar)
    m = nbar > 0
    print(f"saved {out}: shape {shape}, footprint fraction {m.mean():.3f}, n_bar in footprint: median "
          f"{onp.median(nbar[m]):.2e}, 90% {onp.percentile(nbar[m], 90):.2e} (h/Mpc)^3", flush=True)
    return nbar


if __name__ == "__main__":
    main(int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), sys.argv[4])
