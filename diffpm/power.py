"""Linear power spectrum tables for DiffPM's initial conditions (numpy only; CAMB only inside `camb_table`).

The model never calls a Boltzmann code at run time: a spectrum is a TABLE FILE written once per cosmology and read at build.
CAMB is not installed in the model's environment on Perlmutter (it is in the JaxCosmo environment); write tables with

    /pscratch/sd/c/cjacobus/conda-envs/JaxCosmo/bin/python -m diffpm.power write <out.npz> --preset quijote

Format and conventions (documentation/DIFFPM_DESIGN.md sec 4):
  file   .npz with arrays  k [h/Mpc] (ascending, log-spaced),  P [(Mpc/h)^3]  and a JSON string `meta`
  meta   format "diffpm-pk-1"; params (CosmoParams.to_dict()); source ("camb <version>" | "user" | ...); species ("cb" | "tot");
         z_table (the redshift the Boltzmann code evaluated: 0); growth ("unit": P is the a = 1 linear spectrum, the model scales it
         by its own D1(a)^2 -- scale-INDEPENDENT back-scaling, exact for LCDM / w0-wa without massive neutrinos);
         normalisation ("A_s" | "sigma8"), sigma8_table (sigma_8 of THIS table, top-hat 8 Mpc/h), k range, n.
  species "cb" (default): cold dark matter + baryons, the field an N-body of cb particles evolves. Without massive neutrinos cb = tot.
  normalisation: CosmoParams.A_s -> CAMB's own amplitude; CosmoParams.sigma8 -> the table is rescaled so that sigma_8 of the TABLE's
         species equals it (recorded in meta as sigma8_table; with neutrinos the cb / tot distinction matters: memory hyppm-cosmo3 9.74).
Outside the tabulated k range the spectrum is extrapolated as a power law in log-log from the end slopes (flagged by `in_range`).
"""
from __future__ import annotations

import json
import sys

import numpy as np

FORMAT = "diffpm-pk-1"
_trapz = getattr(np, "trapezoid", None) or np.trapz


class PowerSpectrum:
    """callable P(k) [(Mpc/h)^3] at a = 1 from a table (log-log interpolation, power-law extrapolation)."""

    def __init__(self, k, P, meta=None):
        self.k, self.P, self.meta = np.asarray(k, float), np.asarray(P, float), dict(meta or {})
        assert self.k.ndim == 1 and self.k.shape == self.P.shape and np.all(np.diff(self.k) > 0) and np.all(self.P > 0)
        self._lk, self._lp = np.log(self.k), np.log(self.P)
        self._s0 = (self._lp[1] - self._lp[0]) / (self._lk[1] - self._lk[0])
        self._s1 = (self._lp[-1] - self._lp[-2]) / (self._lk[-1] - self._lk[-2])

    def __call__(self, k):
        lk = np.log(np.maximum(np.asarray(k, float), 1e-300))
        lp = np.interp(lk, self._lk, self._lp)
        lp = np.where(lk < self._lk[0], self._lp[0] + self._s0 * (lk - self._lk[0]), lp)
        lp = np.where(lk > self._lk[-1], self._lp[-1] + self._s1 * (lk - self._lk[-1]), lp)
        return np.exp(lp)

    def in_range(self, k):
        k = np.asarray(k, float)
        return (k >= self.k[0]) & (k <= self.k[-1])

    def sigma_R(self, R=8.0, n=4096):
        """top-hat sigma_R of the table (a = 1), integrated over the table's own k range."""
        lk = np.linspace(self._lk[0], self._lk[-1], n)
        k = np.exp(lk)
        x = k * R
        W = 3.0 * (np.sin(x) - x * np.cos(x)) / x ** 3
        return float(np.sqrt(_trapz(k ** 3 * self(k) * W ** 2 / (2.0 * np.pi ** 2), lk)))

    def save(self, path):
        np.savez(path, k=self.k, P=self.P, meta=json.dumps(self.meta, sort_keys=True))

    @classmethod
    def load(cls, path):
        d = np.load(path, allow_pickle=False)
        meta = json.loads(str(d["meta"]))
        assert meta.get("format") == FORMAT, f"{path}: not a {FORMAT} table"
        return cls(d["k"], d["P"], meta)

    @classmethod
    def from_arrays(cls, k, P, params=None, source="user", species="cb"):
        ps = cls(k, P)
        ps.meta = dict(format=FORMAT, params=(params.to_dict() if params is not None else None), source=source, species=species,
                       z_table=0.0, growth="unit", normalisation="as given", sigma8_table=ps.sigma_R(8.0), k_min=float(ps.k[0]),
                       k_max=float(ps.k[-1]), n=int(ps.k.size))
        return ps


def camb_table(params, species="cb", k_min=1e-5, k_max=50.0, n=2048, accuracy=1.0):
    """the a = 1 linear spectrum of `params` from CAMB (needs the camb package). LCDM and w0-wa (CAMB's PPF dark energy for wa != 0);
    other registered dark-energy / growth models have no CAMB counterpart here: supply a table with PowerSpectrum.from_arrays."""
    import camb
    p = params
    assert p.de_name in ("lcdm", "cpl") and p.growth_model == "gr", "camb_table covers LCDM / w0-wa in GR; supply a user table otherwise"
    cp = camb.CAMBparams()
    h = p.h
    cp.set_cosmology(H0=100.0 * h, ombh2=p.Omega_b * h * h, omch2=p.Omega_c * h * h, omk=p.Omega_k, mnu=0.0, num_massive_neutrinos=0,
                     nnu=3.046, tau=0.0544)
    if p.de_name == "cpl":
        cp.set_dark_energy(w=p.w0, wa=p.wa, dark_energy_model="ppf")
    cp.InitPower.set_params(As=(p.A_s if p.A_s is not None else 2.1e-9), ns=p.n_s)
    cp.set_matter_power(redshifts=[0.0], kmax=k_max * 1.2)
    cp.set_accuracy(AccuracyBoost=accuracy, lAccuracyBoost=accuracy)
    cp.NonLinear = camb.model.NonLinear_none
    res = camb.get_results(cp)
    var = "delta_nonu" if species == "cb" else "delta_tot"
    kh, _, pk = res.get_matter_power_spectrum(minkh=k_min, maxkh=k_max, npoints=n, var1=var, var2=var)
    ps = PowerSpectrum(kh, pk[0])
    norm = "A_s"
    if p.sigma8 is not None:
        s8 = ps.sigma_R(8.0)
        ps = PowerSpectrum(kh, pk[0] * (p.sigma8 / s8) ** 2)
        norm = "sigma8"
    ps.meta = dict(format=FORMAT, params=p.to_dict(), source=f"camb {camb.__version__}", species=species, z_table=0.0, growth="unit",
                   normalisation=norm, sigma8_table=ps.sigma_R(8.0), k_min=float(kh[0]), k_max=float(kh[-1]), n=int(kh.size),
                   note="radiation is in CAMB's transfer function but not in the model's growth (Omega_r = 0): the table is the z = 0 "
                        "spectrum, scaled by the model's own D1(a)")
    return ps


if __name__ == "__main__":
    import argparse
    from diffpm.cosmology import CosmoParams, QUIJOTE_FIDUCIAL
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["write", "show"])
    ap.add_argument("path")
    ap.add_argument("--preset", default=None, choices=["quijote"])
    ap.add_argument("--params", default=None, help="JSON of CosmoParams fields")
    ap.add_argument("--species", default="cb")
    a = ap.parse_args()
    if a.cmd == "show":
        ps = PowerSpectrum.load(a.path)
        print(json.dumps(ps.meta, indent=1))
        sys.exit(0)
    prm = QUIJOTE_FIDUCIAL if a.preset == "quijote" else CosmoParams.from_dict(json.loads(a.params))
    ps = camb_table(prm, species=a.species)
    ps.save(a.path)
    print(json.dumps(ps.meta, indent=1))
