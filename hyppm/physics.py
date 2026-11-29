"""Which physics inputs the model uses (2026-11-16, user: "perform the CAMB kernel refits and cosmology and bullfrog engine upgrades
simultaneously"). ONE switch, because the three belong together and a run must not mix them:

    HYPPM_PHYSICS = diffpm   (DEFAULT for a new run)   the DiffPM cosmology object (diffpm/cosmology.py: growth tables to 1e-11) and
                                                        its own BullFrog coefficients (diffpm/bullfrog.py); the CAMB linear spectrum
                                                        (diffpm/data/pk_quijote_fiducial_camb_cb.npz, format diffpm-pk-1); FFT-free IC
                                                        kernels REFITTED to that spectrum at the run's grid spacing
                                                        (hyppm/ic/fits_build.py: broadband fine level + coarse level with the BAO).
                    legacy                              the DISCO-DJ cosmology object and its BullFrog weights; the Eisenstein-Hu table
                                                        (hyppm/ic/pk_quijote_eh_a1.npy); the IC kernels of ic_fits.pkl (dx = 1.953125).

Not a roundoff-level change (the spectra differ by up to 3.3% at the BAO scale), so lightcone runs PIN it (pm_order.json `physics`,
lightcone_hmc_mosaic.pin_run): a run made before 2026-11-16 keeps `legacy`. Read MODE at call time (pin_run sets it), never at import.
"""
from hyppm.settings import ENV  # the engine's settings layer (explicit Config settings -> environment -> default)
import os

MODE = ENV.get("HYPPM_PHYSICS", "diffpm")
assert MODE in ("diffpm", "legacy"), MODE
SPECTRUM_TAG = "camb_quijote_fiducial"
# HYPPM_IC_LEVELS (DEFAULT "auto" since 2026-11-16, user: "document these fixes and set as defaults"):
#   3  the three-level IC (hyppm/ic/baolevel.py): fine Gaussians + coarse level fitted to the BROADBAND spectrum, and the BAO level --
#      the oscillation's compact radial kernels on a 7.8125 Mpc/h lattice, fitted with the restriction's passband divided out
#      (fit cache tag ..._pb_bao3). Built for 512, 256 and (2026-11-17) 128 per Gpc/h.
#   2  the two-level IC (broadband fine level, the oscillation in the coarse level only): faithful at 512 per Gpc/h, loses the
#      oscillation above the coarse Nyquist at coarser spacings (half of it at k = 0.2-0.3, ~94% above 0.3 at 256 per Gpc/h).
#   auto = 3 where it is built (dx = 1000 / 512, 1000 / 256, 1000 / 128), 2 elsewhere. Pinned per run with the physics (pm_order.json `ic_levels`).
IC_LEVELS = ENV.get("HYPPM_IC_LEVELS", "auto")
IC_LEVELS = IC_LEVELS if IC_LEVELS == "auto" else int(IC_LEVELS)
assert IC_LEVELS in ("auto", 2, 3), IC_LEVELS
_DX3 = (1000.0 / 512, 1000.0 / 256, 1000.0 / 128)       # 128 per Gpc/h since 2026-11-17 (the BAO kernels on the fine grid itself)


def ic_levels(dx):
    """the number of IC levels at grid spacing dx (resolves "auto"; an explicit 3 at an unsupported spacing is refused by the build)."""
    if IC_LEVELS == "auto":
        return 3 if any(abs(dx - v) < 1e-9 for v in _DX3) else 2
    return IC_LEVELS


# ---- the cosmology and its spectrum table (2026-11-17: the Config's cosmology reaches the engine; DIFFPM_DESIGN.md section 9).
#   HYPPM_PK_TABLE      path of a diffpm-pk-1 table (diffpm.power). Unset: the packaged Quijote fiducial table.
#   HYPPM_COSMO_PARAMS  JSON of diffpm.CosmoParams.to_dict(): the background / growth cosmology. Unset: the Quijote fiducial.
# diffpm physics only (legacy keeps its DISCO-DJ object and Eisenstein-Hu table). The two must describe the SAME cosmology: the
# table carries its own parameters in its metadata and a mismatch with HYPPM_COSMO_PARAMS is refused (check_cosmo_table). The IC
# kernel fits are cached per (dx, spectrum): a custom table gets its own tag from its file name and a hash of its values.
_DEFAULT_TABLE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "diffpm", "data", "pk_quijote_fiducial_camb_cb.npz")
_TAGS = {}


def table_path():
    return ENV.get("HYPPM_PK_TABLE") or _DEFAULT_TABLE


def custom_cosmology():
    return bool(ENV.get("HYPPM_PK_TABLE") or ENV.get("HYPPM_COSMO_PARAMS"))


def base_tag():
    """the spectrum's name in the kernel-fit cache: SPECTRUM_TAG for the packaged table, tbl_<file stem>_<hash of (k, P)> otherwise."""
    path = table_path()
    if os.path.abspath(path) == os.path.abspath(_DEFAULT_TABLE):
        return SPECTRUM_TAG
    if path not in _TAGS:
        import hashlib
        import numpy as _np
        z = _np.load(path)
        hsh = hashlib.sha1(_np.ascontiguousarray(z["k"], _np.float64).tobytes() + _np.ascontiguousarray(z["P"], _np.float64).tobytes()).hexdigest()[:8]
        stem = "".join(c if c.isalnum() else "_" for c in os.path.splitext(os.path.basename(path))[0])
        _TAGS[path] = f"tbl_{stem}_{hsh}"
    return _TAGS[path]


def cosmo_params_dict():
    """the CosmoParams dict of this process (None: the Quijote fiducial constants of heft_common)."""
    import json
    v = ENV.get("HYPPM_COSMO_PARAMS")
    return json.loads(v) if v else None


def check_cosmo_table():
    """the table's own parameters against HYPPM_COSMO_PARAMS (h, Omega_m, Omega_b, n_s, w0, wa to 1e-6): a table of another cosmology
    under this background would be a silently inconsistent model."""
    import json
    import numpy as _np
    d = cosmo_params_dict()
    path = table_path()
    meta = json.loads(str(_np.load(path)["meta"]))
    tp = meta.get("params", {})
    if d is None:
        return meta
    for k_ in ("h", "Omega_m", "Omega_b", "n_s", "w0", "wa"):
        if k_ in tp and k_ in d and abs(float(tp[k_]) - float(d[k_])) > 1e-6:
            raise SystemExit(f"spectrum table {path} was made for {k_} = {tp[k_]} but the cosmology says {d[k_]}: write a table for this cosmology (diffpm.power)")
    return meta


def apply_cosmo(kw):
    """heft_common's cosmology dict (Omega_c, Omega_b, h, n_s, sigma8 [, w0, wa]) updated IN PLACE from HYPPM_COSMO_PARAMS; sigma8 is
    the TABLE's when the parameters give A_s. No-op without HYPPM_COSMO_PARAMS or under legacy physics."""
    d = cosmo_params_dict()
    if d is None or not diffpm_on():
        return False
    meta = check_cosmo_table()
    s8 = d.get("sigma8") if d.get("sigma8") is not None else meta.get("sigma8_table")
    kw.update(Omega_c=float(d["Omega_m"]) - float(d["Omega_b"]), Omega_b=float(d["Omega_b"]), h=float(d["h"]), n_s=float(d["n_s"]), sigma8=float(s8),
              w0=float(d.get("w0", -1.0)), wa=float(d.get("wa", 0.0)))
    print(f"[physics] cosmology from the configuration: h {kw['h']:g} Omega_m {kw['Omega_c'] + kw['Omega_b']:g} Omega_b {kw['Omega_b']:g} n_s {kw['n_s']:g} "
          f"sigma8 {kw['sigma8']:g} w0 {kw['w0']:g} wa {kw['wa']:g}; spectrum table {os.path.basename(table_path())} (fit tag {base_tag()})", flush=True)
    return True


def ic_ir():
    """HYPPM_IC_IR=1 (OPT-IN, 2026-11-20; DIFFPM_DESIGN.md sec 14 step 1): the IR level of hyppm/ic/irlevel.py -- the coarse level
    refitted to the band T (1 - S) - R (short-range poles) and T S by one FFT at 16 dx. Fit cache tag "..._ir"."""
    return int(ENV.get("HYPPM_IC_IR", "0"))            # 0 off | 1 Gaussian split | 2 the order-2 split (band leak ~ (k / k_s)^4)


def spectrum_tag(dx=None):
    """the IC kernel-fit cache tag at spacing dx (None: as if three-level where "auto"). Three levels: "_pb_bao3" = the BAO kernels
    fitted with the restriction's passband divided out (the level then reproduces 99% of the oscillation at k = 0.3-0.4 instead of 93%);
    HYPPM_IC_BAO_TAG=_bao3 = without that."""
    lev = ic_levels(dx) if dx is not None else (3 if IC_LEVELS == "auto" else IC_LEVELS)
    return base_tag() + (ENV.get("HYPPM_IC_BAO_TAG", "_pb_bao3") if lev == 3 else "") + {0: "", 1: "_ir", 2: "_ir2"}[ic_ir()] + (
        "" if (not ic_ir() or float(ENV.get("HYPPM_IC_IR_KS", "0.03")) == 0.03) else "_ks%04d" % round(float(ENV["HYPPM_IC_IR_KS"]) * 1e4)) + (
        # HYPPM_IC_IR_LEV (2026-11-22): coif3 levels from the F = 4 coarse grid to the IR lattice (default 2: 16 dx). 1 = 8 dx: with
        # k_s doubled the band level's range halves (a nested box's apron), at an 8x larger IR FFT
        "" if (not ic_ir() or ENV.get("HYPPM_IC_IR_LEV", "2") == "2") else "_l" + ENV["HYPPM_IC_IR_LEV"])


def diffpm_on():
    return MODE == "diffpm"


def repo_root():
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def import_diffpm():
    """diffpm/ sits next to hyppm/ and is not installed (hyppm is an editable install): put the repository root on the path."""
    import sys
    r = repo_root()
    if r not in sys.path:
        sys.path.insert(0, r)
    import diffpm
    return diffpm
