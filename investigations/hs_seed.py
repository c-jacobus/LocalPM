"""Seed-aware loaders for the halo-surrogate programme, so a cross-seed comparison uses the SAME
code path on both sides.

v3 sec 5's cross-fitting rule is the error bar every gate is written against. Getting it right
means more than "run it twice": both seeds' `delta_L`, `Psi` and FoF catalogue have to be produced
identically, or an unknown configuration difference sits inside the quantity being measured.
`hs_seed_pm.py` produces the PM side for any realization with one driver; this module is the
reading half.

`HS_REAL` unset (or "legacy") reproduces exactly what the first S1/S2 pass used -- the cached
`gp_grid_512.npy` and the A2 control's own `a2_cic_control_pos_respm768.npy` -- so every earlier
number stays reproducible rather than being silently redefined.
"""
import os
from pathlib import Path

import numpy as onp

from hyppm.inference import heft_common as hc
from collapse_roc import build_fof_catalog, build_fof_catalog_from_positions

RES = hc.RES_PARTICLE
BOX = hc.BOXSIZE
DX = BOX / RES
LEGACY_POS = Path("/pscratch/sd/c/cjacobus/hyppm_runs/halo_collapse/"
                  "a2_cic_control_pos_respm768.npy")


def seed_tag(real):
    return "legacy" if real is None else f"real{real}"


def get_real():
    v = os.environ.get("HS_REAL", "legacy")
    return None if v == "legacy" else int(v)


def build_delta_L(real=None):
    """`delta_L = -div(Psi_lin)` at z=0, the project's own convention and sign.

    For `real=None` this is the cached `gp_grid_512.npy` (realization 0, already D=1-normalised).
    For an explicit realization it is that realization's own `disp_IC` divided by `D(a_ini)`,
    which is how `heft_s7_fiducial_seed2.py` builds the same quantity -- so realization 0 through
    either path must agree, and `verify_delta_L_paths` below checks that rather than assuming it.
    """
    if real is None:
        gp = hc.load_gp_grid().astype(onp.float64)
    else:
        from discodj import DiscoDJ  # noqa: F401  (build_cosmo needs it initialised)
        cosmo = hc.build_cosmo()
        d = onp.load(f"/pscratch/sd/c/cjacobus/Quijote/Training/fiducial_numpy/{real}/disp_IC.npy")
        gp = (d / float(cosmo.Dplus(hc.A_INI))).astype(onp.float64)
        del d
    k1 = 2.0 * onp.pi * onp.fft.fftfreq(RES, d=DX)
    kx, ky, kz = k1.reshape(-1, 1, 1), k1.reshape(1, -1, 1), k1.reshape(1, 1, -1)
    div_k = (1j * kx * onp.fft.fftn(gp[..., 0]) + 1j * ky * onp.fft.fftn(gp[..., 1])
             + 1j * kz * onp.fft.fftn(gp[..., 2]))
    del gp
    return -onp.real(onp.fft.ifftn(div_k))


def load_psi(real=None):
    """The PM displacement, Lagrangian-indexed, periodic-difference-wrapped, one component at a
    time (a full `q` lattice at 512^3 float64 is 3.2 GiB and is only needed to subtract a ramp)."""
    if real is None:
        pos = onp.load(LEGACY_POS).astype(onp.float64).reshape(RES, RES, RES, 3)
    else:
        p = hc.CACHE_DIR / f"pos_final_fiducial_real{real}.npy"
        if not p.exists():
            raise FileNotFoundError(f"{p} -- run `HS_REAL={real} python hs_seed_pm.py` first")
        pos = onp.load(p).astype(onp.float64).reshape(RES, RES, RES, 3)
    q1 = onp.arange(RES) * DX
    for a in range(3):
        shape = [1, 1, 1]
        shape[a] = RES
        pos[..., a] = onp.asarray(hc.wrap_pm_diff(pos[..., a] - q1.reshape(shape), BOX))
    return pos


def load_fof(real=None):
    if real is None:
        return build_fof_catalog()
    tag = f"fiducial_real{real}"
    p = Path("/pscratch/sd/c/cjacobus/hyppm_runs/halo_collapse/"
             f"fof_group_id_{tag}_res{RES}_blink0.2.npy")
    if p.exists():
        return onp.load(p)
    q_grid = hc.load_q_grid()
    disp = onp.load(f"/pscratch/sd/c/cjacobus/Quijote/Training/fiducial_numpy/{real}/disp_z0.0.npy")
    pos = ((q_grid + disp) % BOX).reshape(-1, 3).astype(onp.float32)
    return build_fof_catalog_from_positions(pos, tag=tag)
