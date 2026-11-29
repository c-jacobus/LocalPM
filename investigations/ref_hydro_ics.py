"""IC converters and output readers for the external hydro reference codes (RAMSES, Gadget-4).

Purpose: run a non-radiative DM + gas simulation from IDENTICAL initial conditions in
(A) RAMSES on a uniform grid (levelmin = levelmax) and (B) Gadget-4 SPH, as field-level
references for the differentiable gas solver (hyppm/fluid/).  Builds / run scripts live in
/pscratch/sd/c/cjacobus/ext_codes/{ramses,gadget4,refruns}.

Input .npz (all quantities comoving, h-units for lengths):
    boxsize [Mpc/h], a_ini, res,
    dm_pos (N,3) [Mpc/h] in [0, boxsize), dm_vel (N,3) peculiar velocity [km/s],
    gas_pos (N,3), gas_vel (N,3) [km/s]                       (SPH particles, Gadget-4)
    gas_rho_cells (res,res,res)  gas density / mean baryon density (cell (i,j,k) centred
                                 at ((i+.5)dx, (j+.5)dx, (k+.5)dx), index order [x, y, z])
    gas_vel_cells (3,res,res,res) [km/s], gas_T_cells (res,res,res) [K]  (RAMSES)
    Omega_m, Omega_b, h, mu (= 0.59)
    optional: Omega_L (default 1 - Omega_m), gas_T (N,) per-particle temperature [K]
              (if absent, the Gadget writer CIC-interpolates gas_T_cells to gas_pos).

ONE temperature <-> internal-energy convention is used for both codes so that the specific
internal energy is bit-for-bit the same physical number:
    u = kB T / ((gamma - 1) mu m_p),   m_p = proton mass (Gadget-4's PROTONMASS),
gamma = 5/3.  RAMSES's internal "T2" is (P/rho) * mH / kB with mH = 1 amu (amr/constants.f90:21),
so the RAMSES writer stores T2 = (T / mu) * (amu / m_p); the reader inverts the same relation.

Conventions verified in the sources (paths relative to the clones under ext_codes):

Gadget-4 (gadget4/src, commit c64a4a2):
  * IC velocities are u = v_pec / sqrt(a):  src/main/init.cc:326-333 multiplies the read value by
    a^{3/2} to get the internal p = a^2 dx/dt; v_pec = a dx/dt = sqrt(a) u.  Output (io_func_vel,
    src/io/snap_io.h:215-236) multiplies p by a^{-3/2}, i.e. snapshots also store u = v_pec/sqrt(a)
    (documentation/06_snapshotformat.md:306-311).
  * InternalEnergy in ICs = specific thermal energy per unit mass in (UnitVelocity)^2, read into
    Entropy and converted u -> A with the SPH density (src/main/init.cc:420-424).
  * HDF5 header attributes read: NumPart_ThisFile, NumPart_Total, MassTable, Time, Redshift,
    BoxSize, NumFilesPerSnapshot (src/io/snap_io.cc:950-972); NumPart_ThisFile length must equal
    NTYPES of the build (snap_io.cc:946).
  * Units: UnitLength_in_cm = 3.085678e24 (Mpc/h), UnitMass_in_g = 1.989e43 (1e10 Msun/h),
    UnitVelocity_in_cm_per_s = 1e5; Hubble = 100 in these units (begrun.cc:382-398 checks it).

RAMSES (ramses/src, commit 386c774):
  * Grafic header (amr/init_time.f90:466-468): one Fortran record
    n1,n2,n3 (int32), dx, xoff1, xoff2, xoff3, astart, omega_m, omega_l, h0 (float32);
    dx and offsets in Mpc (NOT Mpc/h: boxlen_ini = nx 2^levelmin dxini h0/100, init_time.f90:521),
    h0 in km/s/Mpc.  Data: one record per z-plane i3, plane stored with i1 (x) fastest
    (hydro/init_flow_fine.f90:283-285).  Cell (i1,i2,i3) has centre ((i1-.5)dx, ...) for xoff = 0
    (init_flow_fine.f90:371-384) -- i.e. our cell (i,j,k).
  * Baryons: ic_deltab = rho_b/<rho_b> - 1 -> code density (1 + delta) Omega_b/Omega_m;
    ic_velb{x,y,z} = proper peculiar velocity [km/s] -> code velocity v a / (h0 L_Mpc)
    (init_flow_fine.f90:331-336 with vfact(1) redefined at init_time.f90:622-623);
    ic_tempb: T2 = (1 + ic_tempb) T2_start with T2_start = 1.356e-2 / a^2 when cooling is off
    (init_flow_fine.f90:330,337), then P = rho T2 / scale_T2 (init_flow_fine.f90:388-391).
  * DM particles: filetype='grafic' builds particles on the lattice from ic_velc / ic_posc fields
    (pm/init_part.f90:307-1120); filetype='ascii' instead reads an arbitrary particle list
    `ic_part` (pm/init_part.f90:1122-1215: "x y z vx vy vz m" in CODE units, x relative to the box
    centre, x_code = x + boxlen/2) while init_cosmo reads the cosmology from the grafic header of
    ic_velcx (init_time.f90:433-468, case 'grafic','ascii') and the hydro init reads the grafic
    baryon files regardless of filetype (init_flow_fine.f90:137-147).  So RAMSES CAN take the DM
    from our particle positions/velocities exactly while the gas comes from grafic cell fields:
    use filetype='ascii'.  Code units (amr/units.f90): x_code = x / L, v_code = v_pec a /(100 L),
    m_code = M / (Omega_m rho_crit L^3) (L in Mpc/h).
  * The baryon density is floored at 0.1 Omega_b/Omega_m at read (init_flow_fine.f90:383-384):
    the writer warns if any cell is below 0.1 of the mean.  Grafic fields are float32 (gas IC
    round trip 1e-8 .. 8e-7 relative); ic_part is written with 16 digits (DM round trip 4e-8 of L).
  * RAMSES writes outputs BEFORE the synchronising half kick, so stored DM velocities lag by
    0.5 dt f; read_ramses_output returns both (see its doc).  Gas velocities are synchronised.

Measured on the 32^3 smoke test (refruns/test32): IC round trip through both codes' own first
outputs, mass conservation exact in both codes (RAMSES gas mass = IC float64 value to 1.5e-8, the
float32 rounding of ic_deltab; RAMSES mcons ~1e-15), low-k linear growth of the DM
displacement and velocity to <= 0.5% / 1.5% (RAMSES after the velocity sync) and 0.3% / 0.2%
(Gadget) at a = 0.2.
"""
from __future__ import annotations

import glob
import json
import os
import re

import numpy as onp

# physical constants (cgs)
KB = 1.38065e-16              # = Gadget-4 BOLTZMANN (src/data/constants.h:120)
M_P = 1.67262178e-24          # = Gadget-4 PROTONMASS (constants.h:124): the T<->u reference mass
AMU_RAMSES = 1.6605390e-24    # RAMSES mH (amr/constants.f90:21)
GAMMA = 5.0 / 3.0

_G4_UNITS = dict(UnitLength_in_cm=3.085678e24, UnitMass_in_g=1.989e43,
                 UnitVelocity_in_cm_per_s=1e5)


def _rho_crit_internal():
    """rho_crit0 in Gadget internal units from the unit system (G in cgs as Gadget-4's GRAVITY)."""
    G = 6.6738e-8                   # Gadget-4 GRAVITY (constants.h:118)
    H0 = 1e7 / 3.085678e24          # 100 km/s/Mpc in 1/s, with L in Mpc/h -> h-free
    rho = 3 * H0 ** 2 / (8 * onp.pi * G)     # h^2 g/cm^3
    return rho * _G4_UNITS["UnitLength_in_cm"] ** 3 / _G4_UNITS["UnitMass_in_g"]


def u_from_T(T, mu):
    """Specific internal energy [(km/s)^2] from temperature [K] (common convention)."""
    return KB * onp.asarray(T, dtype=onp.float64) / ((GAMMA - 1.0) * mu * M_P) / 1e10


def T_from_u(u, mu):
    return onp.asarray(u, dtype=onp.float64) * 1e10 * (GAMMA - 1.0) * mu * M_P / KB


def _load(npz_path):
    d = dict(onp.load(npz_path))
    for k in ("boxsize", "a_ini", "res", "Omega_m", "Omega_b", "h", "mu"):
        if k not in d:
            raise KeyError(f"{npz_path}: missing {k}")
        d[k] = d[k].item() if hasattr(d[k], "item") else d[k]
    d["res"] = int(d["res"])
    d["Omega_L"] = float(d["Omega_L"]) if "Omega_L" in d else 1.0 - float(d["Omega_m"])
    return d


def _cic_interp_periodic(field, pos, boxsize):
    """CIC interpolation of a cell-centred periodic field [x,y,z] to positions."""
    n = field.shape[0]
    g = onp.asarray(pos, dtype=onp.float64) / (boxsize / n) - 0.5
    i0 = onp.floor(g).astype(onp.int64)
    f = g - i0
    out = onp.zeros(len(g))
    for dx in (0, 1):
        wx = f[:, 0] if dx else 1 - f[:, 0]
        for dy in (0, 1):
            wy = f[:, 1] if dy else 1 - f[:, 1]
            for dz in (0, 1):
                wz = f[:, 2] if dz else 1 - f[:, 2]
                out += wx * wy * wz * field[(i0[:, 0] + dx) % n, (i0[:, 1] + dy) % n,
                                            (i0[:, 2] + dz) % n]
    return out


# --------------------------------------------------------------------------- Gadget-4
def write_gadget4_ics(npz_path, out_path, ntypes=2):
    """Write a Gadget-4 HDF5 IC file (ICFormat = 3).  PartType0 = gas, PartType1 = DM.

    Units Mpc/h, km/s, 1e10 Msun/h.  Velocities written as u = v_pec / sqrt(a_ini).
    `ntypes` must equal the build's NTYPES (2 for the reference Config.sh).
    """
    import h5py
    d = _load(npz_path)
    L, a, mu = float(d["boxsize"]), float(d["a_ini"]), float(d["mu"])
    Om, Ob = float(d["Omega_m"]), float(d["Omega_b"])
    ngas, ndm = len(d["gas_pos"]), len(d["dm_pos"])
    rhoc = _rho_crit_internal()
    m_gas = Ob * rhoc * L ** 3 / ngas
    m_dm = (Om - Ob) * rhoc * L ** 3 / ndm
    if "gas_T" in d:
        Tg = onp.asarray(d["gas_T"], dtype=onp.float64)
        tsrc = "per-particle gas_T"
    else:
        Tg = _cic_interp_periodic(onp.asarray(d["gas_T_cells"], onp.float64), d["gas_pos"], L)
        tsrc = "CIC-interpolated gas_T_cells"
    ugas = u_from_T(Tg, mu)
    s = 1.0 / onp.sqrt(a)
    npart = onp.zeros(ntypes, dtype=onp.uint64)
    npart[0], npart[1] = ngas, ndm
    mtab = onp.zeros(ntypes)
    mtab[0], mtab[1] = m_gas, m_dm
    with h5py.File(out_path, "w") as f:
        h = f.create_group("Header")
        h.attrs["NumPart_ThisFile"] = npart
        h.attrs["NumPart_Total"] = npart
        h.attrs["NumPart_Total_HighWord"] = onp.zeros(ntypes, dtype=onp.uint32)
        h.attrs["MassTable"] = mtab
        h.attrs["Time"] = a
        h.attrs["Redshift"] = 1.0 / a - 1.0
        h.attrs["BoxSize"] = L
        h.attrs["NumFilesPerSnapshot"] = onp.int32(1)
        h.attrs["Omega0"] = Om
        h.attrs["OmegaLambda"] = float(d["Omega_L"])
        h.attrs["OmegaBaryon"] = Ob
        h.attrs["HubbleParam"] = float(d["h"])
        g = f.create_group("PartType0")
        g["Coordinates"] = onp.mod(onp.asarray(d["gas_pos"], onp.float64), L)
        g["Velocities"] = onp.asarray(d["gas_vel"], onp.float64) * s
        g["ParticleIDs"] = onp.arange(1, ngas + 1, dtype=onp.uint32)
        g["InternalEnergy"] = ugas
        g = f.create_group("PartType1")
        g["Coordinates"] = onp.mod(onp.asarray(d["dm_pos"], onp.float64), L)
        g["Velocities"] = onp.asarray(d["dm_vel"], onp.float64) * s
        g["ParticleIDs"] = onp.arange(ngas + 1, ngas + ndm + 1, dtype=onp.uint32)
    info = dict(out=out_path, m_gas=m_gas, m_dm=m_dm, ngas=ngas, ndm=ndm, a=a,
                u_gas_mean=float(ugas.mean()), T_source=tsrc)
    return info


def read_gadget4_snapshot(path):
    """Read a Gadget-4 HDF5 snapshot (single file or the .0.hdf5 of a multi-file set).

    Returns comoving positions [Mpc/h], PECULIAR velocities [km/s] (= u sqrt(a)), the SPH density
    (comoving, 1e10 Msun/h / (Mpc/h)^3) and gas_delta_sph = rho / <rho_b> (units of the mean
    baryon density, <rho_b> = total gas mass / L^3), specific internal energy gas_u [(km/s)^2], gas_T [K] for mu given in the
    file header attribute "mu" if present else 0.59, masses, a.
    """
    import h5py
    files = [path]
    m = re.match(r"(.*)\.0\.hdf5$", path)
    if m:
        files = sorted(glob.glob(m.group(1) + ".*.hdf5"),
                       key=lambda p: int(p.rsplit(".", 2)[-2]))
    out = {k: [] for k in ("gas_pos", "gas_vel", "gas_rho_sph", "gas_u", "gas_mass", "gas_hsml",
                           "gas_id", "dm_pos", "dm_vel", "dm_id")}
    for fn in files:
        with h5py.File(fn, "r") as f:
            hd = dict(f["Header"].attrs)
            par = dict(f["Parameters"].attrs) if "Parameters" in f else {}
            a = float(hd["Time"])
            mtab = hd["MassTable"]
            sq = onp.sqrt(a)
            if "PartType0" in f:
                g = f["PartType0"]
                n = len(g["Coordinates"])
                out["gas_pos"].append(g["Coordinates"][:])
                out["gas_vel"].append(g["Velocities"][:] * sq)
                out["gas_rho_sph"].append(g["Density"][:] if "Density" in g else onp.full(n, onp.nan))
                out["gas_u"].append(g["InternalEnergy"][:])
                out["gas_mass"].append(g["Masses"][:] if "Masses" in g else onp.full(n, mtab[0]))
                if "SmoothingLength" in g:
                    out["gas_hsml"].append(g["SmoothingLength"][:])
                out["gas_id"].append(g["ParticleIDs"][:])
            if "PartType1" in f:
                g = f["PartType1"]
                out["dm_pos"].append(g["Coordinates"][:])
                out["dm_vel"].append(g["Velocities"][:] * sq)
                out["dm_id"].append(g["ParticleIDs"][:])
    res = {k: (onp.concatenate(v) if v else None) for k, v in out.items()}
    res["a"] = a
    res["boxsize"] = float(hd["BoxSize"])
    res["dm_mass"] = float(mtab[1])
    Ob = float(par.get("OmegaBaryon", hd.get("OmegaBaryon", onp.nan)))
    res["Omega_b"] = Ob
    res["Omega_m"] = float(par.get("Omega0", hd.get("Omega0", onp.nan)))
    # mean baryon density from the particles themselves (= Omega_b rho_crit for our ICs)
    res["rho_b_mean"] = float(res["gas_mass"].sum()) / res["boxsize"] ** 3
    res["gas_delta_sph"] = res["gas_rho_sph"] / res["rho_b_mean"]
    mu = float(hd.get("mu", 0.59))
    res["gas_T"] = T_from_u(res["gas_u"], mu)
    res["mu_assumed"] = mu
    return res


# --------------------------------------------------------------------------- RAMSES
def _write_f77_record(fh, arr):
    b = onp.ascontiguousarray(arr).tobytes()
    n = onp.array([len(b)], dtype="<i4").tobytes()
    fh.write(n + b + n)


def _write_grafic(path, field_xyz, header):
    """field_xyz[i, j, k] (x, y, z order) -> grafic file: per i3 (z) a record, i1 (x) fastest."""
    n1, n2, n3, dx, x1, x2, x3, astart, om, ol, h0 = header
    hdr = onp.array([n1, n2, n3], dtype="<i4").tobytes() + onp.array(
        [dx, x1, x2, x3, astart, om, ol, h0], dtype="<f4").tobytes()
    zyx = onp.ascontiguousarray(onp.transpose(field_xyz, (2, 1, 0)).astype("<f4"))
    with open(path, "wb") as fh:
        n = onp.array([len(hdr)], dtype="<i4").tobytes()
        fh.write(n + hdr + n)
        for k in range(n3):
            _write_f77_record(fh, zyx[k])


def read_grafic(path):
    """Inverse of _write_grafic (for checks): returns (header tuple, field[x, y, z])."""
    raw = open(path, "rb").read()
    nh = onp.frombuffer(raw[:4], "<i4")[0]
    h = raw[4:4 + nh]
    n1, n2, n3 = onp.frombuffer(h[:12], "<i4")
    rest = onp.frombuffer(h[12:], "<f4")
    off = 4 + nh + 4
    planes = []
    for _ in range(n3):
        nb = onp.frombuffer(raw[off:off + 4], "<i4")[0]
        planes.append(onp.frombuffer(raw[off + 4:off + 4 + nb], "<f4").reshape(n2, n1))
        off += nb + 8
    return (int(n1), int(n2), int(n3), *map(float, rest)), onp.transpose(onp.array(planes), (2, 1, 0))


def write_ramses_ics(npz_path, out_dir):
    """Write RAMSES ICs for a uniform-grid cosmological hydro run with filetype='ascii'.

    Files: ic_deltab, ic_velb{x,y,z}, ic_tempb (grafic, baryons, read by init_flow_fine),
    ic_velc{x,y,z} (grafic; only the HEADER of ic_velcx is used -- init_cosmo reads the cosmology
    from it; contents = the baryon velocity, never used for particles under 'ascii'),
    ic_part (ASCII DM particles in code units: exact positions / velocities from the npz),
    ramses_ic_meta.json (levelmin, T2_start, unit factors, checks).
    res must be a power of 2: levelmin = levelmax = log2(res) with nx = ny = nz = 1.
    """
    d = _load(npz_path)
    os.makedirs(out_dir, exist_ok=True)
    L, a, h, mu = float(d["boxsize"]), float(d["a_ini"]), float(d["h"]), float(d["mu"])
    Om, Ob, OL = float(d["Omega_m"]), float(d["Omega_b"]), float(d["Omega_L"])
    res = d["res"]
    lev = int(round(onp.log2(res)))
    if 2 ** lev != res:
        raise ValueError("RAMSES uniform grid needs res = 2^levelmin")
    dx_mpc = (L / res) / h                      # grafic dx is in Mpc, not Mpc/h
    hdr = (res, res, res, dx_mpc, 0.0, 0.0, 0.0, a, Om, OL, 100.0 * h)
    rho = onp.asarray(d["gas_rho_cells"], onp.float64)
    vel = onp.asarray(d["gas_vel_cells"], onp.float64)
    T = onp.asarray(d["gas_T_cells"], onp.float64)
    assert rho.shape == (res,) * 3 and vel.shape == (3,) + (res,) * 3 and T.shape == (res,) * 3
    nfloor = int((rho < 0.1).sum())
    _write_grafic(os.path.join(out_dir, "ic_deltab"), rho - 1.0, hdr)
    for c, ax in enumerate("xyz"):
        _write_grafic(os.path.join(out_dir, f"ic_velb{ax}"), vel[c], hdr)
        _write_grafic(os.path.join(out_dir, f"ic_velc{ax}"), vel[c], hdr)
    T2_start = 1.356e-2 / a ** 2                 # init_flow_fine.f90:330 (cooling off)
    T2 = (T / mu) * (AMU_RAMSES / M_P)           # same u as Gadget (see module doc)
    _write_grafic(os.path.join(out_dir, "ic_tempb"), T2 / T2_start - 1.0, hdr)

    # DM particles, code units (amr/units.f90): x/L - 1/2, v a/(100 L), M/(Om rho_c L^3)
    pos = onp.mod(onp.asarray(d["dm_pos"], onp.float64), L) / L - 0.5
    v = onp.asarray(d["dm_vel"], onp.float64) * a / (100.0 * L)
    ndm = len(pos)
    m = (Om - Ob) / Om / ndm
    arr = onp.empty((ndm, 7))
    arr[:, :3], arr[:, 3:6], arr[:, 6] = pos, v, m
    onp.savetxt(os.path.join(out_dir, "ic_part"), arr, fmt="%.15e")
    meta = dict(levelmin=lev, res=res, boxsize=L, a_ini=a, Omega_m=Om, Omega_b=Ob, Omega_L=OL,
                h=h, mu=mu, dx_mpc=dx_mpc, T2_start=T2_start, ndm=ndm, m_dm_code=m,
                v_code_per_kms=a / (100.0 * L), cells_below_rho_floor=nfloor,
                gas_mass_code=float(rho.mean() * Ob / Om), dm_mass_code=float(m * ndm))
    with open(os.path.join(out_dir, "ramses_ic_meta.json"), "w") as fh:
        json.dump(meta, fh, indent=1)
    if nfloor:
        print(f"[write_ramses_ics] WARNING: {nfloor} cells have rho_b < 0.1 <rho_b>; RAMSES "
              "floors them at 0.1 (mass not conserved at read)")
    return meta


def _read_descriptor(path):
    names, types = [], []
    for line in open(path):
        if line.startswith("#") or not line.strip():
            continue
        p = [s.strip() for s in line.split(",")]
        names.append(p[1])
        types.append(p[2] if len(p) > 2 else "d")
    return names, types


def _read_info(path):
    info = {}
    for line in open(path):
        if "=" in line:
            k, v = line.split("=", 1)
            k, v = k.strip(), v.strip()
            try:
                info[k] = float(v) if any(c in v for c in ".Ee") else int(v)
            except ValueError:
                info[k] = v
    return info


def _latest_output(d):
    if os.path.basename(os.path.normpath(d)).startswith("output_"):
        return os.path.normpath(d)
    outs = sorted(glob.glob(os.path.join(d, "output_?????")))
    if not outs:
        raise FileNotFoundError(f"no output_XXXXX in {d}")
    return outs[-1]


def read_ramses_output(d, mu=0.59):
    """Read a uniform-grid RAMSES output (the last output_XXXXX in d, or d itself).

    Returns, on the res^3 grid with index order [x, y, z] (cell (i,j,k) centred at (i+.5)dx):
      rho_code      code density (mean MATTER density = 1; gas mean = Omega_b/Omega_m)
      delta_b1      gas density / mean baryon density (= rho_code Omega_m / Omega_b)
      vel           (3, n, n, n) peculiar velocity [km/s]
      P_cgs         physical thermal pressure [erg/cm^3]
      u             specific internal energy [(km/s)^2] = P/((gamma-1) rho)
      T             temperature [K] from u with mu and m_p (same convention as the writers)
      T2_ramses     RAMSES's own T/mu = (P/rho) mH/kB, mH = amu
    plus dm_pos [Mpc/h], dm_mass_code, a, info, and the DM velocities:
      dm_vel_raw    the velocities AS STORED: RAMSES dumps (amr/amr_step.f90:161) BEFORE the
                    synchronising half kick (synchro_fine, amr_step.f90:268), so they lag by
                    0.5 dt f (KDK half step; ~7% in v at dln a = 0.1 steps)
      dm_vel        synchronised estimate v_raw + 0.5 dt_last f, f = the grav_ file force
                    (computed at the previous positions, so O(dt^2) residual), CIC-interpolated
                    to the particles as RAMSES does; dt_last = dtnew(levelmin) of the amr header.
    The gas (hydro) velocities are synchronised.  phi_code / force_code (grav_ files) are
    returned when present.
    """
    from scipy.io import FortranFile
    od = _latest_output(d)
    num = od.rsplit("_", 1)[-1]
    info = _read_info(os.path.join(od, f"info_{num}.txt"))
    ncpu, lmax = int(info["ncpu"]), int(info["levelmax"])
    lmin = int(info["levelmin"])
    a = float(info["aexp"])
    unit_l, unit_d, unit_t = info["unit_l"], info["unit_d"], info["unit_t"]
    unit_v = unit_l / unit_t
    boxlen = float(info["boxlen"])
    Om, Ob = float(info["omega_m"]), float(info["omega_b"])
    h = float(info["H0"]) / 100.0
    hnames, _ = _read_descriptor(os.path.join(od, "hydro_file_descriptor.txt"))
    n = 2 ** lmin
    if lmax != lmin:
        print("[read_ramses_output] levelmax != levelmin: only level-levelmin LEAF cells are "
              "mapped; refined cells would be missing")
    fields = onp.full((len(hnames), n, n, n), onp.nan)
    gfields = None
    for icpu in range(1, ncpu + 1):
        fa = FortranFile(os.path.join(od, f"amr_{num}.out{icpu:05d}"), "r")
        fh = FortranFile(os.path.join(od, f"hydro_{num}.out{icpu:05d}"), "r")
        gpath = os.path.join(od, f"grav_{num}.out{icpu:05d}")
        fg = FortranFile(gpath, "r") if os.path.exists(gpath) else None
        ncpu_f = fa.read_ints("i4")[0]
        ndim = fa.read_ints("i4")[0]
        nx, ny, nz = fa.read_ints("i4")
        nlevelmax = fa.read_ints("i4")[0]
        ngridmax = fa.read_ints("i4")[0]
        nboundary = fa.read_ints("i4")[0]
        fa.read_record("b")        # ngrid_current
        fa.read_record("b")        # boxlen
        fa.read_record("b"); fa.read_record("b"); fa.read_record("b")   # noutput.., tout, aout
        fa.read_record("b")        # t
        fa.read_record("b")        # dtold
        dtnew = fa.read_reals("f8")  # dtnew(1:nlevelmax) (output_amr.f90:291)
        for _ in range(5):         # nstep .. mass_sph
            fa.read_record("b")
        fa.read_record("b")        # headl
        fa.read_record("b")        # taill
        numbl = fa.read_ints("i4").reshape(nlevelmax, ncpu_f)    # Fortran (ncpu, nlevelmax)
        fa.read_record("b")        # numbtot
        if nboundary > 0:
            fa.read_record("b"); fa.read_record("b")
            numbb = fa.read_ints("i4").reshape(nlevelmax, nboundary)
        else:
            numbb = onp.zeros((nlevelmax, 0), int)
        fa.read_record("b")        # headf ...
        ordering = fa.read_record("S128")[0].decode().strip()
        if ordering == "bisection":
            for _ in range(5):
                fa.read_record("b")
        else:
            fa.read_record("b")
        for _ in range(3):         # coarse son, flag1, cpu_map
            fa.read_record("b")
        # hydro header (output_hydro.f90:50-59)
        fh.read_ints("i4"); nvar = fh.read_ints("i4")[0]; fh.read_ints("i4")
        fh.read_ints("i4"); fh.read_ints("i4"); fh.read_reals("f8")
        assert nvar == len(hnames), (nvar, hnames)
        if fg is not None:          # grav header (poisson/output_poisson.f90:37-44): phi, f_x,y,z
            fg.read_ints("i4"); nvg = fg.read_ints("i4")[0]; fg.read_ints("i4"); fg.read_ints("i4")
            if gfields is None:
                gfields = onp.full((nvg, n, n, n), onp.nan)
        for ilev in range(1, nlevelmax + 1):
            dxl = 0.5 ** ilev
            for ib in range(1, nboundary + ncpu_f + 1):
                nc = numbl[ilev - 1, ib - 1] if ib <= ncpu_f else numbb[ilev - 1, ib - ncpu_f - 1]
                fh.read_ints("i4"); nch = fh.read_ints("i4")[0]
                assert nch == nc
                if fg is not None:
                    fg.read_ints("i4"); assert fg.read_ints("i4")[0] == nc
                if nc == 0:
                    continue
                fa.read_record("i4"); fa.read_record("i4"); fa.read_record("i4")
                xg = onp.stack([fa.read_reals("f8") for _ in range(ndim)], axis=1)
                fa.read_record("i4")
                for _ in range(2 * ndim):
                    fa.read_record("i4")
                son = onp.stack([fa.read_ints("i4") for _ in range(8)], axis=1)
                for _ in range(16):
                    fa.read_record("i4")
                vals = onp.empty((8, nvar, nc))
                for ind in range(8):
                    for iv in range(nvar):
                        vals[ind, iv] = fh.read_reals("f8")
                if fg is not None:
                    gv = onp.empty((8, nvg, nc))
                    for ind in range(8):
                        for iv in range(nvg):
                            gv[ind, iv] = fg.read_reals("f8")
                if ib != icpu or ilev != lmin:
                    continue
                for ind in range(8):
                    ix, iy, iz = ind & 1, (ind >> 1) & 1, (ind >> 2) & 1
                    cx = xg[:, 0] + (ix - 0.5) * dxl
                    cy = xg[:, 1] + (iy - 0.5) * dxl
                    cz = xg[:, 2] + (iz - 0.5) * dxl
                    i = onp.floor(cx / (nx * dxl)).astype(int)
                    j = onp.floor(cy / (ny * dxl)).astype(int)
                    k = onp.floor(cz / (nz * dxl)).astype(int)
                    fields[:, i, j, k] = vals[ind]
                    if fg is not None:
                        gfields[:, i, j, k] = gv[ind]
        fa.close(); fh.close()
        if fg is not None:
            fg.close()
    if onp.isnan(fields).any():
        print("[read_ramses_output] WARNING: unfilled cells:", int(onp.isnan(fields[0]).sum()))
    iv = {nm: q for q, nm in enumerate(hnames)}
    rho = fields[iv["density"]]
    vel = onp.stack([fields[iv[f"velocity_{c}"]] for c in "xyz"]) * unit_v / 1e5
    P = fields[iv["pressure"]]
    P_cgs = P * unit_d * unit_v ** 2
    u = P / rho * unit_v ** 2 / 1e10 / (GAMMA - 1.0)
    out = dict(rho_code=rho, delta_b1=rho * Om / Ob, vel=vel, P_cgs=P_cgs, u=u, T=T_from_u(u, mu),
               T2_ramses=P / rho * unit_v ** 2 * AMU_RAMSES / KB, a=a, info=info, mu_assumed=mu,
               hydro_vars=hnames)
    # particles
    pnames, ptypes = _read_descriptor(os.path.join(od, "part_file_descriptor.txt"))
    tmap = {"d": "f8", "f": "f4", "i": "i4", "q": "i8", "b": "i1", "l": "i8"}
    parts = {nm: [] for nm in pnames}
    for icpu in range(1, ncpu + 1):
        fp = FortranFile(os.path.join(od, f"part_{num}.out{icpu:05d}"), "r")
        fp.read_ints("i4"); fp.read_ints("i4"); npart = fp.read_ints("i4")[0]
        fp.read_record("b")                    # localseed
        fp.read_record("b"); fp.read_record("b"); fp.read_record("b"); fp.read_record("b")
        for nm, t in zip(pnames, ptypes):
            parts[nm].append(fp.read_record(tmap.get(t, "f8")) if npart else onp.zeros(0))
        fp.close()
    parts = {k: onp.concatenate(v) for k, v in parts.items()}
    boxsize_mpch = unit_l * boxlen / a / 3.0856776e24 * h     # comoving Mpc/h
    sel = parts["family"] == 1 if "family" in parts else slice(None)
    out["dm_pos"] = onp.stack([parts[f"position_{c}"][sel] for c in "xyz"], 1) * boxsize_mpch / boxlen
    vraw = onp.stack([parts[f"velocity_{c}"][sel] for c in "xyz"], 1)
    out["dm_vel_raw"] = vraw * unit_v / 1e5
    out["dt_last_code"] = float(dtnew[lmin - 1])
    if gfields is not None:
        out["phi_code"] = gfields[0]
        out["force_code"] = gfields[1:4]
        xc = onp.stack([parts[f"position_{c}"][sel] for c in "xyz"], 1) / boxlen
        fp_ = onp.stack([_cic_interp_periodic(gfields[1 + c], xc, 1.0) for c in range(3)], 1)
        out["dm_vel"] = (vraw + 0.5 * out["dt_last_code"] * fp_) * unit_v / 1e5
    else:
        print("[read_ramses_output] no grav_ files: dm_vel = unsynchronised raw velocities")
        out["dm_vel"] = out["dm_vel_raw"]
    out["dm_mass_code"] = parts["mass"][sel]
    out["dm_id"] = parts["identity"][sel]
    out["boxsize"] = boxsize_mpch
    return out
