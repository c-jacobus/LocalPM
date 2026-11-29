"""Stochastic thermal feedback (star formation + AGN) for the cosmological gas (cosmo_gas.py). 2026-11-21. FLUID_RESULTS sec 12.

Scheme: Dalla Vecchia & Schaye 2012 (EAGLE) stochastic thermal feedback. Each BullFrog step, every gas cell has an energy budget
dE_c for each channel c; it is injected as a fixed temperature jump dT_c with probability p = dE_c / (m_gas e(dT_c)), so the
expected energy is the budget but each event is a strong, resolved thermal shock (a Sedov blast on the mesh) instead of a
sub-threshold warming that the grid would diffuse and lose.

Effective sub-grid model (the mesh, dx ~ 2 Mpc/h, does not resolve galaxies, and the gas has no radiative cooling, so star formation
cannot follow cold gas; it is tied to the COLLAPSED gas inside each cell):
  star formation  sf_model "coll" (default): psi_* = eps_* f_coll(> M_min | cell) m_gas / t_dyn, f_coll the extended-Press-Schechter
                  conditional collapsed fraction given the cell's linearised contrast (Mo & White 1996), t_dyn the free-fall time at
                  200 x the mean density -- resolution-aware by construction (a density THRESHOLD is not: at dx = 3.9 Mpc/h a 1e14
                  M_sun cluster is one cell at delta ~ 20; the first threshold model formed 3000x too few stars, sec 12);
                  "thresh": psi_* = eps_* m_gas / t_ff * S((ln rho - ln rho_*) / w).
                  SN energy e_SN = 1e49 erg per M_sun formed (x eps_SN), dT_SN = 10^7.5 K;
  AGN             black-hole growth f_BH psi_* f_coll(> M_AGN) / f_coll(> M_min) (the star formation in massive hosts, M_BH / M_* ~ 1e-3),
                  radiated and coupled with eps_r eps_f = 0.015 (EAGLE): e_AGN = f_BH eps_rf c^2 per M_sun, dT_AGN = 10^8.5 K.
eps_* is CALIBRATED (feedback_calibrate in investigations/gas_feedback.py) to the Madau & Dickinson (2014) cosmic star-formation
history -- the absolute check this model is judged by. Gas is not converted into stars (energy-only; the stellar mass is tracked
as a diagnostic).

Randomness: one uniform draw per (step, channel, cell) from jax.random with a fixed seed -- the forward model is a deterministic
function of (state, seed). Modes:
  "stochastic"  hard events, w = 1[u < p]                      (the physical forward model; gradient through p is zero)
  "soft"        w = sigmoid((p - u) / tau) p / E_u[sigmoid]    (relaxed events, debiased so E[w] = p; differentiable)
  "mean"        w = p                                          (deterministic expected injection; differentiable)
The injected energy goes into E AND the entropy (dual energy), so the energy budget is exact: sum(injected) = dE_total.
"""
from __future__ import annotations

import math
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as onp

RHO_C0 = 2.775e11            # critical density today, (M_sun / h) / (Mpc / h)^3
RHO_C0_CGS = 1.87847e-29     # g cm^-3, x h^2
MSUN_G = 1.98892e33
G_CGS = 6.674e-8
YR_S = 3.15576e7
KB, MP = 1.380649e-16, 1.67262e-24
C2_MSUN_ERG = 2.99792458e10 ** 2 * MSUN_G


class FeedbackParams(NamedTuple):
    mode: str = "stochastic"
    seed: int = 0
    eps_star: float = 0.01          # star-formation efficiency per free-fall time (calibrated)
    delta_star: float = 100.0       # gas overdensity of the star-formation threshold (1 + delta)
    width: float = 0.5              # logistic width in ln rho
    eps_sn: float = 1.0             # x 1e49 erg per M_sun formed
    dT_sn: float = 10 ** 7.5
    agn: bool = True
    f_bh: float = 1e-3
    eps_rf: float = 0.015
    delta_agn: float = 1000.0
    dT_agn: float = 10 ** 8.5
    tau: float = 0.05               # "soft" relaxation width in probability
    sf_model: str = "coll"          # "coll": EPS conditional collapsed fraction (resolution-aware, default); "thresh": density threshold
    log10_mmin: float = 10.5        # star-forming halo mass floor, log10 M_sun/h
    log10_magn: float = 12.5        # AGN host mass floor, log10 M_sun/h
    quench: bool = True             # star formation only in haloes M_min < M < M_AGN (massive hosts quenched: their energy is AGN)
    eps_z_slope: float = 0.0        # eps_*(z) = eps_* (1 + z)^slope: phenomenological history shape for the threshold model, which
                                    # without radiative cooling cannot produce the post-z~2 decline itself (sec 13; TNG: slope 2.0)
    # ---- opt-in physics of FLUID_RESULTS sec 14 (all off by default) ----
    cooling: bool = False           # radiative cooling + photo-heating (cooling.py), implicit per step, Jeans pressure floor
    n_jeans: float = 1.0            # Jeans floor: cooled gas keeps its Jeans length >= n_jeans cells
    uvb: str = "none"               # photo-ionising background per cell: "none" | "uniform" (Gamma_UVB(z) after z_re, smooth in z) |
                                    # "bubbles" (Gamma_UVB(z) x excursion-set x_ion) | "rt" (x_ion x convolution RT of the SFR's photons)
    z_re: float = 7.5               # "uniform": reionization redshift
    zeta: float = 30.0              # "bubbles" / "rt": ionising efficiency of the excursion set
    r_bubble_max: float = 20.0      # largest bubble filter, comoving Mpc/h
    f_esc: float = 0.1              # "rt": escape fraction of the stars' ionising photons
    eps_kin: float = 0.0            # kinetic AGN channel: fraction of f_bh c^2 dm_* (TNG-like low-accretion winds), 0 = off
    sn_kin_frac: float = 0.0        # fraction of the SN budget injected kinetically (winds) instead of thermally
    dT_kin: float = 10 ** 8.0       # kinetic event energy, as the temperature jump of the source cell's gas mass
    dT_kin_sn: float = 0.0          # SN-wind kick energy per unit mass as a temperature (0 = dT_kin); TNG v_w ~ 7.4 sigma_DM ~ 650
                                    # km/s -> 1e7 K (CAMELS A_SN2 = wind speed)
    agn_switch: bool = False        # TNG-like mode switch by HOST mass: kinetic (eps_kin) above log10_m_kin, thermal (eps_rf) below;
                                    # host mass = spherical-overdensity proxy from the gas density pyramid (sec 15)
    log10_m_kin: float = 12.2       # M_200 [M_sun/h] of the switch (TNG: M_BH ~ 1e8.2 <-> M_200 ~ 1e12.2)
    agn_heat_level: float = 0.0     # sec 16: thermal AGN energy deposited over a HALO-SCALE region -- a continuous pyramid-level index
                                    # (0 = the source cell; 1 / 2 / 3 / 4 ~ Gaussian sigma 1.2 / 2.7 / 5.6 / 11 cells), hat-function
                                    # weights between levels (energy-exact, differentiable in the level). Pressure-supported atmospheres
                                    # without ejection: what the TNG fit lacked (gas too clustered AND pressure too smooth)
    wind_therm_level: float = 0.0   # sec 17: the mass-loaded wind's thermalised remainder deposited over a halo-scale region (continuous
                                    # pyramid level, as agn_heat_level; 0 = the 6 face neighbours). TNG's winds / kinetic AGN recouple and
                                    # thermalise INSIDE the halo: hot, bound atmospheres instead of ejected or locally cooled gas
    vir_heat: float = 0.0           # sec 17: UNRESOLVED VIRIAL HEATING nuisance. Gas in halo cells (total contrast > 200) relaxes towards
                                    # vir_heat x T_vir(M_host) on the local free-fall time (softplus: heating only). Our mesh under-resolves
                                    # halo cores (N-body 0.76 of the DM-only power at k = 3.4): the gas > 1e7 K is 5-9x short of every code
                                    # with or without feedback. 0 = off. T_vir = 3.6e5 K (M / 1e11 M_sun/h)^(2/3) / a
    pgd_g: float = 0.0              # sec 17: PGD gravity nuisance (Dai et al. 2018 in-loop form): extra acceleration g grad(phi_f),
                                    # phi_f = the Poisson potential band-passed by exp(-(k_l/k)^2 - (k/k_s)^2). The dense hot cluster
                                    # cores (1 + delta > 1000: 10% of TNG's thermal energy, none of ours) are a FORCE-RESOLUTION deficit;
                                    # 0 = off. Acts on DM and gas alike (one potential)
    pgd_kl: float = 1.0             # h/Mpc
    pgd_ks: float = 16.0            # h/Mpc
    T_reheat: float = 2.0e4         # photo-heating released when neutral gas is ionised (absent from an equilibrium table), added
                                    # as the step's increment of the smooth reionization switch s(z; z_re) x T_reheat (x x_ion)


class StepConsts(NamedTuple):
    a_mid: float
    dt_yr: float                    # cosmic time spanned by the BullFrog step
    conv: float                     # a^2 Ddot^2 at a_mid: e [(km/s)^2] = e_hat * conv
    rho_tot_phys: float             # mean total matter density at a_mid, g cm^-3
    D: float = 1.0                  # linear growth at a_mid
    t_dyn_yr: float = 1e9           # free-fall time at 200 x the mean matter density at a_mid
    t_ff0_yr: float = 0.0           # free-fall time at the MEAN matter density at a_mid (host double: G rho_phys ~ 1e-36 is denormal in
                                    # float32 once these constants are traced in the step scan; sec 16)
    sig2_cell: float = 0.0          # sigma^2(z = 0) of a top-hat of the cell volume
    sig2_min: float = 1.0           # sigma^2(z = 0) at M_min
    sig2_agn: float = 1.0           # sigma^2(z = 0) at M_AGN
    # sec 14 (cooling / UVB / RT); unused unless switched on
    cool_dt_s: float = 0.0
    cool_nH_mean: float = 0.0
    cool_T_cmb: float = 0.0
    cool_z: float = 0.0
    cool_u_per_T: float = 0.0
    cool_tj: float = 0.0
    g12_uvb: float = 0.0            # Gamma_UVB(z) / 1e-12 s^-1 ("uniform": already x the smooth reionization switch)
    rt_far12: float = 0.0           # "rt": homogeneous Gamma_12 per unit mean photon rate per cell [1e50 / s]
    rt_w: object = 0.0              # "rt": kernel weights (n_levels, N_SUB), in 1 / cell^2
    reheat_T: float = 0.0           # this step's reionization heat, K
    rt_near12: float = 0.0          # "rt": sigma_bar / dx_phys^2 / 1e-12 x 1e50 (host double: dx_phys^2 ~ 1e46 overflows float32)


def cosmic_time_yr(cosmo, a):
    from scipy.integrate import quad
    h = cosmo.params.h
    return 9.7779e9 / h * quad(lambda x: 1.0 / (x * float(cosmo.E(x))), 1e-8, a, limit=200)[0]


def _sig2(pk, R):
    return float(pk.sigma_R(R)) ** 2


def step_consts(cosmo, sched, conv_fn, dx=None, fp=None, pk=None, dx_cells_mpc=None, n_cells=None):
    """per-step constants (host side). With dx, fp, pk: the collapsed-fraction model's sigmas (top-hat, CAMB table).
    With fp.cooling / fp.uvb (sec 14): the cooling, UVB and RT constants (needs dx_cells_mpc = gas cell size, n_cells = mesh side)."""
    out = []
    h = cosmo.params.h
    sig = {}
    if dx is not None and pk is not None:
        rho_m = cosmo.params.Omega_m * RHO_C0                                    # (M_sun/h) / (Mpc/h)^3
        R_of = lambda M: (3.0 * M / (4.0 * math.pi * rho_m)) ** (1.0 / 3.0)
        sig = dict(sig2_cell=_sig2(pk, (3.0 / (4.0 * math.pi)) ** (1 / 3) * dx), sig2_min=_sig2(pk, R_of(10 ** fp.log10_mmin)),
                   sig2_agn=_sig2(pk, R_of(10 ** fp.log10_magn)))
    for k in range(len(sched.alpha)):
        a0, a1 = sched.all_a[k], sched.all_a[k + 1]
        Dm = sched.all_D[k] + sched.ddrift1[k]
        am = float(cosmo.a_of_D(onp.asarray([Dm]))[0])
        dt = cosmic_time_yr(cosmo, a1) - cosmic_time_yr(cosmo, a0)
        rho = cosmo.params.Omega_m * RHO_C0_CGS * h ** 2 * am ** -3
        t_dyn = math.sqrt(3.0 * math.pi / (32.0 * G_CGS * 200.0 * rho)) / YR_S
        extra = {}
        if fp is not None and (fp.cooling or fp.uvb != "none"):
            extra = _sec14_consts(cosmo, am, dt, fp, dx_cells_mpc, n_cells)
            if fp.uvb != "none":
                sw = lambda aa: 1.0 / (1.0 + math.exp(min((1.0 / aa - 1.0 - fp.z_re) / 0.25, 600.0)))
                extra["reheat_T"] = fp.T_reheat * (sw(a1) - sw(a0))
        out.append(StepConsts(am, dt, float(conv_fn(cosmo, am)), rho, float(cosmo.Dplus(am)), t_dyn, **sig,
                              t_ff0_yr=math.sqrt(3.0 * math.pi / (32.0 * G_CGS * rho)) / YR_S, **extra))
    return tuple(out)


def _sec14_consts(cosmo, a, dt_yr, fp, dx, n):
    from . import cooling as cl, reionization as ri
    P = cosmo.params
    z = 1.0 / a - 1.0
    cc = cl.cool_consts(a, dt_yr, P.Omega_b, P.h, P.Omega_m, dx, fp.n_jeans)
    g = float(cl.uvb_gamma12(z))
    sw = lambda zz: 1.0 / (1.0 + math.exp(min((zz - fp.z_re) / 0.25, 600.0)))
    if fp.uvb == "uniform":
        g *= sw(z)
    ex = dict(cool_dt_s=cc.dt_s, cool_nH_mean=cc.nH_mean, cool_T_cmb=cc.T_cmb, cool_z=cc.z, cool_u_per_T=cc.u_per_T,
              cool_tj=cc.tj_coef, g12_uvb=g, reheat_T=0.0)
    if fp.uvb == "rt":
        lam_c = ri.mfp_proper_mpc(z) * (1.0 + z) * P.h                 # comoving Mpc/h
        nl = ri.n_levels_for(n, n)
        w, _ = ri.fit_kernel(n, nl, lam_c / dx)
        dxp = dx * a / P.h * ri.MPC_CM
        R = 0.5 * n                                                    # cells: the fitted kernel stops at half the box
        # far field: for a uniform source the exact optically thin answer is nbar sigma_bar lambda / dx^2 [cells]; the pyramid read-back
        # of a uniform field returns nbar sum(w) EXACTLY (every level preserves sums, periodic tails included), so the homogeneous
        # remainder is nbar sigma_bar (lambda - sum w) (gate S3; an e^{-R/lambda} tail double-counted the coarse levels' wrap, +3-8%)
        ex.update(rt_w=w.astype(onp.float32), rt_near12=float(ri.SIGMA_BAR / dxp ** 2 / 1e-12 * 1e50),
                  rt_far12=float(ri.SIGMA_BAR * max(lam_c / dx - float(w.sum()), 0.0) / dxp ** 2 / 1e-12 * 1e50))   # x 1e50 (float32)
    return ex


def _du_cgs(dT, gamma=5.0 / 3.0, mu=0.59):
    return KB * dT / ((gamma - 1.0) * mu * MP)                  # erg / g


THETA_KEYS = ("eps_star", "eps_z_slope", "delta_star", "delta_agn", "eps_sn", "sn_kin_frac", "dT_sn", "dT_kin_sn", "f_bh", "eps_rf",
              "dT_agn", "eps_kin", "dT_kin", "log10_m_kin", "agn_heat_level", "wind_therm_level", "vir_heat", "pgd_g")


def smooth_window(lr, ln_d, w):
    """logistic selection sigmoid((lr - ln_d) / w) with its exponential tail SMOOTHLY suppressed 4 widths below threshold (a second,
    5x narrower sigmoid). The hard cut of sec 15 was a step in the forward (sigmoid(-4) = 1.8% jump): fine for a forward, wrong
    for gradients (sec 16)."""
    return jax.nn.sigmoid((lr - ln_d) / w) * jax.nn.sigmoid((lr - ln_d + 4.0 * w) / (0.2 * w))


def inject(U, k, sc: StepConsts, fp: FeedbackParams, dx, omega_b, h, gamma=5.0 / 3.0, mu=0.59, rho_tot=None, theta=None):
    """apply step k's feedback to the gas state U (6, *mesh) -> (U', diagnostics dict of scalars, no gradient).
    theta: optional dict {name: traced scalar} overriding fp's NUMERIC values (THETA_KEYS) -- the differentiable sub-grid parameters
    (sec 16). fp keeps the STRUCTURE (which channels exist, modes, switches); a channel that theta drives must be switched on in fp."""
    from . import godunov as gd
    g = gamma
    V = lambda name: theta[name] if (theta is not None and name in theta) else getattr(fp, name)
    rho = jnp.maximum(U[0], gd.RHO_MIN)
    vel = U[1:4] / rho
    ke = 0.5 * rho * jnp.sum(vel ** 2, 0)
    m_gas_msun = rho * omega_b * RHO_C0 * dx ** 3 / h                         # M_sun per cell
    lr = jnp.log(rho)
    if fp.sf_model == "coll":
        # EPS conditional collapsed fraction of the cell's mass in haloes > M (Bond et al. 1991), the cell's nonlinear contrast
        # mapped to linear by Mo & White (1996) eq. 18; sigma^2 at z = 0 scaled by D(a)^2
        x = rho
        dL = 1.68647 - 1.35 * x ** (-2.0 / 3.0) - 1.12431 * x ** -0.5 + 0.78785 * x ** -0.58661

        def fcoll(s2):
            return jax.scipy.special.erfc((1.68647 - dL) / jnp.sqrt(2.0 * sc.D ** 2 * jnp.maximum(s2 - sc.sig2_cell, 1e-6)))
        f_min = fcoll(sc.sig2_min)
        f_agn = fcoll(sc.sig2_agn)
        f_sf = f_min - f_agn if fp.quench else f_min                           # gas in star-forming (not quenched) haloes
        psi = V("eps_star") * f_sf * m_gas_msun / sc.t_dyn_yr                     # M_sun / yr
        # AGN: black holes grow with the star formation their hosts had, ~ f_BH x eps_* x (collapsed gas in hosts > M_AGN) / t_dyn
        agn_frac = f_agn / jnp.maximum(f_sf, 1e-30)
    else:
        t_ff_yr = sc.t_ff0_yr / jnp.sqrt(rho)                                 # contrast of gas ~ total (host-side t_ff0: sec 16)
        # logistic selections CUT 4 widths below threshold: the bare tail exp((ln rho - ln delta) / w), summed over every mean-density
        # cell and boosted by (1 + z)^beta, formed stars and black holes at z ~ 35 (sec 15)
        cut = lambda d_: smooth_window(lr, jnp.log(d_), fp.width)
        s_star = cut(V("delta_star"))
        s_q = cut(V("delta_agn"))                                               # cores above delta_agn: AGN hosts
        sf_on = s_star - s_q if fp.quench else s_star                          # quenched: stars only in the window (sec 13)
        psi = V("eps_star") * m_gas_msun / t_ff_yr * sf_on                      # M_sun / yr
        agn_frac = s_q / jnp.maximum(sf_on, 1e-30)                            # AGN budget ~ f_BH eps_* m / t_ff in the cores
    if fp.eps_z_slope or (theta is not None and "eps_z_slope" in theta):
        psi = psi * (1.0 / sc.a_mid) ** V("eps_z_slope")                         # (1 + z)^slope
    dm_star = psi * sc.dt_yr                                                  # M_sun formed this step
    # energies in units of E50 = 1e50 erg: a coarse cell forms ~1e11 M_sun per step, i.e. ~1e60 erg -- beyond float32 (sec 12)
    E50 = 1e50
    eint = U[4] - ke
    P0 = jnp.where(eint > gd.ETA1 * U[4], (g - 1.0) * eint, jnp.maximum(U[5] / rho, 0.0) * rho ** g)
    diag = {}
    if fp.cooling or fp.uvb != "none":
        P0, d14 = _cool_uvb(rho, P0, psi, sc, fp, dx, h, g, mu)
        diag.update(d14)
    if fp.vir_heat > 0 or (theta is not None and "vir_heat" in theta):
        P0, dv = _virial_heat(rho, P0, rho_tot, sc, V("vir_heat"), fp, dx, omega_b, h, g, mu)
        diag.update(dv)
    chi = 1.0
    dm_bh = V("f_bh") * dm_star * agn_frac                                      # BH mass accreted this step [M_sun] (legacy proxy)
    if fp.agn_switch:
        # sec 15 (TNG-like): BHs live in HALOES, not in dense gas -- with TNG-strength winds no gas cell reaches the old core threshold
        # (max 1 + delta_gas 657 at z = 0) and the gas-density proxy grew no BHs. Accretion ~ f_bh x the cell's gas mass / its local
        # free-fall time, inside resolved haloes (TOTAL contrast > 200) of seeded hosts (M_host > 10^10.7 M_sun/h, TNG's 5e10 / h);
        # host mass and the kinetic switch from the TOTAL matter density.
        rt = rho if rho_tot is None else jnp.maximum(rho_tot, 1e-6)
        lrt = jnp.log(rt)
        lm = host_log10_mass(rt, dx, omega_b, h)
        s_halo = smooth_window(lrt, math.log(200.0), fp.width)
        s_seed = jax.nn.sigmoid((lm - 10.7) / 0.15)
        t_ff = sc.t_ff0_yr / jnp.sqrt(rt)
        dm_bh = V("f_bh") * m_gas_msun * s_halo * s_seed * sc.dt_yr / t_ff
        chi = jax.nn.sigmoid((lm - V("log10_m_kin")) / 0.15)
        diag["f_kin_agn"] = jnp.sum(dm_bh * chi) / jnp.maximum(jnp.sum(dm_bh), 1e-30)
    diag["m_bh"] = jnp.sum(dm_bh) if fp.agn else jnp.zeros(())
    budgets = [((1.0 - V("sn_kin_frac")) * V("eps_sn") * (1e49 / E50) * dm_star, V("dT_sn"))]
    if fp.agn:
        th = (1.0 - chi) if fp.agn_switch else 1.0
        budgets.append((V("eps_rf") * (C2_MSUN_ERG / E50) * dm_bh * th, V("dT_agn")))
    key = jax.random.fold_in(jax.random.PRNGKey(fp.seed), k)
    de_hat = jnp.zeros_like(rho)
    diag["m_star"] = jnp.sum(dm_star)
    for c, (E, dT) in enumerate(budgets):
        du = _du_cgs(dT, g, mu)                                               # erg / g per event
        E_ev = m_gas_msun * ((MSUN_G / E50) * du)                               # E50 per event in this cell (constant in double)
        p = jnp.minimum(E / E_ev, 1.0)
        u = jax.random.uniform(jax.random.fold_in(key, c), rho.shape, rho.dtype)
        if fp.mode == "stochastic":
            w = (u < p).astype(rho.dtype)
        elif fp.mode == "soft":
            # relaxed event, DEBIASED: sigmoid((p - u) / tau) alone averages ~ tau ln 2 >> p for rare events (it injected 7.9x the
            # budget, FB1); dividing by its exact mean over u, tau [softplus(p / tau) - softplus((p - 1) / tau)], restores E[w] = p
            ws = jax.nn.sigmoid((p - u) / fp.tau)
            mean_ws = fp.tau * (jax.nn.softplus(p / fp.tau) - jax.nn.softplus((p - 1.0) / fp.tau))
            w = ws * p / jnp.maximum(mean_ws, 1e-30)
        else:
            w = p
        dec = w * (du / 1e10) / sc.conv                                       # (km/s)^2 -> D units
        if c == 1 and (fp.agn_heat_level > 0 or (theta is not None and "agn_heat_level" in theta)):
            dec = _spread(rho * dec, V("agn_heat_level")) / rho                  # energy density spread over the halo scale
        de_hat = de_hat + dec
        name = ("sn", "agn")[c]
        diag[f"E_{name}_budget"] = jnp.sum(E)                                # in 1e50 erg
        diag[f"E_{name}_injected"] = jnp.sum(w * E_ev)                        # in 1e50 erg
        diag[f"n_{name}_events"] = jnp.sum((u < p).astype(rho.dtype))
    # energy into E and into the entropy (dual energy): P' = P + (gamma - 1) rho de_hat
    P1 = jnp.maximum(P0, gd.P_MIN) + (g - 1.0) * rho * de_hat
    U = U.at[4].set(ke + P1 / (g - 1.0)).at[5].set(rho * (P1 / rho ** g))
    diag["dE_hat_total"] = jnp.sum(rho * de_hat)                             # D-unit energy added (exact bookkeeping check)
    kin = []
    if fp.eps_kin > 0 and fp.agn:
        kin.append(("agnkin", V("eps_kin") * (C2_MSUN_ERG / E50) * dm_bh * chi, V("dT_kin")))
    if fp.sn_kin_frac > 0:
        kin.append(("snkin", V("sn_kin_frac") * V("eps_sn") * (1e49 / E50) * dm_star,
                    V("dT_kin_sn") if (fp.dT_kin_sn or (theta is not None and "dT_kin_sn" in theta)) else V("dT_kin")))
    for c, (name, E, dTk) in enumerate(kin):
        U, dk = _kinetic(U, E, m_gas_msun, jax.random.fold_in(key, 10 + c), fp, sc, dx, omega_b, h, g, mu, E50, dT=dTk,
                         wtl=(V("wind_therm_level") if (theta is not None and "wind_therm_level" in theta) else None))
        diag.update({f"{q}_{name}": v for q, v in dk.items()})
    # m_star / m_bh keep their gradients: they are fit observables (sec 16); the rest are bookkeeping
    return U, {k_: (v if k_ in ("m_star", "m_bh") else jax.lax.stop_gradient(v)) for k_, v in diag.items()}


@__import__("functools").lru_cache(maxsize=8)
def _level_sigmas(n, n_levels):
    """rms radius / sqrt(3) (Gaussian sigma, cells) of each pyramid level's measured response."""
    from . import reionization as ri
    rc, H, cnt = ri.level_responses(n, n_levels)
    out = []
    for l in range(n_levels):
        hl = H[l * ri.N_SUB][:len(cnt)] * cnt
        out.append(math.sqrt(float((hl * rc ** 2).sum() / hl.sum()) / 3.0))
    return tuple(out)


def host_log10_mass(rho, dx, omega_b, h, delta=50.0, n_levels=5, omega_m=None):
    """log10 M_host [M_sun/h] per cell: the largest pyramid level whose mean (gas ~ total) contrast exceeds delta, its mass
    rho_m <rho>_l (2 pi)^{3/2} sigma_l^3 (Gaussian volume). A spherical-overdensity proxy, within ~2x of M_200 (sec 15)."""
    from . import reionization as ri
    n = rho.shape[0]
    sig = _level_sigmas(n, n_levels)
    rho_m = 0.3 * RHO_C0 if omega_m is None else omega_m * RHO_C0
    levs = ri.pyramid(rho, n_levels)
    q = []
    for l, lv in enumerate(levs):
        sl = sig[l]                                          # measured on the fine mesh (includes the 2^l)
        lm = math.log10(rho_m * max((2 * math.pi) ** 1.5 * sl ** 3, 1.0) * dx ** 3) + jnp.log10(jnp.maximum(lv, 1e-6))
        q.append(jax.nn.sigmoid((jnp.log(jnp.maximum(lv, 1e-6)) - math.log(delta)) / 0.3) * lm)
    return ri.readback_max(q)


def _virial_heat(rho, P0, rho_tot, sc, f_vh, fp, dx, omega_b, h, g, mu):
    """sec 17: relax halo gas towards f_vh T_vir(M_host): T' = T + s_halo softplus(f_vh T_vir - T) (1 - exp(-dt / t_ff))."""
    KB_OVER_MP = 8.2544e-3
    rt = rho if rho_tot is None else jnp.maximum(rho_tot, 1e-6)
    lrt = jnp.log(rt)
    lm = host_log10_mass(rt, dx, omega_b, h)
    s_halo = smooth_window(lrt, math.log(200.0), fp.width)
    T = P0 / rho * sc.conv * mu / KB_OVER_MP
    Tvir = 3.6e5 * 10.0 ** ((2.0 / 3.0) * (lm - 11.0)) / sc.a_mid
    gap = f_vh * Tvir - T
    w = 1e5                                                                    # softplus width in K: smooth, heating only
    dT = w * jax.nn.softplus(gap / w)
    t_ff = sc.t_ff0_yr / jnp.sqrt(rt)
    frac = 1.0 - jnp.exp(-sc.dt_yr / t_ff)
    T1 = T + s_halo * frac * dT
    P1 = rho * T1 * KB_OVER_MP / (mu * sc.conv)
    return P1, dict(vir_dT_massw=jnp.sum(rho * (T1 - T)) / jnp.sum(rho))


def _spread(e, level, n_levels=5):
    """energy-conserving spread of a density field over a continuous pyramid level (hat weights between integer levels)."""
    from . import reionization as ri
    s = jnp.clip(level, 0.0, n_levels - 1.0)
    w = jnp.stack([jnp.maximum(0.0, 1.0 - jnp.abs(s - l)) for l in range(n_levels)])
    return ri.readback_sum(ri.pyramid(e, n_levels), w.astype(e.dtype))


def _kinetic(U, E, m_gas_msun, key, fp, sc, dx, omega_b, h, g, mu, E50, dT=None, wtl=None):
    """stochastic kinetic events (sec 14): a source cell with budget E [1e50 erg] fires with p = E / E_ev (E_ev = its gas mass at
    dT_kin) and pushes its 6 face neighbours OUTWARD with equal momentum magnitudes P, P^2 sum_n 1 / (2 rho_n) = event energy:
    momentum is exactly conserved, energy exactly the event's for neighbours at rest (the actual change of E is the change of
    kinetic energy and is what is reported). Internal energies are untouched."""
    rho = jnp.maximum(U[0], 1e-6)
    du = _du_cgs(fp.dT_kin if dT is None else dT, g, mu)
    E_ev = m_gas_msun * ((MSUN_G / E50) * du)
    p = jnp.minimum(E / E_ev, 1.0)
    u = jax.random.uniform(key, rho.shape, rho.dtype)
    if fp.mode == "stochastic":
        w = (u < p).astype(rho.dtype)
    elif fp.mode == "soft":
        ws = jax.nn.sigmoid((p - u) / fp.tau)
        w = ws * p / jnp.maximum(fp.tau * (jax.nn.softplus(p / fp.tau) - jax.nn.softplus((p - 1.0) / fp.tau)), 1e-30)
    else:
        w = p
    dE = rho * w * (du / 1e10) / sc.conv                                      # D-unit energy density of the event at the source
    inv = sum(jnp.roll(1.0 / rho, s_, ax) for ax in range(3) for s_ in (1, -1))   # sum over the 6 neighbours of 1 / rho_n
    # safe sqrt: d sqrt(x) / dx is infinite at x = 0 (every cell without a budget) -- NaN gradients through 0 * inf (sec 16)
    xk = 2.0 * dE / inv
    pos = xk > 0
    Pm = jnp.where(pos, jnp.sqrt(jnp.where(pos, xk, 1.0)), 0.0)
    th = None
    if fp.mode == "mean":
        # DETERMINISTIC MASS-LOADED WIND (sec 16). In mean mode the event energy cancels (p ~ 1 / dT_kin, energy per event ~ dT_kin),
        # so the wind speed had NO effect (gate: d / d dT_kin = 0). A wind of speed v carrying E has momentum 2 E / v (mass loading
        # 2 E / v^2); it is shared equally by the 6 neighbours, capped at the full-energy kick, and the energy the cell-averaged gas
        # cannot hold as bulk motion (E - P^2 sum 1 / (2 rho_n)) thermalises in the neighbours. Smooth in v; momentum exact.
        v_hat = jnp.sqrt(2.0 * (du / 1e10) / sc.conv)
        Pm = jnp.minimum(2.0 * dE / (6.0 * v_hat), Pm)
        rem = jnp.maximum(dE - 0.5 * Pm ** 2 * inv, 0.0)
        if fp.wind_therm_level > 0 or wtl is not None:
            th = _spread(rem, fp.wind_therm_level if wtl is None else wtl)        # sec 17: thermalised over the halo scale
        else:
            th = sum(jnp.roll(rem / 6.0, s_, ax) for ax in range(3) for s_ in (1, -1))
    mom = U[1:4]
    ke0 = 0.5 * jnp.sum(mom ** 2, 0) / rho
    for ax in range(3):
        # the neighbour at +e gets +P e from the source at x - e (roll by +1); the one at -e gets -P e (roll by -1)
        mom = mom.at[ax].add(jnp.roll(Pm, 1, ax) - jnp.roll(Pm, -1, ax))
    ke1 = 0.5 * jnp.sum(mom ** 2, 0) / rho
    U = U.at[1:4].set(mom).at[4].add(ke1 - ke0)
    if th is not None:
        U = U.at[4].add(th).at[5].add((g - 1.0) * th * rho ** (1.0 - g))
    to_e50 = sc.conv * (1e10 * MSUN_G * (omega_b * RHO_C0 * dx ** 3 / h) / E50)
    return U, dict(E_budget=jnp.sum(E), E_injected=jnp.sum(ke1 - ke0) * to_e50, n_events=jnp.sum((u < p).astype(rho.dtype)))


def _cool_uvb(rho, P0, psi, sc, fp, dx, h, g, mu):
    """sec 14: per-cell Gamma_12 (UVB / bubbles / RT), then implicit cooling + photo-heating over the step. Returns (P', diag)."""
    from . import cooling as cl, reionization as ri
    KB_OVER_MP = 8.2544e-3
    n = rho.shape[0]
    T0 = P0 / rho * sc.conv * mu / KB_OVER_MP                                 # P_hat / rho = (g - 1) e_hat
    d = {}
    if fp.uvb == "none":
        g12 = jnp.zeros_like(rho)
    elif fp.uvb == "uniform":
        g12 = jnp.full_like(rho, sc.g12_uvb)
    else:
        lr = jnp.log(rho)
        s_sf = jax.nn.sigmoid((lr - math.log(fp.delta_star)) / fp.width)
        nl = ri.n_levels_for(n, fp.r_bubble_max / dx)
        x_ion = ri.ionized_fraction(rho, s_sf, fp.zeta, nl)
        d["x_ion_mean"] = jnp.mean(x_ion)
        d["x_ion_massw"] = jnp.sum(rho * x_ion) / jnp.sum(rho)
        if fp.uvb == "bubbles":
            g12 = sc.g12_uvb * x_ion
        else:
            from .reionization import N_GAMMA_PER_MSUN
            # ionising photons / s per cell in units of 1e50 (a cell emits ~1e52 / s: beyond float32; sec 14)
            ndot = (fp.f_esc * N_GAMMA_PER_MSUN / YR_S / 1e50) * psi
            nlr = ri.n_levels_for(n, n)
            g_near = ri.readback_sum(ri.pyramid(ndot, nlr), sc.rt_w) * sc.rt_near12
            g12 = x_ion * (g_near + sc.rt_far12 * jnp.mean(ndot))
            d["g12_rt_mean"] = jnp.mean(g12)
    if fp.uvb != "none":                                                     # reionization heat of this step
        T0 = T0 + sc.reheat_T * (1.0 if fp.uvb == "uniform" else x_ion)
    if fp.cooling:
        cc = cl.CoolConsts(sc.cool_dt_s, sc.cool_nH_mean, sc.cool_T_cmb, sc.cool_z, sc.cool_u_per_T, sc.cool_tj)
        T1 = cl.cool_step(rho, jnp.maximum(T0, 1.0), g12, cc)
    else:                                                                     # photo-heating only: ionised gas >= 1e4 K
        T1 = jnp.maximum(T0, 1e4 * jnp.minimum(g12 / jnp.maximum(sc.g12_uvb, 1e-6), 1.0))
    d["T_change_massw"] = jnp.sum(rho * (T1 - T0)) / jnp.sum(rho)
    d["g12_mean"] = jnp.mean(g12)
    return rho * T1 * KB_OVER_MP / (mu * sc.conv), d


def madau_dickinson(z):
    """cosmic SFR density, M_sun / yr / Mpc^3 (Madau & Dickinson 2014 eq. 15, Salpeter IMF)."""
    z = onp.asarray(z, float)
    return 0.015 * (1 + z) ** 2.7 / (1 + ((1 + z) / 2.9) ** 5.6)


def md14_stellar_mass_density(cosmo, a_ini=0.1, a_end=1.0, return_fraction=0.27, n=400):
    """integral of MD14 between a_ini and a_end (formed mass, and alive mass with the return fraction), M_sun / Mpc^3."""
    a = onp.linspace(a_ini, a_end, n)
    t = onp.array([cosmic_time_yr(cosmo, x) for x in a])
    psi = madau_dickinson(1 / a - 1)
    formed = onp.trapezoid(psi, t)
    return formed, (1 - return_fraction) * formed
