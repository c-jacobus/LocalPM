"""SAMPLING_RESULTS 9.74: where does the forward's constant ~0.9% large-scale power deficit against Abacus come from?
Abacus c000 (header): NO radiation; Omega_M 0.315192 includes a smooth, non-clustering neutrino component Omega_Smooth 0.00142
(f_cluster 0.99549); ICs at z = 99 are CLASS's z = 1 cb power scaled by Abacus's own growth (ZD_Pk_sigma_ratio = D(99)/D(1));
header Growth (D / a^n -> 1 early): 0.0101254 at z = 99, 0.709126 at z = 0.2. Our chain: delta_L(z=0) = IC * D_ours(1)/D_ours(0.01) / AMP
(AMP = 1.0177, the empirical 9.43 fudge), grown by DiscoDJ's D (all Omega_m clustering, no radiation) to a = 1/1.2.
    JAX_PLATFORMS=cpu python abacus_growth_check.py"""
import numpy as onp
from scipy.integrate import solve_ivp
OM, OS, AMP = 0.315192, 0.00142, 1.0177; FC = (OM - OS) / OM


def D_abacus(a_out, fc=FC):
    n = (-1 + onp.sqrt(1 + 24 * fc)) / 4
    E2 = lambda a: OM * a ** -3 + (1 - OM)
    def rhs(x, y):                     # x = ln a; y = (D, dD/dx)
        a = onp.exp(x); dlnH = -1.5 * OM * a ** -3 / E2(a)
        return [y[1], -(2 + dlnH) * y[1] + 1.5 * fc * OM * a ** -3 / E2(a) * y[0]]
    a0 = 1e-5; s = solve_ivp(rhs, [onp.log(a0), 0.0], [a0 ** n, n * a0 ** n], t_eval=onp.log(onp.atleast_1d(a_out)), rtol=1e-11, atol=1e-16)
    return s.y[0]


def D_ours(a_out):
    from discodj import DiscoDJ
    import sys; sys.path.insert(0, "."); 
    kw = dict(Omega_b=0.02237 / 0.6736 ** 2, h=0.6736, n_s=0.9649, sigma8=0.8079, Omega_c=0.31522 - 0.02237 / 0.6736 ** 2, w0=-1.0, wa=0.0)
    try:
        c = DiscoDJ(dim=3, res=32, boxsize=500.0, cosmo=kw, precision="double").with_timetables().cosmo
    except TypeError:
        kw.pop("w0"); kw.pop("wa"); c = DiscoDJ(dim=3, res=32, boxsize=500.0, cosmo=kw, precision="double").with_timetables().cosmo
    return onp.array([float(c.Dplus(a)) for a in onp.atleast_1d(a_out)])


a = onp.array([0.01, 1 / 1.2, 1.0]); n = (-1 + onp.sqrt(1 + 24 * FC)) / 4
Da = D_abacus(a); Do = D_ours(a); D1 = D_abacus(a, fc=1.0)
print(f"f_cluster {FC:.5f}, n {n:.5f}")
print(f"Abacus ODE: D/a^n at z=99 {Da[0] / a[0] ** n:.7f} (header 0.0101254/0.01^n = {0.010125393629312 / 0.01 ** n:.7f}); D(z=0.2) / a^n... D(0.2)/D(99) ODE {Da[1] / Da[0]:.4f} vs header {0.709125958472418 / 0.010125393629312:.4f}")
print(f"ours (DiscoDJ, all clustering): D(0.833)/D(0.01) {Do[1] / Do[0]:.4f}; D(1)/D(0.01) {Do[2] / Do[0]:.4f}; same ODE with f_c = 1: {D1[1] / D1[0]:.4f}, {D1[2] / D1[0]:.4f}")
amp_th = (Do[2] / Do[0]) / (Da[2] / Da[0])
print(f"AMP that makes delta_L(z=0) = Abacus's own linear cb field at z=0: {amp_th:.5f} (used 1.0177)")
lowk = ((Do[1] / Do[0]) / AMP / (Da[1] / Da[0])) ** 2
print(f"predicted linear P_fwd / P_aba at z=0.2 with AMP 1.0177: {lowk:.5f}  (measured at k 0.02 / 0.05: 0.9913 / 0.9865)")
print(f"  of which z=0 normalisation (AMP_th/AMP)^2 {(amp_th / AMP) ** 2:.5f}, late growth 0.833 -> 1 ratio^2 {((Do[1] / Do[2]) / (Da[1] / Da[2])) ** 2:.5f}")
