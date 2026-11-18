"""SAMPLING_RESULTS 9.51: HEFT P(k), phases marginalised, CAMB forward, 27 Gpc^3, coefficients free: FoG held (multipole mixture, 9.50) vs FoG free (sampled family: sigma_p, beta, f_s).
    python plot_cosmo3_fog6_corner.py  ->  figures/cosmo3_pk_fog6_{phys,kernel}_k0.3.{png,pdf}"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
from hyppm.plotting.corner import corner
R = "/pscratch/sd/c/cjacobus/hyppm_runs/cosmo3_pk_sat"; FIG = "/global/u1/c/cjacobus/LocalPM/figures"
def load(d, tgt, kc="0.3"):
    A = np.load(f"{d}/chains_{tgt}_free_k{kc}.npy"); n = A.shape[1]; Q = A[:, n // 3:]; keep = np.abs(Q[:, :, 0].mean(1) - np.median(Q[:, :, 0].mean(1))) < 0.02; return Q[keep].reshape(-1, Q.shape[-1])
phys = lambda f: np.stack([f[:, 0], np.exp(f[:, 1]), f[:, 2]], -1)
main = lambda f: f[np.exp(f[:, 1]) > 0.80]               # the low-sigma_8 mode: spurious by direct sims (chi^2 41.8 vs 23.0 / 24, results/cosmo3-fog6-kdirect-modes.out)
fig, ax = corner({"Abacus, FoG free, main mode": phys(main(load(R + "_fog6", "stackA216"))), "Abacus, FoG held": phys(load(R + "_fog", "stackA216")), "self-mocks, FoG free": phys(load(R + "_fog6", "stackM216"))}, [r"$\Omega_m$", r"$\sigma_8$", r"$h$"], truth=[0.31522, 0.8079, 0.6736], cell=2.0, title="HEFT $P(k)$, phases marginalised\ncoefficients free, $k \\leq 0.3$, 27 Gpc$^3$, CAMB forward")
fig.savefig(f"{FIG}/cosmo3_pk_fog6_phys_k0.3.png", dpi=200); fig.savefig(f"{FIG}/cosmo3_pk_fog6_phys_k0.3.pdf")
kn = lambda f: np.stack([np.exp(f[:, 3]), f[:, 4], f[:, 5]], -1)
fig, ax = corner({"Abacus, main mode": kn(main(load(R + "_fog6", "stackA216")))}, [r"$\sigma_p$ [Mpc/$h$]", r"$\beta$", r"$f_s$"], cell=2.0, title="FoG family, Abacus, $k \\leq 0.3$, 27 Gpc$^3$")
fig.savefig(f"{FIG}/cosmo3_pk_fog6_kernel_k0.3.png", dpi=200); fig.savefig(f"{FIG}/cosmo3_pk_fog6_kernel_k0.3.pdf")
