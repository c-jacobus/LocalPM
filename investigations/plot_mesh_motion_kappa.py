"""Plot: mesh-motion kappa sweep (frozen real 2LPT density, RES=48) -- sqrt(g)_min and
lambda_min_min vs kappa, with the paper's own ~0.15 operating-point line for reference."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({
    "font.family": "serif", "font.size": 11, "axes.linewidth": 1.0,
    "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True, "ytick.right": True,
})

kappas = [0.0, 0.5, 1.0, 2.0, 4.0, 8.0]
sqrt_g_min = [1.000, 0.655, 0.398, 0.240, 0.156, 0.132]
lambda_min_min = [1.000, 0.808, 0.615, 0.359, 0.195, 0.167]

fig, ax = plt.subplots(figsize=(6.5, 4.6))
ax.plot(kappas, sqrt_g_min, "o-", color="#2a6f97", label=r"$\sqrt{g}_{\min}$")
ax.plot(kappas, lambda_min_min, "s-", color="#c1440e", label=r"$\lambda_{\min}(A)_{\min}$")
ax.axhline(0.15, color="crimson", ls="--", lw=1.0, label="paper's own operating point (~0.15)")
ax.axhline(0.0, color="black", ls="-", lw=0.8)
ax.set_xlabel(r"mesh-response gain $\kappa$")
ax.set_ylabel("value")
ax.set_title("Mesh-motion solve: admissibility holds while\n"
            r"$\sqrt{g}_{\min}$ reaches the target compression (RES=48, frozen 2LPT density)")
ax.legend(fontsize=9)
fig.tight_layout()
fig.savefig("/global/u1/c/cjacobus/LocalPM/results/moving_mesh/mesh_motion_kappa_sweep.png",
           dpi=140, bbox_inches="tight")
print("saved mesh_motion_kappa_sweep.png")
