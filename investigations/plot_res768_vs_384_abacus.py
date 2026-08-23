"""Plot: res_pm=384 vs res_pm=768 P_ratio(k) against Abacus's own real z=0.1 spectrum -- the
decisive figure for the mesh's own justification (per user instruction: "measure the 768 curve
against Abacus... If it closes most of the deficit, the mesh becomes an optimization rather than
an enabler")."""
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({
    "font.family": "serif", "font.size": 11, "axes.linewidth": 1.0,
    "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True, "ytick.right": True,
})

with open("/global/u1/c/cjacobus/LocalPM/results/p_suite/abacus_forward_model_compare_resp384_respm384_zi99_np6.json") as f:
    d384 = json.load(f)
with open("/global/u1/c/cjacobus/LocalPM/results/p_suite/abacus_res768_compare_respm768.json") as f:
    d768 = json.load(f)

fig, ax = plt.subplots(figsize=(7, 5))

# res_pm=384 only saved summary stats in its own JSON (mean/median/std), not the full k-array --
# but abacus_res768_compare.py DOES save the full arrays; re-derive 384's own full comparison
# directly if available, else annotate with its summary stats only.
if "kavg" in d384.get("vs_pack9", {}):
    ax.plot(d384["vs_pack9"]["kavg"], d384["vs_pack9"]["ratio"], "o-", ms=3, color="#8c8c8c",
           label=f"res_pm=384 (mean={d384['vs_pack9']['mean_ratio']:.3f})")
else:
    ax.axhline(d384["vs_pack9"]["mean_ratio"], color="#8c8c8c", ls="--",
              label=f"res_pm=384 mean ratio ({d384['vs_pack9']['mean_ratio']:.3f}, no k-array cached)")

ax.plot(d768["vs_pack9"]["kavg"], d768["vs_pack9"]["ratio"], "s-", ms=3, color="#2a6f97",
       label=f"res_pm=768 (mean={d768['vs_pack9']['mean_ratio']:.3f})")
ax.axhline(1.0, color="black", lw=0.8, ls=":")
ax.set_xlabel("k [h/Mpc]")
ax.set_ylabel(r"$P_{\rm ours}/P_{\rm Abacus}$")
ax.set_title("Force-resolution test: does higher res_pm close the Abacus gap?\n"
            "(z_init=99, z_final=0.1, N_p=6, mesh-only res_particle scaling)")
ax.legend(fontsize=9)
ax.set_ylim(0.4, 1.15)
fig.tight_layout()
fig.savefig("/global/u1/c/cjacobus/LocalPM/results/moving_mesh/abacus_res768_vs_384.png",
           dpi=140, bbox_inches="tight")
print("saved abacus_res768_vs_384.png")
