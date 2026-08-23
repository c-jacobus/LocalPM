"""Collects per-chunk timing from the fast-pipeline's own saved npz fields (t_ic, t_dyn, t_sel,
t_excl_ic, wall_time_s) across all 25 chunks of the 5x5x1 sweep, and prints a markdown table."""
import numpy as onp

from lightcone_extract import CACHE_DIR, N_CHUNKS_PER_AXIS

TAG = "fast"


def collect():
    rows = []
    for ix in range(N_CHUNKS_PER_AXIS):
        for iy in range(N_CHUNKS_PER_AXIS):
            p = CACHE_DIR / f"chunk_{ix}_{iy}_lightcone_{TAG}.npz"
            with onp.load(p) as d:
                rows.append(dict(
                    ix=ix, iy=iy, a_end=float(d["a_end"]),
                    r_min=float(d["r_min"]), r_max=float(d["r_max"]),
                    t_ic=float(d["t_ic"]), t_dyn=float(d["t_dyn"]), t_sel=float(d["t_sel"]),
                    t_excl_ic=float(d["t_excl_ic"]), wall_time_s=float(d["wall_time_s"]),
                    frac_crossed=float(onp.mean(d["crossed_full"])),
                ))
    return rows


if __name__ == "__main__":
    rows = collect()
    rows.sort(key=lambda r: (r["ix"], r["iy"]))

    print("| chunk (ix,iy) | a_end | r range [Mpc/h] | IC load+extract (s) | dynamics (s) | "
         "selection (s) | total excl. IC (s) | wall total (s) |")
    print("|---|---|---|---|---|---|---|---|")
    for r in rows:
        print(f"| ({r['ix']},{r['iy']}) | {r['a_end']:.4f} | "
             f"[{r['r_min']:.0f},{r['r_max']:.0f}] | {r['t_ic']:.1f} | {r['t_dyn']:.1f} | "
             f"{r['t_sel']:.1f} | {r['t_excl_ic']:.1f} | {r['wall_time_s']:.1f} |")

    t_ic = onp.array([r["t_ic"] for r in rows])
    t_dyn = onp.array([r["t_dyn"] for r in rows])
    t_sel = onp.array([r["t_sel"] for r in rows])
    t_excl = onp.array([r["t_excl_ic"] for r in rows])
    t_wall = onp.array([r["wall_time_s"] for r in rows])

    print()
    print(f"n_chunks={len(rows)}")
    print(f"IC load+extract:  mean={t_ic.mean():.1f}s  min={t_ic.min():.1f}s  max={t_ic.max():.1f}s")
    print(f"dynamics:         mean={t_dyn.mean():.1f}s  min={t_dyn.min():.1f}s  max={t_dyn.max():.1f}s")
    print(f"selection:        mean={t_sel.mean():.1f}s  min={t_sel.min():.1f}s  max={t_sel.max():.1f}s")
    print(f"total excl. IC:   mean={t_excl.mean():.1f}s  min={t_excl.min():.1f}s  max={t_excl.max():.1f}s")
    print(f"wall total:       mean={t_wall.mean():.1f}s  min={t_wall.min():.1f}s  max={t_wall.max():.1f}s")
    print(f"sum wall_time_s across all 25 (serial-equivalent): {t_wall.sum():.1f}s "
         f"({t_wall.sum()/60:.1f} min)")
