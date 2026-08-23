"""Free (no-GPU) extension of `diagnose_chunk_edge_profile.py`'s shell analysis, out to the full
local mesh's own center (dist up to floor(358/2)=179), reusing the ALREADY-SAVED
`chunkfull_512_seed1_{010,100}.npy` / `chunkfull_true_512_seed1_{010,100}.npy` arrays -- no new GPU
computation. Purpose: characterize the residual's own decay rate/functional form precisely enough
to predict, ANALYTICALLY, how much a wider buffer would help before spending any GPU time on
either a literal buffer-widen rerun or building the cheaper "wide particle sheet, fixed mesh"
optimization the user proposed.
"""
import numpy as onp

import multi_chunk_resolution_scan as mcrs

TAG = "512_seed1"
BUF_CELLS = 51
RES_SUB_CORE = 256
DX = 1000.0 / 512


def analyze(ix, iy, iz):
    delta_c_full = onp.load(mcrs.CACHE_DIR / f"chunkfull_{TAG}_{ix}{iy}{iz}.npy")
    true_full = onp.load(mcrs.CACHE_DIR / f"chunkfull_true_{TAG}_{ix}{iy}{iz}.npy")
    resid = delta_c_full - true_full
    n = resid.shape[0]

    ax = onp.arange(n)
    dist = onp.minimum(ax, n - 1 - ax)
    dist3 = onp.minimum(onp.minimum(dist[:, None, None] * onp.ones((1, n, n)),
                                    dist[None, :, None] * onp.ones((n, 1, n))),
                        dist[None, None, :] * onp.ones((n, n, 1)))

    print(f"\n=== chunk ({ix},{iy},{iz}): full shell profile out to center (dist in cells, "
         f"{DX:.4f} Mpc/h each) ===")
    rows = []
    for d in range(0, n // 2 + 1):
        mask = dist3 == d
        if mask.sum() == 0:
            continue
        m = float(resid[mask].mean())
        rows.append((d, m))
        if d <= 60 or d % 10 == 0 or d == n // 2:
            print(f"  dist={d:>3}  mpc={d*DX:>7.1f}  mean(resid)={m:>10.6f}")

    # Fit an exponential decay |resid| ~ A*exp(-d/L) to the tail (dist=56..BUF_CELLS+40, i.e.
    # inside what WOULD be the core region under the current buffer) to extrapolate.
    ds = onp.array([r[0] for r in rows])
    ms = onp.array([r[1] for r in rows])
    tail = (ds >= 56) & (ds <= 130) & (onp.abs(ms) > 1e-6)
    if tail.sum() > 5:
        logabs = onp.log(onp.abs(ms[tail]))
        A_fit = onp.polyfit(ds[tail], logabs, 1)
        slope, intercept = A_fit[0], A_fit[1]
        decay_length_cells = -1.0 / slope if slope < 0 else float("inf")
        print(f"  fitted decay length (dist={56}-{130} cells): {decay_length_cells:.1f} cells "
             f"= {decay_length_cells*DX:.1f} Mpc/h")
        for target_buf_mpc in (100, 150, 200, 300, 400):
            target_cells = target_buf_mpc / DX
            pred = onp.exp(intercept) * onp.exp(-target_cells / decay_length_cells)
            print(f"    predicted |mean(resid)| at buffer={target_buf_mpc} Mpc/h "
                 f"({target_cells:.0f} cells): {pred:.6f}")

    core_actual = resid[BUF_CELLS:BUF_CELLS + RES_SUB_CORE, BUF_CELLS:BUF_CELLS + RES_SUB_CORE,
                        BUF_CELLS:BUF_CELLS + RES_SUB_CORE]
    print(f"  actual core-region mean residual (buf=51 cells=100 Mpc/h): {core_actual.mean():.6f}")


def main():
    analyze(0, 1, 0)
    analyze(1, 0, 0)


if __name__ == "__main__":
    main()
