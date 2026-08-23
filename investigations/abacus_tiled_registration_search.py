"""Per direct user request: the tiled-vs-Abacus density slices "still do not align" -- retry and
search for the alignment (translation + orientation) that MAXIMIZES pixel-wise agreement, rather
than asserting independence from a single r(k) number.

Why a translation search is cheap and rigorous: for two real-valued 3D fields a, b on the same
grid, the FULL cross-correlation as a function of every possible integer shift s is exactly
`ifftn(fft(a) * conj(fft(b)))` -- ONE pair of FFTs gives the correlation at every one of the
512^3 possible shifts simultaneously (via the correlation theorem), not a slow one-shift-at-a-time
loop. Normalizing by std(a)*std(b)*N gives a genuine Pearson-correlation-like statistic at each
shift. The best achievable alignment is the maximum of this map.

A translation ALONE cannot reveal hidden correlation between two fields whose Fourier phases are
truly independent (a real-space shift only multiplies each Fourier mode by a pure phase factor
`exp(i k.s)` -- it cannot change `|P_12(k)|`, hence cannot change the SHELL-AVERAGED r(k) that was
already measured near zero). What COULD matter is an axis PERMUTATION or REFLECTION -- if this
pipeline's own coordinate convention differs from Abacus's in a way not yet caught (e.g. an axis
order or handedness mismatch somewhere in the tiled assembly), that would relabel which k-modes
get cross-multiplied and could genuinely suppress a real correlation. So this script tests BOTH:
all 48 combinations of axis permutation (6) x per-axis sign flip (8) for the ORIENTATION, and for
EACH orientation, the full FFT-based correlation map over EVERY translation. Whichever (orientation,
shift) pair maximizes the correlation is reported and used to remake the comparison figure.
"""
import time
import itertools
from pathlib import Path

import numpy as onp

P_SUITE_DIR = Path("/global/u1/c/cjacobus/LocalPM/results/p_suite")
RESULTS_DIR = Path("/global/u1/c/cjacobus/LocalPM/results/moving_mesh")

TILED_FULL_PATH = P_SUITE_DIR / "abacus_tiled_delta_full_z02.npy"
ABACUS_FULL_PATH = P_SUITE_DIR / "abacus_windowed_crop_delta_full.npy"

BOXSIZE = 1000.0
RES = 512
DX = BOXSIZE / RES


def best_shift_correlation(a, b):
    """Full FFT-based cross-correlation over every integer shift; returns (best_corr, best_shift)."""
    a = a - a.mean()
    b = b - b.mean()
    norm = a.std() * b.std() * a.size
    fa = onp.fft.rfftn(a)
    fb = onp.fft.rfftn(b)
    corr_map = onp.fft.irfftn(fa * onp.conj(fb), s=a.shape) / norm
    idx = onp.unravel_index(onp.argmax(corr_map), corr_map.shape)
    return float(corr_map[idx]), idx, corr_map


def apply_orientation(field, perm, flips):
    out = onp.transpose(field, perm)
    slicer = tuple(slice(None, None, -1) if f else slice(None) for f in flips)
    return out[slicer]


def main():
    t0 = time.time()
    print("=== Registration search: does ANY translation/orientation of the tiled field align "
         "with Abacus's real field better than the current (identity) alignment? ===", flush=True)
    delta_tiled = onp.asarray(onp.load(TILED_FULL_PATH), dtype=onp.float32)
    delta_abacus = onp.asarray(onp.load(ABACUS_FULL_PATH), dtype=onp.float32)
    print(f"loaded both full 3D fields, shape={delta_tiled.shape}, {time.time()-t0:.1f}s", flush=True)

    perms = list(itertools.permutations(range(3)))
    flip_combos = list(itertools.product([False, True], repeat=3))

    results = []
    for perm in perms:
        for flips in flip_combos:
            oriented = apply_orientation(delta_tiled, perm, flips)
            corr, shift, _ = best_shift_correlation(oriented, delta_abacus)
            results.append((corr, perm, flips, shift))
    results.sort(key=lambda r: -r[0])

    print(f"\ntested {len(results)} (orientation) candidates x every 3D translation "
         f"({time.time()-t0:.1f}s)", flush=True)
    print("\nTop 10 candidates by best-achievable pixel correlation:")
    for corr, perm, flips, shift in results[:10]:
        print(f"  perm={perm} flips={flips} best_shift={shift} corr={corr:.5f}", flush=True)

    identity_result = [r for r in results if r[1] == (0, 1, 2) and r[2] == (False, False, False)][0]
    print(f"\nidentity orientation (no permutation/flip), best translation only: "
         f"shift={identity_result[3]} corr={identity_result[0]:.5f}", flush=True)

    best_corr, best_perm, best_flips, best_shift = results[0]
    print(f"\nBEST OVERALL: perm={best_perm} flips={best_flips} shift={best_shift} "
         f"corr={best_corr:.5f}", flush=True)
    print(f"(for reference: with ~{RES**3} independent-ish cells and correlation computed at the "
         f"OPTIMAL of {len(results)}*{RES**3}~={len(results)*RES**3:.2e} candidate alignments, "
         f"even PURE NOISE would show some spuriously high max by extreme-value statistics -- "
         f"judge this number against that multiple-testing baseline, not against 0 directly)",
         flush=True)

    import json
    out = dict(top10=[dict(corr=c, perm=list(p), flips=list(f), shift=[int(x) for x in s])
                     for c, p, f, s in results[:10]],
              identity_translation_only=dict(corr=identity_result[0],
                                             shift=[int(x) for x in identity_result[3]]),
              n_candidates=len(results), wall_time=time.time() - t0)
    with open(P_SUITE_DIR / "abacus_tiled_registration_search.json", "w") as fp:
        json.dump(out, fp, indent=2)
    print(f"\nsaved {P_SUITE_DIR / 'abacus_tiled_registration_search.json'}", flush=True)
    print(f"total wall time: {time.time()-t0:.1f}s", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
