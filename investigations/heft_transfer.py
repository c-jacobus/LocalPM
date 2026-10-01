"""HEFT_FORWARD_MODEL.md v2 sec 5.4.1/5.4.2 -- the replacement metrics for the retired
`alpha_model/alpha_floor` and `D_i(k)`.

sec 5.4.1 (per-operator transfer/decorrelation): fit-free, target-free. For each operator i and
each k-shell,

    T_i(k) = sum_shell Re[d_i^model(k) conj(d_i^floor(k))] / sum_shell |d_i^floor(k)|^2
    r_i(k) = sum_shell Re[d_i^model conj(d_i^floor)] / sqrt(sum|d_i^model|^2 * sum|d_i^floor|^2)
    P_i^n(k) = P_i^model(k) - T_i(k)^2 * P_i^floor(k)     (decorrelated remainder)

sec 5.4.2 (composite transfer, frozen coefficients): b_i fit ONCE on the floor side only
(`fit_bi_floor_only`), then the SAME b_i are used to build both

    d_g^floor(k) = sum_i b_i^floor d_i^floor(k)
    d_g^model(k) = sum_i b_i^floor d_i^model(k)     # same b_i, NOT refit on the model side

and T(k)/r(k)/P_n(k) are computed between these two composite fields by the sec 5.4.1 formulas.
Refitting on the model side is exactly what made `alpha_ratio` span-invariant and `D_i(k)`
unidentified (sec 0) -- there is no fit anywhere in this module that touches the model side.

Every P(k)/cross-spectrum below carries this project's own established normalization,
`boxsize**3/res**6` (Session 3 fix 1; sec 11 "check every absolute power against a physical
scale") -- applied uniformly, per H0.8(c).

Shell sums are aggregated (summed/averaged over all modes in a k-bin) BEFORE any ratio is formed
(sec 11's "aggregate before ratioing" rule) -- T_i, r_i, and T, r are all ratios of already-binned
sums, never a per-mode ratio subsequently averaged.
"""
import numpy as onp


def shell_bin_edges(kmag, res):
    nbins = res // 4
    return onp.linspace(0, kmag.max(), nbins + 1)


def _bin_index(kmag, edges):
    return onp.digitize(kmag.ravel(), edges) - 1


def per_operator_transfer(d_floor_k, d_model_k, kmag, res, boxsize, names):
    """sec 5.4.1. Returns a list of per-k-bin dicts, one row per shell, with T_i/r_i/Pn_i for
    every operator in `names`, plus T_mean/T_std (the operator-mixing spread, sec 5.4.1's own
    `std_i(T_i(k))`)."""
    norm = boxsize ** 3 / res ** 6
    edges = shell_bin_edges(kmag, res)
    idx = _bin_index(kmag, edges)
    d_floor_flat = {n: d_floor_k[n].ravel() for n in names}
    d_model_flat = {n: d_model_k[n].ravel() for n in names}
    rows = []
    for b in range(len(edges) - 1):
        sel = idx == b
        n_modes = int(sel.sum())
        if n_modes < 1:
            continue
        k_mid = 0.5 * (edges[b] + edges[b + 1])
        row = dict(k=k_mid, n_modes=n_modes)
        Ts = []
        for name in names:
            df = d_floor_flat[name][sel]
            dm = d_model_flat[name][sel]
            P_floor = float(onp.mean(onp.abs(df) ** 2)) * norm
            P_model = float(onp.mean(onp.abs(dm) ** 2)) * norm
            cross = float(onp.mean((dm * onp.conj(df)).real)) * norm
            T_i = cross / P_floor if P_floor > 0 else onp.nan
            r_i = (cross / onp.sqrt(P_floor * P_model)
                  if P_floor > 0 and P_model > 0 else onp.nan)
            Pn_i = P_model - T_i ** 2 * P_floor if not onp.isnan(T_i) else onp.nan
            row[f"T_{name}"] = T_i
            row[f"r_{name}"] = r_i
            row[f"Pn_{name}"] = Pn_i
            row[f"Pfloor_{name}"] = P_floor
            row[f"Pmodel_{name}"] = P_model
            Ts.append(T_i)
        row["T_mean"] = float(onp.nanmean(Ts))
        row["T_std"] = float(onp.nanstd(Ts))
        rows.append(row)
    return rows


def fit_bi_floor_only(d_floor_k, d_t_floor_k, kmag, k_fit, names, pin=("O_1",)):
    """sec 5.4.2: constant b_i, FLOOR SIDE ONLY, b_1=1 pinned, normal equations over k<k_fit.
    Never called with model-side data -- there is no model-side fit anywhere in this module."""
    sel = (kmag > 0) & (kmag < k_fit)
    free = [n for n in names if n not in pin]
    y = d_t_floor_k[sel].copy()
    for p in pin:
        y = y - d_floor_k[p][sel]
    X = onp.stack([d_floor_k[n][sel] for n in free], axis=1)
    A = onp.real(X.conj().T @ X)
    v = onp.real(X.conj().T @ y)
    b_free = onp.linalg.solve(A, v)
    b = {p: 1.0 for p in pin}
    b.update(dict(zip(free, b_free)))
    return b


def composite_transfer(d_floor_k, d_model_k, b_frozen, kmag, res, boxsize, names):
    """sec 5.4.2: build d_g^floor/d_g^model with the SAME frozen b_i, then apply the sec 5.4.1
    formulas to the two composite fields (not per-operator)."""
    norm = boxsize ** 3 / res ** 6
    shape = d_floor_k[names[0]].shape
    dg_floor = onp.zeros(shape, dtype=complex)
    dg_model = onp.zeros(shape, dtype=complex)
    for name in names:
        b = b_frozen[name]
        dg_floor = dg_floor + b * d_floor_k[name]
        dg_model = dg_model + b * d_model_k[name]
    edges = shell_bin_edges(kmag, res)
    idx = _bin_index(kmag, edges)
    df_flat = dg_floor.ravel()
    dm_flat = dg_model.ravel()
    rows = []
    for b_ in range(len(edges) - 1):
        sel = idx == b_
        n_modes = int(sel.sum())
        if n_modes < 1:
            continue
        k_mid = 0.5 * (edges[b_] + edges[b_ + 1])
        df = df_flat[sel]
        dm = dm_flat[sel]
        P_floor = float(onp.mean(onp.abs(df) ** 2)) * norm
        P_model = float(onp.mean(onp.abs(dm) ** 2)) * norm
        cross = float(onp.mean((dm * onp.conj(df)).real)) * norm
        T = cross / P_floor if P_floor > 0 else onp.nan
        r = cross / onp.sqrt(P_floor * P_model) if P_floor > 0 and P_model > 0 else onp.nan
        P_n = P_model - T ** 2 * P_floor if not onp.isnan(T) else onp.nan
        rows.append(dict(k=k_mid, n_modes=n_modes, P_floor=P_floor, P_model=P_model,
                         T=T, r=r, P_n=P_n))
    return rows


def nearest_row(rows, k_target):
    return min(rows, key=lambda r: abs(r["k"] - k_target))


def _self_test():
    """Sanity checks before trusting this on real data: (1) floor vs itself gives T=1, r=1, Pn=0
    everywhere for both the per-operator and composite estimators; (2) a KNOWN coherent rescaling
    d_model = D0 * d_floor (D0 a real constant, the exact failure mode alpha_ratio was blind to)
    is correctly RECOVERED as T=D0 with Pn=0 -- this is the metric alpha_ratio could not compute,
    so it must pass here before being trusted on real data."""
    res = 8
    boxsize = 100.0
    rng = onp.random.default_rng(0)
    shape = (res, res, res // 2 + 1)
    names = ["A", "B"]
    d_floor_k = {n: (rng.normal(size=shape) + 1j * rng.normal(size=shape)) for n in names}

    kx = onp.fft.fftfreq(res)[:, None, None]
    ky = onp.fft.fftfreq(res)[None, :, None]
    kz = onp.fft.rfftfreq(res)[None, None, :]
    kmag = onp.sqrt(kx ** 2 + ky ** 2 + kz ** 2) * (2 * onp.pi * res / boxsize)

    # Test 1: floor vs itself.
    rows = per_operator_transfer(d_floor_k, d_floor_k, kmag, res, boxsize, names)
    for row in rows:
        for n in names:
            assert abs(row[f"T_{n}"] - 1.0) < 1e-10, row
            assert abs(row[f"r_{n}"] - 1.0) < 1e-10, row
            assert abs(row[f"Pn_{n}"]) < 1e-8, row
    b_frozen = {"A": 1.3, "B": -0.7}
    crows = composite_transfer(d_floor_k, d_floor_k, b_frozen, kmag, res, boxsize, names)
    for row in crows:
        assert abs(row["T"] - 1.0) < 1e-10, row
        assert abs(row["P_n"]) < 1e-8, row

    # Test 2: a coherent rescaling alpha_ratio was blind to -- T_i must recover D0 exactly.
    D0 = 0.37
    d_model_k = {n: D0 * d_floor_k[n] for n in names}
    rows2 = per_operator_transfer(d_floor_k, d_model_k, kmag, res, boxsize, names)
    for row in rows2:
        for n in names:
            assert abs(row[f"T_{n}"] - D0) < 1e-10, (row, D0)
            assert abs(row[f"r_{n}"] - 1.0) < 1e-10, row
            assert abs(row[f"Pn_{n}"]) < 1e-6, row
    crows2 = composite_transfer(d_floor_k, d_model_k, b_frozen, kmag, res, boxsize, names)
    for row in crows2:
        assert abs(row["T"] - D0) < 1e-10, row
        assert abs(row["P_n"]) < 1e-6, row

    # Test 3: pure decorrelated noise added -- T stays ~1 (noise is zero-mean, uncorrelated with
    # floor) and P_n picks up (close to) the injected noise power, not folded into T.
    noise_scale = 2.0
    noise = {n: noise_scale * (rng.normal(size=shape) + 1j * rng.normal(size=shape)) for n in names}
    d_model_k3 = {n: d_floor_k[n] + noise[n] for n in names}
    rows3 = per_operator_transfer(d_floor_k, d_model_k3, kmag, res, boxsize, names)
    T_A = onp.array([row["T_A"] for row in rows3])
    assert abs(onp.mean(T_A) - 1.0) < 0.15, T_A  # noise uncorrelated with floor -> T~1 on average

    print("heft_transfer._self_test: ALL PASS")


if __name__ == "__main__":
    _self_test()
