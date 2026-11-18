"""lookup-table slope / interpolation of the lightcone tables r(D), a D'(D) (LH_RPRIME / LH_INTERP = lut).

MOVED OUT OF `lightcone_hmc_mosaic.make_lc_chunk` verbatim (investigations/refactor_split_chunk.py, 2026-11-17: the first step of
splitting that closure, DIFFPM_REBUILD_PLAN.md section 3.2). `build` is called once per chunk model; its body is the former
`if RPRIME_LUT or INTERP_LUT:` block. Arguments: g = the lightcone module (its globals, as they are at build time); late = a dict the caller fills
with names it defines after this block (read at trace time by the functions below); then the enclosing function's own values.
"""


def build(g, late, Dt, INTERP_LUT, RPRIME_LUT, T, _Dth, rt):
    # the lightcone module's globals this block reads
    DT = g.DT; jax = g.jax; jnp = g.jnp; onp = g.onp
    _D64, _r64 = onp.asarray(T["D"], onp.float64), onp.asarray(T["r"], onp.float64)
    _h = 0.45 * float(onp.diff(_D64).min())
    _nl = int(onp.ceil((_D64[-1] - _D64[0]) / _h)) + 3
    assert _h > 0 and _nl < 2 ** 22, ("r(D) table not strictly increasing or too fine for the slope LUT", _h, _nl)
    _lut = onp.clip(onp.searchsorted(_Dth, (_D64[0] + (onp.arange(_nl) - 1) * _h).astype(_Dth.dtype), "right") - 1, 0, len(_Dth) - 2)
    LUT_I = jnp.asarray(_lut, jnp.int32)
    LUT_D0, LUT_IH, NTAB = float(_D64[0]), 1.0 / _h, len(_Dth)
    SLOPE_T = (rt[1:] - rt[:-1]) / (Dt[1:] - Dt[:-1])        # jnp.interp's own df / dx per segment

    def rprime_lut(D):
        j = jnp.clip(jnp.floor((D - LUT_D0) * LUT_IH).astype(jnp.int32), 0, LUT_I.shape[0] - 1)
        i = LUT_I[j]
        i = i + (D >= Dt[jnp.minimum(i + 1, NTAB - 1)]).astype(jnp.int32)
        i = jnp.minimum(i, NTAB - 2)
        i = i + (D >= Dt[jnp.minimum(i + 1, NTAB - 1)]).astype(jnp.int32)
        i = jnp.minimum(i, NTAB - 2)
        return jnp.where((D >= Dt[0]) & (D <= Dt[-1]), SLOPE_T[i], 0.0).astype(DT)

    def _seg(D):
        j = jnp.clip(jnp.floor((D - LUT_D0) * LUT_IH).astype(jnp.int32), 0, LUT_I.shape[0] - 1)
        i = LUT_I[j]
        i = jnp.minimum(i + (D >= Dt[jnp.minimum(i + 1, NTAB - 1)]).astype(jnp.int32), NTAB - 2)
        return jnp.minimum(i + (D >= Dt[jnp.minimum(i + 1, NTAB - 1)]).astype(jnp.int32), NTAB - 2)

    def interp_lut(D, fp):
        """jnp.interp(D, Dt, fp) (same segment, same arithmetic: fp[i] + (D - Dt[i]) / (Dt[i + 1] - Dt[i]) * (fp[i + 1] - fp[i]), end values held)."""
        i = jax.lax.stop_gradient(_seg(jax.lax.stop_gradient(D)))
        f = fp[i] + ((D - Dt[i]) / (Dt[i + 1] - Dt[i])) * (fp[i + 1] - fp[i])
        return jnp.where(D < Dt[0], fp[0], jnp.where(D > Dt[-1], fp[-1], f))
    # a name some configuration's branch never binds comes back as None (in the closure: an unbound local that path never touched)
    _loc = locals()
    return {_k: _loc.get(_k) for _k in ('interp_lut', 'rprime_lut')}
