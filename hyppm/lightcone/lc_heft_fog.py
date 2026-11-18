"""the HEFT potential-width LOS dispersion (LH_HEFT_FOG_KIND = potential).

MOVED OUT OF `lightcone_hmc_mosaic.make_lc_chunk` verbatim (investigations/refactor_split_chunk.py, 2026-11-17: the first step of
splitting that closure, DIFFPM_REBUILD_PLAN.md section 3.2). `build` is called once per chunk model; its body is the former
`if HEFT and FOG_POT:` block. Arguments: g = the lightcone module (its globals, as they are at build time); late = a dict the caller fills
with names it defines after this block (read at trace time by the functions below); then the enclosing function's own values.
"""


def build(g, late, BOXL, L, ch, dep, heft_cen5_ck, heft_cen_ck, heft_w, n, pos_rsd):
    # the lightcone module's globals this block reads
    DT = g.DT; DX = g.DX; ENV = g.ENV; FOG_D0 = g.FOG_D0; FOG_POT = g.FOG_POT; FOG_W = g.FOG_W; HEFT = g.HEFT; M = g.M; PGD_KL = g.PGD_KL
    PGD_KS = g.PGD_KS; jax = g.jax; jnp = g.jnp; onp = g.onp
    from ..gravity import pgd as _PGDf
    _sdf = _PGDf.fit_kernel(DX, PGD_KL, PGD_KS)[0]
    _potL = M.sg.make_open_multilevel(_sdf, L)[1]["potential"]

    @jax.custom_vjp
    def fog_pot(r):
        return _potL(r)
    fog_pot.defvjp(lambda r: (_potL(r), None), lambda _r, g: (_potL(g),))     # K symmetric (zero padding): VJP = K g, no tape

    def _fog_sigma(xl, alpha):
        rho = dep(xl, jnp.ones((n, 1), DT) + 0.0 * xl[:1, :1]) * jnp.asarray(L ** 3 / n, DT) - 1.0
        ps = M.gather_multi(fog_pot(rho)[None].astype(DT), xl, L, BOXL, ch, M.PM_ORDER)[:, 0]
        return alpha * jnp.sqrt(FOG_W * jax.nn.softplus((ps - FOG_D0) / FOG_W) / 3.0)
    # LH_FOG_REMAT=0 (DEFAULT since 2026-11-16; =1 restores the checkpoint): no rematerialisation. Under jax.checkpoint the position VJP evaluates the width TWICE
    # (the forward sweep and again under the linearisation; XLA does not merge them): 180 of the paint VJP's 640 ms at C = 512. Without
    # it the only residuals kept are the band potential (L^3) and three per-particle arrays (~2 GiB at C = 512). Same arithmetic.
    fog_sigma = jax.checkpoint(_fog_sigma) if ENV.get("LH_FOG_REMAT", "0") == "1" else _fog_sigma   # rematerialised: no depth tape kept

    def _mix32(h):
        h = h ^ (h >> 16); h = h * jnp.uint32(0x85EBCA6B); h = h ^ (h >> 13); h = h * jnp.uint32(0xC2B2AE35)
        return h ^ (h >> 16)

    def fog_xi(obs):
        """frozen N(0, 1) draw per particle from its GLOBAL lattice coordinates (local lattice index - round(obs / dx)): the same in every
        tiling and every call (Box-Muller on two 32-bit hashes)."""
        idx = jnp.arange(n, dtype=jnp.int32)
        o = jnp.round(obs / DX).astype(jnp.int32)
        g = [(idx // (L * L) - o[0]), ((idx // L) % L - o[1]), (idx % L - o[2])]
        h0 = (g[0].astype(jnp.uint32) * jnp.uint32(73856093)) ^ (g[1].astype(jnp.uint32) * jnp.uint32(19349663)) ^ \
            (g[2].astype(jnp.uint32) * jnp.uint32(83492791))
        u1 = (_mix32(h0 ^ jnp.uint32(0x9E3779B9)).astype(jnp.float32) + 0.5) / 4294967296.0
        u2 = (_mix32(h0 ^ jnp.uint32(0x7F4A7C15)).astype(jnp.float32) + 0.5) / 4294967296.0
        return (jnp.sqrt(-2.0 * jnp.log(u1)) * jnp.cos(2.0 * onp.pi * u2)).astype(DT)

    def heft_pot_field(xl, pl, Dl, dL, p1, own, obs, alpha, coef=None):
        """the potential-FoG galaxy field: channels (coef None, (5, L^3)) or the combined field sum_n coef_n O_n (L^3)."""
        s, rh = pos_rsd(xl, pl, Dl, obs)
        s2 = s + (fog_sigma(xl, alpha) * fog_xi(obs))[:, None] * rh
        W = heft_w(dL, p1, Dl) * own.reshape(1, -1)
        if coef is None:
            return heft_cen5_ck(s2, W)
        return heft_cen_ck(s2, jnp.einsum("i,in->n", coef, W))
    # a name some configuration's branch never binds comes back as None (in the closure: an unbound local that path never touched)
    _loc = locals()
    return {_k: _loc.get(_k) for _k in ('fog_sigma', 'heft_pot_field')}
