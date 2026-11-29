"""the convolution-shaped force (LH_FORCE = convf / pyr): deposit, multilevel short range, far field + B_k, explicit transposes.

MOVED OUT OF `lightcone_hmc_mosaic.make_lc_chunk` verbatim (investigations/refactor_split_chunk.py, 2026-11-17: the first step of
splitting that closure, DIFFPM_REBUILD_PLAN.md section 3.2). `build` is called once per chunk model; its body is the former
`if CONVF:` block. Arguments: g = the lightcone module (its globals, as they are at build time); late = a dict the caller fills
with names it defines after this block (read at trace time by the functions below); then the enclosing function's own values.
"""


def build(g, late, CH, CONVF, G, Lp, PYR, R, nwin, s0, src):
    # the lightcone module's globals this block reads
    DI = g.DI; DT = g.DT; DX = g.DX; ENV = g.ENV; FC = g.FC; FORCE = g.FORCE; GR = g.GR; HCW = g.HCW; HF4 = g.HF4; M = g.M; NP = g.NP; PG = g.PG
    jax = g.jax; jnp = g.jnp; onp = g.onp
    assert G > 0, "LH_FORCE=convf / pyr needs the open tile (CH_GHOST > 0)"
    assert FORCE != "pyr" or CH["MF"] == 2, (FORCE, CH["MF"])      # the convf family on a 2x mesh IS the pyramid
    from hyppm.gravity.split import multilevel_conv as MLC
    NF, PADF = FC * nwin, FC * HCW                    # padded fine mesh: coarse node i at fine FC i (the force window's frame)
    assert NF == Lp + 2 * PADF, (NF, Lp)
    SIG_A = 2.0 * DX                                  # anti-alias Gaussian before the F = 4 restriction
    # EXPERIMENT switches (2026-11-18, "how many kernels do we need": PM_CONVOLUTION_DESIGN.md "Kernel count"); defaults = the gated sets.
    # LH_FAR_QUAD=panels:nodes -- the far field's Gauss-Legendre rule per octave (2:2 = 4 Gaussians per octave); LH_SR_TOL -- the
    # short-range Gaussian-sum fit tolerance (1e-3: 7 terms at 1x, 10 at 2x).
    _fq = [float(v) for v in ENV.get("LH_FAR_QUAD", "2:2").split(":")]
    _srtol = float(ENV.get("LH_SR_TOL", 1e-3))
    _Sg, _Wg = MLC.tail_gaussians(float(onp.sqrt((1.8 * FC * DX) ** 2 - SIG_A ** 2)), nwin * FC * DX, _fq[0], int(_fq[1]))
    # LH_FAR_FREE=N / LH_SR_FREE=N: N Gaussians with FREE widths (investigations/convf_kernel_count.py -> results/convf_kernel_count.json)
    _kc = None
    if ENV.get("LH_FAR_FREE", "") or ENV.get("LH_SR_FREE", ""):
        import json as _json
        from pathlib import Path as _Path
        _kc = _json.load(open(_Path(__file__).resolve().parents[2] / "results" / "convf_kernel_count.json"))
    if ENV.get("LH_FAR_FREE", ""):
        _e = _kc[f"far{nwin}_free_{int(ENV['LH_FAR_FREE'])}"]
        _Sg, _Wg = onp.asarray(_e["sigmas"]), onp.asarray(_e["weights"])
    _Sg = M.sg.soft_widths(_Sg, DX / CH["MF"])                  # SR_SOFT (opt-in): the long range smoothed like the short range
    far, far_info = MLC.make(nwin, FC * DX, _Sg, _Wg)
    if PYR:
        from hyppm.gravity.split import pyramid_sr as PYM
        Lm = CH["Lm"]
        _sd2, _ = M.sg.fit_kernel_potential(1.8 * 2, DX / 2, tol=_srtol)
        pyr_force, pyr_info = PYM.make_fast(_sd2, Lm, s_r=float(ENV.get("LH_PYR_SR", 1.2)))
        assert pyr_info["halos"][1] == FC * HCW, (pyr_info["halos"], FC * HCW)   # level 1 = the lattice mesh = prolong(w)'s NF^3
    else:
        _sd, _ = M.sg.fit_kernel_potential(1.8, DX, tol=_srtol)
        if ENV.get("LH_SR_FREE", ""):
            _e = _kc[f"x1_free_{int(ENV['LH_SR_FREE'])}"]
            assert abs(DX - 1.953125) < 1e-6, "the free short-range sets were fitted at dx = 1.953"
            _sd, _ = M.sg.fit_kernel_potential(1.8, DX, tol=_srtol, sig_coef=(onp.asarray(_e["sigmas_over_h"]) * DX, onp.asarray(_e["weights"])))
        _, _si = M.sg.make_open_multilevel(_sd, Lp)
        sr_pot, sr_der = _si["potential"], _si["deriv"]
    GDL, GDF, BOXLp, BOXF = G * DX, (G + PADF) * DX, Lp * DX, NF * DX
    SRCJ = jnp.asarray(src, DT)
    chs = int(ENV.get("LH_CONVF_CHUNK", 2 ** 21))       # particles per scan chunk of the XLA deposit / gather-VJP paths (2026-11-28: a setting)
    C4 = (1.0 / 12, -8.0 / 12, 0.0, 8.0 / 12, -1.0 / 12)
    E4 = Lp + 2 * HF4

    # ---- LH_PP (opt-in, 2026-11-21; P3M_HALO_CORRECTION_DESIGN.md sec 14): the P3M pair correction (hyppm/gravity/p3m.py) added to the 1x
    # convf force at the step's midpoint -- every evolved particle inside the lattice frame, all pairs within r_cut, C^1 Hermite Delta_F of
    # THIS operator's measured mesh pair force (results/pp_pairforce_dx{DX}.json, pp_phase0_pairforce.py). A kick that depends only on
    # x_mid, so the reversible adjoint stays exact; its VJP is the kernel's exact derivative. "1" = eps 0.15 dx, r_cut 2 dx (sec 14.9);
    # "eps:rcut" in units of dx. Pinned per run (pm_order.json "pp", stamped explicitly as "eps:rcut").
    PP = str(ENV.get("LH_PP", "0"))
    pp_force = None
    if PP not in ("", "0"):
        # (2026-11-21) also on the 2x mesh (the pyramid force): its own measured table (pp_pairforce_tile.py -> ..._mf2.json) and a shorter
        # cut, since the 2x mesh reaches Newton within ~1.5 dx (DIFFPM_DESIGN.md 16.8)
        MF_ = int(CH["MF"])
        assert ENV.get("LH_BWD_FCACHE", "0") != "1", "LH_PP with LH_BWD_FCACHE: the cached-field backward has no pair term"
        from pathlib import Path as _Pth
        from hyppm.gravity import pp as _PPM, p3m as _P3M
        # "1" = eps 0.15 dx, r_cut 2 dx since 2026-11-21 (sec 14.9: more haloes than 0.1 dx AND an exact adjoint as tame as the mesh's)
        _eps_dx, _rc_dx = ((0.15, 2.0) if MF_ == 1 else (0.15, float(ENV.get("LH_PP_RCUT2X", 1.5)))) if PP == "1" else tuple(float(v) for v in PP.split(":"))
        _tabf = _Pth(__file__).resolve().parents[2] / "results" / (f"pp_pairforce_dx{DX:.4f}.json" if MF_ == 1 else f"pp_pairforce_dx{DX:.4f}_mf{MF_}.json")
        assert _tabf.exists(), (f"LH_PP: no measured pair table for dx = {DX:.4f} at MF {MF_} ({_tabf}; make it with "
                                + ("pp_phase0_pairforce.py)" if MF_ == 1 else "pp_pairforce_tile.py)"))
        _r_ext, _dF_ext, _rc, _ = _PPM.load_table(_tabf, _eps_dx * DX, r_cut=_rc_dx * DX)
        # LH_PP_GRAD=eps (in dx; opt-in): the pair term's ADJOINT from the pair kernel at that softening (the forward keeps its own) --
        # a smoothed surrogate gradient for the stiff forward (sec 14.3); unset = the exact adjoint
        _ge = ENV.get("LH_PP_GRAD", "")
        _gt = None
        if _ge:
            _rb, _db, _, _ = _PPM.load_table(_tabf, float(_ge) * DX, r_cut=_rc_dx * DX)
            _gt = (_rb, _db)
        # LH_PP_GW=w:r1:r2 (in dx; opt-in, 2026-11-22, DIFFPM_DESIGN.md sec 17): the LEVEL-WEIGHTED adjoint -- the pair term decomposed by
        # separation with a smooth partition of unity in r, and the adjoint of the TIGHT level (r < r1) scaled by w, ramping (smoothstep)
        # to the exact adjoint at r2. The forward is the exact pair force; the gradient is a surrogate (w = 1: exact). The tight pairs of
        # bound halo cores are where the exact adjoint's chaotic growth lives (sec 14.3: eps 0.1 dx).
        _gw = ENV.get("LH_PP_GW", "")
        if _gw:
            assert not _ge, "LH_PP_GW and LH_PP_GRAD are alternatives"
            _w, _r1, _r2 = (float(v) for v in _gw.split(":"))
            _t = onp.clip((_r_ext / DX - _r1) / max(_r2 - _r1, 1e-9), 0.0, 1.0)
            _W = _w + (1.0 - _w) * _t * _t * (3 - 2 * _t)
            _gt = (_r_ext, _dF_ext * _W)
        _p3 = _P3M.make_p3m(_r_ext, _dF_ext, _rc, float(BOXLp), grad_table=_gt)

        def pp_force(x_mid):
            xm = x_mid + GDL
            inside = jnp.all((xm >= 0.0) & (xm < BOXLp), axis=-1)
            pos = jnp.where(inside[:, None], xm, 0.5 * BOXLp)
            return _p3(pos.astype(jnp.float32), jax.lax.stop_gradient(inside.astype(jnp.float32))).astype(DT)

        def pp_vjp(x_mid, ct):
            """the VJP of pp_force at x_mid alone (no forward kernel): pos = where(inside, x_mid + GDL, const) passes ct's position
            cotangent through on the inside particles only."""
            xm = x_mid + GDL
            inside = jnp.all((xm >= 0.0) & (xm < BOXLp), axis=-1)
            pos = jnp.where(inside[:, None], xm, 0.5 * BOXLp)
            g = _p3.vjp_only(pos.astype(jnp.float32), inside.astype(jnp.float32), ct.astype(jnp.float32)).astype(DT)
            return jnp.where(inside[:, None], g, 0.0)
        if DI.RANK == 0:
            print(f"[build] LH_PP (MF {MF_}): P3M pair correction eps {_eps_dx:g} dx ({_eps_dx * DX:.3f} Mpc/h), r_cut {_rc_dx:g} dx, table {_tabf.name}, "
                  f"frame {float(BOXLp):.1f} Mpc/h; adjoint {('level-weighted ' + _gw) if _gw else ('exact' if not _ge else 'softened to eps ' + _ge + ' dx')}", flush=True)

    def dep_nf(xl, gpos):
        """evolved particles (local frame) inside the NF mesh + the ghost shell (Lp mesh frame), one CIC/TSC deposit on NF^3."""
        xm = xl + GDF
        ins = jnp.all((xm >= 0.0) & (xm < BOXF), axis=-1)
        pos = jnp.concatenate([jnp.where(ins[:, None], xm, 0.5 * BOXF), gpos + PADF * DX])
        w = jnp.concatenate([ins.astype(DT), jnp.ones(gpos.shape[0], DT)])[:, None]
        return M.scatter_multi_scan(pos, w, NF, BOXF, chs, M.PM_ORDER)[0].reshape((NF,) * 3)

    def RS_raw(m):
        return GR(m, SIG_A, DX, FC)

    def M1():
        """the fixed uniform background (1 on the lattice + ghost cells), built in-graph (a baked NF^3 constant is ~1 GiB at
        C = 512). It cancels between the evolved term and B_k in exact arithmetic; subtracting it BEFORE the far convolution
        keeps float32 from turning the scatter's summation-order noise into force noise (PM_CONVOLUTION_DESIGN.md "Gradient")."""
        return jnp.zeros((NF,) * 3, DT).at[PADF:PADF + Lp, PADF:PADF + Lp, PADF:PADF + Lp].set(1.0)

    def D4(f, a):                                    # periodic 4th-order derivative (rolls); its transpose is -D4
        return sum(cj * jnp.roll(f, -(j - 2), a) for j, cj in enumerate(C4) if cj != 0.0) / DX

    def field_lin(m, Bk):
        """(background-subtracted deposit m (NF^3), B_k (nwin^3)) -> the 3-component force on the Lp mesh (short + long)."""
        return field_from(*field_parts(m, Bk))

    def field_parts(m, Bk):
        """the expensive, cacheable half of field_lin: (short-range potential u on Lp^3, total coarse potential w on nwin^3)."""
        return sr_pot(m[PADF:PADF + Lp, PADF:PADF + Lp, PADF:PADF + Lp].astype(DT)), Bk + far(RS_raw(m)).astype(DT)

    def field_from(u, w):
        fine = M.lr.prolong_lagrange(w, FC, 5)[s0:s0 + E4, s0:s0 + E4, s0:s0 + E4]
        return jnp.stack([sr_der(u, a).astype(DT) - D4(fine, a)[HF4:-HF4, HF4:-HF4, HF4:-HF4].astype(DT) for a in range(3)])

    def field_lin_T(Gc):
        """the explicit transpose of field_lin (no residuals): short range pot^T = pot, der^T = -der, crop^T = embed; long range
        (-crop D4 crop prolong)^T = F^3 restrict embed D4 embed, far^T = far, RS^T = gaussian prolong / F^3."""
        us = sr_pot(sum(-sr_der(Gc[a], a) for a in range(3)).astype(DT))
        m_sr = jnp.zeros((NF,) * 3, DT).at[PADF:PADF + Lp, PADF:PADF + Lp, PADF:PADF + Lp].set(us)
        Ge = sum(D4(jnp.zeros((E4,) * 3, DT).at[HF4:-HF4, HF4:-HF4, HF4:-HF4].set(Gc[a]), a) for a in range(3))
        fb = jnp.zeros((NF,) * 3, DT).at[s0:s0 + E4, s0:s0 + E4, s0:s0 + E4].set(Ge)
        wb = (FC ** 3) * M.lr.restrict_lagrange(fb, FC, 5)
        rb = far(wb).astype(DT)
        m_lr = (PG(rb, FC, SIG_A, DX) / FC ** 3).astype(DT)
        return m_sr + m_lr, wb

    @jax.custom_vjp
    def field(m, Bk):
        return field_lin(m, Bk)
    field.defvjp(lambda m, Bk: (field_lin(m, Bk), None), lambda _r, Gc: field_lin_T(Gc))

    # ---- DRAFT (2026-11-09, user: "try to speed up PGD-in loop in drafts"), LH_PGD_FUSE=1 (opt-in, 1x convf, LH_PGD_KIND=loop): the in-loop
    # PGD force FUSED into the convf field -- u = sr_pot(m) + g P(m) on the same core deposit, ONE derivative of the sum (the PGD fit uses the
    # same band-limited taps), ONE gather -- instead of pgd_force's own deposit, derivative passes and 3-channel gather. P = the PGD Gaussian
    # sum (multilevel with LH_PGD_ML=1: the wide Gaussians on coarse levels, as the short range). Density: the convf deposit (evolved + ghost
    # shell) where late["pgd_force"] used the evolved particles only (differs in the ghost layer only). Explicit transpose: us gains g P(v), and
    # dU/dg = <m_core, P(v)> (P symmetric), v = -sum_a der(Gc_a). LH_PGD_SKIP0=1: P skipped (lax.cond) on the steps where g = 0.
    def _mc(m):
        return m[PADF:PADF + Lp, PADF:PADF + Lp, PADF:PADF + Lp].astype(DT)

    def field_g_lin(m, Bk, g):
        mc = _mc(m)
        u = sr_pot(mc)
        pp = (jax.lax.cond(g != 0, lambda: late["pgd_pot"](mc), lambda: jnp.zeros_like(mc)) if late["PGD_SKIP0"] else late["pgd_pot"](mc))
        u = u + g.astype(DT) * pp.astype(DT)
        w = Bk + far(RS_raw(m)).astype(DT)
        fine = M.lr.prolong_lagrange(w, FC, 5)[s0:s0 + E4, s0:s0 + E4, s0:s0 + E4]
        return jnp.stack([sr_der(u, a).astype(DT) - D4(fine, a)[HF4:-HF4, HF4:-HF4, HF4:-HF4].astype(DT) for a in range(3)])

    @jax.custom_vjp
    def field_g(m, Bk, g):
        return field_g_lin(m, Bk, g)

    def _field_g_bwd(res, Gc):
        mc, g = res                                     # the CORE deposit only (Lp^3), not the padded NF^3 mesh
        v = sum(-sr_der(Gc[a], a) for a in range(3)).astype(DT)
        pv = (jax.lax.cond(g != 0, lambda: late["pgd_pot"](v), lambda: jnp.zeros_like(v)) if late["PGD_SKIP0"] else late["pgd_pot"](v)).astype(DT)
        us = sr_pot(v) + g.astype(DT) * pv
        m_sr = jnp.zeros((NF,) * 3, DT).at[PADF:PADF + Lp, PADF:PADF + Lp, PADF:PADF + Lp].set(us)
        Ge = sum(D4(jnp.zeros((E4,) * 3, DT).at[HF4:-HF4, HF4:-HF4, HF4:-HF4].set(Gc[a]), a) for a in range(3))
        fb = jnp.zeros((NF,) * 3, DT).at[s0:s0 + E4, s0:s0 + E4, s0:s0 + E4].set(Ge)
        wb = (FC ** 3) * M.lr.restrict_lagrange(fb, FC, 5)
        rb = far(wb).astype(DT)
        m_lr = (PG(rb, FC, SIG_A, DX) / FC ** 3).astype(DT)
        dg = jnp.sum(mc.astype(jnp.float64) * pv.astype(jnp.float64)).astype(g.dtype)
        return m_sr + m_lr, wb, dg
    field_g.defvjp(lambda m, Bk, g: (field_g_lin(m, Bk, g), (_mc(m), g)), _field_g_bwd)

    def accel_g(x_mid, gpos, Bk, gg):
        m = dep_nf(x_mid, gpos)
        F = field_g(m - M1(), Bk, jnp.asarray(gg, DT))
        xm = x_mid + GDL
        inside = jnp.all((xm >= 0.0) & (xm < BOXLp), axis=-1)
        pos = jnp.where(inside[:, None], xm, 0.5 * BOXLp)
        A = M.gather_multi(F, pos, Lp, BOXLp, chs, M.PM_ORDER) * inside[:, None].astype(DT)
        return A if pp_force is None else A + pp_force(x_mid)

    def dep_fine(xl, gpos):
        """MF = 2: evolved particles inside the Lp mesh + the ghost shell, one CIC/TSC deposit on the fine Lm^3 mesh, minus 1."""
        xm = xl + GDL
        ins = jnp.all((xm >= 0.0) & (xm < BOXLp), axis=-1)
        gin = jnp.all((gpos >= 0.0) & (gpos < BOXLp), axis=-1)
        pos = jnp.concatenate([jnp.where(ins[:, None], xm, 0.5 * BOXLp), jnp.where(gin[:, None], gpos, 0.5 * BOXLp)])
        w = jnp.concatenate([ins, gin]).astype(DT)[:, None]
        return M.scatter_multi_scan(pos, w, Lm, BOXLp, chs, M.PM_ORDER)[0].reshape((Lm,) * 3) * 8.0 - 1.0

    # LH_PYR_PERCOMP=1 (default, 2026-11-04 memory audit item 1): the force ONE COMPONENT AT A TIME -- the fine potential U once, then
    # per axis its derivative and a one-channel gather, sequenced by optimization barriers so only one fine force component is ever
    # alive (C = 512: the 3-component fine force was 18.5 GiB and the 3-channel gather's own temp 18.7 GiB). Same arithmetic; 0 = the
    # 3-component force + one 3-channel gather.
    PERCOMP = ENV.get("LH_PYR_PERCOMP", "1") == "1"
    # LH_PYR_DG=1 (default, 2026-11-04 memory audit (a)): the per-axis derivative + gather as ONE custom VJP that accumulates the
    # U-cotangent in place (pyramid_sr.make_deriv_gather); 0 = autodiff of the per-axis pieces (one full U-cotangent per axis)
    PYR_DG = PERCOMP and ENV.get("LH_PYR_DG", "1") == "1"
    if PYR:
        from hyppm import paint_gather as _PGm
        pyr_dg = pyr_info["make_deriv_gather"](
            lambda F_, p_: M.gather_multi(F_[None].astype(DT), p_, Lm, BOXLp, chs, M.PM_ORDER)[:, 0],
            lambda F_, p_, c_: _PGm.gather_pos_vjp(F_[None].astype(DT), p_, c_[:, None], Lm, BOXLp, chs, M.PM_ORDER),
            lambda p_, c_: M.scatter_multi_scan(p_, c_[:, None].astype(DT), Lm, BOXLp, chs, M.PM_ORDER)[0].reshape((Lm,) * 3))

    def accel_pyr(x_mid, gpos, Bk):
        w = Bk + farRS(dep_nf(x_mid, gpos) - M1())
        xm = x_mid + GDL
        inside = jnp.all((xm >= 0.0) & (xm < BOXLp), axis=-1)
        pos = jnp.where(inside[:, None], xm, 0.5 * BOXLp)
        ext_ = -M.lr.prolong_lagrange(w, FC, 5).astype(DT)
        if not PERCOMP:
            F = pyr_force(dep_fine(x_mid, gpos), ext_)
            return M.gather_multi(F.astype(DT), pos, Lm, BOXLp, chs, M.PM_ORDER) * inside[:, None].astype(DT)
        U = pyr_info["potential_cv"](dep_fine(x_mid, gpos), ext_)
        if PYR_DG:                                      # memory audit (a): derivative + gather under ONE custom VJP
            return pyr_dg(U, pos) * inside[:, None].astype(DT)
        cols = []
        for a in range(3):
            Fa = pyr_info["deriv_cv"][a](U)
            ca = M.gather_multi(Fa[None].astype(DT), pos, Lm, BOXLp, chs, M.PM_ORDER)[:, 0]
            cols.append(ca)
            if a < 2:
                U, ca = jax.lax.optimization_barrier((U, ca))
                cols[-1] = ca
        return jnp.stack(cols, -1) * inside[:, None].astype(DT)

    def accel_mesh(x_mid, gpos, Bk):
        if PYR:
            return accel_pyr(x_mid, gpos, Bk)
        m = dep_nf(x_mid, gpos)
        F = field(m - M1(), Bk)
        xm = x_mid + GDL
        inside = jnp.all((xm >= 0.0) & (xm < BOXLp), axis=-1)
        pos = jnp.where(inside[:, None], xm, 0.5 * BOXLp)
        return M.gather_multi(F, pos, Lp, BOXLp, chs, M.PM_ORDER) * inside[:, None].astype(DT)

    def accel(x_mid, gpos, Bk):
        A = accel_mesh(x_mid, gpos, Bk)
        return A if pp_force is None else A + pp_force(x_mid)

    def gat_F(F, x_mid):
        xm = x_mid + GDL
        inside = jnp.all((xm >= 0.0) & (xm < BOXLp), axis=-1)
        pos = jnp.where(inside[:, None], xm, 0.5 * BOXLp)
        return M.gather_multi(F, pos, Lp, BOXLp, chs, M.PM_ORDER) * inside[:, None].astype(DT)

    # LH_BWD_FCACHE=1 (OPT-IN draft, 2026-11-15; 1x convf, no in-loop PGD): the forward keeps every step's (w, u) -- the total coarse
    # potential and the short-range potential, flattened into ONE (NP, nwin^3 + Lp^3) array in the slot that carried B_k -- and the
    # reverse scan rebuilds the force field from them (derivatives + prolongation only) instead of re-running the deposit, the
    # short-range potential, the restriction and the far field: 72 -> 49 ms per reverse step at C = 256
    # (investigations/prof_lc_backward.py). + 4 Lp^3 B per step held between forward and backward (5.6 GiB at C = 512, 8 steps).
    FCACHE = ENV.get("LH_BWD_FCACHE", "0") == "1" and not PYR
    NW3 = nwin ** 3

    def accel_uw(x_mid, gpos, Bk):
        u, w = field_parts(dep_nf(x_mid, gpos) - M1(), Bk)
        return gat_F(field_from(u, w), x_mid), jnp.concatenate([w.reshape(-1), u.reshape(-1)])

    def farRS_lin(m):
        return far(RS_raw(m)).astype(DT)

    def farRS_T(g):                                  # (far RS)^T = RS^T far: far self-adjoint, RS^T = gaussian prolong / F^3
        return (PG(far(g).astype(DT), FC, SIG_A, DX) / FC ** 3).astype(DT)

    # LH_CONVF_PREP_T=1 (default): the B_k precompute's linear part as a custom VJP with the explicit transpose and NO residuals,
    # so the per-epoch rematerialisation in the backward recomputes only the 2LPT positions (the deposit, restriction and far
    # field of the forward are dead code there); 0 = autodiff through them (the first port)
    if ENV.get("LH_CONVF_PREP_T", "1") == "1":
        @jax.custom_vjp
        def farRS(m):
            return farRS_lin(m)
        farRS.defvjp(lambda m: (farRS_lin(m), None), lambda _r, g: (farRS_T(g),))
    else:
        farRS = farRS_lin

    # LH_BK_COARSE=1 (OPT-IN, 2026-11-28; DIFFPM_DESIGN.md 21.2): the 2LPT lattice of B_k is deposited on the 2x COARSER mesh (NF / 2, cell 2 dx)
    # and restricted with sigma_c = sqrt(SIG_A^2 - dx^2 / 2) (the CIC window's variance grows by dx^2 / 2 per axis from dx to 2 dx), F = FC / 2,
    # / 8 -- the same trick as LH_LP_COARSE=2 -- instead of the fine NF^3 deposit restricted by GR(SIG_A, dx, FC). The background is restricted
    # once on the fine mesh (RS(M1), the same constant either way). The evolved term keeps the fine deposit (it is shared with the short range),
    # so the two 2LPT-vs-evolved operators differ by the coarse deposit's window: gate it (P, r, FD gradient) before trusting it.
    BKC = ENV.get("LH_BK_COARSE", "0") == "1"
    if BKC:
        assert NF % 2 == 0 and FC % 2 == 0 and M.PM_ORDER == 2, (NF, FC, M.PM_ORDER)
        NF2, FC2 = NF // 2, FC // 2
        SIG_BKC = float(onp.sqrt(SIG_A ** 2 - 0.5 * DX ** 2))

        def dep_nf2(xl, gpos):
            xm = xl + GDF
            ins = jnp.all((xm >= 0.0) & (xm < BOXF), axis=-1)
            pos = jnp.concatenate([jnp.where(ins[:, None], xm, 0.5 * BOXF), gpos + PADF * DX])
            w = jnp.concatenate([ins.astype(DT), jnp.ones(gpos.shape[0], DT)])[:, None]
            return M.scatter_multi_scan(pos, w, NF2, BOXF, chs, M.PM_ORDER)[0].reshape((NF2,) * 3)

        def farRSc_lin(m2):
            return far(GR(m2, SIG_BKC, 2 * DX, FC2) * (1.0 / 8.0)).astype(DT)

        @jax.custom_vjp
        def farRSc(m2):
            return farRSc_lin(m2)
        farRSc.defvjp(lambda m2: (farRSc_lin(m2), None),
                      lambda _r, g: ((PG(far(g).astype(DT), FC2, SIG_BKC, 2 * DX) / (FC2 ** 3 * 8.0)).astype(DT),))

    def prep(p1, p2, p1g, p2g, FL, q, kgeo=None):
        """B_k = PW_k - far(RS(2LPT lattice + ghosts at epoch k)) for every epoch, rematerialised per epoch in the backward.
        kgeo (forward, LC_STOP): epochs k > kgeo are never stepped -- their B_k is not computed (zeros)."""
        farM1 = far(RS_raw(M1())).astype(DT) if BKC else None     # far is linear: far(RSc(m2) - RS(M1)) = farRSc(m2) - far(RS(M1))

        def bk(args):
            pw, k = args
            de = SRCJ[k]
            if BKC:
                return pw - (farRSc(dep_nf2((q + de[0] * p1 + de[1] * p2).astype(DT), R["ghost_pos"](p1g, p2g, k))) - farM1)
            m = dep_nf((q + de[0] * p1 + de[1] * p2).astype(DT), R["ghost_pos"](p1g, p2g, k))
            return pw - farRS(m - M1())
        bkc = jax.checkpoint(bk)
        if kgeo is None:
            return jax.lax.map(bkc, (FL, jnp.arange(NP, dtype=jnp.int32)))
        return jax.lax.map(lambda a: jax.lax.cond(a[1] <= kgeo, lambda: bkc(a), lambda: jnp.zeros_like(a[0])),
                           (FL, jnp.arange(NP, dtype=jnp.int32)))

    def bk_lin(p1, p2, p1g, p2g, q, k):
        """the psi-dependent part of epoch k's B_k (B_k = PW_k + this)."""
        de = SRCJ[k]
        if BKC:                                         # (only its VJP is used: the constant background term does not enter)
            return -farRSc(dep_nf2((q + de[0] * p1 + de[1] * p2).astype(DT), R["ghost_pos"](p1g, p2g, k)))
        return -farRS(dep_nf((q + de[0] * p1 + de[1] * p2).astype(DT), R["ghost_pos"](p1g, p2g, k)) - M1())

    def make_prep_vjp(p1, p2, p1g, p2g, q, FL_like):
        """the precompute's VJP g -> (d p1, d p2, d p1g, d p2g, d FL). LH_PREP_SKIP=1 (default, 2026-11-10): epoch by epoch in a scan that
        ACCUMULATES the psi cotangents and skips every epoch whose cotangent is exactly zero -- the epochs the chunk-wise stop never stepped
        (back_lc returns zeros there); 0 = the original whole-map VJP (every epoch recomputed and differentiated)."""
        if ENV.get("LH_PREP_SKIP", "1") != "1":
            return jax.vjp(lambda a, b, c_, d, e: prep(a, b, c_, d, e, q), p1, p2, p1g, p2g, jnp.zeros_like(FL_like))[1]

        def vjp_fn(g):
            def one(acc, xs):
                gk, k = xs

                def do():
                    _, vj = jax.vjp(lambda a, b, c_, d: bk_lin(a, b, c_, d, q, k), p1, p2, p1g, p2g)
                    return tuple(u + v for u, v in zip(acc, vj(gk)))
                return jax.lax.cond(jnp.any(gk != 0), do, lambda: acc), None
            acc, _ = jax.lax.scan(one, tuple(jnp.zeros_like(a) for a in (p1, p2, p1g, p2g)), (g, jnp.arange(NP, dtype=jnp.int32)))
            return acc + (g,)                       # d B_k / d PW_k = identity
        return vjp_fn

    def step_cf(x, pi, Bk, c, gpos, gg=None):
        x_mid = x + c[0] * pi
        if gg is not None and late["PGD_FUSE"]:                 # DRAFT LH_PGD_FUSE: the PGD potential inside the convf field (one deposit, one gather)
            A = accel_g(x_mid, gpos, Bk, gg)
        else:
            A = accel(x_mid, gpos, Bk)
        if gg is not None and not late["PGD_FUSE"]:                            # LH_PGD_KIND=loop / bank: the in-loop PGD force, gg = g (vector for bank) on steps > PGD_K, else 0
            A = A + late["pgd_force"](x_mid, gg)
        pi1 = c[2] * pi + c[3] * A
        return x_mid + c[1] * pi1, pi1

    if DI.RANK == 0 and PYR:
        # the hand-adjoint dot-product test on a SMALL mesh (same kernel, same code path): at the chunk's own Lm it runs EAGERLY and
        # keeps every intermediate alive -- at C = 512 it alone OOMed the 80 GB card (2026-11-04, mem_audit_2x.py)
        _nt = 96
        _ft, _fi = PYM.make_fast(_sd2, _nt, s_r=float(ENV.get("LH_PYR_SR", 1.2)))
        _k = jax.random.split(jax.random.PRNGKey(3), 3)
        _x = jax.random.normal(_k[0], (_nt,) * 3, DT)
        _e = 0.1 * jax.random.normal(_k[1], _fi["extra_shape"], DT)
        _G = jax.random.normal(_k[2], (3, _nt, _nt, _nt), DT)
        _F, _vj = jax.vjp(_ft, _x, _e)
        _xb, _eb = _vj(_G)
        _l = float(jnp.sum(_G.astype(jnp.float64) * _F))
        _r = float(jnp.sum(_xb.astype(jnp.float64) * _x) + jnp.sum(_eb.astype(jnp.float64) * _e))
        print(f"[build] force pyr: 2x mesh {Lm}^3, pyramid levels {pyr_info['per_level']} (fine taps {pyr_info['fine_taps']}); "
              f"long range merged at level 1 (far field {far_info['n_gauss']} Gaussians on the {nwin}^3 window); hand-adjoint "
              f"dot-product test ({_nt}^3) rel {abs(_l - _r) / abs(_l):.1e}", flush=True)
        del _x, _e, _G, _F, _xb, _eb
    elif DI.RANK == 0:
        _k = jax.random.split(jax.random.PRNGKey(3), 3)
        _m = jax.random.normal(_k[0], (NF,) * 3, DT)
        _B = jax.random.normal(_k[1], (nwin,) * 3, DT)
        _G = jax.random.normal(_k[2], (3, Lp, Lp, Lp), DT)
        _l = float(jnp.sum(_G.astype(jnp.float64) * jax.jit(field_lin)(_m, _B)))
        _mT, _BT = jax.jit(field_lin_T)(_G)
        _r = float(jnp.sum(_mT.astype(jnp.float64) * _m) + jnp.sum(_BT.astype(jnp.float64) * _B))
        _l2 = float(jnp.sum(_B.astype(jnp.float64) * jax.jit(farRS_lin)(_m)))
        _r2 = float(jnp.sum(jax.jit(farRS_T)(_B).astype(jnp.float64) * _m))
        print(f"[build] force convf: far field {far_info['n_gauss']} Gaussians on {far_info['levels']} levels of the {nwin}^3 window, "
              f"short range multilevel on {Lp}^3; transpose dot-product tests rel {abs(_l - _r) / abs(_l):.1e} (field), "
              f"{abs(_l2 - _r2) / abs(_l2):.1e} (B_k)", flush=True)
        del _m, _B, _G, _mT, _BT
    # a name some configuration's branch never binds comes back as None (in the closure: an unbound local that path never touched)
    _loc = locals()
    return {_k: _loc.get(_k) for _k in ('BOXLp', 'D4', 'E4', 'FCACHE', 'GDL', 'M1', 'NF', 'NW3', 'PADF', 'RS_raw', '_l', 'accel', 'accel_g', 'accel_uw', 'chs', 'dep_nf', 'far', 'field', 'field_from', 'field_lin', 'field_lin_T', 'field_parts', 'gat_F', 'make_prep_vjp', 'prep', 'sr_der', 'sr_pot', 'step_cf', 'pp_force', 'accel_mesh', 'pp_vjp')}
