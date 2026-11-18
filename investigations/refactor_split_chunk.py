"""Split blocks out of `make_lc_chunk` into their own modules, mechanically (2026-11-17; DIFFPM_REBUILD_PLAN.md section 3.2).

`make_lc_chunk` is one closure of ~1300 lines. Its top-level `if <FLAG>:` blocks are self-contained in a checkable sense: each READS a
known set of the enclosing function's names and module globals and DEFINES names that later code uses. This tool computes those sets
from the AST and moves a block's body, verbatim, into

    hyppm/lightcone/<module>.py:   def build(g, late, <inputs>):  ...body...  return dict(<outputs>)

leaving in `make_lc_chunk`

    if <FLAG>:
        _o = <module>.build(sys.modules[__name__], _late, <inputs>)
        <outputs> = (_o[k] for k in ...)

`g` is the lightcone module itself: the block's module globals are bound from it at the top of `build` (the values at BUILD time, as
the closure saw them). `late` is a dict for the few names a block's nested functions use that the enclosing function defines AFTER
the block (late-bound closures): those loads become `late["name"]`, and `make_lc_chunk` fills the dict once they exist.

    python refactor_split_chunk.py <path to lightcone_hmc_mosaic.py> [--dry]
The arithmetic is untouched (body text verbatim, dedented); gate with gate_lc_speed_equivalence.py and the CPU suite.
"""
import ast
import os
import re
import sys
from pathlib import Path

# (flag expression exactly as in the source, module name, one-line description)
BLOCKS = [
    ("RPRIME_LUT or INTERP_LUT", "lc_lut", "lookup-table slope / interpolation of the lightcone tables r(D), a D'(D) (LH_RPRIME / LH_INTERP = lut)"),
    ("CONVF", "lc_convf", "the convolution-shaped force (LH_FORCE = convf / pyr): deposit, multilevel short range, far field + B_k, explicit transposes"),
    ("HEFT and FOG_POT", "lc_heft_fog", "the HEFT potential-width LOS dispersion (LH_HEFT_FOG_KIND = potential)"),
]


def scope_stores(nodes):
    out = set()

    def visit(n):
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            out.add(n.name)
            return
        if isinstance(n, (ast.Lambda, ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
            return
        if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store):
            out.add(n.id)
        if isinstance(n, (ast.Import, ast.ImportFrom)):
            for a in n.names:
                out.add((a.asname or a.name).split(".")[0])
        for c in ast.iter_child_nodes(n):
            visit(c)
    for n in nodes:
        visit(n)
    return out


def loads(nodes):
    """names READ by these statements that are not bound inside them by a nested scope: a nested function's parameters and
    locals, a lambda's parameters and a comprehension's targets are that scope's own, not references to the enclosing function."""
    out = set()

    def params(a):
        return {x.arg for x in a.posonlyargs + a.args + a.kwonlyargs} | ({a.vararg.arg} if a.vararg else set()) | ({a.kwarg.arg} if a.kwarg else set())

    def visit(n, bound):
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for d_ in n.decorator_list + n.args.defaults + [k for k in n.args.kw_defaults if k is not None]:
                visit(d_, bound)
            inner = bound | params(n.args) | scope_stores(n.body)
            for c in n.body:
                visit(c, inner)
            return
        if isinstance(n, ast.Lambda):
            for d_ in n.args.defaults + [k for k in n.args.kw_defaults if k is not None]:
                visit(d_, bound)
            visit(n.body, bound | params(n.args))
            return
        if isinstance(n, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
            tg = {t.id for g_ in n.generators for t in ast.walk(g_.target) if isinstance(t, ast.Name)}
            inner = bound | tg
            for g_ in n.generators:
                visit(g_.iter, inner)
                for i_ in g_.ifs:
                    visit(i_, inner)
            for e in ([n.key, n.value] if isinstance(n, ast.DictComp) else [n.elt]):
                visit(e, inner)
            return
        if isinstance(n, ast.Name):
            if isinstance(n.ctx, ast.Load) and n.id not in bound:
                out.add(n.id)
            return
        for c in ast.iter_child_nodes(n):
            visit(c, bound)
    for n in nodes:
        visit(n, set())
    return out


def module_globals(tree):
    return scope_stores(tree.body)


def split_one(src, flag, mod, desc):
    tree = ast.parse(src)
    F = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "make_lc_chunk")
    cand = [n for n in F.body if isinstance(n, ast.If) and ast.unparse(n.test) == flag]
    assert len(cand) == 1, (flag, len(cand))
    blk = cand[0]
    assert not blk.orelse, f"block `if {flag}:` has an else branch"
    lines = src.split("\n")
    lo, hi = blk.lineno, blk.end_lineno                  # 1-based, inclusive
    before = [n for n in F.body if n.end_lineno < lo]
    after = [n for n in F.body if n.lineno > hi]
    args = {a.arg for a in F.args.args}
    d, l = scope_stores([blk]), loads([blk])
    sb, sa = scope_stores(before) | args, scope_stores(after)
    locF = scope_stores(F.body) | args
    inputs = sorted(l & sb)
    late = sorted((l & sa) - d - sb)
    outputs = sorted(d & loads(after))
    assert not (d & sb), f"`if {flag}:` rebinds names that existed before: {sorted(d & sb)}"
    glob = sorted(((l & module_globals(tree)) - locF) | (set(late) & set()))
    body = lines[lo:hi]                                  # the If's body (the line after `if ...:` to the end)
    ind = len(lines[lo - 1]) - len(lines[lo - 1].lstrip())
    assert all((not b.strip()) or b.startswith(" " * (ind + 4)) for b in body), "unexpected indentation in the block"
    body = [b[ind:] if b.strip() else "" for b in body]  # one level in -> function-body indentation (4 spaces)
    text = "\n".join(body)
    for nm in late:                                      # late-bound enclosing names -> the holder
        text = re.sub(rf"(?<![\w.\"'])({re.escape(nm)})(?![\w\"'(=]|\s*=[^=])", r'late["\1"]', text)
        text = re.sub(rf"(?<![\w.\"'])({re.escape(nm)})\(", r'late["\1"](', text)
    hdr = [f'"""{desc}.', "",
           "MOVED OUT OF `lightcone_hmc_mosaic.make_lc_chunk` verbatim (investigations/refactor_split_chunk.py, 2026-11-17: the first step of",
           "splitting that closure, DIFFPM_REBUILD_PLAN.md section 3.2). `build` is called once per chunk model; its body is the former",
           f"`if {flag}:` block. Arguments: g = the lightcone module (its globals, as they are at build time); late = a dict the caller fills",
           "with names it defines after this block (read at trace time by the functions below); then the enclosing function's own values.",
           '"""', "", "",
           f"def build(g, late, {', '.join(inputs)}):"]
    if glob:
        hdr.append("    # the lightcone module's globals this block reads")
        row = "    "
        for k in glob:
            piece = f"{k} = g.{k}; "
            if len(row) + len(piece) > 150:
                hdr.append(row.rstrip("; ").rstrip())
                row = "    "
            row += piece
        hdr.append(row.rstrip("; ").rstrip())
    # a name some configuration's branch never binds (e.g. the 1x-mesh functions on the 2x pyramid path) comes back as None: in the
    # closure it was an unbound local that path never touched
    ret = ("    _loc = locals()\n    return {_k: _loc.get(_k) for _k in (" + ", ".join(repr(k) for k in outputs) + ("," if len(outputs) == 1 else "") + ")}")
    modsrc = "\n".join(hdr) + "\n" + text + "\n" + ret + "\n"
    ast.parse(modsrc)
    call = [" " * ind + f"if {flag}:",
            " " * (ind + 4) + f"# moved to hyppm/lightcone/{mod}.py (2026-11-17): {desc}",
            " " * (ind + 4) + f"_o = {mod}.build(sys.modules[__name__], _late, {', '.join(inputs)})"]
    if outputs:
        row = " " * (ind + 4)
        names = ", ".join(outputs)
        call.append(" " * (ind + 4) + f"{names}{',' if len(outputs) == 1 else ''} = (_o[_k] for _k in ({', '.join(repr(o) for o in outputs)}{',' if len(outputs) == 1 else ''}))")
    new = "\n".join(lines[:lo - 1] + call + lines[hi:])
    return new, modsrc, dict(flag=flag, module=mod, lines=hi - lo, inputs=inputs, outputs=outputs, late=late, globals=glob)


def main(path, dry):
    path = Path(path)
    src = path.read_text()
    info, mods = [], {}
    for flag, mod, desc in BLOCKS:
        if f"{mod}.build(" in src:
            print(f"{mod}: already split")
            continue
        src, modsrc, inf = split_one(src, flag, mod, desc)
        mods[mod] = modsrc
        info.append(inf)
        print(f"{mod}: {inf['lines']} lines; inputs {len(inf['inputs'])}, outputs {len(inf['outputs'])}, late {inf['late']}, module globals {len(inf['globals'])}")
    if not info:
        return
    all_late = sorted({n for i in info for n in i["late"]})
    tree = ast.parse(src)
    F = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "make_lc_chunk")
    lines = src.split("\n")
    # the holder: created at the top of make_lc_chunk's body, filled after the LAST statement that binds one of the late names
    first = F.body[0]
    k0 = first.end_lineno if isinstance(first, ast.Expr) and isinstance(getattr(first, "value", None), ast.Constant) else first.lineno - 1
    last = max((n.end_lineno for n in F.body if scope_stores([n]) & set(all_late)), default=None)
    ins = []
    if all_late and last is not None:
        ins.append((last, "    _late.update({_k: _v for _k, _v in locals().items() if _k in (" + ", ".join(repr(n) for n in all_late) + ("," if len(all_late) == 1 else "") + ")})"
                          "   # names the split-out blocks read at trace time"))
    ins.append((k0, "    _late = {}                                           # filled below: names defined later that the split-out blocks' functions use"))
    for at, text in sorted(ins, reverse=True):
        lines.insert(at, text)
    src = "\n".join(lines)
    imp = "from hyppm.lightcone import " + ", ".join(i["module"] for i in info) + "  # noqa: E402  (blocks split out of make_lc_chunk)"
    if "import sys\n" not in src:
        src = src.replace("import os\n", "import os\nimport sys\n", 1)
    # put the import right before `def make_lc_chunk`
    src = src.replace("\ndef make_lc_chunk(", "\n" + imp + "\n\n\ndef make_lc_chunk(", 1)
    ast.parse(src)
    if dry:
        print("(dry run)")
        return
    for mod, modsrc in mods.items():
        p = path.parent / f"{mod}.py"
        open(str(p) + ".tmp", "w").write(modsrc)
        os.replace(str(p) + ".tmp", p)
    open(str(path) + ".tmp", "w").write(src)
    os.replace(str(path) + ".tmp", path)
    print("written:", ", ".join(mods), "and", path.name)


if __name__ == "__main__":
    main(sys.argv[1], "--dry" in sys.argv)
