"""One-off mechanical refactor (2026-11-17, DIFFPM plan item 2): the TOP-LEVEL `from discodj... import ...` lines of the hyppm modules
the engine loads become `hyppm._optional.optional(...)` (the real object when DISCO-DJ is installed, a placeholder that raises on
use otherwise). Function-level imports are left alone (they already fail only when the legacy path runs). AST-checked, atomic,
idempotent. `python refactor_optional_discodj.py [--dry]`."""
import ast
import os
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
DRY = "--dry" in sys.argv
PAT = re.compile(r"^from (discodj[\w.]*) import ([\w, ]+?)\s*(#.*)?$")
n_tot = 0
for p in sorted((REPO / "hyppm").rglob("*.py")):
    s = p.read_text()
    if "discodj" not in s or p.name == "_optional.py":
        continue
    lines, changed = s.split("\n"), 0
    for i, l in enumerate(lines):
        m = PAT.match(l)
        if not m:
            continue
        mod, names = m.group(1), [n.strip() for n in m.group(2).split(",") if n.strip()]
        assert all(" as " not in n for n in names), (p, l)
        lines[i] = f"{', '.join(names)} = _optional({mod!r}, {', '.join(repr(n) for n in names)})" + (f"  {m.group(3)}" if m.group(3) else "")
        changed += 1
    if not changed:
        continue
    t = "\n".join(lines)
    if "from hyppm._optional import optional as _optional" not in t:
        tree = ast.parse(s)
        first = next(node.lineno - 1 for node in tree.body if isinstance(node, (ast.Import, ast.ImportFrom))
                     and not (isinstance(node, ast.ImportFrom) and node.module == "__future__"))
        tl = t.split("\n")
        tl.insert(first, "from hyppm._optional import optional as _optional  # DISCO-DJ is optional: legacy paths only (hyppm/_optional.py)")
        t = "\n".join(tl)
    ast.parse(t)
    n_tot += changed
    print(f"{str(p.relative_to(REPO)):50s} {changed} import line(s)", flush=True)
    if not DRY:
        open(str(p) + ".tmp", "w").write(t)
        os.replace(str(p) + ".tmp", p)
print(f"total {n_tot}{' (dry run)' if DRY else ''}")
