"""The SIMD fragments compiled per instruction set: library.py's vertices, propagators and closures (+, ×, ÷ only:
library.HAND_KINDS) compiled by symjit's `dag` allocator (symjit >= 2.31.0) for the ISA's registers, written to
lib_hand_<isa>/. The kernels of an ISA take these (library.fragment(name, isa)); library.HAND_FRAGMENTS = False
keeps lib/'s. They replace the fragments of handgen.py, our own fragment compiler (pacrunner <= 0.7), whose algorithm
symjit's `dag` option took over:

  - the trees' operations in their order (pacops'): the outputs are lib/'s bit for bit;
  - negations folded where IEEE gives the same bits; common subexpressions shared;
  - the operations scheduled in Sethi-Ullman post-order and in the program's order, the shorter code kept;
  - registers allocated over the ISA's pool by next use: an input is reloaded from its Mem rather than spilled,
    a value used once may stay a memory operand (LoadMath); computed values spill to the fragment's own stack
    (Stack 80 + k) only when the pool runs out;
  - outputs that overwrite an input stored after every input is read (inlined and chained fragments may alias
    them).

The registers per ISA (symjit's, POOLS): avx2 the 14 of the portable MIR (`dump(.., "json")`, ymm2-ymm15);
avx512 and neon the wide MIR (`dump(.., "json-wide")`: ty="amd;avx512=true" with enable_simd512, xmm/zmm2-31;
ty="arm", symjit's FMAP). The targets are named, not the host's, so any host writes the same files.

    python -m pacrunner.simd.dagfrag [isa...]     writes lib_hand_<isa>/ (default: every ISA of POOLS)
"""
from __future__ import annotations

import json
import os
import sys
import tempfile

from . import library as L

# the logical registers (MIR Gen numbers) symjit's allocator may give a fragment, per ISA
POOLS = {
    "avx2": list(range(14)),
    "avx512": list(range(30)),
    "neon": list(range(27)),
}
SPILL_BASE = 80          # the fragments' own stack slots (compile_simd: T = max(80, count_stack))

# per ISA: what to dump, and the options of compile_func
OPTIONS = {
    "avx2": ("json", dict(use_simd=True)),
    "avx512": ("json-wide", dict(use_simd=True, enable_simd512=True, ty="amd;avx512=true")),
    "neon": ("json-wide", dict(use_simd=True, ty="arm")),
}


def supported() -> bool:
    """whether the installed symjit has the options the fragments need, `dag` and `avx512` (2.31.0 on)"""
    import sympy
    import symjit
    x = sympy.Symbol("x", real=True)
    try:
        symjit.compile_func([x], [x * x], dag=True, use_threads=False, ty="amd;avx512=true")
    except (TypeError, ValueError):     # 2.30.0: no `dag` keyword; no `avx512` option
        return False
    return True


def fragment(name: str, isa: str) -> dict:
    """the fragment `name` compiled by symjit's `dag` for `isa`"""
    import sympy
    import symjit
    what, opts = OPTIONS[isa]
    f, outs = L.build(name)
    syms = [sympy.Symbol(f"x{k}", real=True) for k in range(len(f.names))]
    obs, nout = None, len(outs)
    if f.lets:
        obs = [sympy.Symbol(f"__t{k}") for k in range(len(f.lets))] + [sympy.Symbol(f"${k}") for k in range(nout)]
        outs = f.lets + outs
    fn = symjit.compile_func(syms, outs, obs=obs, fastmath=False, use_threads=False, opt_level=2, dag=True, **opts)
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "f.json")
        fn.dump(path, what)
        with open(path) as fd:
            app = json.load(fd)
    if app.get("pool") != ("wide" if what == "json-wide" else None) or app["mir"]["complexified"]:
        raise L.LibraryError(f"{name}: symjit did not write the {what} MIR of a real program")
    stack = app["program"]["builder"]["count_stack"]
    return {"format": L.FORMAT, "format_version": L.FORMAT_VERSION, "name": name,
            "symjit_version": app["symjit_version"], "inputs": f.names, "outputs": nout, "count_stack": stack,
            "consts": app["mir"]["consts"], "code": app["mir"]["code"],
            "hand": {"isa": isa, "spills": max(0, stack - SPILL_BASE), "generator": f"symjit dag ({what})"}}


def write(isa: str, quiet=False):
    out = L.hand_dir(isa)
    out.mkdir(exist_ok=True)
    for name in L.catalogue():
        if L.hand_compiled(name):
            d = fragment(name, isa)
            (out / L.file_of(name).name).write_text(json.dumps(d, separators=(",", ":")) + "\n")
            if not quiet:
                lib = json.loads(L.file_of(name).read_text())
                print(f"{name:32} MIR {len(lib['code']):4} -> {len(d['code']):4}, spill slots {d['hand']['spills']}")
    return out


if __name__ == "__main__":
    if not supported():
        sys.exit("symjit >= 2.31.0 (the options `dag` and `avx512`) needed")
    for isa in sys.argv[1:] or list(POOLS):
        print(f"== {isa}")
        write(isa)
