"""The rows of a program as straight-line GPU code (devices cuda-straight and
metal-straight, the baseline the UIR interpreter is measured against).

straight_rows(prog) is uir_straight_rows, the function that takes the place of the interpreter's
fetch-decode-dispatch loop (uir_rows) when the program's source defines UIR_STRAIGHT: one call per
row of c/uirstraight.c (CUDA, and the CPU build that tests it) or c/metal/uirstraight.metal (Metal),
every operand a constant: the plane starts of the edges' currents, their forms, the table indices,
the run flags. The helpers are the interpreter's rows with their fields as arguments, so the values
are the interpreter's bit for bit. Kernel rows call the interpreter's run_kernel on the row's word in
the program's table (their stubs are the interpreter's), so the program must encode in one-word rows
(check_interpretable), as for the interpreter.

Hierarchical kernels: leaf_rows (argument, else PACRUNNER_HIERARCHICAL; 0: off) makes the rows a tree
of functions, none with more than `leaf_rows` calls: leaves of at most `leaf_rows` consecutive rows
(noinline: UIR_NOINLINE, so the compiler sees small functions instead of one of every row), cut only
where no vertex sum is open (a leaf has its own accumulator), and as many layers above them as that
takes (two up to leaf_rows² rows), uir_straight_rows the root. The same calls in the same order: the
same bits. On Metal the functions may be inlined (MSL has no noinline).
"""

from __future__ import annotations

import os

from ..uir import Lowered, Opcode, PhysicalType, describe, is_kernel, reads_momenta, source_fields
from .common import CompileError
from .compile_vm import VM_MAX_COMPONENTS, firsts

# the vertex opcodes' shapes (uirvm.c's run_vertex): components of l, r and the output
VERTEX_SHAPE = {Opcode.V_WEYL_VECTOR_A: (2, 4, 2), Opcode.V_WEYL_VECTOR_B: (2, 4, 2), Opcode.V_TENSOR_VECTOR: (6, 4, 4),
                Opcode.V_VECTOR_WEDGE: (4, 4, 6), Opcode.V_THREE_VECTOR: (4, 4, 4),
                Opcode.V_THREE_VECTOR_FULL: (4, 4, 4)}
VERTEX_NAME = {Opcode.V_WEYL_VECTOR_A: "UIR_V_WEYL_VECTOR_A", Opcode.V_WEYL_VECTOR_B: "UIR_V_WEYL_VECTOR_B",
               Opcode.V_TENSOR_VECTOR: "UIR_V_TENSOR_VECTOR", Opcode.V_VECTOR_WEDGE: "UIR_V_VECTOR_WEDGE",
               Opcode.V_THREE_VECTOR: "UIR_V_THREE_VECTOR", Opcode.V_THREE_VECTOR_FULL: "UIR_V_THREE_VECTOR_FULL"}
# the propagators: pacops' type and the current's components (uirvm.c's run_propagator)
PROPAGATOR = {Opcode.P_WEYL_A: ("PROPAGATOR_WEYL_A", 2), Opcode.P_WEYL_B: ("PROPAGATOR_WEYL_B", 2),
              Opcode.P_VECTOR: ("PROPAGATOR_VECTOR", 4)}
# the source families: pacops' family and the components (uirvm.c's run_source)
FAMILY = {PhysicalType.SCALAR: ("FAMILY_SCALAR", 1), PhysicalType.WEYL: ("FAMILY_WEYL", 2),
          PhysicalType.DIRAC: ("FAMILY_DIRAC", 4), PhysicalType.VECTOR: ("FAMILY_VECTOR", 4)}
NONE_FORM = 255        # an edge without a form (the edge table's 8-bit none)
NONE_EMBEDDING = 0x3ff
NONE_FACTOR = 0x3f


def hierarchical_leaf_rows() -> int:
    """PACRUNNER_HIERARCHICAL: a hierarchical kernel's rows per leaf function (0, unset: one function)"""
    s = os.environ.get("PACRUNNER_HIERARCHICAL", "").strip()
    n = int(s) if s else 0
    if n < 0 or n == 1:
        raise CompileError(f"PACRUNNER_HIERARCHICAL={s}: 0 (off) or at least 2")
    return n


def row_calls(prog: Lowered, metal: bool = False) -> list[tuple[list[str], bool]]:
    """each row's lines (its comment and call; none for an empty row) and whether a vertex sum is
    open after it (the next row continues its accumulator)"""
    def start(e) -> int:
        if e is None:
            raise CompileError("a row reads a null operand")
        return prog.edge_layout(e).start

    def form(e) -> int:
        f = None if e is None else prog.edge_form(e)
        return NONE_FORM if f is None else f

    def x_of(op) -> int:
        return 0 if op.x is None else op.x

    list_first = firsts(len(x) for x in prog.lists)
    rows = []
    for k, op in enumerate(prog.ops):
        o = op.op
        out = [f"/* {k}: {describe(prog, op)} */"]
        open_after = False
        if o in VERTEX_SHAPE:
            (nl, nr, n) = VERTEX_SHAPE[o]
            three = reads_momenta(o)
            out.append(f"s_vertex(g, a, acc, {VERTEX_NAME[o]}, {nl}, {nr}, {n}, {start(op.l)}u, {start(op.r)}u, "
                       f"{start(op.d)}u, {form(op.l) if three else 0}u, {form(op.r) if three else 0}u, {op.t}u, {op.x}u, "
                       f"{int(op.first)}, {int(op.set)}, {int(op.last)});")
            open_after = not op.last
        elif o in PROPAGATOR:
            (ty, n) = PROPAGATOR[o]
            out.append(f"s_propagator(g, a, {ty}, {n}, {start(op.d)}u, {form(op.d)}u, {op.x}u);")
        elif o == Opcode.CLOSURE:
            n = len(prog.lists[op.t])
            if n > VM_MAX_COMPONENTS:
                raise CompileError(f"row {k}: a closure of {n} components")
            if n:
                out.append(f"s_closure(g, a, {op.d}u, {start(op.l)}u, {start(op.r)}u, {list_first[op.t]}u, {n}, {op.x}u);")
        elif o == Opcode.SCALE_ROW:
            if op.n > VM_MAX_COMPONENTS:
                raise CompileError(f"row {k}: a scale of {op.n} components")
            if op.n:
                out.append(f"s_scale(g, a, {start(op.d)}u, {op.n}, {op.x}u);")
        elif o == Opcode.CLEAR:
            out.append(f"s_clear(a, {start(op.d)}u, {op.n});")
        elif o == Opcode.SOURCE:
            (family, anti, h, ch) = source_fields(op)
            if family not in FAMILY:
                raise CompileError(f"row {k}: a source of type {family.name}")
            (fam, n) = FAMILY[family]
            e = NONE_EMBEDDING if op.l is None else op.l
            out.append(f"s_source(g, a, {fam}, {n}, {start(op.d)}u, {form(op.d)}u, {'ANTIPARTICLE' if anti else 'PARTICLE'}, "
                       f"{h}, {ch}, {op.t}u, {x_of(op)}u, {e}u);")
        elif o == Opcode.CLEAR_AMPLITUDE:
            out.append(f"s_clear_amplitude(a, {op.d}u);")
        elif o in (Opcode.COPY, Opcode.SCATTER):
            n = prog.edge_layout(op.d).components
            if not 1 <= n <= VM_MAX_COMPONENTS:
                raise CompileError(f"row {k}: a copy of {n} components")
            out.append(f"s_copy(g, a, {int(o == Opcode.SCATTER)}, {n}, {start(op.d)}u, {start(op.l)}u, {int(op.set)}, "
                       f"{x_of(op)}u);")
        elif o == Opcode.REDUCE:
            x = NONE_FACTOR if op.x is None else op.x
            target = "out, out_step" if metal else "out"
            out.append(f"s_reduce(g, a, {target}, {op.d}u, {op.t}u, {x}u, {op.n}u);")
        elif is_kernel(o):
            table = "g.rows" if metal else "g->rows"
            out.append(f"{{ int status = run_kernel(g, a, {table} + {2 * k}); if (status != 0) return status; }}")
        else:
            raise CompileError(f"row {k}: unknown opcode {o.name}")
        rows.append((out, open_after))
    if rows and rows[-1][1]:
        raise CompileError("the program ends in an open vertex sum")
    return rows


def leaves(rows: list[tuple[list[str], bool]], leaf_rows: int) -> list[list[list[str]]]:
    """the rows in runs of at most `leaf_rows`, each cut after a row with no open vertex sum (a run's
    first row starts a sum, or follows a closed one)"""
    out, run, last_safe = [], [], 0      # last_safe: the rows of `run` before its last safe cut
    for (lines, open_after) in rows:
        if len(run) == leaf_rows:            # full: cut at the last safe point; the rest are one open sum
            if last_safe == 0:
                raise CompileError(f"a vertex sum of more than {leaf_rows} rows (PACRUNNER_HIERARCHICAL)")
            out.append(run[:last_safe])
            run, last_safe = run[last_safe:], 0
        run.append(lines)
        if not open_after:
            last_safe = len(run)
    if run:
        out.append(run)
    return out


def straight_rows(prog: Lowered, metal: bool = False, leaf_rows: int | None = None) -> str:
    """uir_straight_rows for `prog` (C, or Metal's signature with `metal`); leaf_rows: a hierarchical
    kernel (see the module)"""
    if leaf_rows is None:
        leaf_rows = hierarchical_leaf_rows()
    if metal:
        params, args = ("thread const uir_program &g, thread const uir_arena &a, device float2 *out, uint out_step",
                        "g, a, out, out_step")
        acc = ["rcplx acc[UIR_MAX_COMPONENTS];"]
        head, leaf_head = "static int", "static int"
    else:
        params, args = "const uir_program *g, const uir_arena *a, double *out", "g, a, out"
        acc = ["acc_cplx acc[UIR_MAX_COMPONENTS];", "(void)acc;"]
        head, leaf_head = "PAC_FN static int", "PAC_FN static UIR_NOINLINE int"
    rows = row_calls(prog, metal)
    if not leaf_rows:
        out = [f"{head} uir_straight_rows({params})", "{", *acc]
        for (lines, _) in rows:
            out += lines
        out += ["return 0;", "}"]
        return "".join(line + "\n" for line in out)
    out = []
    # the leaves: uir_straight_0_K, each its rows
    names = []
    for k, run in enumerate(leaves(rows, leaf_rows)):
        names.append(f"uir_straight_0_{k}")
        out += [f"{leaf_head} {names[-1]}({params})", "{", *acc]
        for lines in run:
            out += lines
        out += ["return 0;", "}", ""]
    # the layers above them, `leaf_rows` calls each, until one function is left (the root)
    layer = 1
    while True:
        groups = [names[i:i + leaf_rows] for i in range(0, len(names), leaf_rows)]
        root = len(groups) == 1
        upper = []
        for k, group in enumerate(groups):
            name = "uir_straight_rows" if root else f"uir_straight_{layer}_{k}"
            upper.append(name)
            out += [f"{head if root else leaf_head} {name}({params})", "{", "int status;"]
            out += [f"if ((status = {f}({args})) != 0) return status;" for f in group]
            out += ["return 0;", "}", ""]
        if root:
            break
        names, layer = upper, layer + 1
    return "".join(line + "\n" for line in out)
