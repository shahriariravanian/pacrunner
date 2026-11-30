"""The rows of a program as straight-line GPU code (branch ics27: devices cuda-straight and
metal-straight, the baseline the UIR interpreter is measured against).

straight_rows(prog) is uir_straight_rows, the function that takes the place of the interpreter's
fetch-decode-dispatch loop (uir_rows) when the program's source defines UIR_STRAIGHT: one call per
row of c/uirstraight.c (CUDA, and the CPU build that tests it) or c/metal/uirstraight.metal (Metal),
every operand a constant: the plane starts of the edges' currents, their forms, the table indices,
the run flags. The helpers are the interpreter's rows with their fields as arguments, so the values
are the interpreter's bit for bit. Kernel rows call the interpreter's run_kernel on the row's word in
the program's table (their stubs are the interpreter's), so the program must encode in one-word rows
(check_interpretable), as for the interpreter.
"""

from __future__ import annotations

from ..uir import Lowered, Opcode, PhysicalType, describe, is_kernel, source_fields
from .common import CompileError
from .compile_vm import VM_MAX_COMPONENTS, firsts

# the vertex opcodes' shapes (uirvm.c's run_vertex): components of l, r and the output
VERTEX_SHAPE = {Opcode.V_WEYL_VECTOR_A: (2, 4, 2), Opcode.V_WEYL_VECTOR_B: (2, 4, 2), Opcode.V_TENSOR_VECTOR: (6, 4, 4),
                Opcode.V_VECTOR_WEDGE: (4, 4, 6), Opcode.V_THREE_VECTOR: (4, 4, 4)}
VERTEX_NAME = {Opcode.V_WEYL_VECTOR_A: "UIR_V_WEYL_VECTOR_A", Opcode.V_WEYL_VECTOR_B: "UIR_V_WEYL_VECTOR_B",
               Opcode.V_TENSOR_VECTOR: "UIR_V_TENSOR_VECTOR", Opcode.V_VECTOR_WEDGE: "UIR_V_VECTOR_WEDGE",
               Opcode.V_THREE_VECTOR: "UIR_V_THREE_VECTOR"}
# the propagators: pacops' type and the current's components (uirvm.c's run_propagator)
PROPAGATOR = {Opcode.P_WEYL_A: ("PROPAGATOR_WEYL_A", 2), Opcode.P_WEYL_B: ("PROPAGATOR_WEYL_B", 2),
              Opcode.P_VECTOR: ("PROPAGATOR_VECTOR", 4)}
# the source families: pacops' family and the components (uirvm.c's run_source)
FAMILY = {PhysicalType.SCALAR: ("FAMILY_SCALAR", 1), PhysicalType.WEYL: ("FAMILY_WEYL", 2),
          PhysicalType.DIRAC: ("FAMILY_DIRAC", 4), PhysicalType.VECTOR: ("FAMILY_VECTOR", 4)}
NONE_FORM = 255        # an edge without a form (the edge table's 8-bit none)
NONE_EMBEDDING = 0x3ff
NONE_FACTOR = 0x3f


def straight_rows(prog: Lowered, metal: bool = False) -> str:
    """uir_straight_rows for `prog` (C, or Metal's signature with `metal`)"""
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
    if metal:
        out = ["static int uir_straight_rows(thread const uir_program &g, thread const uir_arena &a, device float2 *out, "
               "uint out_step)", "{", "rcplx acc[UIR_MAX_COMPONENTS];"]
    else:
        out = ["PAC_FN static int uir_straight_rows(const uir_program *g, const uir_arena *a, double *out)", "{",
               "acc_cplx acc[UIR_MAX_COMPONENTS];", "(void)acc;"]
    for k, op in enumerate(prog.ops):
        o = op.op
        out.append(f"/* {k}: {describe(prog, op)} */")
        if o in VERTEX_SHAPE:
            (nl, nr, n) = VERTEX_SHAPE[o]
            three = o == Opcode.V_THREE_VECTOR
            out.append(f"s_vertex(g, a, acc, {VERTEX_NAME[o]}, {nl}, {nr}, {n}, {start(op.l)}u, {start(op.r)}u, "
                       f"{start(op.d)}u, {form(op.l) if three else 0}u, {form(op.r) if three else 0}u, {op.t}u, {op.x}u, "
                       f"{int(op.first)}, {int(op.set)}, {int(op.last)});")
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
            rows = "g.rows" if metal else "g->rows"
            out.append(f"{{ int status = run_kernel(g, a, {rows} + {2 * k}); if (status != 0) return status; }}")
        else:
            raise CompileError(f"row {k}: unknown opcode {o.name}")
    out += ["return 0;", "}"]
    return "".join(line + "\n" for line in out)
