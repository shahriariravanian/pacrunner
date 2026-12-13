"""EXPERIMENTAL (branch asm; plans/uirvm-asm/PACKED.md): the packed UIR VM's additions to an interpreter folder.

The packed VM (c/uirvm_x64_packed.S) runs a block of LANES points at once (ld = LANES, i = 0) through
umami_pac.c's PAC_SIMD path. `add_packed(folder, prog, isa)` writes beside the interpreter's runner.c:

  - kernel.h: the block's pac_kernel (elf.header): 4 x legs states, the outputs, its stack (the block's
    arena on the stack, plus the largest kernel frame);
  - the program's kernels as symjit SIMD kernels for the ISA, one object each (pac_vk_<sha16>; the method of
    the simd-avx2 / simd-avx512 devices: compile_simd.jit_kernel, simd/elf.write_object). A kernel whose code
    would need a relocation (it calls a function) has none: its stub runs the C kernel lane by lane;
  - appended to runner.c (the generated file itself stays the goldens': compile_vm writes nothing of this):
    uir_stub_lanes, the packed stubs, and pac_kernel. A packed stub hands its kernel slices of LANES
    elements: a plane or form input points into the block's arena (each a contiguous column), a scale or the
    factor is a filled column; the kernel's output pairs go to a block, then into the destination columns
    through uirvm.c's uir_output_lanes (uir_output's operations: the row's mode and factor).

The kernels' bits are the C stub's: symjit's SIMD kernel of an application computes its C (kernel_c) bits,
as the simd devices' tests check."""
from __future__ import annotations

import json
from pathlib import Path

from ..uir.types import InputKind, Lowered
from .common import ArenaIndex

LANES = {"avx2": 4, "avx512": 8}
STACK_MARGIN = 65536


def _input_ptr(i, lanes: int, col: str) -> tuple[str, str]:
    """(the slice's pointer, a fill statement or "") of kernel input `i` for the block's lanes"""
    part = "plane_im" if i.im else "plane_re"
    if i.kind == InputKind.IN_L:
        return f"{part}(a, edge_start(g, UIR_L(w)) + {i.n}u)", ""
    if i.kind == InputKind.IN_R:
        return f"{part}(a, edge_start(g, UIR_R(w)) + {i.n}u)", ""
    if i.kind == InputKind.OUT:
        return f"{part}(a, edge_start(g, UIR_D(w)) + {i.n}u)", ""
    if i.kind in (InputKind.MOMENTUM_U, InputKind.MOMENTUM_V):
        edge = "UIR_L(w)" if i.kind == InputKind.MOMENTUM_U else "UIR_R(w)"
        return f"a->forms + (4 * (size_t)edge_form(g, {edge}) + {i.n}u) * a->ld", ""
    value = f"g->scales[2 * (size_t)scaleset[{i.n}]]" if i.kind == InputKind.SCALE else \
        f"g->factors[2 * (size_t)UIR_X(w) + {int(i.im)}]"
    return col, f"for (int k = 0; k < {lanes}; k++) {col}[k] = {value};"


def packed_c(prog: Lowered, lanes: int, simd: dict) -> str:
    """runner.c's packed part: uir_stub_lanes (a stub whose kernel is in `simd`, name -> symbol, calls it;
    the others run the C stub lane by lane) and pac_kernel"""
    b = ArenaIndex.of(prog)
    out = ["", "/* EXPERIMENTAL (branch asm): the packed VM's kernels and stubs for umami_pac.c's PAC_SIMD path",
           " * (codegen/compile_vm_packed.py, plans/uirvm-asm/PACKED.md) */",
           "#ifdef PAC_UIR_PACKED",
           "#define SYMJIT_SLICE_DEFINED  /* pacops.h's symjit_slice */",
           '#include "kernel.h"']
    for sym in sorted(set(simd.values())):
        out.append(f"__attribute__((visibility(\"hidden\"))) int {sym}(double *mem, const symjit_slice *states, size_t idx, const double *params);")
    out += ["", "/* stub `stub` of kernel row w on the block's lanes (a->ld = lanes, i = 0) */",
            "PAC_FN int uir_stub_lanes(uint32_t stub, const uir_program *g, const uir_arena *a, const uint32_t *w, "
            "const uint32_t *scaleset) {",
            "\tswitch (stub) {"]
    for s, stub in enumerate(prog.stubs):
        name = stub.kernel.name
        if name not in simd:
            continue
        nin, nout = len(stub.inputs), 2 * len(stub.outputs)
        out.append(f"\tcase {s}: {{  /* {name}: symjit's SIMD kernel */")
        fills, cols = [], 0
        out.append(f"\t\tsymjit_slice sl[{nin + nout}];")
        ncols = sum(1 for i in stub.inputs if i.kind in (InputKind.SCALE, InputKind.FACTOR))
        out.append(f"\t\tdouble cols[{max(ncols, 1)} * {lanes}], o[{nout} * {lanes}];")
        for j, i in enumerate(stub.inputs):
            col = f"(cols + {cols * lanes})"
            ptr, fill = _input_ptr(i, lanes, col)
            if fill:
                cols += 1
                fills.append("\t\t" + fill)
            out.append(f"\t\tsl[{j}].ptr = (double *)({ptr}); sl[{j}].len = {lanes};")
        out += fills
        out.append(f"\t\tfor (int j = 0; j < {nout}; j++) {{ sl[{nin} + j].ptr = o + j * {lanes}; sl[{nin} + j].len = {lanes}; }}")
        out.append(f"\t\tint status = {simd[name]}(NULL, sl, 0, NULL);")
        out.append("\t\tif (status != 0) return status;")
        for n, c in enumerate(stub.outputs):
            out.append(f"\t\tuir_output_lanes(g, a, w, {c}, o + {2 * n * lanes}, o + {(2 * n + 1) * lanes});")
        out += ["\t\treturn 0;", "\t\t}"]
    out += ["\tdefault:   /* the C stub lane by lane */",
            "\t\tfor (size_t k = 0; k < a->ld; k++) {",
            "\t\t\tuir_arena const lane = {a->forms, a->amplitudes, a->planes, a->ld, k};",
            "\t\t\tint status = uir_stub(stub, g, &lane, w, scaleset);",
            "\t\t\tif (status != 0) return status;",
            "\t\t\t}",
            "\t\treturn 0;",
            "\t}",
            "}", "",
            "int pac_kernel(double *mem, const symjit_slice *s, size_t i, const double *params) {",
            "\t(void)mem; (void)params;",
            "\t/* not zeroed: the rows write a plane before they read it (CLEAR, CLEAR_AMPLITUDE), as the scalar",
            "\t * runner's arena, reused from event to event, relies on */",
            f"\tdouble p[{b.size} * PAC_UIR_PACKED] __attribute__((aligned(64)));",
            f"\tuir_arena a = {{p + {b.forms} * PAC_UIR_PACKED, p + {b.amplitudes} * PAC_UIR_PACKED, "
            f"p + {b.planes} * PAC_UIR_PACKED, PAC_UIR_PACKED, 0}};",
            "\treturn uir_run_lanes(&program, &a, s[0].ptr + i, s[0].len, s[PAC_KERNEL_COUNT_STATES].ptr + i);",
            "\t}",
            "#endif", ""]
    return "\n".join(out)


def add_packed(folder, prog: Lowered, isa: str) -> list[Path]:
    """the packed VM's files in an interpreter folder (see the module); returns the kernels' objects"""
    import symjit
    from ..simd import elf
    from .compile_simd import jit_kernel
    folder = Path(folder)
    lanes = LANES[isa]
    simd, objects, frame, seen = {}, [], 0, set()
    for stub in prog.stubs:
        k = stub.kernel
        if k.name in seen:
            continue
        seen.add(k.name)
        app = json.loads(symjit.mir_json(k.application, "json"))
        try:
            elf.no_relocations(app["mir"]["code"])
        except elf.ObjectError:
            continue                                   # its stub runs the C kernel lane by lane
        code = jit_kernel(app, isa, "simd", folder)
        symbol = "pac_v" + k.name                      # pac_vk_<sha16>
        objects.append(folder / elf.write_object(folder, "v" + k.name, symbol, code, isa))
        simd[k.name] = symbol
        frame = max(frame, elf.stack_bytes(app, lanes))
    size = ArenaIndex.of(prog).size
    (folder / "kernel.h").write_text(elf.header("pac_kernel", lanes, 4 * prog.legs, prog.output_count(),
                                                8 * size * lanes + frame + STACK_MARGIN,
                                                f"the UIR VM, {lanes} lanes"))
    with open(folder / "runner.c", "a", encoding="utf-8") as f:
        f.write(packed_c(prog, lanes, simd))
    return objects
