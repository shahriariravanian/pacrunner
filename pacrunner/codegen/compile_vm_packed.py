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
from typing import Optional

from ..uir.types import InputKind, Lowered
from .common import ArenaIndex

LANES = {"avx2": 4, "avx512": 8, "neon": 2}
MIXED_LANES = {"avx2": 8, "avx512": 16, "neon": 4}   # the mixed VM's blocks: f32 planes, twice the f64 lanes (SPLIT.md)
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


def packed_mixed_c(prog: Lowered, lanes: int, splits: dict = None) -> str:
    """runner.c's part for the mixed packed VM (precision mixed, plans/uirvm-asm/SPLIT.md): the program's
    kernels in f64 (kernel_c) as k64_<name>, uir_stub64 (uirvm.c's run_kernel under PAC_MIXED_CPU: runner.c's
    own stubs run the PAC_MIXED kernels), and pac_kernel over a block's arena with float planes. `splits` (stub ->
    compile_vm_split.StubSplit): those stubs run their split kernels' C (A double, B float) instead"""
    from .compile_vm_split import C_HELPERS, stub_c
    splits = splits or {}
    from ..kernels import kernel_c
    from .common import used_kernels
    from .compile_vm import input_code
    b = ArenaIndex.of(prog)
    kernels = {k.name: k for k in used_kernels(prog)}
    out = ["", "/* EXPERIMENTAL (branch asm): the mixed packed VM's f64 kernels and stubs and pac_kernel for umami_pac.c's",
           " * PAC_SIMD path (codegen/compile_vm_packed.py, plans/uirvm-asm/SPLIT.md) */",
           "#if defined(PAC_UIR_PACKED) && defined(PAC_MIXED_CPU)",
           "#define SYMJIT_SLICE_DEFINED  /* pacops.h's symjit_slice */",
           '#include "kernel.h"']
    for k in kernels.values():
        out.append(kernel_c("k64_" + k.name, k.mir))
    if splits:
        out.append(C_HELPERS)
        seen = set()
        for ss in splits.values():
            if ss.tag in seen:
                continue
            seen.add(ss.tag)
            if ss.a_c:
                out.append(ss.a_c)
            out.append(ss.b_c)
    out += ["int uir_stub64(uint32_t stub, const uir_program *g, const uir_arena *a, const uint32_t *w, "
            "const uint32_t *scaleset) {",
            "\tswitch (stub) {"]
    for s, stub in enumerate(prog.stubs):
        if s in splits:
            out += stub_c(prog, splits[s], input_code)
            continue
        k = kernels[stub.kernel.name]
        out.append(f"\tcase {s}: {{  /* {k.name} in f64 */")
        out.append(f"\t\tdouble mem[{k.inputs + k.outputs + 1}];")
        for j, i in enumerate(stub.inputs):
            out.append(f"\t\tmem[{j}] = uir_input(g, a, w, {input_code(i)}u, scaleset);")
        out += [f"\t\tint status = k64_{k.name}(mem);", "\t\tif (status != 0) return status;"]
        for n, c in enumerate(stub.outputs):
            out.append(f"\t\tuir_output(g, a, w, {c}, cx(mem[{k.inputs + 2 * n}], mem[{k.inputs + 2 * n + 1}]));")
        out += ["\t\treturn 0;", "\t\t}"]
    out += ["\tdefault: return -1;", "\t}", "}", "",
            "/* the assembly's kernel rows (uirvm_x64_mixed.S): the f64 stub lane by lane */",
            "int uir_stub_lanes(uint32_t stub, const uir_program *g, const uir_arena *a, const uint32_t *w, "
            "const uint32_t *scaleset) {",
            "\tfor (size_t k = 0; k < a->ld; k++) {",
            "\t\tuir_arena const lane = {a->forms, a->amplitudes, a->planes, a->ld, k};",
            "\t\tint status = uir_stub64(stub, g, &lane, w, scaleset);",
            "\t\tif (status != 0) return status;",
            "\t\t}",
            "\treturn 0;",
            "\t}", "",
            "int pac_kernel(double *mem, const symjit_slice *s, size_t i, const double *params) {",
            "\t(void)mem; (void)params;",
            "\t/* not zeroed (see the f64 VM's); the planes are floats in the doubles' room */",
            f"\tdouble p[{b.size} * PAC_UIR_PACKED] __attribute__((aligned(64)));",
            f"\tuir_arena a = {{p + {b.forms} * PAC_UIR_PACKED, p + {b.amplitudes} * PAC_UIR_PACKED, "
            f"(pac_real *)(p + {b.planes} * PAC_UIR_PACKED), PAC_UIR_PACKED, 0}};",
            "\treturn uir_run_lanes(&program, &a, s[0].ptr + i, s[0].len, s[PAC_KERNEL_COUNT_STATES].ptr + i);",
            "\t}",
            "#endif", ""]
    return "\n".join(out)


def add_packed_mixed(folder, prog: Lowered, isa: str) -> tuple[list[Path], list[str]]:
    """the mixed packed VM's files in an interpreter folder (plans/uirvm-asm/SPLIT.md): kernel.h, runner.c's
    mixed part (packed_mixed_c) and uir_stubs.inc (the f64 kernels inlined: inline_stub_mixed;
    PACRUNNER_UIR_INLINE=0: none); returns (objects: none, the flags of the inlined stubs)"""
    import os
    import symjit
    from ..simd import elf
    folder = Path(folder)
    lanes = MIXED_LANES[isa]
    codes, splits, sdata = {}, {}, []
    flags, kbytes = [], 0
    if os.environ.get("PACRUNNER_UIR_INLINE", "1") != "0" and isa == "neon":
        # aarch64 (branch a64, AARCH64.md step 7): the split kernels (compile_vm_split.inline_splits_a64; in the C
        # too) where they inline, the other stubs' f64 kernels by halves (inline_stub_a64_mixed)
        from .compile_simd import SimdError, kernel_fragment
        from .compile_vm_split import application
        if os.environ.get("PACRUNNER_UIR_MIXED_KERNELS", "split") == "split":
            from .compile_vm_split import inline_splits_a64, stub_splits
            splits, sdata = inline_splits_a64(prog, stub_splits(prog), folder)
        for n, stub in enumerate(prog.stubs):
            k = stub.kernel
            if k.name in codes or n in splits:
                continue
            try:
                codes[k.name] = application({**kernel_fragment(k), "symjit_version": None})
            except (SimdError, KeyError):
                continue
        if codes or splits:
            text, kbytes, done = inline_stubs_a64(prog, codes, folder, mixed=True, pre=splits, pre_data=sdata)
            if done:
                (folder / "uir_stubs.inc").write_text(text)
                flags = ["-DUIR_STUBS", f"-DUIR_STUBS_COUNT={len(prog.stubs)}", f"-DUIR_KSTACK_BYTES={kbytes}"]
    if os.environ.get("PACRUNNER_UIR_INLINE", "1") != "0" and isa != "neon":
        if os.environ.get("PACRUNNER_UIR_MIXED_KERNELS", "split") == "split":
            # the split kernels (compile_vm_split.py): only the stubs that inline are split, in the C too
            from .compile_vm_split import inline_splits, stub_splits
            splits, sdata = inline_splits(prog, stub_splits(prog), isa, LANES[isa], folder)
        for n, stub in enumerate(prog.stubs):  # the f64 kernels symjit lists (no calls, as add_packed's)
            k = stub.kernel
            if k.name in codes or n in splits:
                continue
            app = json.loads(symjit.mir_json(k.application, "json"))
            try:
                elf.no_relocations(app["mir"]["code"])
            except elf.ObjectError:
                continue
            codes[k.name] = app
        if codes or splits:
            text, kbytes, done = inline_stubs(prog, codes, isa, LANES[isa], folder, mixed=True, pre=splits, pre_data=sdata)
            if done:
                kbytes = (kbytes + 63) // 64 * 64
                (folder / "uir_stubs.inc").write_text(text)
                flags = ["-DUIR_STUBS", f"-DUIR_STUBS_COUNT={len(prog.stubs)}", f"-DUIR_KSTACK_BYTES={kbytes}"]
    size = ArenaIndex.of(prog).size
    (folder / "kernel.h").write_text(elf.header("pac_kernel", lanes, 4 * prog.legs, prog.output_count(),
                                                8 * size * lanes + kbytes + STACK_MARGIN,
                                                f"the mixed UIR VM, {lanes} lanes"))
    with open(folder / "runner.c", "a", encoding="utf-8") as f:
        f.write(packed_mixed_c(prog, lanes, splits))
    return [], flags


def add_packed(folder, prog: Lowered, isa: str) -> tuple[list[Path], list[str]]:
    """the packed VM's files in an interpreter folder (see the module); returns the kernels' objects and the
    flags of the inlined stubs (uir_stubs.inc, where symjit lists the kernels: inline_stubs;
    PACRUNNER_UIR_INLINE=0: none)"""
    import os
    import symjit
    from ..simd import elf
    from .compile_simd import jit_kernel
    folder = Path(folder)
    lanes = LANES[isa]
    simd, objects, frame, seen, codes = {}, [], 0, set(), {}
    if isa == "neon":   # aarch64 (branch a64, AARCH64.md step 7): no kernel objects; the kernels inlined, else C lane by lane
        from .compile_simd import SimdError, kernel_fragment
        from .compile_vm_split import application
        for stub in prog.stubs:
            k = stub.kernel
            if k.name in codes or os.environ.get("PACRUNNER_UIR_INLINE", "1") == "0":
                continue
            try:
                codes[k.name] = application({**kernel_fragment(k), "symjit_version": None})
            except (SimdError, KeyError):
                continue
        flags, kbytes = [], 0
        if codes:
            text, kbytes, done = inline_stubs_a64(prog, codes, folder)
            if done:
                (folder / "uir_stubs.inc").write_text(text)
                flags = ["-DUIR_STUBS", f"-DUIR_STUBS_COUNT={len(prog.stubs)}", f"-DUIR_KSTACK_BYTES={kbytes}"]
        size = ArenaIndex.of(prog).size
        (folder / "kernel.h").write_text(elf.header("pac_kernel", lanes, 4 * prog.legs, prog.output_count(),
                                                    8 * size * lanes + kbytes + STACK_MARGIN, f"the UIR VM, {lanes} lanes"))
        with open(folder / "runner.c", "a", encoding="utf-8") as f:
            f.write(packed_c(prog, lanes, simd))
        return [], flags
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
        codes[k.name] = app
        frame = max(frame, elf.stack_bytes(app, lanes))
    flags, kbytes = [], 0
    if codes and os.environ.get("PACRUNNER_UIR_INLINE", "1") != "0":
        text, kbytes, done = inline_stubs(prog, codes, isa, lanes, folder)
        if done:
            kbytes = (kbytes + 63) // 64 * 64
            (folder / "uir_stubs.inc").write_text(text)
            flags = ["-DUIR_STUBS", f"-DUIR_STUBS_COUNT={len(prog.stubs)}", f"-DUIR_KSTACK_BYTES={kbytes}"]
    size = ArenaIndex.of(prog).size
    (folder / "kernel.h").write_text(elf.header("pac_kernel", lanes, 4 * prog.legs, prog.output_count(),
                                                8 * size * lanes + frame + kbytes + STACK_MARGIN,
                                                f"the UIR VM, {lanes} lanes"))
    with open(folder / "runner.c", "a", encoding="utf-8") as f:
        f.write(packed_c(prog, lanes, simd))
    return objects, flags


# ---- the kernels' bodies inlined into the packed VM (uir_stubs.inc) ---------------------------------------
#
# A symjit SIMD kernel (indirect mode) is a prologue (5 registers saved, each state slice copied into a frame,
# Mem i at [r13 + VW i]; the stack slots at [rbx + ..], rbx 64-aligned), the body, and an epilogue (the
# outputs, Mem n_states + j, copied to their slices). The body addresses memory only through r13, rbx and rip
# (checked): symjit's disassembler (symjit >= 2.30.0, feature `disasm`) lists the body, between the labels
# its generators put after the prologue and before the epilogue, as plain assembler text with the stub's own
# label prefix (.Lk<s>_) and the kernel's data prefix (.Lkd<n>_), and the data area once per kernel. Here each
# [r13 + VW i] becomes the stub's input i where it lives (an arena column: a plane of L, R or D, a form of L
# or R; a scale or the factor: a broadcast column in the scratch area) or output slot j, each [rbx + ..] a
# compacted stack slot in the scratch area (r11, 64-aligned in the packed VM's frame). The same instructions
# on the same values: the kernel's bits.
#
# The stub, entered from uirvm_x64_packed.S's .Lkernel (rbx = w, rbp = rfactors, r12 = planes, r13 = VW,
# r15 = edges; rdi = the row's scale set, rsi = g->scales): its bases (rax D, rcx L, rdx R, r8 L's form,
# r9 R's form), the broadcast columns, the body, then each output pair into its component of D as uir_output
# (KERNEL_DIRECT: the pair, else pair x factor; SET: =, else old +), and on to the next row.

import re as _re

_GPR = _re.compile(r"\b(r(?:[abcd]x|[sd]i|[sb]p|ip|\d+[dwb]?)|e(?:[abcd]x|[sd]i|[sb]p)|[abcd][lh])\b")
_MEM = _re.compile(r"(?:(?:[xyz]mm|q)word ptr )?\[(r13|rbx)(?:\+(0x[0-9a-f]+|\d+))?\]")


class InlineError(ValueError):
    pass


def inline_stub(s: int, stub, body: list[str], lanes: int) -> tuple[str, int]:
    """stub s's code (see above) from its kernel's body (symjit's lines, labels .Lk<s>_*); returns (the text,
    the scratch bytes it uses)"""
    vw = 8 * lanes
    nin = len(stub.inputs)
    consts = [j for j, i in enumerate(stub.inputs) if i.kind in (InputKind.SCALE, InputKind.FACTOR)]
    cslot = {j: k for k, j in enumerate(consts)}
    out_base = len(consts) * vw
    stack_base = out_base + 2 * len(stub.outputs) * vw
    stack = {}
    bases = set()

    def where(i, within):
        if i.kind in (InputKind.IN_L, InputKind.IN_R, InputKind.OUT):
            reg = {InputKind.IN_L: "rcx", InputKind.IN_R: "rdx", InputKind.OUT: "rax"}[i.kind]
            bases.add(reg)
            return f"[{reg} + {(2 * i.n + int(i.im)) * vw + within}]"
        if i.kind in (InputKind.MOMENTUM_U, InputKind.MOMENTUM_V):
            reg = "r8" if i.kind == InputKind.MOMENTUM_U else "r9"
            bases.add(reg)
            return f"[{reg} + {i.n * vw + within}]"
        raise AssertionError(i)

    def rewrite(line):
        operands = line.split(None, 1)[1] if " " in line else ""
        if set(_GPR.findall(operands)) - {"r13", "rbx", "rip"} or ".insn" in line or line.startswith("."):
            raise InlineError(f"the body uses another register or a directive: {line}")
        first = operands.split(",")[0]

        def sub(m):
            off = int(m.group(2), 0) if m.group(2) else 0
            slot, within = divmod(off, vw)
            if m.group(1) == "rbx":
                k = stack.setdefault(slot, len(stack))
                return f"[r11 + {stack_base + k * vw + within}]"
            if slot >= nin:
                j = slot - nin
                if j >= 2 * len(stub.outputs):
                    raise InlineError(f"Mem {slot}: beyond the outputs")
                return f"[r11 + {out_base + j * vw + within}]"
            if m.group(0) in first:
                raise InlineError(f"the body writes its input {slot}: {line}")
            i = stub.inputs[slot]
            if slot in cslot:
                return f"[r11 + {cslot[slot] * vw + within}]"
            return where(i, within)
        return _MEM.sub(sub, line)

    text = [l if l.endswith(":") else rewrite(l) for l in body]
    pre = [f".Lstub_{s}:                             /* {stub.kernel.name}: the inlined body */",
           "    lea r11, [rsp + F_KS + 63]",
           "    and r11, -64"]
    pre += ["    FIELD_D eax", "    EDGE_PLANE rax, eax"]   # D: the outputs' destination (and OUT inputs)
    if "rcx" in bases or "r8" in bases:
        pre += ["    mov ecx, [rbx + 4]", "    and ecx, 0x1fff"]
        if "r8" in bases:
            pre += ["    mov r8d, [r15 + 4 * rcx]", "    shr r8d, 15", "    and r8d, 0xff", "    shl r8d, 2",
                    "    imul r8, r13", "    add r8, [rsp + F_FORMS]"]
        if "rcx" in bases:
            pre += ["    EDGE_PLANE rcx, ecx"]
    if "rdx" in bases or "r9" in bases:
        pre += ["    mov edx, [rbx + 4]", "    shr edx, 13", "    and edx, 0x1fff"]
        if "r9" in bases:
            pre += ["    mov r9d, [r15 + 4 * rdx]", "    shr r9d, 15", "    and r9d, 0xff", "    shl r9d, 2",
                    "    imul r9, r13", "    add r9, [rsp + F_FORMS]"]
        if "rdx" in bases:
            pre += ["    EDGE_PLANE rdx, edx"]
    for j in consts:
        i = stub.inputs[j]
        if i.kind == InputKind.SCALE:          # g->scales[2 scaleset[n]]
            pre += [f"    mov r10d, [rdi + {4 * i.n}]", "    shl r10, 4", "    vbroadcastsd V(0), [rsi + r10]"]
        else:                                  # the row's factor (re, im): rfactors = factors (f64)
            pre += ["    mov r10d, [rbx + 4]", "    shr r10d, 26", "    shl r10d, 4",
                    f"    vbroadcastsd V(0), [rbp + r10 + {8 * int(i.im)}]"]
        pre += [f"    vmovapd [r11 + {cslot[j] * vw}], V(0)"]
    post = ["    mov r10d, [rbx]", "    and r10d, 31", "    cmp r10d, 12          /* KERNEL_DIRECT: the pairs as they are */",
            f"    je .Lk{s}_store",
            "    mov r10d, [rbx + 4]", "    shr r10d, 26", "    shl r10d, 4",
            "    vbroadcastsd V(6), [rbp + r10]", "    vbroadcastsd V(7), [rbp + r10 + 8]"]
    for n in range(len(stub.outputs)):         # pair x factor: mul(pair, f)
        o = out_base + 2 * n * vw
        post += [f"    vmovapd V(0), [r11 + {o}]", f"    vmovapd V(1), [r11 + {o + vw}]",
                 "    CMULP V(2), V(3), V(0), V(1), V(6), V(7), V(4)",
                 f"    vmovapd [r11 + {o}], V(2)", f"    vmovapd [r11 + {o + vw}], V(3)"]
    post += [f".Lk{s}_store:", "    test dword ptr [rbx], 0x40", f"    jnz .Lk{s}_set"]
    for n, c in enumerate(stub.outputs):       # old + value
        o = out_base + 2 * n * vw
        post += [f"    vmovupd V(0), [rax + {2 * c * vw}]", f"    vmovupd V(1), [rax + {(2 * c + 1) * vw}]",
                 f"    vaddpd V(0), V(0), [r11 + {o}]", f"    vaddpd V(1), V(1), [r11 + {o + vw}]",
                 f"    vmovupd [rax + {2 * c * vw}], V(0)", f"    vmovupd [rax + {(2 * c + 1) * vw}], V(1)"]
    post += ["    jmp .Lnext", f".Lk{s}_set:"]
    for n, c in enumerate(stub.outputs):
        o = out_base + 2 * n * vw
        post += [f"    vmovapd V(0), [r11 + {o}]", f"    vmovapd V(1), [r11 + {o + vw}]",
                 f"    vmovupd [rax + {2 * c * vw}], V(0)", f"    vmovupd [rax + {(2 * c + 1) * vw}], V(1)"]
    post += ["    jmp .Lnext", ""]
    body_text = ["    " + l if not l.endswith(":") else l for l in text]
    return "\n".join(pre + body_text + post), stack_base + len(stack) * vw


def inline_stub_mixed(s: int, stub, body: list[str], klanes: int) -> tuple[str, int]:
    """the mixed packed VM's stub s (uirvm_x64_mixed.S, plans/uirvm-asm/SPLIT.md): the f64 kernel's body (klanes
    doubles, one vector: VW = 8 klanes bytes, the mixed VM's too) run on each half of the block in turn (esi
    counts them; the body touches no other register than r13, rbx and rip, rewritten). Its inputs: a plane
    component of L, R or D (floats) widened into the scratch area (r11) for the half; a form of L or R (doubles)
    read where it is (r8, r9: the half's column); a scale or the factor a broadcast column. Its outputs as
    uir_output (KERNEL_DIRECT: the pair, else mul(pair, factor); SET: =, else old + value; in double), each
    rounded into its float half. rax, rcx, rdx: D's, L's and R's planes, moved by half a column (VW / 2) for
    the second half, r8, r9 by VW. Returns (the text, the scratch bytes it uses)."""
    vw = 8 * klanes
    nin = len(stub.inputs)
    plane_kinds = (InputKind.IN_L, InputKind.IN_R, InputKind.OUT)
    consts = [j for j, i in enumerate(stub.inputs) if i.kind in (InputKind.SCALE, InputKind.FACTOR)]
    planes = [j for j, i in enumerate(stub.inputs) if i.kind in plane_kinds]
    slot_of = {j: k for k, j in enumerate(consts + planes)}
    out_base = len(slot_of) * vw
    stack_base = out_base + 2 * len(stub.outputs) * vw
    stack = {}
    bases = {"rax"}
    base_of = {InputKind.IN_L: "rcx", InputKind.IN_R: "rdx", InputKind.OUT: "rax"}
    for j in planes:
        bases.add(base_of[stub.inputs[j].kind])

    def rewrite(line):
        operands = line.split(None, 1)[1] if " " in line else ""
        if set(_GPR.findall(operands)) - {"r13", "rbx", "rip"} or ".insn" in line or line.startswith("."):
            raise InlineError(f"the body uses another register or a directive: {line}")
        first = operands.split(",")[0]

        def sub(m):
            off = int(m.group(2), 0) if m.group(2) else 0
            slot, within = divmod(off, vw)
            if m.group(1) == "rbx":
                k = stack.setdefault(slot, len(stack))
                return f"[r11 + {stack_base + k * vw + within}]"
            if slot >= nin:
                j = slot - nin
                if j >= 2 * len(stub.outputs):
                    raise InlineError(f"Mem {slot}: beyond the outputs")
                return f"[r11 + {out_base + j * vw + within}]"
            if m.group(0) in first:
                raise InlineError(f"the body writes its input {slot}: {line}")
            if slot in slot_of:
                return f"[r11 + {slot_of[slot] * vw + within}]"
            i = stub.inputs[slot]
            reg = "r8" if i.kind == InputKind.MOMENTUM_U else "r9"
            bases.add(reg)
            return f"[{reg} + {2 * i.n * vw + within}]"   # form component n: 2 n VW (ld doubles = 2 VW)
        return _MEM.sub(sub, line)

    text = [l if l.endswith(":") else rewrite(l) for l in body]
    pre = [f".Lstub_{s}:                             /* {stub.kernel.name}: the inlined f64 body, twice */",
           "    lea r11, [rsp + F_KS + 63]",
           "    and r11, -64",
           "    FIELD_D eax", "    EDGE_PLANE rax, eax"]
    if "rcx" in bases or "r8" in bases:
        pre += ["    mov ecx, [rbx + 4]", "    and ecx, 0x1fff"]
        if "r8" in bases:
            pre += ["    mov r8d, [r15 + 4 * rcx]", "    shr r8d, 15", "    and r8d, 0xff", "    shl r8d, 3",
                    "    imul r8, r13", "    add r8, [rsp + F_FORMS]"]
        if "rcx" in bases:
            pre += ["    EDGE_PLANE rcx, ecx"]
    if "rdx" in bases or "r9" in bases:
        pre += ["    mov edx, [rbx + 4]", "    shr edx, 13", "    and edx, 0x1fff"]
        if "r9" in bases:
            pre += ["    mov r9d, [r15 + 4 * rdx]", "    shr r9d, 15", "    and r9d, 0xff", "    shl r9d, 3",
                    "    imul r9, r13", "    add r9, [rsp + F_FORMS]"]
        if "rdx" in bases:
            pre += ["    EDGE_PLANE rdx, edx"]
    for j in consts:
        i = stub.inputs[j]
        if i.kind == InputKind.SCALE:          # g->scales[2 scaleset[n]] (double)
            pre += [f"    mov r10d, [rdi + {4 * i.n}]", "    shl r10, 4", "    vbroadcastsd V(0), [rsi + r10]"]
        else:                                  # the row's factor (re, im): g->factors (double)
            pre += ["    mov r10d, [rbx + 4]", "    shr r10d, 26", "    shl r10d, 4", "    add r10, [rsp + F_FACTORS]",
                    f"    vbroadcastsd V(0), [r10 + {8 * int(i.im)}]"]
        pre += [f"    vmovapd [r11 + {slot_of[j] * vw}], V(0)"]
    pre += ["    xor esi, esi", f".Lk{s}_half:"]
    for j in planes:                           # the half's plane inputs, widened
        i = stub.inputs[j]
        pre += [f"    vmovups H(0), [{base_of[i.kind]} + {(2 * i.n + int(i.im)) * vw}]", "    vcvtps2pd V(0), H(0)",
                f"    vmovapd [r11 + {slot_of[j] * vw}], V(0)"]
    post = ["    mov r10d, [rbx]", "    and r10d, 31", "    cmp r10d, 12          /* KERNEL_DIRECT: the pairs as they are */",
            f"    je .Lk{s}_store",
            "    mov r10d, [rbx + 4]", "    shr r10d, 26", "    shl r10d, 4", "    add r10, [rsp + F_FACTORS]",
            "    vbroadcastsd V(6), [r10]", "    vbroadcastsd V(7), [r10 + 8]"]
    for n in range(len(stub.outputs)):         # pair x factor: mul(pair, f), in double
        o = out_base + 2 * n * vw
        post += [f"    vmovapd V(0), [r11 + {o}]", f"    vmovapd V(1), [r11 + {o + vw}]",
                 "    vmulpd V(4), V(1), V(7)", "    vmulpd V(2), V(0), V(6)", "    vsubpd V(2), V(2), V(4)",
                 "    vmulpd V(4), V(1), V(6)", "    vmulpd V(3), V(0), V(7)", "    vaddpd V(3), V(3), V(4)",
                 f"    vmovapd [r11 + {o}], V(2)", f"    vmovapd [r11 + {o + vw}], V(3)"]
    post += [f".Lk{s}_store:", "    test dword ptr [rbx], 0x40", f"    jnz .Lk{s}_set"]
    for n, c in enumerate(stub.outputs):       # old + value, rounded
        o = out_base + 2 * n * vw
        for part in (0, 1):
            dst = f"[rax + {(2 * c + part) * vw}]"
            post += [f"    vmovups H(0), {dst}", "    vcvtps2pd V(0), H(0)", f"    vaddpd V(0), V(0), [r11 + {o + part * vw}]",
                     "    vcvtpd2ps H(0), V(0)", f"    vmovups {dst}, H(0)"]
    post += [f"    jmp .Lk{s}_next", f".Lk{s}_set:"]
    for n, c in enumerate(stub.outputs):       # value, rounded
        o = out_base + 2 * n * vw
        for part in (0, 1):
            post += [f"    vmovapd V(0), [r11 + {o + part * vw}]", "    vcvtpd2ps H(0), V(0)",
                     f"    vmovups [rax + {(2 * c + part) * vw}], H(0)"]
    post += [f".Lk{s}_next:"]
    for reg in sorted(bases & {"rax", "rcx", "rdx"}):
        post += [f"    add {reg}, {vw // 2}"]
    for reg in sorted(bases & {"r8", "r9"}):
        post += [f"    add {reg}, {vw}"]
    post += ["    inc esi", "    cmp esi, 2", f"    jb .Lk{s}_half", "    jmp .Lnext", ""]
    body_text = ["    " + l if not l.endswith(":") else l for l in text]
    return "\n".join(pre + body_text + post), stack_base + len(stack) * vw


# ---- AArch64 (branch a64, plans/uirvm-asm/AARCH64.md step 7): the kernels' bodies in uirvm_a64_packed.S ---------
#
# symjit's AArch64 SIMD kernel (indirect mode) keeps Mem i at [x19 + 16 i] (one float64x2 q register a slot), its
# stack at x24 and its constants at x25 (the first constant's address); the body uses x9-x12 (scratch), x15 and
# x30 (its local subroutines: bl/ret) besides (checked). Its application is the kernel's real fragment
# (compile_simd.kernel_fragment: kernel_c's operations, fused ones as fma: the C stub's bits; symjit's own complex
# Times rounds the other product on AArch64). The stub (entered from the VM's Lkernel: x9 = the row's scale set,
# x10 = g->scales) saves the VM's x19 and x24 (frame F_SAVE), points x19 at a Mem block in the frame (F_KS): the
# constant inputs (scales, the factor: ld1r columns) and the forms (copied) at their slots, the outputs after them;
# a plane input (L, R or D) is rewritten to its arena address ([x14 L, x16 R, x13 D + 32 n + 16 im]: no copy), an
# ldp/stp pair split where its slots part. x24 = the stack after the Mem block, x25 = the kernel's constants
# (adr). After the body: x19, x24, x25 back, then each output pair into its component of D as uir_output_lanes
# (KERNEL_DIRECT: the pair, else mul(pair, factor) as FCMLA's; SET: =, else old +), and on (NEXT).

_A64_REG = _re.compile(r"\b([xw](\d+)|sp|xzr|wzr)\b")
_A64_OK = {9, 10, 11, 12, 15, 19, 24, 25, 30}
_A64_MEM = _re.compile(r"\[x19(?:, #(\d+))?\]")


def inline_stub_a64(s: int, stub, body: list[str], consts: Optional[str]) -> tuple[str, int]:
    """stub s's code for uirvm_a64_packed.S (see above) from its kernel's body (labels Lk<s>_*); consts: the
    kernel's constants label (None: it has none); returns (the text, the scratch bytes it uses)"""
    nin, nout = len(stub.inputs), 2 * len(stub.outputs)
    plane_base = {InputKind.IN_L: "x14", InputKind.IN_R: "x16", InputKind.OUT: "x13"}
    planes = {j: (plane_base[i.kind], 32 * i.n + 16 * int(i.im)) for j, i in enumerate(stub.inputs) if i.kind in plane_base}
    mem_bytes = 16 * (nin + nout)
    stack_top = 0

    def where(slot):                           # (base, offset) of Mem slot
        return planes.get(slot, ("x19", 16 * slot))

    def rewrite(line):
        nonlocal stack_top
        op, _, operands = line.partition(" ")
        operands = operands.strip()
        regs = {m.group(0) for m in _A64_REG.finditer(operands)}
        for r in regs - {"xzr", "wzr"}:
            if r == "sp" or int(r[1:]) not in _A64_OK:
                raise InlineError(f"the body uses another register: {line}")
        if line.startswith(".") or ".insn" in line:
            raise InlineError(f"a directive: {line}")
        if "x24" in regs:                      # its stack: the area after the Mem block, as large as it reaches
            imms = [int(x) for x in _re.findall(r"#(\d+)", operands)]
            stack_top = max(stack_top, max(imms, default=0) + 64)
        if "x25" in regs and consts is None:
            raise InlineError("constants without a label")
        if "x19" not in regs:
            return [line]
        m = _A64_MEM.search(operands)
        if op in ("ldr", "str") and m and operands.startswith("q"):
            off = int(m.group(1) or 0)
            if off % 16:
                raise InlineError(f"Mem offset {off}: {line}")
            slot = off // 16
            if op == "str" and slot < nin:
                raise InlineError(f"the body writes its input {slot}: {line}")
            base, o = where(slot)
            return [f"{op} {operands[:m.start()]}[{base}, #{o}]{operands[m.end():]}"]
        if op in ("ldp", "stp") and m and operands.startswith("q"):
            off = int(m.group(1) or 0)
            if off % 16 or m.end() != len(operands):
                raise InlineError(f"Mem pair at {off}: {line}")
            slot = off // 16
            if op == "stp" and slot < nin:
                raise InlineError(f"the body writes its input {slot}: {line}")
            (b1, o1), (b2, o2) = where(slot), where(slot + 1)
            r1, r2 = [x.strip() for x in operands[:m.start()].rstrip(", ").split(",")]
            if b1 == b2 and o2 == o1 + 16 and o1 <= 1008:
                return [f"{op} {r1}, {r2}, [{b1}, #{o1}]"]
            single = "ldr" if op == "ldp" else "str"
            return [f"{single} {r1}, [{b1}, #{o1}]", f"{single} {r2}, [{b2}, #{o2}]"]
        if op == "add" and _re.fullmatch(r"x(9|1[0-2]), x19, #(\d+)", operands):
            off = int(operands.rsplit("#", 1)[1])
            if any(sl in planes for sl in (off // 16, off // 16 + 1)) or off % 16:
                raise InlineError(f"a Mem address in a register: {line}")
            return [line]
        raise InlineError(f"x19 as: {line}")

    text = []
    for l in body:
        text += [l] if l.endswith(":") else ["    " + x for x in rewrite(l)]
    stack_bytes = (stack_top + 15) // 16 * 16
    bases = {b for b, _ in planes.values()}
    pre = [f"Lstub_{s}:                              /* {stub.kernel.name}: the inlined body */",
           "    ldp w11, w12, [x19]                 /* the row: w0, w1 */",
           "    stp x19, x24, [sp, #F_SAVE]"]
    pre += ["    ubfx w13, w11, #9, #13", "    EDGE_PLANE 13, w13"]   # D: the outputs' destination (and OUT inputs)
    if "x14" in bases:
        pre += ["    and w14, w12, #0x1fff", "    EDGE_PLANE 14, w14"]
    if "x16" in bases:
        pre += ["    ubfx w16, w12, #13, #13", "    EDGE_PLANE 16, w16"]
    pre += ["    add x19, sp, #F_KS"]
    for j, i in enumerate(stub.inputs):
        if j in planes:
            continue
        if i.kind == InputKind.SCALE:          # g->scales[2 scaleset[n]]
            pre += [f"    ldr w15, [x9, #{4 * i.n}]", "    add x15, x10, x15, lsl #4"]
        elif i.kind == InputKind.FACTOR:       # g->factors[2 X + im] (rfactors: the double build's factors)
            pre += ["    lsr w15, w12, #26", "    add x15, x27, x15, lsl #4"]
            if i.im:
                pre += ["    add x15, x15, #8"]
        elif i.kind in (InputKind.MOMENTUM_U, InputKind.MOMENTUM_V):   # the form of L (u) or R (v): component n
            field = "and w15, w12, #0x1fff" if i.kind == InputKind.MOMENTUM_U else "ubfx w15, w12, #13, #13"
            pre += [f"    {field}", "    ldr w15, [x26, w15, uxtw #2]", "    FORM_ADDR 15, 15",
                    f"    ldr q0, [x15, #{16 * i.n}]", f"    str q0, [x19, #{16 * j}]"]
            continue
        else:
            raise InlineError(f"input {i}")
        pre += ["    ld1r {v0.2d}, [x15]", f"    str q0, [x19, #{16 * j}]"]
    pre += [f"    add x24, x19, #{mem_bytes}"]
    if consts is not None:
        pre += [f"    adr x25, {consts}"]
    post = ["    mov x25, #16", "    ldp x19, x24, [sp, #F_SAVE]",
            "    ldr w11, [x19]", "    and w12, w11, #31", "    cmp w12, #12          /* KERNEL_DIRECT: the pairs as they are */",
            f"    b.eq Lst{s}_store",
            "    ldr w12, [x19, #4]", "    lsr w12, w12, #26", "    add x12, x27, x12, lsl #4",
            "    ldr q6, [x12]                       /* the factor (re, im) */",
            "    add x12, sp, #F_KS"]
    for n in range(len(stub.outputs)):         # mul(pair, f) as FCMLA's: re = fma(-p.im, f.im, fma(p.re, f.re, 0)), ..
        o = 16 * (nin + 2 * n)
        post += [f"    ldp q0, q1, [x12, #{o}]" if o <= 1008 else f"    ldr q0, [x12, #{o}]\n    ldr q1, [x12, #{o + 16}]",
                 "    movi v2.2d, #0", "    movi v3.2d, #0",
                 "    fmla v2.2d, v0.2d, v6.d[0]", "    fmls v2.2d, v1.2d, v6.d[1]",
                 "    fmla v3.2d, v0.2d, v6.d[1]", "    fmla v3.2d, v1.2d, v6.d[0]",
                 f"    stp q2, q3, [x12, #{o}]" if o <= 1008 else f"    str q2, [x12, #{o}]\n    str q3, [x12, #{o + 16}]"]
    post += [f"Lst{s}_store:", "    add x12, sp, #F_KS", f"    tbnz w11, #6, Lst{s}_set"]
    for n, c in enumerate(stub.outputs):       # old + value
        o = 16 * (nin + 2 * n)
        post += [f"    ldr q0, [x12, #{o}]", f"    ldr q1, [x12, #{o + 16}]",
                 f"    ldp q2, q3, [x13, #{32 * c}]" if 32 * c <= 1008 else f"    ldr q2, [x13, #{32 * c}]\n    ldr q3, [x13, #{32 * c + 16}]",
                 "    fadd v2.2d, v2.2d, v0.2d", "    fadd v3.2d, v3.2d, v1.2d",
                 f"    stp q2, q3, [x13, #{32 * c}]" if 32 * c <= 1008 else f"    str q2, [x13, #{32 * c}]\n    str q3, [x13, #{32 * c + 16}]"]
    post += ["    NEXT", f"Lst{s}_set:"]
    for n, c in enumerate(stub.outputs):
        o = 16 * (nin + 2 * n)
        post += [f"    ldr q0, [x12, #{o}]", f"    ldr q1, [x12, #{o + 16}]",
                 f"    stp q0, q1, [x13, #{32 * c}]" if 32 * c <= 1008 else f"    str q0, [x13, #{32 * c}]\n    str q1, [x13, #{32 * c + 16}]"]
    post += ["    NEXT", ""]
    if mem_bytes + stack_bytes > 1 << 15:
        raise InlineError("scratch too large")
    return "\n".join(pre + text + post), mem_bytes + stack_bytes


def _a64_check(body: list[str]) -> int:
    """the body's registers checked (x9-x12, x15, x19, x24, x25, x30); returns the stack bytes it reaches"""
    top = 0
    for line in body:
        if line.endswith(":"):
            continue
        op, _, operands = line.partition(" ")
        if line.startswith(".") or ".insn" in line:
            raise InlineError(f"a directive: {line}")
        regs = {m.group(0) for m in _A64_REG.finditer(operands)} - {"xzr", "wzr"}
        if any(r == "sp" or int(r[1:]) not in _A64_OK for r in regs):
            raise InlineError(f"the body uses another register: {line}")
        if "x24" in regs:
            top = max(top, max((int(x) for x in _re.findall(r"#(\d+)", operands)), default=0) + 64)
    return (top + 15) // 16 * 16


def inline_stub_a64_mixed(s: int, stub, body: list[str], consts: Optional[str]) -> tuple[str, int]:
    """the mixed packed VM's stub s (uirvm_a64_mixed.S, blocks of 4: float planes, double forms in two halves):
    the f64 kernel's body (float64x2) run on each half in turn. Every input is copied, as uir_input reads it, into
    a Mem block per half (F_KS, F_KS + M): a plane component (L, R or D) widened (fcvtl: the half's 2 floats), a
    form component (the half's 2 doubles), a scale or the factor broadcast (double); x19 = the half's block (the
    body's Mem as it is), x24 = the stack after the two, x25 = the kernel's constants. Then each output pair of both
    halves as uir_output (KERNEL_DIRECT: the pair, else mul(pair, factor) unfused, in double; SET: =, else old +
    value, in double), rounded into its float component (fcvtn, fcvtn2). Returns (the text, the scratch bytes)."""
    nin, nout = len(stub.inputs), 2 * len(stub.outputs)
    stack_bytes = _a64_check(body)
    if consts is None and any("x25" in l for l in body):
        raise InlineError("constants without a label")
    m = 16 * (nin + nout)                      # a Mem block
    if 2 * m > 4095 or 2 * m + stack_bytes > 1 << 15:
        raise InlineError("scratch too large")
    base = {InputKind.IN_L: "x14", InputKind.IN_R: "x16", InputKind.OUT: "x13"}
    used = {base[i.kind] for i in stub.inputs if i.kind in base}
    pre = [f"Lstub_{s}:                              /* {stub.kernel.name}: the inlined f64 body, a half at a time */",
           "    ldp w11, w12, [x19]                 /* the row: w0, w1 */",
           "    stp x19, x24, [sp, #F_SAVE]",
           "    ubfx w13, w11, #9, #13", "    EDGE_PLANE 13, w13"]   # D: the outputs' destination (and OUT inputs)
    if "x14" in used:
        pre += ["    and w14, w12, #0x1fff", "    EDGE_PLANE 14, w14"]
    if "x16" in used:
        pre += ["    ubfx w16, w12, #13, #13", "    EDGE_PLANE 16, w16"]
    pre += ["    add x19, sp, #F_KS"]
    for j, i in enumerate(stub.inputs):
        lo, hi = f"[x19, #{16 * j}]", f"[x19, #{m + 16 * j}]"
        if i.kind in base:                     # the component's 4 floats: halves widened
            pre += [f"    ldr q0, [{base[i.kind]}, #{32 * i.n + 16 * int(i.im)}]", "    fcvtl v1.2d, v0.2s",
                    "    fcvtl2 v2.2d, v0.4s", f"    str q1, {lo}", f"    str q2, {hi}"]
            continue
        if i.kind in (InputKind.MOMENTUM_U, InputKind.MOMENTUM_V):   # the form of L (u) or R (v): component n's halves
            field = "and w15, w12, #0x1fff" if i.kind == InputKind.MOMENTUM_U else "ubfx w15, w12, #13, #13"
            pre += [f"    {field}", "    ldr w15, [x26, w15, uxtw #2]", "    FORM_ADDR 15, 15",
                    f"    ldp q1, q2, [x15, #{32 * i.n}]", f"    str q1, {lo}", f"    str q2, {hi}"]
            continue
        if i.kind == InputKind.SCALE:          # g->scales[2 scaleset[n]]
            pre += [f"    ldr w15, [x9, #{4 * i.n}]", "    add x15, x10, x15, lsl #4"]
        elif i.kind == InputKind.FACTOR:       # g->factors[2 X + im] (double)
            pre += ["    lsr w15, w12, #26", "    ldr x17, [x21, #G_FACTORS]", "    add x15, x17, x15, lsl #4"]
            if i.im:
                pre += ["    add x15, x15, #8"]
        else:
            raise InlineError(f"input {i}")
        pre += ["    ld1r {v0.2d}, [x15]", f"    str q0, {lo}", f"    str q0, {hi}"]
    pre += [f"    add x24, x19, #{2 * m}"]
    if consts is not None:
        pre += [f"    adr x25, {consts}"]
    pre += [f"Lst{s}_half:"]
    loop = [f"    add x19, x19, #{m}", "    cmp x19, x24", f"    b.lo Lst{s}_half"]
    post = ["    mov x25, #16", "    ldp x19, x24, [sp, #F_SAVE]", "    add x12, sp, #F_KS",
            "    ldr w11, [x19]", "    and w15, w11, #31", "    cmp w15, #12          /* KERNEL_DIRECT: the pairs as they are */",
            f"    b.eq Lst{s}_store",
            "    ldr w15, [x19, #4]", "    lsr w15, w15, #26", "    ldr x17, [x21, #G_FACTORS]", "    add x15, x17, x15, lsl #4",
            "    ldr q6, [x15]                       /* the factor (re, im), double */"]
    for n in range(len(stub.outputs)):         # mul(pair, f), unfused: re = p.re f.re - p.im f.im, im = p.re f.im + p.im f.re
        for h in (0, 1):
            o = h * m + 16 * (nin + 2 * n)
            post += [f"    ldr q0, [x12, #{o}]", f"    ldr q1, [x12, #{o + 16}]",
                     "    fmul v2.2d, v0.2d, v6.d[0]", "    fmul v4.2d, v1.2d, v6.d[1]", "    fsub v2.2d, v2.2d, v4.2d",
                     "    fmul v3.2d, v0.2d, v6.d[1]", "    fmul v4.2d, v1.2d, v6.d[0]", "    fadd v3.2d, v3.2d, v4.2d",
                     f"    str q2, [x12, #{o}]", f"    str q3, [x12, #{o + 16}]"]
    post += [f"Lst{s}_store:", f"    tbnz w11, #6, Lst{s}_set"]
    for n, c in enumerate(stub.outputs):       # old + value (double), rounded
        for part in (0, 1):
            o, d = 16 * (nin + 2 * n + part), f"[x13, #{32 * c + 16 * part}]"
            post += [f"    ldr q0, {d}", "    fcvtl v1.2d, v0.2s", "    fcvtl2 v2.2d, v0.4s",
                     f"    ldr q3, [x12, #{o}]", f"    ldr q4, [x12, #{m + o}]",
                     "    fadd v1.2d, v1.2d, v3.2d", "    fadd v2.2d, v2.2d, v4.2d",
                     "    fcvtn v0.2s, v1.2d", "    fcvtn2 v0.4s, v2.2d", f"    str q0, {d}"]
    post += ["    NEXT", f"Lst{s}_set:"]
    for n, c in enumerate(stub.outputs):       # value, rounded
        for part in (0, 1):
            o, d = 16 * (nin + 2 * n + part), f"[x13, #{32 * c + 16 * part}]"
            post += [f"    ldr q1, [x12, #{o}]", f"    ldr q2, [x12, #{m + o}]",
                     "    fcvtn v0.2s, v1.2d", "    fcvtn2 v0.4s, v2.2d", f"    str q0, {d}"]
    post += ["    NEXT", ""]
    text = [l if l.endswith(":") else "    " + l for l in body]
    return "\n".join(pre + text + loop + post), 2 * m + stack_bytes


def inline_stubs_a64(prog: Lowered, codes: dict, folder, mixed: bool = False, pre: dict = None,
                     pre_data: list = ()) -> tuple[str, int, set]:
    """uir_stubs.inc for uirvm_a64_packed.S: the stubs whose kernel (name -> its fragment application) symjit
    lists on this (AArch64) machine and that inline (inline_stub_a64); the rest run the C stub lane by lane"""
    from .compile_simd import jit_listings
    parts, data, table, kbytes, done, listings = [], [], [], 0, set(), {}
    for n, (name, app) in enumerate(codes.items()):
        stubs = [s for s, stub in enumerate(prog.stubs) if stub.kernel.name == name]
        dp = f"Lkd{n}_"
        whats = [f"asm-simd;code=0;comments=0;data_prefix={dp}"]
        whats += [f"asm-simd;body;data=0;exact=0;comments=0;code_prefix=Lk{s}_;data_prefix={dp}" for s in stubs]
        texts = jit_listings(app, "neon", folder, whats)
        if texts is None:
            continue
        lines = [[l.split("//")[0].strip() for l in t.splitlines()] for t in texts]
        lines = [[l for l in ls if l] for ls in lines]
        consts = f"{dp}consts" if f"{dp}consts:" in lines[0] else None
        listings[name] = (lines[0], dict(zip(stubs, lines[1:])), consts)
    pre = pre or {}
    for s, stub in enumerate(prog.stubs):
        name = stub.kernel.name
        if s in pre:                           # a split stub (compile_vm_split.inline_split_a64)
            parts.append(pre[s].asm)
            table.append(f"    .long Lstub_{s} - Lstubs_table")
            kbytes = max(kbytes, pre[s].nbytes)
            done.add(s)
            continue
        if name not in listings:
            table.append("    .long Lkernel_c - Lstubs_table")
            continue
        try:
            text, nbytes = (inline_stub_a64_mixed if mixed else inline_stub_a64)(s, stub, listings[name][1][s],
                                                                                listings[name][2])
        except InlineError:
            table.append("    .long Lkernel_c - Lstubs_table")
            continue
        parts.append(text)
        table.append(f"    .long Lstub_{s} - Lstubs_table")
        kbytes = max(kbytes, nbytes)
        done.add(s)
    for name, (dlines, _, _) in listings.items():
        if any(prog.stubs[s].kernel.name == name for s in done):
            data += ["    .p2align 4"] + [l if l.endswith(":") else "    " + l for l in dlines]
    head = [f"/* the inlined kernel stubs ({len(done)} of {len(prog.stubs)}; codegen/compile_vm_packed.py; "
            "UIR_STUBS_COUNT: the build's -D) */"]
    tail = ["    .p2align 2", "Lstubs_table:", *table, *data, *pre_data, ""]
    return "\n".join(head + parts + tail), kbytes, done


def inline_stubs(prog: Lowered, codes: dict, isa: str, lanes: int, folder, mixed: bool = False, pre: dict = None,
                 pre_data: list = ()) -> tuple[str, int, set]:
    """uir_stubs.inc: the stubs whose kernel (name -> its application in `codes`) symjit lists and that inline;
    returns (the text, the scratch bytes, the stubs inlined). mixed: the mixed packed VM's (inline_stub_mixed;
    `lanes` the f64 kernel's); pre (stub -> compile_vm_split.StubSplit): stubs inlined already (their asm and
    scratch), pre_data their data lines"""
    pre = pre or {}
    from .compile_simd import jit_listings
    parts, data, table, kbytes, done = [], [], [], 0, set()
    listings = {}                              # name -> (data lines, {stub: body lines})
    for n, (name, app) in enumerate(codes.items()):
        stubs = [s for s, stub in enumerate(prog.stubs) if stub.kernel.name == name]
        dp = f".Lkd{n}_"
        whats = [f"asm-simd;code=0;comments=0;data_prefix={dp}"]
        whats += [f"asm-simd;body;data=0;exact=0;comments=0;code_prefix=.Lk{s}_;data_prefix={dp}" for s in stubs]
        texts = jit_listings(app, isa, folder, whats)
        if texts is None:
            continue
        lines = [[l.strip() for l in t.splitlines() if l.strip()] for t in texts]
        listings[name] = (lines[0], dict(zip(stubs, lines[1:])))
    for s, stub in enumerate(prog.stubs):
        name = stub.kernel.name
        if s in pre:
            parts.append(pre[s].asm)
            table.append(f"    .long .Lstub_{s} - .Lstubs_table")
            kbytes = max(kbytes, pre[s].nbytes)
            done.add(s)
            continue
        if name not in listings:
            table.append("    .long .Lkernel_c - .Lstubs_table")
            continue
        try:
            text, nbytes = (inline_stub_mixed if mixed else inline_stub)(s, stub, listings[name][1][s], lanes)
        except InlineError:
            table.append("    .long .Lkernel_c - .Lstubs_table")
            continue
        parts.append(text)
        table.append(f"    .long .Lstub_{s} - .Lstubs_table")
        kbytes = max(kbytes, nbytes)
        done.add(s)
    for name, (dlines, _) in listings.items():
        if not any(prog.stubs[s].kernel.name == name for s in done):
            continue
        data += ["    .p2align 6"]
        data += [l if l.endswith(":") else "    " + l for l in dlines]
    head = [f"/* the inlined kernel stubs ({len(done)} of {len(prog.stubs)}; codegen/compile_vm_packed.py; "
            "UIR_STUBS_COUNT: the build's -D) */"]
    tail = ["    .pushsection .rodata", "    .p2align 2", ".Lstubs_table:", *table, *data, *pre_data, "    .popsection", ""]
    return "\n".join(head + parts + tail), kbytes, done
