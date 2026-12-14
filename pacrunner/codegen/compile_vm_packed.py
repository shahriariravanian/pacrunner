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
    if os.environ.get("PACRUNNER_UIR_INLINE", "1") != "0" and isa != "neon":   # aarch64: the f64 C stubs lane by lane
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
    for stub in prog.stubs:
        if isa == "neon":   # aarch64 (branch a64, AARCH64.md): no kernel objects or inlining: the C stubs lane by lane
            break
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
