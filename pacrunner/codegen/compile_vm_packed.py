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


def add_packed(folder, prog: Lowered, isa: str) -> tuple[list[Path], list[str]]:
    """the packed VM's files in an interpreter folder (see the module); returns the kernels' objects and the
    flags of the inlined stubs (uir_stubs.inc, where a disassembler is found, see kernel_text;
    PACRUNNER_UIR_INLINE=0: none)"""
    import os
    import symjit
    from ..simd import elf
    from .compile_simd import jit_kernel
    folder = Path(folder)
    lanes = LANES[isa]
    simd, objects, frame, seen, codes = {}, [], 0, set(), {}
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
        codes[k.name] = (app, code)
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
# (checked): symjit's disassembler (kernel_text; else sjb2asm of symjit-utils) lists it as assembler text, and
# here each [r13 + VW i] becomes the stub's input i where it lives (an arena column: a plane of L, R or D, a
# form of L or R; a scale or the factor: a broadcast column in the scratch area) or output slot j, each
# [rbx + ..] a compacted stack slot in the scratch area (r11, 64-aligned in the packed VM's frame), the
# constants (rip) a copy of the kernel's data area, and the labels the stub's own. The same instructions on
# the same values: the kernel's bits.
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


def sjb2asm_path():
    """the sjb2asm program (symjit-utils): $PACRUNNER_SJB2ASM, else on PATH; None if neither (kernel_text)"""
    import os
    import shutil
    p = os.environ.get("PACRUNNER_SJB2ASM") or shutil.which("sjb2asm")
    return p if p and os.path.exists(p) else None


def kernel_text(app: dict, code: bytes, isa: str, folder) -> str:
    """a SIMD kernel as assembler text: symjit's own disassembler (symjit >= 2.30.0, the labels its assembler
    named), else sjb2asm on its machine code `code` (labels .L_at_<offset>); InlineError if neither"""
    import subprocess
    from .compile_simd import jit_listing
    text = jit_listing(app, isa, folder)
    if text is not None:
        return text
    if not sjb2asm_path():
        raise InlineError("no disassembler: symjit without `disasm` (< 2.30.0) and no sjb2asm")
    path = Path(folder) / "inline_kernel.bin"
    path.write_bytes(code)
    try:
        return subprocess.run([sjb2asm_path(), "--raw", "--arch", "x86_64", "--asm", str(path)], capture_output=True,
                              text=True, check=True).stdout
    finally:
        path.unlink()


def kernel_listing(text: str) -> tuple[list[str], list[str]]:
    """a SIMD kernel's assembler text (kernel_text) split: (the body's lines, the data area's lines)"""
    lines = [l.split("#")[0].strip() for l in text.splitlines()]
    try:
        i = lines.index("{load} mov rbx, rsp")
        # the epilogue: `xor rax, rax`, then `or r14, r14` (symjit's listing labels it between: .L_epilogue)
        code = [n for n in range(i, len(lines)) if lines[n] and not lines[n].endswith(":")]
        j = next(n for n, m in zip(code, code[1:]) if lines[n] == "{load} xor rax, rax"
                 and lines[m] == "{load} or r14, r14")
        d = lines.index(".L_data:")
    except (ValueError, StopIteration) as e:
        raise InlineError("not the shape of a symjit SIMD kernel in indirect mode") from e
    if not (lines[i - 2].startswith("sub rsp,") and ".insn 0x81/4, rsp, -64" in lines[i - 1]):
        raise InlineError("no 64-aligned stack frame before the body")
    return [l for l in lines[i + 1:j] if l], [l for l in lines[d:] if l]


def inline_stub(s: int, stub, body: list[str], data_label: str, lanes: int,
                data_names: Optional[set] = None) -> tuple[str, int]:
    """stub s's code (see above) from its kernel's body; returns (the text, the scratch bytes it uses).
    data_names: the labels of the data area, if known (a reference to another label: InlineError)"""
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
        line = _MEM.sub(sub, line)
        line = _re.sub(r"\.L_\w+", label, line)
        return _re.sub(r"\{(?:disp8|disp32)\} ", "", line)

    def label(m):
        # the body's own labels become the stub's, the data area's the kernel's copy of it
        if m.group(0) in local:
            return f".Lk{s}_{m.group(0)[3:]}"
        if data_names is not None and m.group(0) not in data_names:
            raise InlineError(f"the body refers to {m.group(0)}, outside the body and the data area")
        return f"{data_label}_{m.group(0)[3:]}"

    local = {l[:-1] for l in body if l.endswith(":")}
    text = [rewrite(l) if not l.endswith(":") else f".Lk{s}_{l[3:-1]}:" for l in body]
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


def inline_stubs(prog: Lowered, codes: dict, isa: str, lanes: int, folder) -> tuple[str, int, set]:
    """uir_stubs.inc: the stubs whose kernel (name -> (its application, its SIMD machine code) in `codes`)
    inlines; returns (the text, the scratch bytes, the stubs inlined)"""
    parts, data, table, kbytes, done = [], [], [], 0, set()
    listings = {}
    for name, (app, code) in codes.items():
        try:
            listings[name] = kernel_listing(kernel_text(app, code, isa, folder))
        except InlineError:
            pass
    labels = {name: f".Lkd{n}" for n, name in enumerate(listings)}
    for s, stub in enumerate(prog.stubs):
        name = stub.kernel.name
        if name not in listings:
            table.append("    .long .Lkernel_c - .Lstubs_table")
            continue
        try:
            body, dlines = listings[name]
            text, nbytes = inline_stub(s, stub, body, labels[name], lanes,
                                       {l[:-1] for l in dlines if l.endswith(":")})
        except InlineError:
            table.append("    .long .Lkernel_c - .Lstubs_table")
            continue
        parts.append(text)
        table.append(f"    .long .Lstub_{s} - .Lstubs_table")
        kbytes = max(kbytes, nbytes)
        done.add(s)
    for name, (_, dlines) in listings.items():
        if not any(prog.stubs[s].kernel.name == name for s in done):
            continue
        data += ["    .p2align 6"]
        for l in dlines:
            l = _re.sub(r"\.L_\w+", lambda m: f"{labels[name]}_{m.group(0)[3:]}", l)
            data.append(l if l.endswith(":") else "    " + l)
    head = [f"/* the inlined kernel stubs ({len(done)} of {len(prog.stubs)}; codegen/compile_vm_packed.py; "
            "UIR_STUBS_COUNT: the build's -D) */"]
    tail = ["    .pushsection .rodata", "    .p2align 2", ".Lstubs_table:", *table, *data, "    .popsection", ""]
    return "\n".join(head + parts + tail), kbytes, done
