"""EXPERIMENTAL (branch asm; plans/uirvm-asm/SPLIT.md, step 7): the mixed packed VM's split kernels.

A kernel stub of the mixed packed VM (uirvm_x64_mixed.S) runs its kernel split as the split devices do
(simd/split_kernel.py): A, its wide steps that read no current (the divisors' backward slices, comparisons on
constants), in f64; B, the rest, in f32. Per stub (its inputs' kinds decide the split):

  - A (its static inputs x<k>: forms, scales, the factor; outputs the crossing values) is symjit's f64 SIMD
    body, run on each half of the block as the f64 kernels (inline_stub_mixed); its outputs are rounded into
    float columns.
  - B (every input, then the crossing values; outputs the kernel's pairs) is symjit's f32 twin of its SIMD
    kernel (`dump(.., "asm-simd-f32")`), run once on the block: its current inputs are the arena's float
    columns, its static inputs rounded into float columns.
  - B's outputs, widened, go through uir_output's double operations (x the factor unless KERNEL_DIRECT;
    old + value unless SET) and are rounded into the planes, as the f64 kernels' outputs.

The C reference (the appended uir_stub64, per lane) runs the same fragments rendered as C (fragment_c: A in
double, B in float; every operation as symjit's machine code computes it: fma for the fused operations,
masks as all-ones bits), with the same roundings. A stub whose split, listings or rendering fails keeps its
f64 kernel, in both."""
from __future__ import annotations

import json
import struct
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from ..uir.types import InputKind, Lowered

CURRENT = (InputKind.IN_L, InputKind.IN_R, InputKind.OUT)


class SplitError(ValueError):
    pass


# ---- the fragments as symjit applications --------------------------------------------------------------

def application(frag: dict) -> dict:
    """a fragment (simd/mir.py's) as a symjit-application: its inputs the states (Mem 0 ..), its outputs the
    observables, the options of compile_simd's applications"""
    from ..simd import library
    cfg = library.config()
    cfg["options"].update({"use_threads": False, "fastmath": False, "compress": False, "ultra": False,
                           "simd_branch": True})
    version = frag["symjit_version"] or library.fragment(library.catalogue()[0])["symjit_version"]
    return {
        "format": "symjit-application", "format_version": 1, "symjit_version": version,
        "program": {"config": cfg, "count_states": len(frag["inputs"]), "count_params": 0, "count_obs": frag["outputs"],
                    "count_diffs": 0, "count_loops": 0,
                    "builder": {"consts": frag["consts"], "count_loops": 0, "count_stack": frag["count_stack"], "ft": []}},
        "prepared": {"compiled": True, "fast": False, "simd": False},
        "mir": {"complexified": False, "code": frag["code"] + ["End"], "consts": frag["consts"], "labels": {}},
        "reals": [],
    }


# ---- the fragments as C ---------------------------------------------------------------------------------

C_HELPERS = """\
/* the split kernels' C (codegen/compile_vm_split.py): bits of doubles and floats, masks all ones */
static inline uint64_t sj_bd(double x) { uint64_t u; __builtin_memcpy(&u, &x, 8); return u; }
static inline double sj_db(uint64_t u) { double x; __builtin_memcpy(&x, &u, 8); return x; }
static inline uint32_t sj_bf(float x) { uint32_t u; __builtin_memcpy(&u, &x, 4); return u; }
static inline float sj_fb(uint32_t u) { float x; __builtin_memcpy(&x, &u, 4); return x; }
"""


def _const(bits: str, ty: str) -> str:
    x = struct.unpack("<d", struct.pack("<Q", int(bits, 16)))[0]
    if ty == "double":
        return f"sj_db(0x{int(bits, 16):016x}ull)"
    f = struct.unpack("<f", struct.pack("<f", x))[0]
    if f != x and not (x != x):
        raise SplitError(f"a float fragment's constant {x!r} is not a float")
    return f"sj_fb(0x{struct.unpack('<I', struct.pack('<f', x))[0]:08x}u)"


def fragment_c(frag: dict, fname: str, ty: str) -> str:
    """`static void fname(const ty *x, ty *y)`: the fragment in C (ty double or float), x its inputs, y its
    outputs; SplitError for an operation it does not render"""
    d = ty == "double"
    B, F = ("sj_bd", "sj_db") if d else ("sj_bf", "sj_fb")
    ones = "0xffffffffffffffffull" if d else "0xffffffffu"
    sign = "0x8000000000000000ull" if d else "0x80000000u"
    fma, sqrt, fabs = ("fma", "sqrt", "fabs") if d else ("fmaf", "sqrtf", "fabsf")
    nin = len(frag["inputs"])
    consts = frag["consts"]
    regs, slots, body = set(), set(), []

    def loc(l):
        if "Gen" in l:
            regs.add(l["Gen"])
            return f"g{l['Gen']}"
        if "Stack" in l:
            slots.add(l["Stack"])
            return f"s{l['Stack']}"
        if "Mem" in l:
            m = l["Mem"]
            return f"x[{m}]" if m < nin else f"y[{m - nin}]"
        raise SplitError(f"{fname}: the location {l}")

    def mask(c):
        return f"{F}(({c}) ? {ones} : 0)"

    for ins in frag["code"]:
        if ins == "End" or ins == "Nop":
            continue
        (kind, a), = ins.items()
        if kind == "Load":
            body.append(f"{loc(a['dst'])} = {loc(a['loc'])};")
        elif kind == "Save":
            body.append(f"{loc(a['loc'])} = {loc(a['src'])};")
        elif kind == "LoadConst":
            body.append(f"{loc(a['dst'])} = {_const(consts[a['idx']], ty)};")
        elif kind == "Bi":
            p, q, op = loc(a["s1"]), loc(a["s2"]), a["op"]
            e = {"Plus": f"{p} + {q}", "Minus": f"{p} - {q}", "Times": f"{p} * {q}", "Divide": f"{p} / {q}",
                 "GreaterThan": mask(f"!({p} <= {q})"), "GreaterThanEqual": mask(f"!({p} < {q})"),
                 "LittleThan": mask(f"{p} < {q}"), "LittleThanEqual": mask(f"{p} <= {q}"),
                 "Equal": mask(f"{p} == {q}"), "NotEqual": mask(f"{p} != {q}"),
                 "And": f"{F}({B}({p}) & {B}({q}))", "AndNot": f"{F}(~{B}({p}) & {B}({q}))",
                 "Or": f"{F}({B}({p}) | {B}({q}))", "Xor": f"{F}({B}({p}) ^ {B}({q}))"}.get(op)
            if e is None:
                raise SplitError(f"{fname}: the operation {op}")
            body.append(f"{loc(a['dst'])} = {e};")
        elif kind == "Fused":
            p, q, r, op = loc(a["a"]), loc(a["b"]), loc(a["c"]), a["op"]
            e = {"MulAdd": f"{fma}({p}, {q}, {r})", "MulSub": f"{fma}({p}, {q}, -{r})",
                 "NegMulAdd": f"{fma}(-{p}, {q}, {r})", "NegMulSub": f"{fma}(-{p}, {q}, -{r})"}.get(op)
            if e is None:
                raise SplitError(f"{fname}: the operation {op}")
            body.append(f"{loc(a['dst'])} = {e};")
        elif kind == "Uni":
            p, op = loc(a["s1"]), a["op"]
            e = {"Neg": f"-{p}", "Root": f"{sqrt}({p})", "Abs": f"{fabs}({p})", "Not": f"{F}(~{B}({p}))",
                 "IsZero": mask(f"{p} == 0"), "IsNotZero": mask(f"{p} != 0"),
                 "Sign": f"{F}({B}({p}) & {sign})"}.get(op)
            if e is None:
                raise SplitError(f"{fname}: the operation {op}")
            body.append(f"{loc(a['dst'])} = {e};")
        elif kind == "IfElse":
            c, t, f = loc(a["cond"]), loc(a["true_val"]), loc(a["false_val"])
            body.append(f"{loc(a['dst'])} = {F}(({B}({c}) & {B}({t})) | (~{B}({c}) & {B}({f})));")
        else:
            raise SplitError(f"{fname}: the instruction {kind}")
    decl = []
    if regs:
        decl.append(f"{ty} " + ", ".join(f"g{r} = 0" for r in sorted(regs)) + ";")
    if slots:
        decl.append(f"{ty} " + ", ".join(f"s{k} = 0" for k in sorted(slots)) + ";")
    lines = [f"static void {fname}(const {ty} *x, {ty} *y) {{", *("\t" + l for l in decl + body), "}"]
    return "\n".join(lines)


# ---- a stub's split ------------------------------------------------------------------------------------

@dataclass
class StubSplit:
    """stub s's split: its fragments, applications and the C of both (a_c None when no crossing values)"""
    s: int
    key: tuple
    split: object
    statics: list                       # the stub's static input indices, in A's input order
    a_frag: Optional[dict]
    b_frag: dict
    a_app: Optional[dict] = None
    b_app: Optional[dict] = None
    a_c: Optional[str] = None
    b_c: str = ""
    asm: str = ""                       # the inlined stub (uir_stubs.inc)
    nbytes: int = 0                     # its scratch
    data: list = field(default_factory=list)

    @property
    def crossing(self) -> int:
        return len(self.split.crossing)


def stub_splits(prog: Lowered) -> dict:
    """the stubs' splits (stub -> StubSplit) for the stubs split_kernel splits and fragment_c renders"""
    from ..simd import split_kernel
    from .common import kernel_info
    out, cache = {}, {}
    for s, stub in enumerate(prog.stubs):
        kinds = tuple("current" if i.kind in CURRENT else "static" for i in stub.inputs)
        key = (stub.kernel.sha256, kinds)
        try:
            if key not in cache:
                info = kernel_info(stub.kernel)
                sp = split_kernel.split(stub.kernel.name, info.mir, list(kinds), info.inputs, info.outputs)
                a = sp.a_fragment() if sp.crossing else None
                b = sp.b_fragment()
                tag = f"{stub.kernel.name}_{len(cache)}"   # the split's own names (a kernel may split two ways)
                a_c = fragment_c(a, f"sja_{tag}", "double") if a else None
                b_c = fragment_c(b, f"sjb_{tag}", "float")
                cache[key] = (sp, a, b, a_c, b_c, tag)
        except Exception as e:            # refused by split_kernel (control flow, calls, ...) or fragment_c
            cache[key] = e
        got = cache[key]
        if isinstance(got, Exception):
            continue
        sp, a, b, a_c, b_c, tag = got
        statics = [k for k, kind in enumerate(kinds) if kind == "static"]
        out[s] = StubSplit(s, key, sp, statics, a, b, a_c=a_c, b_c=b_c)
        out[s].tag = tag
    return out


def stub_c(prog: Lowered, ss: StubSplit, input_code) -> list[str]:
    """the C reference's case of a split stub in uir_stub64 (per lane): A (double) on its static inputs, B
    (float) on every input rounded and the crossing values rounded, B's pairs through uir_output"""
    stub = prog.stubs[ss.s]
    nin, nout, nc = len(stub.inputs), 2 * len(stub.outputs), ss.crossing
    out = [f"\tcase {ss.s}: {{  /* {stub.kernel.name}: split (A f64, B f32) */",
           f"\t\tdouble xd[{nin}];"]
    for j, i in enumerate(stub.inputs):
        out.append(f"\t\txd[{j}] = uir_input(g, a, w, {input_code(i)}u, scaleset);")
    out.append(f"\t\tfloat xb[{nin + nc}], o[{nout}];")
    out.append(f"\t\tfor (int j = 0; j < {nin}; j++) xb[j] = (float)xd[j];")
    if nc:
        xa = ", ".join(f"xd[{k}]" for k in ss.statics) or "0.0"
        out += [f"\t\tdouble xa[{max(len(ss.statics), 1)}] = {{{xa}}}, ka[{nc}];",
                f"\t\tsja_{ss.tag}(xa, ka);",
                f"\t\tfor (int j = 0; j < {nc}; j++) xb[{nin} + j] = (float)ka[j];"]
    out.append(f"\t\tsjb_{ss.tag}(xb, o);")
    for n, c in enumerate(stub.outputs):
        out.append(f"\t\tuir_output(g, a, w, {c}, cx((double)o[{2 * n}], (double)o[{2 * n + 1}]));")
    out += ["\t\treturn 0;", "\t\t}"]
    return out


# ---- a stub's split inlined (uir_stubs.inc) --------------------------------------------------------------

def _rewrite(body: list[str], vw: int, mem, stack_base: int, what: str):
    """the body's lines with [r13 + VW i] → mem(i, within, written) and [rbx + ..] → compacted scratch slots
    from stack_base (r11); returns (lines, slots used)"""
    from .compile_vm_packed import _GPR, _MEM, InlineError
    stack = {}

    def rewrite(line):
        operands = line.split(None, 1)[1] if " " in line else ""
        if set(_GPR.findall(operands)) - {"r13", "rbx", "rip"} or ".insn" in line or line.startswith("."):
            raise InlineError(f"{what}: the body uses another register or a directive: {line}")
        first = operands.split(",")[0]

        def sub(m):
            off = int(m.group(2), 0) if m.group(2) else 0
            slot, within = divmod(off, vw)
            if m.group(1) == "rbx":
                k = stack.setdefault(slot, len(stack))
                return f"[r11 + {stack_base + k * vw + within}]"
            return mem(slot, within, m.group(0) in first)
        return _MEM.sub(sub, line)

    return ["    " + rewrite(l) if not l.endswith(":") else l for l in body], len(stack)


def inline_split(prog: Lowered, ss: StubSplit, a_body: Optional[list[str]], b_body: list[str], klanes: int) -> None:
    """ss.asm, ss.nbytes: the stub's inlined code (see the module). The scratch area (r11, 64-aligned), VW-sized
    columns: A's broadcast scale/factor columns (f64), A's outputs (f64), B's static input columns (floats,
    rounded), B's crossing columns (floats), B's outputs (floats), then A's and B's stack slots."""
    from .compile_vm_packed import InlineError
    stub = prog.stubs[ss.s]
    s = ss.s
    vw = 8 * klanes
    nin, nout, nc = len(stub.inputs), 2 * len(stub.outputs), ss.crossing
    consts = [k for k in ss.statics if stub.inputs[k].kind in (InputKind.SCALE, InputKind.FACTOR)]
    col = {}
    n = 0
    for k in consts:
        col[("a", k)] = n; n += 1
    for j in range(nc):
        col[("aout", j)] = n; n += 1
    for k in ss.statics:
        col[("b", k)] = n; n += 1
    for j in range(nc):
        col[("bx", j)] = n; n += 1
    for j in range(nout):
        col[("bout", j)] = n; n += 1
    stack_base = n * vw
    bases, used_a, used_b = set(), set(), set()
    base_of = {InputKind.IN_L: "rcx", InputKind.IN_R: "rdx", InputKind.OUT: "rax"}

    def a_mem(slot, within, written):
        na = len(ss.statics)
        if slot >= na:
            j = slot - na
            if j >= nc:
                raise InlineError(f"A Mem {slot}: beyond its outputs")
            return f"[r11 + {col[('aout', j)] * vw + within}]"
        if written:
            raise InlineError(f"A writes its input {slot}")
        k = ss.statics[slot]
        i = stub.inputs[k]
        used_a.add(k)
        if i.kind in (InputKind.MOMENTUM_U, InputKind.MOMENTUM_V):
            reg = "r8" if i.kind == InputKind.MOMENTUM_U else "r9"
            bases.add(reg)
            return f"[{reg} + {2 * i.n * vw + within}]"
        return f"[r11 + {col[('a', k)] * vw + within}]"

    def b_mem(slot, within, written):
        if slot >= nin + nc:
            j = slot - nin - nc
            if j >= nout:
                raise InlineError(f"B Mem {slot}: beyond its outputs")
            return f"[r11 + {col[('bout', j)] * vw + within}]"
        if written:
            raise InlineError(f"B writes its input {slot}")
        if slot >= nin:
            return f"[r11 + {col[('bx', slot - nin)] * vw + within}]"
        i = stub.inputs[slot]
        if i.kind in CURRENT:
            reg = base_of[i.kind]
            bases.add(reg)
            return f"[{reg} + {(2 * i.n + int(i.im)) * vw + within}]"
        used_b.add(slot)
        return f"[r11 + {col[('b', slot)] * vw + within}]"

    a_text, a_slots = _rewrite(a_body, vw, a_mem, stack_base, "A") if nc else ([], 0)
    b_text, b_slots = _rewrite(b_body, vw, b_mem, stack_base + a_slots * vw, "B")
    forms_b = [k for k in used_b if stub.inputs[k].kind in (InputKind.MOMENTUM_U, InputKind.MOMENTUM_V)]
    if forms_b:
        for k in forms_b:
            bases.add("r8" if stub.inputs[k].kind == InputKind.MOMENTUM_U else "r9")
    pre = [f".Lstub_{s}:                             /* {stub.kernel.name}: split, A f64 on each half, B f32 */",
           "    lea r11, [rsp + F_KS + 63]", "    and r11, -64", "    FIELD_D eax", "    EDGE_PLANE rax, eax"]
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
    # the static inputs: A's scale/factor broadcast (f64), B's rounded columns
    for k in ss.statics:
        i = stub.inputs[k]
        if i.kind in (InputKind.MOMENTUM_U, InputKind.MOMENTUM_V):
            if k not in used_b:
                continue
            reg = "r8" if i.kind == InputKind.MOMENTUM_U else "r9"
            c = col[("b", k)] * vw
            pre += [f"    vmovupd V(0), [{reg} + {2 * i.n * vw}]", "    vcvtpd2ps H(0), V(0)", f"    vmovups [r11 + {c}], H(0)",
                    f"    vmovupd V(0), [{reg} + {2 * i.n * vw + vw}]", "    vcvtpd2ps H(0), V(0)",
                    f"    vmovups [r11 + {c + vw // 2}], H(0)"]
            continue
        if k not in used_a and k not in used_b:
            continue
        if i.kind == InputKind.SCALE:          # g->scales[2 scaleset[n]]
            pre += [f"    mov r10d, [rdi + {4 * i.n}]", "    shl r10, 4", "    vmovsd xmm0, [rsi + r10]"]
        else:                                  # g->factors[2 X + im]
            pre += ["    mov r10d, [rbx + 4]", "    shr r10d, 26", "    shl r10d, 4", "    add r10, [rsp + F_FACTORS]",
                    f"    vmovsd xmm0, [r10 + {8 * int(i.im)}]"]
        if k in used_a:
            pre += ["    vbroadcastsd V(1), xmm0", f"    vmovapd [r11 + {col[('a', k)] * vw}], V(1)"]
        if k in used_b:
            pre += ["    vcvtsd2ss xmm0, xmm0, xmm0", "    vbroadcastss V(1), xmm0", f"    vmovaps [r11 + {col[('b', k)] * vw}], V(1)"]
    if nc:                                     # A on each half; its outputs rounded into B's crossing columns
        pre += [f"    lea r10, [r11 + {col[('bx', 0)] * vw}]", "    xor esi, esi", f".Lk{s}_half:"]
        pre += a_text
        for j in range(nc):
            pre += [f"    vmovapd V(0), [r11 + {col[('aout', j)] * vw}]", "    vcvtpd2ps H(0), V(0)",
                    f"    vmovups [r10 + {j * vw}], H(0)"]
        pre += [f"    add r10, {vw // 2}"]
        for reg in sorted(bases & {"r8", "r9"}):
            pre += [f"    add {reg}, {vw}"]
        pre += ["    inc esi", "    cmp esi, 2", f"    jb .Lk{s}_half"]
    pre += b_text
    # B's pairs, widened, through uir_output's double operations, rounded (each half)
    post = ["    mov r10d, [rbx + 4]", "    shr r10d, 26", "    shl r10d, 4", "    add r10, [rsp + F_FACTORS]",
            "    vbroadcastsd V(6), [r10]", "    vbroadcastsd V(7), [r10 + 8]",
            "    mov r10d, [rbx]", "    and r10d, 31"]     # r10d = the opcode (12: KERNEL_DIRECT)
    for n, c in enumerate(stub.outputs):
        ore, oim = col[("bout", 2 * n)] * vw, col[("bout", 2 * n + 1)] * vw
        for h in (0, 1):
            dre, dim = f"[rax + {2 * c * vw + h * vw // 2}]", f"[rax + {(2 * c + 1) * vw + h * vw // 2}]"
            post += [f"    vmovups H(0), [r11 + {ore + h * vw // 2}]", "    vcvtps2pd V(0), H(0)",
                     f"    vmovups H(1), [r11 + {oim + h * vw // 2}]", "    vcvtps2pd V(1), H(1)",
                     "    cmp r10d, 12", f"    je .Lk{s}_d{n}_{h}",
                     "    vmulpd V(4), V(1), V(7)", "    vmulpd V(2), V(0), V(6)", "    vsubpd V(2), V(2), V(4)",
                     "    vmulpd V(4), V(1), V(6)", "    vmulpd V(3), V(0), V(7)", "    vaddpd V(1), V(3), V(4)",
                     "    vmovapd V(0), V(2)",
                     f".Lk{s}_d{n}_{h}:",
                     "    test dword ptr [rbx], 0x40", f"    jnz .Lk{s}_s{n}_{h}",
                     f"    vmovups H(2), {dre}", "    vcvtps2pd V(2), H(2)", "    vaddpd V(0), V(2), V(0)",
                     f"    vmovups H(3), {dim}", "    vcvtps2pd V(3), H(3)", "    vaddpd V(1), V(3), V(1)",
                     f".Lk{s}_s{n}_{h}:",
                     "    vcvtpd2ps H(0), V(0)", f"    vmovups {dre}, H(0)",
                     "    vcvtpd2ps H(1), V(1)", f"    vmovups {dim}, H(1)"]
    post += ["    jmp .Lnext", ""]
    ss.asm = "\n".join(pre + post)
    ss.nbytes = stack_base + (a_slots + b_slots) * vw


def inline_split_a64(prog: Lowered, ss: StubSplit, a_body: Optional[list[str]], b_body: list[str],
                     a_consts: Optional[str], b_consts: Optional[str]) -> None:
    """ss.asm, ss.nbytes for uirvm_a64_mixed.S (branch a64, AARCH64.md step 7): the stub split as on x86, with
    every input copied (compile_vm_packed.inline_stub_a64_mixed's way). The frame's scratch (F_KS, x19 the Mem
    in use): A's Mem block per half (its static inputs as uir_input reads them: a form's half, a scale or the factor
    broadcast; then its crossing outputs), B's Mem block (every input as a float: a plane component as it is, a
    form's halves rounded, a scale or the factor rounded and broadcast; the crossing values, A's halves rounded;
    B's outputs), then the stack the two share. A runs on each half (x19 its block), B once; B's pairs widened,
    through uir_output's double operations (x the factor, unfused, unless KERNEL_DIRECT; old + value unless SET),
    rounded into D's components."""
    from .compile_vm_packed import InlineError, _a64_check
    stub = prog.stubs[ss.s]
    s = ss.s
    nin, nout, nc = len(stub.inputs), 2 * len(stub.outputs), ss.crossing
    na = len(ss.statics)
    stack = max(_a64_check(a_body) if nc else 0, _a64_check(b_body))
    for body, consts in ((a_body if nc else [], a_consts), (b_body, b_consts)):
        if consts is None and any("x25" in l for l in body):
            raise InlineError("constants without a label")
    ma = 16 * (na + nc) if nc else 0           # an A block
    bo = 2 * ma                                # B's block (from F_KS)
    mb = 16 * (nin + nc + nout)
    if bo + mb > 4095 or bo + mb + stack > 1 << 15:
        raise InlineError("scratch too large")
    base = {InputKind.IN_L: "x14", InputKind.IN_R: "x16", InputKind.OUT: "x13"}
    used = {base[i.kind] for i in stub.inputs if i.kind in base}
    pre = [f"Lstub_{s}:                              /* {stub.kernel.name}: split, A f64 on each half, B f32 */",
           "    ldp w11, w12, [x19]                 /* the row: w0, w1 */",
           "    stp x19, x24, [sp, #F_SAVE]",
           "    ubfx w13, w11, #9, #13", "    EDGE_PLANE 13, w13"]
    if "x14" in used:
        pre += ["    and w14, w12, #0x1fff", "    EDGE_PLANE 14, w14"]
    if "x16" in used:
        pre += ["    ubfx w16, w12, #13, #13", "    EDGE_PLANE 16, w16"]
    pre += ["    add x19, sp, #F_KS"]
    a_slot = {k: m for m, k in enumerate(ss.statics)}
    for j, i in enumerate(stub.inputs):
        bslot = f"[x19, #{bo + 16 * j}]"
        if i.kind in base:                     # B: the component's floats as they are
            pre += [f"    ldr q0, [{base[i.kind]}, #{32 * i.n + 16 * int(i.im)}]", f"    str q0, {bslot}"]
            continue
        if i.kind in (InputKind.MOMENTUM_U, InputKind.MOMENTUM_V):   # the form's halves: A's, B's rounded
            field = "and w15, w12, #0x1fff" if i.kind == InputKind.MOMENTUM_U else "ubfx w15, w12, #13, #13"
            pre += [f"    {field}", "    ldr w15, [x26, w15, uxtw #2]", "    FORM_ADDR 15, 15",
                    f"    ldp q1, q2, [x15, #{32 * i.n}]"]
            if nc:
                pre += [f"    str q1, [x19, #{16 * a_slot[j]}]", f"    str q2, [x19, #{ma + 16 * a_slot[j]}]"]
            pre += ["    fcvtn v0.2s, v1.2d", "    fcvtn2 v0.4s, v2.2d", f"    str q0, {bslot}"]
            continue
        if i.kind == InputKind.SCALE:          # g->scales[2 scaleset[n]]
            pre += [f"    ldr w15, [x9, #{4 * i.n}]", "    add x15, x10, x15, lsl #4"]
        elif i.kind == InputKind.FACTOR:       # g->factors[2 X + im] (double)
            pre += ["    lsr w15, w12, #26", "    ldr x17, [x21, #G_FACTORS]", "    add x15, x17, x15, lsl #4"]
            if i.im:
                pre += ["    add x15, x15, #8"]
        else:
            raise InlineError(f"input {i}")
        pre += ["    ld1r {v1.2d}, [x15]"]
        if nc:
            pre += [f"    str q1, [x19, #{16 * a_slot[j]}]", f"    str q1, [x19, #{ma + 16 * a_slot[j]}]"]
        pre += ["    fcvtn v0.2s, v1.2d", "    dup v0.4s, v0.s[0]", f"    str q0, {bslot}"]
    pre += [f"    add x24, x19, #{bo + mb}"]
    if nc:                                     # A on each half; its outputs rounded into B's crossing slots
        if a_consts is not None:
            pre += [f"    adr x25, {a_consts}"]
        pre += [f"Lst{s}_ahalf:"]
        pre += [l if l.endswith(":") else "    " + l for l in a_body]
        pre += [f"    add x19, x19, #{ma}", f"    sub x9, x24, #{mb}", "    cmp x19, x9", f"    b.lo Lst{s}_ahalf",
                "    add x12, sp, #F_KS"]
        for j in range(nc):
            o = 16 * (na + j)
            pre += [f"    ldr q1, [x12, #{o}]", f"    ldr q2, [x12, #{ma + o}]", "    fcvtn v0.2s, v1.2d",
                    "    fcvtn2 v0.4s, v2.2d", f"    str q0, [x19, #{16 * (nin + j)}]"]
    else:
        pre += [f"    add x19, x19, #{bo}"] if bo else []
    if b_consts is not None:
        pre += [f"    adr x25, {b_consts}"]
    pre += [l if l.endswith(":") else "    " + l for l in b_body]
    post = ["    mov x25, #16", "    ldp x19, x24, [sp, #F_SAVE]", f"    add x12, sp, #F_KS",
            "    ldr w11, [x19]", "    and w10, w11, #31",
            "    ldr w15, [x19, #4]", "    lsr w15, w15, #26", "    ldr x17, [x21, #G_FACTORS]", "    add x15, x17, x15, lsl #4",
            "    ldr q6, [x15]                       /* the factor (re, im), double */"]
    for n, c in enumerate(stub.outputs):
        ore, oim = bo + 16 * (nin + nc + 2 * n), bo + 16 * (nin + nc + 2 * n + 1)
        dre, dim = f"[x13, #{32 * c}]", f"[x13, #{32 * c + 16}]"
        post += [f"    ldr q0, [x12, #{ore}]", f"    ldr q1, [x12, #{oim}]",
                 "    fcvtl v16.2d, v0.2s", "    fcvtl2 v17.2d, v0.4s",     # re halves
                 "    fcvtl v18.2d, v1.2s", "    fcvtl2 v19.2d, v1.4s",     # im halves
                 "    cmp w10, #12", f"    b.eq Lst{s}_d{n}"]
        for r, i in ((16, 18), (17, 19)):     # mul(pair, f), unfused: re = p.re f.re - p.im f.im, im = p.re f.im + p.im f.re
            post += [f"    fmul v2.2d, v{r}.2d, v6.d[0]", f"    fmul v4.2d, v{i}.2d, v6.d[1]", "    fsub v2.2d, v2.2d, v4.2d",
                     f"    fmul v3.2d, v{r}.2d, v6.d[1]", f"    fmul v4.2d, v{i}.2d, v6.d[0]", "    fadd v3.2d, v3.2d, v4.2d",
                     f"    mov v{r}.16b, v2.16b", f"    mov v{i}.16b, v3.16b"]
        post += [f"Lst{s}_d{n}:", f"    tbnz w11, #6, Lst{s}_s{n}",
                 f"    ldr q0, {dre}", "    fcvtl v2.2d, v0.2s", "    fcvtl2 v3.2d, v0.4s",
                 "    fadd v16.2d, v2.2d, v16.2d", "    fadd v17.2d, v3.2d, v17.2d",
                 f"    ldr q1, {dim}", "    fcvtl v2.2d, v1.2s", "    fcvtl2 v3.2d, v1.4s",
                 "    fadd v18.2d, v2.2d, v18.2d", "    fadd v19.2d, v3.2d, v19.2d",
                 f"Lst{s}_s{n}:",
                 "    fcvtn v0.2s, v16.2d", "    fcvtn2 v0.4s, v17.2d", f"    str q0, {dre}",
                 "    fcvtn v1.2s, v18.2d", "    fcvtn2 v1.4s, v19.2d", f"    str q1, {dim}"]
    post += ["    NEXT", ""]
    ss.asm = "\n".join(pre + post)
    ss.nbytes = bo + mb + stack


def inline_splits_a64(prog: Lowered, splits: dict, folder) -> tuple[dict, list[str]]:
    """inline_splits for uirvm_a64_mixed.S (inline_split_a64): the listings symjit makes on this machine"""
    from .compile_simd import jit_listings
    from .compile_vm_packed import InlineError
    done, data, byfrag = {}, [], {}
    for s, ss in splits.items():
        byfrag.setdefault(ss.key, []).append(s)
    lines = lambda t: [y for y in (x.split("//")[0].strip() for x in t.splitlines()) if y]
    for n, (key, stubs) in enumerate(byfrag.items()):
        ss0 = splits[stubs[0]]
        texts_a = None
        if ss0.crossing:
            dpa = f"Lsa{n}_"
            whats = [f"asm-simd;code=0;comments=0;data_prefix={dpa}"]
            whats += [f"asm-simd;body;data=0;exact=0;comments=0;code_prefix=Lk{s}a_;data_prefix={dpa}" for s in stubs]
            texts_a = jit_listings(application(ss0.a_frag), "neon", folder, whats)
            if texts_a is None:
                continue
        dpb = f"Lsb{n}_"
        whats = [f"asm-simd-f32;code=0;comments=0;data_prefix={dpb}"]
        whats += [f"asm-simd-f32;body;data=0;exact=0;comments=0;code_prefix=Lk{s}b_;data_prefix={dpb}" for s in stubs]
        texts_b = jit_listings(application(ss0.b_frag), "neon", folder, whats)
        if texts_b is None:
            continue
        da = lines(texts_a[0]) if texts_a else []
        db = lines(texts_b[0])
        ca = f"Lsa{n}_consts" if "Lsa%d_consts:" % n in da else None
        cb = f"Lsb{n}_consts" if "Lsb%d_consts:" % n in db else None
        ok = []
        for m, s in enumerate(stubs):
            try:
                inline_split_a64(prog, splits[s], lines(texts_a[1 + m]) if texts_a else None, lines(texts_b[1 + m]), ca, cb)
            except InlineError:
                continue
            ok.append(s)
        if not ok:
            continue
        for s in ok:
            done[s] = splits[s]
        for t in ([da] if texts_a else []) + [db]:
            data += ["    .p2align 4"] + [l if l.endswith(":") else "    " + l for l in t]
    return done, data


def inline_splits(prog: Lowered, splits: dict, isa: str, klanes: int, folder) -> tuple[dict, list[str]]:
    """the splits symjit lists and that inline: stub -> StubSplit (asm, nbytes set), and the data lines of their
    fragments (A's f64, B's f32 data areas, once per fragment)"""
    from .compile_simd import jit_listings
    from .compile_vm_packed import InlineError
    done, data, byfrag = {}, [], {}
    for s, ss in splits.items():
        byfrag.setdefault(ss.key, []).append(s)
    for n, (key, stubs) in enumerate(byfrag.items()):
        ss0 = splits[stubs[0]]
        texts_a = None
        if ss0.crossing:
            dpa = f".Lsa{n}_"
            whats = [f"asm-simd;code=0;comments=0;data_prefix={dpa}"]
            whats += [f"asm-simd;body;data=0;exact=0;comments=0;code_prefix=.Lk{s}a_;data_prefix={dpa}" for s in stubs]
            texts_a = jit_listings(application(ss0.a_frag), isa, folder, whats)
            if texts_a is None:
                continue
        dpb = f".Lsb{n}_"
        whats = [f"asm-simd-f32;code=0;comments=0;data_prefix={dpb}"]
        whats += [f"asm-simd-f32;body;data=0;exact=0;comments=0;code_prefix=.Lk{s}b_;data_prefix={dpb}" for s in stubs]
        texts_b = jit_listings(application(ss0.b_frag), isa, folder, whats)
        if texts_b is None:
            continue
        lines = lambda t: [l.strip() for l in t.splitlines() if l.strip()]
        ok = []
        for m, s in enumerate(stubs):
            try:
                inline_split(prog, splits[s], lines(texts_a[1 + m]) if texts_a else None, lines(texts_b[1 + m]), klanes)
            except InlineError:
                continue
            ok.append(s)
        if not ok:
            continue
        for s in ok:
            done[s] = splits[s]
        for t in ([texts_a[0]] if texts_a else []) + [texts_b[0]]:
            data += ["    .p2align 6"] + [l if l.endswith(":") else "    " + l for l in lines(t)]
    return done, data
