"""A symjit kernel's MIR from symjit's application JSON (symjit ≥ 2.31.2, format "symjit-application"
v1 to v3; symjit's rust/mir/json.rs): `read_mir(sjb bytes)` calls `symjit.mir_json(bytes, "json-complex")`, which reads
the saved application without compiling it and writes its MIR of real operations (a complex model's
complexified, LoadComplex/SaveComplex and ComplexBi kept). This replaces pac-julia's sjb.jl and
complexify.jl.

The instructions are symjit's `mir::Instruction`, variant for variant and field for field (serde's
externally tagged form: {"Bi": {"op": "Times", "dst": {"Gen": 3}, ...}}, "Nop"); registers and
locations are Reg and Loc, the constants doubles (the file has their bit patterns)."""

from __future__ import annotations

import json
import os
import re
import struct
from dataclasses import dataclass, fields
from typing import Optional, Union


class MirError(ValueError):
    """MIR JSON this reader does not take"""


@dataclass(frozen=True)
class Reg:
    kind: str      # Ret, Temp, Left, Right, Gen, Static
    index: int = 0  # of Gen and Static

    def __repr__(self) -> str:
        return {"Ret": "%$", "Temp": "%t", "Left": "%l", "Right": "%r"}.get(self.kind) or \
            ("%" if self.kind == "Gen" else "σ") + str(self.index)


@dataclass(frozen=True)
class Loc:
    kind: str      # Mem, Stack, Param
    index: int

    def __repr__(self) -> str:
        return f"{self.kind}[{self.index}]"


# ---- the instructions (symjit's mir::Instruction) --------------------------------------------------------

class Instruction:
    pass


@dataclass(frozen=True)
class Nop(Instruction):
    pass


@dataclass(frozen=True)
class End(Instruction):
    pass


@dataclass(frozen=True)
class Uni(Instruction):
    op: str
    dst: Reg
    s1: Reg


@dataclass(frozen=True)
class Bi(Instruction):
    op: str
    dst: Reg
    s1: Reg
    s2: Reg


@dataclass(frozen=True)
class Mov(Instruction):
    dst: Reg
    s1: Reg


@dataclass(frozen=True)
class Load(Instruction):
    dst: Reg
    loc: Loc


@dataclass(frozen=True)
class Save(Instruction):
    src: Reg
    loc: Loc


@dataclass(frozen=True)
class LoadComplex(Instruction):
    xd: Reg
    yd: Reg
    loc: Loc


@dataclass(frozen=True)
class SaveComplex(Instruction):
    xs: Reg
    ys: Reg
    loc: Loc


@dataclass(frozen=True)
class LoadConst(Instruction):
    dst: Reg
    idx: int


@dataclass(frozen=True)
class LoadArgs(Instruction):
    locs: tuple
    complex: bool
    ultra: bool


@dataclass(frozen=True)
class SaveArgs(Instruction):
    num_args: int
    complex: bool
    ultra: bool


@dataclass(frozen=True)
class Call(Instruction):
    label: str
    num_args: int


@dataclass(frozen=True)
class Fused(Instruction):
    op: str
    dst: Reg
    a: Reg
    b: Reg
    c: Reg


@dataclass(frozen=True)
class IfElse(Instruction):
    dst: Reg
    true_val: Reg
    false_val: Reg
    cond: Loc


@dataclass(frozen=True)
class Select(Instruction):
    """IfElse with its condition, a mask, in a register (symjit 2.31.2)"""
    dst: Reg
    cond: Reg
    true_val: Reg
    false_val: Reg


@dataclass(frozen=True)
class Label(Instruction):
    label: str


@dataclass(frozen=True)
class Branch(Instruction):
    label: str


@dataclass(frozen=True)
class BranchIf(Instruction):
    cond: Reg
    label: str
    is_else: bool


@dataclass(frozen=True)
class LoadMath(Instruction):
    op: str
    dst: Reg
    s1: Reg
    loc: Loc


@dataclass(frozen=True)
class LoadConstMath(Instruction):
    op: str
    dst: Reg
    s1: Reg
    idx: int


@dataclass(frozen=True)
class ComplexBi(Instruction):
    op: str
    xd: Reg
    yd: Reg
    x1: Reg
    y1: Reg
    x2: Reg
    y2: Reg


INSTRUCTIONS = {cls.__name__: cls for cls in (Nop, End, Uni, Bi, Mov, Load, Save, LoadComplex, SaveComplex, LoadConst, LoadArgs,
                                              SaveArgs, Call, Fused, IfElse, Select, Label, Branch, BranchIf, LoadMath, LoadConstMath,
                                              ComplexBi)}


def _reg(x) -> Reg:
    if isinstance(x, str):
        if x not in ("Ret", "Temp", "Left", "Right"):
            raise MirError(f"register {x}")
        return Reg(x)
    ((kind, index),) = x.items()
    if kind not in ("Gen", "Static"):
        raise MirError(f"register {x}")
    return Reg(kind, int(index))


def _loc(x) -> Loc:
    ((kind, index),) = x.items()
    if kind not in ("Mem", "Stack", "Param"):
        raise MirError(f"location {x}")
    return Loc(kind, int(index))


def _value(cls, name: str, v):
    t = cls.__dataclass_fields__[name].type
    if t == "Reg":
        return _reg(v)
    if t == "Loc":
        return _loc(v)
    if name == "locs":
        return tuple(_loc(x) for x in v)
    return v


def instruction(x) -> Instruction:
    """one instruction from its JSON"""
    if isinstance(x, str):
        name, body = x, {}
    else:
        ((name, body),) = x.items()
    cls = INSTRUCTIONS.get(name)
    if cls is None:
        raise MirError(f"instruction {name}")
    names = [f.name for f in fields(cls)]
    if sorted(names) != sorted(body):
        raise MirError(f"{name}: fields {sorted(body)}, this reader takes {sorted(names)}")
    return cls(**{n: _value(cls, n, body[n]) for n in names})


def double(bits: str) -> float:
    """a constant from its bit pattern, "0x" and 16 hex digits"""
    if not (bits.startswith("0x") and len(bits) == 18):
        raise MirError(f"constant {bits}")
    return struct.unpack("<d", struct.pack("<Q", int(bits, 16)))[0]


# ---- the kernel ---------------------------------------------------------------------------------------------

FORMAT = "symjit-application"
FORMAT_VERSION = 3
# format 2 (symjit 2.29.5) adds the writer (`producer`), the called functions' kinds (`calls`) and
# `opt_ext` in the options (when not 0); the program and the MIR are as in format 1. Format 3
# (symjit 2.31.2) is a MIR with a Select, Min or Max: symjit writes the others as format 2
FORMAT_VERSIONS = (1, 2, 3)


@dataclass(frozen=True)
class Mir:
    """A kernel's MIR of real operations and what kernel_c needs of its application: the counts, the
    configuration's options (symjit.toml's names: complex, direct_arena, ...) and the real locations."""
    code: tuple[Instruction, ...]
    consts: tuple[float, ...]
    labels: dict
    count_states: int
    count_params: int
    count_obs: int
    count_diffs: int
    options: dict
    reals: tuple[Loc, ...]
    complexified: bool
    symjit_version: str

    def is_complex(self) -> bool:
        """a complex model (its configuration's option: complexified or not)"""
        return bool(self.options.get("complex", False))

    def option(self, name: str) -> bool:
        return bool(self.options.get(name, False))


def parse_mir(text: Union[str, bytes, dict]) -> Mir:
    """a Mir from symjit's application JSON (format "symjit-application" v1 to v3: the program in
    `program`, the MIR in `mir`)"""
    d = text if isinstance(text, dict) else json.loads(text)
    if d.get("format") == "symjit-mir":
        raise MirError(f"the MIR JSON of symjit {d.get('symjit_version', '?')} before the application format "
                       f"(a 2.29 development build): update symjit ({SYMJIT_INSTALL})")
    if d.get("format") != FORMAT or d.get("format_version") not in FORMAT_VERSIONS:
        raise MirError(f"format {d.get('format')} v{d.get('format_version')}, this reader takes {FORMAT} "
                       f"v{FORMAT_VERSIONS[0]} to v{FORMAT_VERSIONS[-1]}")
    (prog, m) = (d["program"], d["mir"])
    options = dict(prog["config"]["options"])
    if options.get("complex") and not m["complexified"]:
        raise MirError("a complex model's MIR before complexification (dump it with json-complex)")
    return Mir(code=tuple(instruction(x) for x in m["code"]), consts=tuple(double(c) for c in m["consts"]),
               labels=dict(m["labels"]), count_states=int(prog["count_states"]), count_params=int(prog["count_params"]),
               count_obs=int(prog["count_obs"]), count_diffs=int(prog["count_diffs"]), options=options,
               reals=tuple(_loc(x) for x in d["reals"]), complexified=bool(m["complexified"]),
               symjit_version=str(d["symjit_version"]))


SYMJIT_REQUIRED = (2, 31, 2)
SYMJIT_INSTALL = "python -m pip install 'symjit>=2.31.2', or conda install -c conda-forge 'symjit>=2.31.2'"


def symjit_version() -> Optional[str]:
    """the version of the imported symjit, as its native library says it (symjit's package metadata
    need not be the library imported); None without symjit (or without its library)"""
    try:
        from symjit import engine
        v = engine.lib.info()
    except Exception:   # not installed, or its library does not load here
        return None
    return v.decode() if isinstance(v, bytes) else str(v)


def _version_tuple(v: str) -> Optional[tuple]:
    m = re.search(r"(\d+)\.(\d+)(?:\.(\d+))?", v)
    return None if m is None else (int(m.group(1)), int(m.group(2)), int(m.group(3) or 0))


def symjit_problem() -> Optional[str]:
    """why the imported symjit will not do (not installed, older than 2.31.2, or without mir_json),
    or None"""
    v = symjit_version()
    need = f"pacrunner needs symjit >= {'.'.join(map(str, SYMJIT_REQUIRED))}: {SYMJIT_INSTALL}"
    if v is None:
        return f"symjit is not installed, or its library does not load ({need})"
    t = _version_tuple(v)
    if t is None or t < SYMJIT_REQUIRED:
        return f"symjit {v} is too old ({need})"
    import symjit
    if not hasattr(symjit, "mir_json"):
        return f"symjit {v} has no mir_json, a development build before it ({need})"
    return None


def require_symjit() -> str:
    """symjit's version, or the MirError saying why the imported symjit will not do (symjit_problem)"""
    problem = symjit_problem()
    if problem is not None:
        raise MirError(problem)
    return symjit_version()


def read_mir(application: Union[bytes, os.PathLike, str]) -> Mir:
    """the MIR of a saved symjit application (.sjb bytes, or a path), lowered to real operations"""
    require_symjit()
    import symjit
    return parse_mir(symjit.mir_json(application, "json-complex"))


def symjit_fingerprint() -> Optional[str]:
    """symjit's native library (the file mir_json runs in) as a hash, the first 16 hex digits of its
    SHA-256: another symjit, another fingerprint (its package metadata need not be the one imported);
    None without symjit"""
    try:
        import symjit
    except ImportError:
        return None
    import hashlib
    from pathlib import Path
    h = hashlib.sha256()
    for lib in sorted(Path(symjit.__file__).parent.glob("_lib*")):
        h.update(lib.read_bytes())
    return h.hexdigest()[:16]


def listing(mir: Mir) -> str:
    """the code, one instruction a line numbered from 0 (for messages and dumps)"""
    return "".join(f"{k:05d}\t{i}\n" for k, i in enumerate(mir.code))
