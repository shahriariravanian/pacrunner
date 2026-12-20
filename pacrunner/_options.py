"""What a build is: BuildOptions (where the code runs, who makes it, its precision, ...), the profiles that name the
usual ones, and resolve(), which fills in the defaults and refuses what cannot be built.

The default is the fastest build this machine can make of what is asked: on the CPU the packed assembly VM for its best
instruction set (AVX-512, else AVX2; NEON), on a GPU the VM; f64 on the CPU, mixed on the GPUs (CUDA and Metal); fused
multiply-adds where the build has them. No environment variable selects or changes a build."""

import hashlib
import json
import platform
import sys
import warnings
from dataclasses import asdict, dataclass, replace

from . import _env
from ._env import PacRunnerError

BACKENDS = ("cpu", "cuda", "metal")
COMPILERS = ("cc", "symjit", "asm")
ISAS = ("avx2", "avx512", "neon")
PRECISIONS = ("f64", "mixed")
PRECISION_ALIASES = {"split": "mixed"}   # the SIMD devices' former word
CHOICES = ("backend", "madspace", "vm", "compiler", "simd", "precision", "fused", "single")


@dataclass(frozen=True)
class BuildOptions:
    """A build, every option resolved (resolve()):

    backend    "cpu", "cuda" or "metal": where the matrix elements are computed
    madspace   "cpu" or "gpu": where MadSpace and the caller's arrays are ("gpu": cuda only)
    vm         True: the UIR interpreter, a loop over the program's rows; False: straight-line code
    compiler   "cc" (the C compiler, nvcc, Metal's), "symjit" (its JIT) or "asm" (the assembly VMs)
    simd       False, or the instruction set whose lanes hold the events: "avx2", "avx512", "neon"
    precision  "f64" or "mixed" (f64 and f32; Metal: f32 and df64)
    fused      fused multiply-adds where the build has them; False: the reference bits, for tests
    single     one library for the whole provider, as the stock one, instead of one per program"""
    backend: str
    madspace: str
    vm: bool
    compiler: str
    simd: "bool | str"
    precision: str
    fused: bool
    single: bool

    def as_dict(self) -> dict:
        return asdict(self)

    @property
    def name(self) -> str:
        """a folder name for this build: its profile's on this machine ("cpu", "simd-mixed"), with -unfused and
        -single as they apply; "custom-<digest>" for a build that no profile names"""
        base = replace(self, fused=True, single=False)
        name = _profile_names().get(base)
        if name is None:
            text = json.dumps(base.as_dict(), sort_keys=True)
            name = "custom-" + hashlib.sha256(text.encode()).hexdigest()[:8]
        return name + ("" if self.fused else "-unfused") + ("-single" if self.single else "")


def _profiles() -> dict:
    straight, vm = {"vm": False, "compiler": "symjit"}, {"vm": True, "compiler": "asm"}
    cuda, provider = {"backend": "cuda"}, {"backend": "cuda", "madspace": "gpu"}
    f64, mixed = {"precision": "f64"}, {"precision": "mixed"}
    p = {
        "cpu": {},
        "cpu-mixed": mixed,
        "cpu-scalar": {"vm": True, "simd": False},   # vm by name: refused with single=True, as the other VMs' profiles
        "cpu-asm": {**vm, "simd": False},
        "cpu-cc": {"vm": True, "compiler": "cc"},
        "cpu-straight": {"vm": False, "compiler": "cc"},
        "cpu-jit": {**straight, "simd": False},
    }
    for prefix, kind in (("simd", straight), ("vm", vm)):
        for isa in (True, *ISAS):
            name = {("simd", True): "simd", ("vm", True): "vm-simd"}.get((prefix, isa), f"{prefix}-{isa}")
            p[name] = {**kind, "simd": isa}
            p[f"{name}-mixed"] = {**kind, "simd": isa, **mixed}
    p.update({
        "cuda": cuda, "cuda-f64": {**cuda, **f64},
        "cuda-provider": provider, "cuda-provider-f64": {**provider, **f64},
        "cuda-straight": {**cuda, "vm": False}, "cuda-straight-f64": {**cuda, "vm": False, **f64},
        "metal": {"backend": "metal"}, "metal-straight": {"backend": "metal", "vm": False},
        "gpu": {"backend": "gpu"},
    })
    return p


PROFILES = _profiles()   # name: the options it sets; the others are resolve()'s defaults
PROFILE_ALIASES = {
    "cpu-vm": "cpu-cc", "cuda_provider": "cuda-provider", "cuda_full": "cuda-provider",
    "cuda-mixed": "cuda", "cuda-provider-mixed": "cuda-provider", "cuda-straight-mixed": "cuda-straight",
    "metal-mixed": "metal", "metal-straight-mixed": "metal-straight",
    **{f"{n}-split": f"{n}-mixed" for n in ("simd", *(f"simd-{isa}" for isa in ISAS))},
}


def machine_isas() -> tuple:
    """the instruction sets a SIMD build can use here, the best one last"""
    return tuple(d.removeprefix("simd-") for d in _env.simd_devices())


def has_assembly() -> bool:
    """whether pacrunner has an assembly VM for this machine"""
    return platform.machine().lower() in ("x86_64", "amd64", "aarch64", "arm64")


def _choice(option, value, values):
    if isinstance(value, bool) or value not in values:
        raise PacRunnerError(f"{option} {value!r}: one of {', '.join(values)}")
    return value


def _flag(option, value, default):
    if value is None:
        return default
    if not isinstance(value, bool):
        raise PacRunnerError(f"{option} {value!r}: True or False")
    return value


def profile_options(profile: str = "cpu", precision=None, **options) -> dict:
    """the keywords of compile_umami that `profile` stands for, with `precision` and `options` in place of its own
    (None leaves an option as the profile has it)"""
    name = PROFILE_ALIASES.get(profile, profile) if isinstance(profile, str) else profile
    if not isinstance(name, str) or name not in PROFILES:
        raise PacRunnerError(f"profile {str(profile)!r}: one of {', '.join(PROFILES)}")
    return {**PROFILES[name], **{k: v for k, v in {**options, "precision": precision}.items() if v is not None}}


def resolve_options(**options) -> BuildOptions:
    """The build of compile_umami's keywords (BuildOptions' fields), None or absent: the default. A build that
    does not exist, or that this machine cannot make, is a PacRunnerError: no option is changed silently."""
    unknown = sorted(set(options) - set(CHOICES))
    if unknown:
        raise PacRunnerError(f"unknown build options {', '.join(unknown)}: {', '.join(CHOICES)}")
    return _resolve({k: v for k, v in options.items() if v is not None})


def resolve(profile: str = "cpu", precision=None, **options) -> BuildOptions:
    """the build compile(profile, precision, **options) makes"""
    return resolve_options(**profile_options(profile, precision, **options))


def _resolve(asked: dict, here: bool = True) -> BuildOptions:
    """the build of the options `asked`; here=False: without this machine's checks (a build made elsewhere), which
    needs an instruction set by name"""
    backend = asked.get("backend", "cpu")
    if backend == "gpu":
        backend = "metal" if sys.platform == "darwin" else "cuda"
    _choice("backend", backend, BACKENDS)
    madspace = _choice("madspace", asked.get("madspace", "cpu"), ("cpu", "gpu"))
    precision = asked.get("precision") or ("f64" if backend == "cpu" else "mixed")
    precision = _choice("precision", PRECISION_ALIASES.get(precision, precision), PRECISIONS)
    single = _flag("single", asked.get("single"), False)
    fused = _flag("fused", asked.get("fused"), True)
    vm = _flag("vm", asked.get("vm"), not single)
    compiler, simd = asked.get("compiler"), asked.get("simd")
    if compiler is not None:
        _choice("compiler", compiler, COMPILERS)
    if simd is not None and not isinstance(simd, bool):
        _choice("simd", simd, ISAS)

    if single and backend != "cpu":
        raise PacRunnerError(f"single=True is a CPU build, not {backend}'s")
    if single and vm:
        raise PacRunnerError("single=True is straight-line code: vm=False (or no vm)")
    if madspace == "gpu" and backend != "cuda":
        raise PacRunnerError(f"madspace='gpu' needs backend='cuda', not {backend!r}")
    if backend != "cpu":
        if compiler not in (None, "cc"):
            raise PacRunnerError(f"compiler {compiler!r} is a CPU build's: {backend} has its own compiler ('cc')")
        if simd:
            raise PacRunnerError(f"simd={simd!r} is a CPU build's, not {backend}'s")
        if madspace == "gpu" and not vm:
            raise PacRunnerError("madspace='gpu' is the VM's: vm=True (straight-line code: madspace='cpu')")
        if backend == "metal" and precision == "f64":
            raise PacRunnerError("Metal has no f64: precision='mixed' (or none)")
        if here and backend == "metal" and sys.platform != "darwin":
            raise PacRunnerError("backend 'metal' is an Apple GPU: macOS only")
        return BuildOptions(backend, madspace, vm, "cc", False, precision, fused, single)

    isas = machine_isas() if here else ISAS
    vector = "asm" if vm else "symjit"   # the compiler of a SIMD build
    if compiler not in (None, "cc", vector):
        raise PacRunnerError("compiler 'asm' is the VM's: vm=True" if compiler == "asm"
                             else "compiler 'symjit' makes straight-line code: vm=False")
    if compiler == "cc" and simd:
        raise PacRunnerError(f"simd={simd!r} needs compiler={vector!r} (or no compiler), not 'cc'")
    if here and compiler == "asm" and not has_assembly():
        raise PacRunnerError(f"no assembly VM for this machine ({platform.machine()}): compiler='cc'")
    if compiler == "symjit" and not isas:
        raise PacRunnerError(f"symjit's kernels do not build on this machine ({platform.machine()}): x86-64 with AVX2 "
                             "and FMA, or aarch64; compiler='cc'")
    if simd is None:
        simd = compiler != "cc" and bool(isas)
    if simd is True:
        if not isas:
            raise PacRunnerError(f"no SIMD build for this machine ({platform.machine()}): simd=False")
        simd = isas[-1]
    if simd and simd not in isas:
        raise PacRunnerError(f"simd {simd!r} does not build on this machine ({platform.machine()}; it has: "
                             f"{', '.join(isas) or 'none'})")
    if compiler is None:
        compiler = vector if simd or (vm and has_assembly()) else "cc"
    if precision == "mixed" and not simd:
        raise PacRunnerError("precision 'mixed' on the CPU is a SIMD build's: simd=True, where the machine has it")
    return BuildOptions(backend, madspace, vm, compiler, simd, precision, fused, single)


def _profile_names() -> dict:
    """{build: the first profile that names it} for this machine's builds"""
    names = {}
    for name in PROFILES:
        try:
            names.setdefault(resolve(name), name)
        except PacRunnerError:   # another machine's
            pass
    return names


# the former device names: the build each one made. Not the profile of the same name: `cpu` was unfused straight-line C.
_STRAIGHT_C = {"vm": False, "compiler": "cc"}
DEVICE_BUILDS = {
    "cpu": _STRAIGHT_C,
    "cpu-jit": {"vm": False, "compiler": "symjit", "simd": False},
    **{f"simd-{isa}": {"vm": False, "compiler": "symjit", "simd": isa} for isa in ISAS},
    "cuda": {"backend": "cuda"}, "cuda_provider": {"backend": "cuda", "madspace": "gpu"},
    "cuda-straight": {"backend": "cuda", "vm": False},
    "metal": {"backend": "metal"}, "metal-straight": {"backend": "metal", "vm": False},
}


def from_device(device: str, precision: str = "f64", *, interpreter: bool = False, fastmath: bool = False, fmad=None,
                single: bool = False, here: bool = True) -> BuildOptions:
    """The build that the former arguments made, for the deprecated device=, interpreter= and fastmath= and for
    the libraries built with them (here=False: built on any machine)"""
    if device.endswith("-split"):
        device, precision = device.removesuffix("-split"), "split"
    name = _env.device_name(device)
    if name not in DEVICE_BUILDS:
        raise PacRunnerError(f"device {device!r}: one of {', '.join(DEVICE_BUILDS)}")
    asked = dict(DEVICE_BUILDS[name])
    if interpreter and name == "cpu":
        asked["vm"] = True   # the C interpreter; the other devices ignored the argument
    if asked.get("backend") == "metal":
        precision = "mixed"   # whatever was asked
    if asked.get("backend") == "cuda":
        fused = precision == "mixed" if fmad is None else bool(fmad)
    else:
        fused = bool(fastmath)
    return _resolve({**asked, "precision": precision, "fused": fused, "single": bool(single)}, here)


def compile_options(profile=None, precision=None, device=None, interpreter=None, fastmath=None, stacklevel=3, **options) -> dict:
    """compile's arguments as compile_umami's keywords: the profile's (default "cpu") with `precision` and `options` in
    place of its own; or, with a DeprecationWarning, the build that device=, interpreter= and fastmath= made"""
    if device is None and interpreter is None and fastmath is None:
        return profile_options(profile or "cpu", precision, **options)
    warnings.warn("device=, interpreter= and fastmath= are deprecated: compile(profile) (pacrunner._options.PROFILES) or "
                  "compile_umami(backend=..., vm=..., fused=...)", DeprecationWarning, stacklevel=stacklevel)
    if profile is not None:
        raise PacRunnerError(f"profile {str(profile)!r} with device=, interpreter= or fastmath=: one or the other")
    single = options.pop("single", None)
    given = sorted(k for k, v in options.items() if v is not None)
    if given:
        raise PacRunnerError(f"{', '.join(given)} with device=, interpreter= or fastmath=: compile_umami's keywords only")
    return from_device(device or "cpu", precision or "f64", interpreter=bool(interpreter), fastmath=bool(fastmath),
                       single=bool(single)).as_dict()


def former_names(o: BuildOptions) -> tuple:
    """(device, precision): the former names nearest to a build, in umami_pac.json for its readers ("cuda_provider"
    is what a MadGraph7 run asks for); every CPU VM is "cpu", and "split" a SIMD device's mixed"""
    if o.backend != "cpu":
        device = "cuda_provider" if o.madspace == "gpu" else o.backend + ("" if o.vm else "-straight")
        return device, o.precision
    if o.compiler != "symjit":
        return "cpu", o.precision
    return (f"simd-{o.simd}" if o.simd else "cpu-jit"), ("split" if o.precision == "mixed" else o.precision)


def from_table(table: dict) -> "BuildOptions | None":
    """the build of an umami_pac.json: its "options", else what its device, precision and fastmath say (None: an
    older experimental build they do not describe)"""
    if "options" in table:
        return BuildOptions(**table["options"])
    try:
        return from_device(table["device"], table.get("precision", "f64"), fastmath=bool(table.get("fastmath")),
                           single=bool(table.get("single")), here=False)
    except PacRunnerError:
        return None


def _simd_argument(text):
    return {"yes": True, "no": False}.get(text, text)


def add_arguments(parser, former=False):
    """compile's arguments as command-line flags (build_options reads them back): --profile, and one flag per build
    option; former=True: also --device, --interpreter and --fastmath"""
    import argparse
    g = parser.add_argument_group("the build", "a profile, and options in place of the profile's (pacrunner._options)")
    flag = argparse.BooleanOptionalAction
    g.add_argument("--profile", metavar="NAME", help=f"default: cpu, the fastest CPU build here. One of {', '.join(PROFILES)}")
    g.add_argument("--precision", choices=(*PRECISIONS, *PRECISION_ALIASES), help="default: f64 on the CPU, mixed on a GPU")
    g.add_argument("--backend", choices=(*BACKENDS, "gpu"), help="where the matrix elements are computed")
    g.add_argument("--madspace", choices=("cpu", "gpu"), help="where MadSpace is (gpu: with the cuda backend)")
    g.add_argument("--vm", action=flag, default=None, help="the UIR interpreter, or straight-line code")
    g.add_argument("--compiler", choices=COMPILERS, help="cc (C, nvcc, Metal's), symjit, or asm (the assembly VMs)")
    g.add_argument("--simd", type=_simd_argument, choices=(True, False, *ISAS), metavar="{yes,no," + ",".join(ISAS) + "}",
                   help="several events at a time (CPU); yes: this machine's best instruction set")
    g.add_argument("--fused", action=flag, default=None, help="fused multiply-adds (the default); --no-fused: the reference bits")
    g.add_argument("--single", action="store_true", default=None,
                   help="one library for the provider, with the stock library's interface (CPU, straight-line code)")
    if former:
        g.add_argument("--device", help="deprecated: the build of a former device name")
        g.add_argument("--interpreter", action="store_true", default=None, help="deprecated: with --device cpu, the C interpreter")
        g.add_argument("--fastmath", action="store_true", default=None, help="deprecated: with --device, --fused")


def build_options(args, **more) -> dict:
    """compile_umami's keywords from add_arguments' flags; `more`: options set by the caller"""
    given = {k: getattr(args, k) for k in CHOICES if k != "precision"}
    former = [getattr(args, k, None) for k in ("device", "interpreter", "fastmath")]
    if any(v is not None for v in former):
        print("--device, --interpreter and --fastmath are deprecated: --profile, --vm and --fused", file=sys.stderr)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)   # said above
        return compile_options(args.profile, args.precision, *former, **{**given, **more})


def arguments(o: BuildOptions) -> list:
    """the flags of a build (add_arguments), for a process of its own"""
    simd = o.simd if o.simd else "no"
    return ["--backend", o.backend, "--madspace", o.madspace, "--vm" if o.vm else "--no-vm", "--compiler", o.compiler,
            "--simd", simd, "--precision", o.precision, "--fused" if o.fused else "--no-fused", *(["--single"] if o.single else [])]
