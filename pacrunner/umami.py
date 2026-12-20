"""UMAMI libraries for MadSpace, one per program (pac-julia's src/umami.jl): umami_libraries(export,
metadata, dir) writes, for each (process, colour flow, leg permutation) a pyAmpliCol artifact's UMAMI
provider uses (API/umami/metadata.json: its channels, each channel's flavours, each flavour one
contribution), a shared library made of the program's compiled C (codegen.compile: runner.c, pacops.c)
and c/umami_pac.c, a thin UMAMI layer: the permutation, the helicity tables, the factor, the colour
index, the masses and the exported model parameters are constants of the library.

The flavour splitting is MadSpace's: dir/umami_pac.json lists the libraries and, per channel, the
library of each flavour (`flavor_libraries`) and the channel's libraries (`libraries`). An integrand
per channel loads flavour f's library as a matrix element of its own, with one differential cross
section per flavour:
  flavor_diff_xs_indices[f] = f,
  flavor_remap[f] = 0 (each library sees flavour 0),
flavor_per_subproc_remap and flavor_subproc_indices as for the stock provider (the event output's
flavour and subprocess ids). MadSpace splits each batch by flavour itself; a library never sees
another flavour's events.

device "cuda": the program runs on a CUDA GPU (the UIR interpreter, c/cuda/uirgpu.c, built by nvcc); the
library still identifies as a CPU provider (host pointers, MadSpace's CPU threads).
device "cuda_provider" (alias "cuda_full"): the library identifies as CUDA, for MadSpace's GPU runtime
(its device pointers and stream; asynchronous, umami_pac.c).
device "metal" (macOS): the program runs on an Apple GPU (the UIR interpreter in MSL, c/metal/, mixed
f32/df64: Metal has no f64), the library a CPU provider (c/metal/umami_metal.c: the inputs and each
event's end on the host in f64, one GPU run per call); one slot pool per process, libpacmetal.dylib.
device "gpu": this system's GPU with MadSpace on the CPU, metal on macOS and cuda elsewhere.
devices "simd-avx2", "simd-avx512" (x86-64), "simd-neon" (aarch64), and "simd" (this machine's: simd-avx512
where the CPU has AVX-512, else simd-avx2; simd-neon on aarch64): the program as one symjit kernel
(codegen.compile_simd: the library of pacops operations spliced; symjit's kernel for the instruction set as
an object file), 4, 8 or 2 events per kernel call; the library a CPU provider with the CPU build's bits
(umami_pac.c, PAC_SIMD). precision "split" (a SIMD device; "simd-avx2-split" and so on): the split kernels,
kernel A in f64 and kernel B in f32 (symjit's f32 twin, twice the lanes).
device "cpu-jit": the CPU runner made by symjit: the SIMD device's kernel of the program (simd-avx2's application on
x86-64, simd-neon's on aarch64) as symjit's scalar code, one event per kernel call, in the same wrapper; f64, the
cpu runner's bits (compile_simd(..., scalar=True)).

The programs come from RustiCol's recurrence export (uir.load_recurrence_export) of the same artifact,
with the same model parameters: a library refuses other values (umami_set_parameter).
"""

from __future__ import annotations

import dataclasses
import json
import os
import platform
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Sequence, Union

from . import _env, _options, codegen, kernels, uir
from ._options import BuildOptions
from ._literal import julia_repr
from .codegen.common import C_DIR, cstring
from .codegen.compile_vm import GPU_MEMORY_DEFAULT
from .uir import Lowered

DEVICES = _env.DEVICES                        # cuda: on the GPU, a CPU provider; cuda_provider: a CUDA one;
                                              # metal: an Apple GPU, a CPU provider, always mixed
DEVICE_ALIASES = _env.DEVICE_ALIASES          # cuda_full: all on the GPU (MadSpace's GPU runtime)
PRECISIONS = _env.PRECISIONS                  # a CUDA device: mixed is pacops.h's PAC_MIXED
GPU_DEVICES = ("cuda", "cuda_provider", "metal", "cuda-straight", "metal-straight")
CUDA_DEVICES = ("cuda", "cuda_provider", "cuda-straight")
POOL_DEVICES = ("cuda", "cuda-straight")       # the CUDA builds on the slot pool (CPU providers)
METAL_DEVICES = ("metal", "metal-straight")
SIMD_DEVICES = tuple(_env.SIMD_DEVICES)
CPU_JIT = _env.CPU_JIT                         # the scalar kernel of a SIMD device's application
SO = "dylib" if sys.platform == "darwin" else "so"

Flags = Union[str, Sequence[str]]


class UmamiError(RuntimeError):
    """a provider umami_libraries cannot build"""


@dataclass(frozen=True)
class Tools:
    """How a build is made, beside what it is (BuildOptions).

    compile_umami's `toolchain`: cc, cflags (None: default_cflags()), nvcc, nvflags, cuda_arch ("native": this machine's
    GPU), jobs (programs built at a time; None: the CPUs)
    its `runtime`: gpu_slots (device cuda's pool; 0: one per CPU), gpu_memory (the device bytes of a slot or launch)
    its `hierarchical`: straight-line GPU code in functions of at most so many rows (0: one function)
    for development only: inline (the kernels inlined in the assembly VMs; False: called), split_kernels (the mixed
    VM's kernels split in f64 and f32; False: f64), reference (the C that an assembly VM must equal bit for bit)"""
    cc: Optional[str] = None
    cflags: Optional[Flags] = None
    nvcc: Optional[str] = None
    nvflags: Flags = ("-O3",)
    cuda_arch: str = "native"
    jobs: Optional[int] = None
    gpu_slots: int = 0
    gpu_memory: int = GPU_MEMORY_DEFAULT
    hierarchical: int = 0
    inline: bool = True
    split_kernels: bool = True
    reference: bool = False


TOOLCHAIN = ("cc", "cflags", "nvcc", "nvflags", "cuda_arch", "jobs")
RUNTIME = ("gpu_slots", "gpu_memory")


def device_name(device: str) -> str:
    """a device's own name (an alias's target; gpu: metal on macOS, cuda elsewhere)"""
    return _env.device_name(device)


@dataclass(frozen=True)
class UmamiLibrary:
    process: str                  # the provider's runtime process (the export's process_key)
    colour: str                   # its colour flow (colour_id)
    permutation: tuple            # runtime leg j = input leg permutation[j]
    colour_index: int
    factor: float
    helicity_export: tuple        # runtime helicity → exported helicity


def clit(x: float) -> str:
    if x != x or x in (float("inf"), float("-inf")):
        raise UmamiError(f"not finite: {x}")
    return julia_repr(float(x))


def permuted(l: Lowered, permutation: Sequence[int]) -> Lowered:
    """`l` reading the caller's legs (MadSpace's order): the library's leg permutation (runtime leg j =
    input leg permutation[j]) folded into the crossing, so program leg l is sign × the caller's leg
    permutation[crossing leg] (× 1.0 without a crossing: the same bits). No gather in the library: the
    form fill reads the caller's momenta as they are."""
    if len(permutation) != l.legs:
        raise UmamiError(f"{l.process} {l.colour}: a permutation of {len(permutation)} legs for {l.legs}")
    if sorted(permutation) != list(range(l.legs)):
        raise UmamiError(f"{l.process} {l.colour}: {list(permutation)} is not a permutation")
    if l.crossing is None:
        crossing = tuple((permutation[k], 1.0) for k in range(l.legs))
    else:
        crossing = tuple((permutation[leg], sign) for (leg, sign) in l.crossing)
    return dataclasses.replace(l, crossing=crossing)


def _jlist(v) -> str:
    """a vector as Julia prints it: [0, 1, 2]"""
    return "[" + ", ".join(str(x) for x in v) + "]"


def umami_program_h(lib: UmamiLibrary, l: Lowered, provider: dict, exported_count: int, parameters) -> tuple[str, str]:
    """umami_tables.h of `lib` (whose program is `l`): what umami_finish.h reads, on the CPU and the GPU
    (its tables PAC_TABLE: __device__ under nvcc), and umami_program.h: the host's constants"""
    what = f"{lib.process} {lib.colour}"
    if exported_count <= 0:
        raise UmamiError(f"{what}: the provider exports no helicities")
    if not lib.helicity_export:
        raise UmamiError(f"{what}: no runtime helicities")
    runtime = [-1] * exported_count
    for r, e in enumerate(lib.helicity_export):
        if not 0 <= e < exported_count:
            raise UmamiError(f"{what}: runtime helicity {r} is exported helicity {e}, not in 0:{exported_count - 1}")
        if runtime[e] != -1:
            raise UmamiError(f"{what}: exported helicity {e} is runtime helicity {runtime[e]} and {r}")
        runtime[e] = r
    (alpha_s0, power) = (0.0, None) if l.alpha_s is None else l.alpha_s
    scales = power is not None and alpha_s0 > 0   # values at another alpha_s: × (alpha_s / alpha_s0)^power
    masses = [float(m) for m in provider["masses"]]
    tables = "".join(s + "\n" for s in [
        f"/* {lib.process} {lib.colour}, permutation {_jlist(lib.permutation)} (in the program's crossing): "
        "written by PacRunner's umami_libraries, included by umami_finish.h */",
        f"#define PAC_PARTICLES {int(provider['particle_count'])}",
        f"#define PAC_HELICITY_COUNT {int(provider['helicity_count'])}",
        f"#define PAC_EXPORTED_HELICITY_COUNT {exported_count}",
        f"#define PAC_COLOR_COUNT {int(provider['color_count'])}",
        f"#define PAC_COLOR_INDEX {lib.colour_index}",
        f"#define PAC_FACTOR {clit(lib.factor)}",
        f"#define PAC_ALPHA_S_SCALES {int(scales)}",
        f"#define PAC_ALPHA_S0 {clit(alpha_s0)}",
        f"#define PAC_ALPHA_S_POWER {power if scales else 0}",
        "PAC_TABLE int pac_helicity_runtime[] = {" + ", ".join(str(x) for x in runtime) + "};",
        "PAC_TABLE int pac_helicity_export[] = {" + ", ".join(str(x) for x in lib.helicity_export) + "};",
    ])
    program = [f"/* {lib.process} {lib.colour}: written by PacRunner's umami_libraries (umami_tables.h: the rest) */",
               "static const double pac_masses[] = {" + ", ".join(clit(m) for m in masses) + "};",
               "static const PacParameter pac_parameters[] = {"]
    program += [f"    {{{cstring(name)}, {clit(z.real)}, {clit(z.imag)}}}," for (name, z) in parameters]
    program += ["    {NULL, 0.0, 0.0},", "};"]
    return (tables, "".join(s + "\n" for s in program))


# ---- the tools ------------------------------------------------------------------------------------------------

def _flags(f: Flags) -> list[str]:
    return shlex.split(f) if isinstance(f, str) else list(f)


# The default C flags of the libraries (cflags = None). The CPU device's C (runner.c's calls into pacops.c) runs
# about 2x faster on x86-64 at -O3 for x86-64-v3 with link-time inlining of pacops.c than at -O2 (bit for bit:
# -ffp-contract=off is always given); on aarch64 (Apple clang) LTO is slower and -O3 a few % faster than -O2.
X86_64_V3_FLAGS = ("avx2", "fma", "bmi1", "bmi2", "f16c", "movbe", "abm")   # /proc/cpuinfo's names (abm: lzcnt)


def _host_x86_64_v3() -> bool:
    """whether this machine is x86-64 at level x86-64-v3 (Linux: /proc/cpuinfo)"""
    import platform
    if platform.machine().lower() not in ("x86_64", "amd64"):
        return False
    try:
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.startswith("flags"):
                    have = set(line.split(":", 1)[1].split())
                    return all(x in have for x in X86_64_V3_FLAGS)
    except OSError:
        pass
    return False


def _cc_accepts(cc: list, flags: list) -> bool:
    """whether `cc` builds and links a shared library of two files with `flags` (and -ffp-contract=off)"""
    with tempfile.TemporaryDirectory() as d:
        (Path(d) / "a.c").write_text("double g(double);\ndouble f(double x) { return g(x) * 2.0; }\n")
        (Path(d) / "b.c").write_text("double g(double x) { return x + 1.0; }\n")
        r = subprocess.run([*cc, *flags, "-ffp-contract=off", "-fPIC", "-shared", "-o", str(Path(d) / f"t.{SO}"),
                            str(Path(d) / "a.c"), str(Path(d) / "b.c")], capture_output=True)
        return r.returncode == 0


_DEFAULT_CFLAGS: dict = {}


def default_cflags(cc: Optional[str] = None) -> tuple:
    """the libraries' C flags when none are given: on x86-64 at level x86-64-v3, -O3 -march=x86-64-v3 -flto=auto
    (each part kept only if `cc` takes it: LTO needs the compiler's linker plugin); elsewhere -O3. A library
    built for x86-64-v3 refuses to initialize on a CPU without it (umami_pac.c: host_cpu)"""
    words = tuple(_flags(cc or find_cc() or "cc"))
    if words not in _DEFAULT_CFLAGS:
        flags = ["-O3"]
        if _host_x86_64_v3():
            for extra in (["-march=x86-64-v3"], ["-flto=auto"]):
                if _cc_accepts(list(words), flags + extra):
                    flags += extra
        _DEFAULT_CFLAGS[words] = tuple(flags)
    return _DEFAULT_CFLAGS[words]


def _cflags(cflags: Optional[Flags], cc: Optional[str] = None) -> list[str]:
    """`cflags`, or the default ones for `cc`"""
    return list(default_cflags(cc)) if cflags is None else _flags(cflags)


def _contract(o: BuildOptions) -> str:
    """the C compiler's multiply-add contraction: fast for a fused build of the C compiler or of symjit (the C around
    its kernels; gcc 13 takes "on" as off for C), else off, the values bit for bit. The assembly VMs fuse by their
    own rows (PAC_FUSED), nvcc by --fmad, Metal not at all (its df64 needs every operation rounded)"""
    return "-ffp-contract=fast" if o.fused and o.backend == "cpu" and o.compiler != "asm" else "-ffp-contract=off"


def _no_lto(flags: list) -> list:
    """`flags` without LTO: for an object another tool (nvcc) links"""
    return [f for f in flags if not f.startswith("-flto")]


def find_cc() -> Optional[str]:
    """CC (a command, possibly with arguments: "ccache gcc") when its program is found, else None"""
    c = os.environ.get("CC") or "cc"
    words = shlex.split(c)
    return c if words and shutil.which(words[0]) else None


def _replace_copy(src, dst) -> None:
    """copy `src` to `dst` as a new file (written beside it, then renamed): a process that has the old
    `dst` loaded (a shared library) keeps its own copy instead of reading a truncated one"""
    dst = Path(dst)
    with tempfile.NamedTemporaryFile(dir=dst.parent, prefix=f".{dst.name}.", delete=False) as f:
        tmp = f.name
    try:
        shutil.copyfile(src, tmp)
        os.chmod(tmp, 0o755)
        os.replace(tmp, dst)
    except BaseException:
        os.unlink(tmp)
        raise


def find_nvcc() -> Optional[str]:
    c = os.environ.get("NVCC") or shutil.which("nvcc") or "/usr/local/cuda/bin/nvcc"
    return c if shutil.which(c) or os.path.isfile(c) else None


def _run(args, cwd=None) -> None:
    r = subprocess.run([os.fspath(a) for a in args], cwd=cwd, capture_output=True, text=True)
    if r.returncode != 0:
        raise UmamiError(f"{shlex.join(os.fspath(a) for a in args)} failed ({r.returncode}):\n{r.stdout}{r.stderr}")


def nvcc_toolkit(nvcc: str) -> Optional[str]:
    """the CUDA toolkit's folder as nvcc itself reports it (its `TOP`): right also when `nvcc` is a
    wrapper script (Ubuntu's /usr/bin/nvcc execs a toolkit's nvcc); None if nvcc cannot say"""
    try:
        with tempfile.TemporaryDirectory() as d:
            src = Path(d) / "t.cu"
            src.write_text("")
            r = subprocess.run([nvcc, "--dryrun", "-c", str(src), "-o", str(Path(d) / "t.o")], capture_output=True, text=True)
            if r.returncode != 0:
                return None
            out = r.stdout + r.stderr   # nvcc --dryrun prints its steps on stderr
    except OSError:
        return None
    m = re.search(r"^#\$ TOP=(.*)$", out, re.M)
    return os.path.normpath(m.group(1).strip()) if m else None


def find_cudart(nvcc: str) -> str:
    """the CUDA runtime library's file of nvcc's toolkit (libcudart.so.N, its soname): the toolkit nvcc
    reports, else the folders next to nvcc"""
    bin_ = os.path.dirname(shutil.which(nvcc) or nvcc)
    tops = list(dict.fromkeys(t for t in (nvcc_toolkit(nvcc), os.path.join(bin_, "..")) if t))
    tried = []
    for top in tops:
        for lib in (os.path.join(top, "lib64"), os.path.join(top, "targets", "x86_64-linux", "lib")):
            tried.append(os.path.normpath(lib))
            if not os.path.isdir(lib):
                continue
            names = sorted(f for f in os.listdir(lib) if re.fullmatch(r"libcudart\.so\.\d+", f))
            if names:
                return os.path.realpath(os.path.join(lib, names[0]))   # the file it links to
    raise UmamiError(f"no libcudart.so.N in the CUDA toolkit of {nvcc} (looked in {', '.join(tried)}); "
                     "set NVCC to the toolkit's nvcc, e.g. NVCC=/usr/local/cuda/bin/nvcc")


def build_cuda_runtime(dir, nvcc: Optional[str] = None, cuda_arch: str = "native", pool: bool = True) -> str:
    """the process-wide GPU pool (pool.cu) in `dir`: libpacpool.so, with a copy of the CUDA runtime it
    and the program libraries share (libcudart.so.N, found through rpath $ORIGIN). pool = False (the
    CUDA provider, which runs on the caller's stream): the runtime copy alone."""
    nvcc = nvcc or find_nvcc() or "nvcc"
    dir = Path(dir)
    so = dir / f"libpacpool.{SO}"
    cudart = find_cudart(nvcc)
    m = re.match(r"(libcudart\.so\.\d+)", os.path.basename(cudart))
    copy = dir / (m.group(1) if m else os.path.basename(cudart))
    _replace_copy(cudart, copy)
    if not pool:
        return str(copy)
    shutil.copyfile(C_DIR / "cuda" / "pool.h", dir / "pool.h")
    _run([nvcc, "-O3", f"-arch={cuda_arch}", "-shared", "-Xcompiler", "-fPIC", "-cudart", "shared", "-Xlinker",
          f"-soname=libpacpool.{SO}", "-Xlinker", "-rpath", "-Xlinker", "$ORIGIN", f"-I{dir}", "-o", so, C_DIR / "cuda" / "pool.cu"])
    return str(so)


METAL_POOL = ("metalpool.h", "metalpool.m")
METAL_FRAMEWORKS = ["-framework", "Metal", "-framework", "Foundation"]


def _require_macos(device: str = "metal") -> None:
    if sys.platform != "darwin":
        raise UmamiError(f"device = {device} builds on macOS only (Metal)")


def build_metal_runtime(dir, cc: Optional[str] = None) -> str:
    """the process-wide Metal slot pool (c/metal/metalpool.m) in `dir`: libpacmetal.dylib (macOS), which
    every program library links (rpath @loader_path)"""
    _require_macos()
    dir = Path(dir)
    for f in METAL_POOL:
        shutil.copyfile(C_DIR / "metal" / f, dir / f)
    so = dir / "libpacmetal.dylib"
    _run([*_flags(cc or find_cc() or "cc"), "-O2", "-fPIC", "-fobjc-arc", "-dynamiclib", "-install_name",
          "@rpath/libpacmetal.dylib", "-o", so, dir / "metalpool.m", *METAL_FRAMEWORKS])
    return str(so)


def build_umami_metal(dir, lib: UmamiLibrary, l: Lowered, provider: dict, exported_count: int, parameters, *,
                      options: BuildOptions, tools: Tools = Tools(), runtime_dir=None) -> str:
    """build_umami_library for device "metal" (macOS): compile_metal's folder (the permutation folded into
    the crossing), the UMAMI layer c/metal/umami_metal.c, linked against libpacmetal.dylib in
    `runtime_dir` (built there if missing); every symbol but the UMAMI functions hidden"""
    _require_macos()
    if int(provider["particle_count"]) != l.legs:
        raise UmamiError(f"{lib.process} {lib.colour}: the provider has {provider['particle_count']} particles, "
                         f"the program {l.legs} legs")
    dir = Path(dir)
    runtime_dir = Path(runtime_dir) if runtime_dir is not None else dir
    l = permuted(l, lib.permutation)   # the library reads the caller's legs
    codegen.compile_metal(dir, l, straight_rows=not options.vm, leaf_rows=tools.hierarchical)
    (tables, program) = umami_program_h(lib, l, provider, exported_count, parameters)
    (dir / "umami_tables.h").write_text(tables, encoding="utf-8")
    (dir / "umami_program.h").write_text(program, encoding="utf-8")
    shutil.copyfile(C_DIR / "metal" / "umami_metal.c", dir / "umami_metal.c")
    for f in ("umami_finish.h", "umami.h"):
        shutil.copyfile(C_DIR / f, dir / f)
    if not (runtime_dir / "libpacmetal.dylib").is_file():
        build_metal_runtime(runtime_dir, tools.cc)
    so = dir / "libumami_pac.dylib"
    rpath = "@loader_path/" + os.path.relpath(runtime_dir.resolve(), dir.resolve())
    _run([*_flags(tools.cc or find_cc() or "cc"), *_cflags(tools.cflags, tools.cc), _contract(options), "-fPIC",
          "-fvisibility=hidden", "-fobjc-arc",
          "-dynamiclib", "-o", so, dir / "umami_metal.c", dir / "uirmetal.m", dir / "runner_metal.c", f"-I{runtime_dir}",
          f"-L{runtime_dir}", "-lpacmetal", f"-Wl,-rpath,{rpath}", *METAL_FRAMEWORKS, "-lm"])
    return str(so)


def _simd_kernel(o: BuildOptions) -> dict:
    """compile_simd's arguments for a build: its instruction set's kernel, or symjit's scalar one"""
    return {"isa": o.simd or None, "scalar": not o.simd, "precision": "split" if o.precision == "mixed" else "f64"}


def build_umami_simd(dir, lib: UmamiLibrary, l: Lowered, provider: dict, exported_count: int, parameters, *,
                     options: BuildOptions, tools: Tools = Tools()) -> str:
    """build_umami_library for a SIMD device (simd-avx2, simd-avx512, simd-neon) or cpu-jit: compile_simd's folder
    for its instruction set (the permutation folded into the crossing; the kernel as kernel.o, x86-64, or kernel.S,
    aarch64; cpu-jit: the scalar kernel, compile_simd(..., scalar=True)) and umami_pac.c with PAC_SIMD, linked with
    only the UMAMI functions exported. precision mixed: the split kernels (kernelA, kernelB) and PAC_SIMD_SPLIT"""
    if int(provider["particle_count"]) != l.legs:
        raise UmamiError(f"{lib.process} {lib.colour}: the provider has {provider['particle_count']} particles, "
                         f"the program {l.legs} legs")
    cc, cflags = _flags(tools.cc or find_cc() or "cc"), _cflags(tools.cflags, tools.cc)
    mixed = options.precision == "mixed"
    dir = Path(dir)
    l = permuted(l, lib.permutation)   # the library reads the caller's legs
    try:
        codegen.compile_simd(dir, l, **_simd_kernel(options))
    except codegen.CompileError as e:
        raise UmamiError(f"{lib.process} {lib.colour}: {e}") from e
    (tables, program) = umami_program_h(lib, l, provider, exported_count, parameters)
    (dir / "umami_tables.h").write_text(tables, encoding="utf-8")
    (dir / "umami_program.h").write_text(program, encoding="utf-8")
    for f in ("umami_pac.c", "umami_finish.h", "umami.h"):
        shutil.copyfile(C_DIR / f, dir / f)
    exports = dir / "umami.map"
    exports.write_text("{ global: umami_*; local: *; };\n")
    hide = [f"-Wl,--version-script={exports}"] if sys.platform.startswith("linux") else []
    so = dir / f"libumami_pac.{SO}"
    stems = ("kernelA", "kernelB") if mixed else ("kernel",)
    objects = [dir / f"{n}{ext}" for n in stems for ext in (".o", ".S") if (dir / f"{n}{ext}").is_file()]
    if len(objects) != len(stems):
        raise UmamiError(f"{lib.process} {lib.colour}: compile_simd wrote no kernel objects in {dir}")
    flag = ["-DPAC_SIMD_SPLIT"] if mixed else []
    _run([*cc, *cflags, "-std=c99", _contract(options), "-fPIC", "-fvisibility=hidden", "-DPAC_SIMD",
          *flag, "-shared", *hide, "-o", so, dir / "umami_pac.c", *objects, "-lm", "-pthread"])   # the stack check
    return str(so)


SIMD_NEEDS = {"avx512": "AVX-512 F and DQ", "avx2": "AVX2 and FMA", "neon": "NEON"}


def _vm_sources(dir: Path, l: Lowered, o: BuildOptions, tools: Tools) -> tuple[list, list]:
    """(sources, defines) that make a CPU build's interpreter folder an assembly VM; none for the C interpreter and
    straight-line C. The scalar VM: uir_rows in assembly (uirvm_x64.s, uirvm_a64.S). With simd, also the packed VM, a
    block of events at once through umami_pac.c's PAC_SIMD path (uirvm_*_packed.S; mixed: uirvm_*_mixed.S), with the
    kernels inlined from symjit's listings. On aarch64 a complex product is FCMLA's (PAC_FCMLA), and the f64 packed VM
    has fused rows (PAC_FUSED). tools.reference: the C with the assembly's bits instead"""
    if o.compiler != "asm":
        return [], []
    arm = platform.machine().lower() in ("aarch64", "arm64")
    mixed = o.precision == "mixed"
    fused = ["-DPAC_FUSED"] if arm and o.simd and not mixed and o.fused else []
    if tools.reference and not mixed:
        return [], ["-DPAC_FCMLA", *fused] if arm else []
    sources, defines = [], []

    def assembly(name):
        shutil.copyfile(C_DIR / name, dir / name)
        sources.append(dir / name)

    if not mixed:
        assembly("uirvm_a64.S" if arm else "uirvm_x64.s")
        defines += ["-DUIR_ASM", *(["-DPAC_FCMLA"] if arm else [])]
    if not o.simd:
        return sources, defines
    from .codegen.compile_vm_packed import LANES, MIXED_LANES, add_packed, add_packed_mixed
    if mixed:
        objects, inline = add_packed_mixed(dir, l, o.simd, inline=tools.inline, split_kernels=tools.split_kernels)
        sources += objects
        if not tools.reference:
            assembly("uirvm_a64_mixed.S" if arm else "uirvm_x64_mixed.S")
            inline = [*inline, "-DUIR_ASM"]
        # runner.c's run() (the goldens' scalar entry, unused here) puts its double arena's planes into the float
        # pointer: an error from gcc 14 on
        defines += [*inline, "-DPAC_MIXED", "-DPAC_MIXED_CPU", "-Wno-incompatible-pointer-types"]
    else:
        assembly("uirvm_a64_packed.S" if arm else "uirvm_x64_packed.S")
        objects, inline = add_packed(dir, l, o.simd, inline=tools.inline)   # kernel.h, the kernels, runner.c's packed part
        sources += objects
        defines += [*inline, *fused]
    lanes = (MIXED_LANES if mixed else LANES)[o.simd]
    defines += [f"-DPAC_UIR_PACKED={lanes}", "-DPAC_SIMD", f"-DPAC_SIMD_ISA_{o.simd.upper()}=1",
                f'-DPAC_SIMD_DEVICE="cpu-vm-{o.simd}{"-mixed" if mixed else ""}"',
                f'-DPAC_SIMD_NEEDS="{SIMD_NEEDS[o.simd]}"', "-pthread"]
    return sources, defines


def build_umami_library(dir, lib: UmamiLibrary, l: Lowered, provider: dict, exported_count: int, parameters, *,
                        options: BuildOptions, tools: Tools = Tools(), runtime_dir=None) -> str:
    """The shared library of `lib` in `dir` (codegen.compile's folder plus the UMAMI layer) for the build `options`
    (resolved: _options), made with `tools`; every symbol but the UMAMI functions hidden. Backend cuda: the
    interpreter's runner.c built by nvcc, on the process-wide GPU slot pool of libpacpool.so in `runtime_dir` (built
    there if missing; one CUDA runtime, libcudart.so.N, shared through rpath); the first library of a process decides
    the pool's slots. Metal: build_umami_metal; symjit's kernels: build_umami_simd; the CPU's VMs: _vm_sources."""
    if options.backend == "metal":
        return build_umami_metal(dir, lib, l, provider, exported_count, parameters, options=options, tools=tools,
                                 runtime_dir=runtime_dir)
    if options.compiler == "symjit":
        return build_umami_simd(dir, lib, l, provider, exported_count, parameters, options=options, tools=tools)
    cuda = options.backend == "cuda"
    provider_build = options.madspace == "gpu"
    cflags = _cflags(tools.cflags, tools.cc)
    cc = _flags(tools.cc or find_cc() or "cc")   # a command, possibly with arguments
    nvcc, cuda_arch = tools.nvcc or find_nvcc(), tools.cuda_arch
    if cuda and nvcc is None:
        raise UmamiError("a CUDA device needs nvcc (NVCC, the PATH or /usr/local/cuda/bin)")
    if int(provider["particle_count"]) != l.legs:
        raise UmamiError(f"{lib.process} {lib.colour}: the provider has {provider['particle_count']} particles, "
                         f"the program {l.legs} legs")
    dir = Path(dir)
    runtime_dir = Path(runtime_dir) if runtime_dir is not None else dir
    l = permuted(l, lib.permutation)   # the library reads the caller's legs
    codegen.compile(dir, l, interpreter=options.vm or cuda, straight_rows=cuda and not options.vm,
                    leaf_rows=tools.hierarchical)
    (tables, program) = umami_program_h(lib, l, provider, exported_count, parameters)
    (dir / "umami_tables.h").write_text(tables, encoding="utf-8")
    (dir / "umami_program.h").write_text(program, encoding="utf-8")
    for f in ("umami_pac.c", "umami_finish.h", "umami.h"):
        shutil.copyfile(C_DIR / f, dir / f)
    so = dir / f"libumami_pac.{SO}"
    if cuda:
        if provider_build:
            if not any(f.startswith("libcudart.so") for f in os.listdir(runtime_dir)):
                build_cuda_runtime(runtime_dir, nvcc, cuda_arch, pool=False)
        elif not (runtime_dir / f"libpacpool.{SO}").is_file():
            build_cuda_runtime(runtime_dir, nvcc, cuda_arch)
        rpath = "$ORIGIN/" + os.path.relpath(runtime_dir.resolve(), dir.resolve())
        mixed = ["-DPAC_MIXED"] if options.precision == "mixed" else []
        # the CPU provider runs on the slot pool (libpacpool.so); the CUDA provider on the caller's
        # stream (gpu_memory: the workspace budget of a launch), with the same CUDA runtime copy
        gpu = ["-DUIRGPU_PROVIDER"] if provider_build else ["-DPACPOOL_EXTERNAL", "-DUIRGPU_UMAMI", f"-DUIRGPU_SLOTS={tools.gpu_slots}"]
        _run([nvcc, *_flags(tools.nvflags), f"-arch={cuda_arch}", f"--fmad={'true' if options.fused else 'false'}", *mixed, "-Xcompiler",
              "-fPIC,-fvisibility=hidden", *gpu, f"-DUIRGPU_SLOT_BYTES={int(tools.gpu_memory)}", "-x", "cu", "-c", "-o",
              dir / "runner_gpu.o", dir / "runner.c"])
        _run([*cc, *_no_lto(cflags), "-std=c99", _contract(options), "-fPIC", "-fvisibility=hidden",
              "-DPAC_CUDA_PROVIDER" if provider_build else "-DPAC_CUDA", "-c", "-o", dir / "umami_pac.o", dir / "umami_pac.c"])
        pool = [] if provider_build else [f"-L{runtime_dir}", "-lpacpool"]
        _run([nvcc, "-shared", f"-arch={cuda_arch}", "-cudart", "shared", "-o", so, dir / "umami_pac.o", dir / "runner_gpu.o",
              *pool, "-Xlinker", "-rpath", "-Xlinker", rpath, "-lm"])
    else:
        sources, defines = _vm_sources(dir, l, options, tools)
        _run([*cc, *cflags, "-std=c99", _contract(options), "-fPIC", "-fvisibility=hidden", *defines, "-shared", "-o", so,
              *(dir / f for f in ("umami_pac.c", "runner.c", "pacops.c")), *sources, "-lm"])
    return str(so)


# ---- the single library: every program of the provider in one library (c/umami_single.h) ---------------------

SINGLE_DEVICES = ("cpu", CPU_JIT, *SIMD_DEVICES)   # the former devices a single library is built for
SINGLE_LIBRARY = "libumami.so"                     # its name (on macOS too, as the stock library's)
UMAMI_FUNCTIONS = ("umami_get_meta", "umami_supported_inputs", "umami_required_inputs", "umami_supported_outputs",
                   "umami_initialize", "umami_set_parameter", "umami_get_parameter", "umami_matrix_element", "umami_free")
KERNEL_SYMBOLS = ("pac_kernel", "pac_kernel_a", "pac_kernel_b")
# runner.c's global definitions (codegen.compile writes them at the start of a line; static ones start "static")
_RUNNER_GLOBAL = re.compile(r"^(?:const\s+)?(?:double|float|int|void)\s+(\w+)\s*[\[(]", re.M)


def program_prefix(k: int) -> str:
    """program k's names in a single library: pac_p<k>_<name>"""
    return f"pac_p{k:04d}"


def single_names_h(prefix: str, runner_c: Optional[str] = None) -> str:
    """single_names.h of a program (umami_program_single.c): its table's name and the renames of its global
    names, umami_pac.c's UMAMI functions, the kernels' symbols and (`runner_c`, the CPU) runner.c's"""
    names = list(UMAMI_FUNCTIONS) + list(KERNEL_SYMBOLS)
    if runner_c is not None:
        names += [n for n in _RUNNER_GLOBAL.findall(runner_c) if n not in names]
    lines = [f"/* the program's names ({prefix}_): written by PacRunner's umami_libraries, included by "
             "umami_program_single.c */", f"#define PAC_PROGRAM_TABLE {prefix}_program"]
    lines += [f"#define {n} {prefix}_{n}" for n in names]
    return "\n".join(lines) + "\n"


def defined_globals(obj) -> list[str]:
    """the global symbols an object file defines (nm; without macOS's leading underscore)"""
    r = subprocess.run(["nm", "-g", os.fspath(obj)], capture_output=True, text=True)
    if r.returncode != 0:
        raise UmamiError(f"nm -g {obj} failed ({r.returncode}): {r.stderr}")
    names = []
    for line in r.stdout.splitlines():
        f = line.split()
        if len(f) >= 2 and f[-2] not in ("U", "u", "w", "v"):
            name = f[-1]
            names.append(name[1:] if sys.platform == "darwin" and name.startswith("_") else name)
    return names


def build_single_program(dir, k: int, lib: UmamiLibrary, l: Lowered, provider: dict, exported_count: int, parameters, *,
                         options: BuildOptions, tools: Tools = Tools()) -> list:
    """program k of a single library in `dir`: the per-program library's folder (codegen.compile on the CPU;
    compile_simd on a SIMD device or cpu-jit, the kernels' symbols prefixed) and umami_program_single.c compiled
    with the program's names (single_names.h) and the per-program library's flags; returns its objects (the
    program's, then its kernels'). Every global symbol they define must carry the program's prefix (checked:
    the programs share one library)."""
    if int(provider["particle_count"]) != l.legs:
        raise UmamiError(f"{lib.process} {lib.colour}: the provider has {provider['particle_count']} particles, "
                         f"the program {l.legs} legs")
    cc, cflags = _flags(tools.cc or find_cc() or "cc"), _cflags(tools.cflags, tools.cc)
    dir = Path(dir)
    prefix = program_prefix(k)
    l = permuted(l, lib.permutation)   # the library reads the caller's legs
    simd, mixed = options.compiler == "symjit", options.precision == "mixed"
    if simd:
        try:
            codegen.compile_simd(dir, l, **_simd_kernel(options), symbol_prefix=prefix + "_")
        except codegen.CompileError as e:
            raise UmamiError(f"{lib.process} {lib.colour}: {e}") from e
    else:
        codegen.compile(dir, l, interpreter=False)
    (tables, program) = umami_program_h(lib, l, provider, exported_count, parameters)
    (dir / "umami_tables.h").write_text(tables, encoding="utf-8")
    (dir / "umami_program.h").write_text(program, encoding="utf-8")
    for f in ("umami_pac.c", "umami_finish.h", "umami.h", "umami_single.h", "umami_program_single.c"):
        shutil.copyfile(C_DIR / f, dir / f)
    (dir / "single_names.h").write_text(single_names_h(prefix, None if simd else (dir / "runner.c").read_text()))
    flags = (["-DPAC_SIMD", "-pthread"] + (["-DPAC_SIMD_SPLIT"] if mixed else [])) if simd else []
    obj = dir / "program.o"
    _run([*cc, *cflags, "-std=c99", _contract(options), "-fPIC", "-fvisibility=hidden", *flags, "-c", "-o", obj,
          dir / "umami_program_single.c"])
    objects = [obj]
    if simd:
        for stem in (("kernelA", "kernelB") if mixed else ("kernel",)):
            if (dir / f"{stem}.S").is_file():   # aarch64: the kernel's bytes in an assembler file
                _run([*cc, "-c", "-o", dir / f"{stem}.o", dir / f"{stem}.S"])
            if not (dir / f"{stem}.o").is_file():
                raise UmamiError(f"{lib.process} {lib.colour}: compile_simd wrote no {stem} object in {dir}")
            objects.append(dir / f"{stem}.o")
    for o in objects:
        stray = [s for s in defined_globals(o) if not s.startswith(prefix + "_")]
        if stray:
            raise UmamiError(f"{lib.process} {lib.colour}: {o} defines {', '.join(stray[:5])} without the program's "
                             f"prefix {prefix}_: the programs would clash in one library")
    return objects


def single_table_h(channels: list, particle_count: int, count: int) -> str:
    """single_table.h (umami_single.c): the programs' tables and each channel's flavour -> program"""
    lines = ["/* the provider's programs and channels: written by PacRunner's umami_libraries, included by "
             "umami_single.c */", "#ifndef SINGLE_TABLE_H", "#define SINGLE_TABLE_H", "",
             f"#define PAC_PROGRAM_COUNT {count}", f"#define PAC_CHANNEL_COUNT {len(channels)}",
             f"#define PAC_PARTICLES {int(particle_count)}", ""]
    lines += [f"extern PacProgram const {program_prefix(k)}_program;" for k in range(count)]
    lines += ["", "static PacProgram const *const pac_programs[PAC_PROGRAM_COUNT] = {"]
    lines += [f"    &{program_prefix(k)}_program," for k in range(count)]
    lines += ["};", ""]
    lines += [f"static int const pac_channel{c}[] = {{{', '.join(str(k) for k in fl)}}};" for c, fl in enumerate(channels)]
    lines += ["", "static struct { size_t flavours; int const *programs; } const pac_channels[PAC_CHANNEL_COUNT] = {"]
    lines += [f"    {{{len(fl)}, pac_channel{c}}}," for c, fl in enumerate(channels)]
    lines += ["};", "", "#endif"]
    return "\n".join(lines) + "\n"


def link_single_library(dir, objects: list, channels: list, provider: dict, count: int, *,
                        options: BuildOptions, tools: Tools = Tools()) -> str:
    """the single library dir/libumami.so: the dispatcher (umami_single.c, single_table.h) and the programs'
    objects (on the CPU with pacops.c, once), only the UMAMI functions exported"""
    cc, cflags = _flags(tools.cc or find_cc() or "cc"), _cflags(tools.cflags, tools.cc)
    dir = Path(dir)
    for f in ("umami_single.c", "umami_single.h", "umami.h"):
        shutil.copyfile(C_DIR / f, dir / f)
    (dir / "single_table.h").write_text(single_table_h(channels, provider["particle_count"], count))
    base = [*cc, *cflags, "-std=c99", _contract(options), "-fPIC", "-fvisibility=hidden"]
    _run([*base, "-c", "-o", dir / "umami_single.o", dir / "umami_single.c"])
    shared = []
    if options.compiler == "cc":   # the programs' runner.c call pacops
        for f in ("pacops.c", "pacops.h"):
            shutil.copyfile(C_DIR / f, dir / f)
        _run([*base, "-c", "-o", dir / "pacops.o", dir / "pacops.c"])
        shared.append(dir / "pacops.o")
    if sys.platform == "darwin":
        (dir / "umami.exports").write_text("".join(f"_{n}\n" for n in UMAMI_FUNCTIONS))
        exports = ["-Wl,-exported_symbols_list", dir / "umami.exports"]
    else:
        (dir / "umami.map").write_text("{ global: " + " ".join(f"{n};" for n in UMAMI_FUNCTIONS) + " local: *; };\n")
        exports = [f"-Wl,--version-script={dir / 'umami.map'}"]
    so = dir / SINGLE_LIBRARY
    _run([*cc, *cflags, _contract(options), "-shared", "-o", so, dir / "umami_single.o", *objects, *shared, *exports,
          "-lm", "-pthread"])   # with LTO the programs' code is made here
    return str(so)


# ---- the provider ---------------------------------------------------------------------------------------------

def export_programs(d: dict) -> dict:
    """the export's programs by (process_key, colour_id), each with its helicity ids"""
    ls = uir.load_recurrence_export(d)
    return {(l.process, l.colour): (l, [str(h["id"]) for h in p["helicity_outputs"]]) for l, p in zip(ls, d["programs"])}


def flavour_library(r: dict, procs, programs: dict, export_path, place: str) -> UmamiLibrary:
    """the library of one flavour of a channel (`r`: its runtime entry in the metadata), checked
    against its program: the helicities are the provider's in order, one exported helicity per output"""
    proc = procs[int(r["process_index"])]
    lib = UmamiLibrary(str(proc["id"]), str(r["color_id"]), tuple(int(x) for x in r["permutation"]), int(r["color_index"]),
                       float(r["factor"]), tuple(int(x) for x in r["helicity_export"]))
    if (lib.process, lib.colour) not in programs:
        raise UmamiError(f"{place}: no program {lib.process} {lib.colour} in {export_path}")
    (l, ids) = programs[(lib.process, lib.colour)]
    if ids != [str(h) for h in proc["helicity_ids"]]:
        raise UmamiError(f"{lib.process} {lib.colour}: the export's helicities are not the provider's, in order")
    if len(lib.helicity_export) != l.output_count():
        raise UmamiError(f"{lib.process} {lib.colour}: {len(lib.helicity_export)} exported helicities for "
                         f"{l.output_count()} outputs")
    return lib


def provider_libraries(meta: dict, programs: dict, export_path) -> tuple[list, list]:
    """the provider's distinct libraries, and per channel each flavour's library (an index into them)"""
    procs = meta["runtime_processes"]
    libraries: list[UmamiLibrary] = []
    index: dict = {}
    channels = []
    for c, channel in enumerate(meta["channels"]):
        fl = []
        for f, flavour in enumerate(channel["processes"]):
            lib = flavour_library(flavour["runtime"], procs, programs, export_path, f"channel {c} flavour {f}")
            if lib not in index:
                index[lib] = len(libraries)
                libraries.append(lib)
            fl.append(index[lib])
        channels.append(fl)
    return (libraries, channels)


def library_entry(k: int, lib: UmamiLibrary, path: str) -> dict:
    """a library's entry of umami_pac.json (its path relative to the table)"""
    return {"index": k, "path": path, "process": lib.process, "colour": lib.colour, "permutation": list(lib.permutation),
            "colour_index": lib.colour_index, "factor": lib.factor}


def read_metadata(metadata_path, d: dict) -> dict:
    """the artifact's UMAMI metadata, checked against the export"""
    with open(metadata_path) as f:
        meta = json.load(f)
    if meta.get("kind") != "pyamplicol-umami-metadata":
        raise UmamiError(f"{metadata_path}: not a pyAmpliCol UMAMI metadata file")
    provider = meta["provider"]
    if provider["artifact_id"] != d["artifact_id"]:
        raise UmamiError(f"the export is of artifact {d['artifact_id']}, the metadata of {provider['artifact_id']}")
    if provider["color_accuracy"] != "lc":
        raise UmamiError(f"the provider is {provider['color_accuracy']}, not lc")
    return meta


def export_parameters(d: dict) -> list:
    return [(str(p["name"]), complex(float(p["value"]["re"]), float(p["value"]["im"]))) for p in d["parameters"]]


def umami_libraries(export, metadata, dir, *, optimize_programs: bool = True, interpreter: bool = False,
                    cc: Optional[str] = None, cflags: Optional[Flags] = None, device: str = "cpu", cuda_arch: str = "native",
                    nvcc: Optional[str] = None, gpu_slots: int = 0, gpu_memory: int = GPU_MEMORY_DEFAULT,
                    precision: str = "f64", fmad: Optional[bool] = None, nvflags: Flags = ("-O3",), quiet: bool = False,
                    jobs: Optional[int] = None, single: bool = False, fastmath: bool = False, hierarchical: int = 0) -> str:
    """build_libraries with the former arguments: `device` and `precision` (README's devices), `interpreter` (the C
    interpreter instead of straight-line C), `fastmath` (the C with -ffp-contract=fast), `fmad` (nvcc's contraction;
    default: with precision mixed only) name the build (_options.from_device), the others are Tools' fields."""
    try:
        options = _options.from_device(device, precision, interpreter=interpreter, fastmath=fastmath, fmad=fmad, single=single)
    except _env.PacRunnerError as e:
        raise UmamiError(str(e)) from e
    if fmad and not (options.backend == "cuda" and options.precision == "mixed"):
        raise UmamiError("fmad = True is not the CPU's bits: a CUDA device with precision = mixed only")
    return build_libraries(export, metadata, dir, options, optimize=optimize_programs, quiet=quiet,
                           tools=Tools(cc=cc, cflags=cflags, nvcc=nvcc, nvflags=nvflags, cuda_arch=cuda_arch, jobs=jobs,
                                       gpu_slots=gpu_slots, gpu_memory=gpu_memory, hierarchical=hierarchical))


def build_libraries(export, metadata, dir, options: BuildOptions, *, tools: Tools = Tools(), optimize: bool = True,
                    quiet: bool = False) -> str:
    """One UMAMI library per (process, colour flow, permutation) of the artifact's UMAMI provider
    (`metadata`: the artifact's API/umami/metadata.json), its program from the recurrence export
    `export` of the same artifact, as the build `options` (resolved: _options.resolve_options) made with `tools`;
    written into `dir`, with `dir/umami_pac.json` (the build, the libraries and each channel's flavours, for
    MadSpace). Returns the path of umami_pac.json. `optimize`: the programs after uir.optimize (the same values) or
    as imported. The libraries are built in parallel.

    Where MadSpace is on the CPU, a GPU build's libraries are CPU providers on a process-wide pool of slots in `dir`:
    libpacpool.so with a copy of the CUDA runtime (a call that needs more memory than a slot runs as several launches),
    or libpacmetal.dylib (PAC_METAL_SLOTS, PAC_METAL_CHUNK, PAC_METAL_SLOT_BYTES). With madspace "gpu" each library is
    a CUDA provider: device pointers, the caller's stream, nothing synchronized.

    options.single: one library for the whole provider instead, dir/libumami.so (c/umami_single.h): every program
    compiled with its own names (programs/<k>/program.o) and linked with a dispatcher that takes every
    channel and flavour, as pyAmpliCol's stock library does, so it can stand in its place (replace_lib).
    The same code and the same bits as the per-program libraries. umami_pac.json then lists that one library (every flavour on it,
    "single": true) and the programs ("programs"; per channel "flavor_programs")."""
    if options.backend == "metal":
        _require_macos()
    kernels.require_symjit()   # symjit >= 2.30 (the kernels' MIR), before any work
    tools = dataclasses.replace(tools, cflags=tuple(_cflags(tools.cflags, tools.cc)))   # the default ones found once
    (device, precision) = _options.former_names(options)
    export_path = os.path.abspath(export) if isinstance(export, (str, os.PathLike)) else None   # or an export already read
    d = uir.read_export(export)
    meta = read_metadata(metadata, d)
    provider = meta["provider"]
    exported_count = len(meta["helicities"])
    parameters = export_parameters(d)
    programs = export_programs(d)
    (libraries, channels) = provider_libraries(meta, programs, export_path or "the export")

    dir = Path(dir).resolve()
    dir.mkdir(parents=True, exist_ok=True)
    if options.backend == "cuda":
        nvcc = tools.nvcc or find_nvcc()
        if nvcc is None:
            raise UmamiError("a CUDA device needs nvcc (NVCC, the PATH or /usr/local/cuda/bin)")
        build_cuda_runtime(dir, nvcc, tools.cuda_arch, pool=options.madspace == "cpu")
    if options.backend == "metal":
        build_metal_runtime(dir, tools.cc)

    def build(k: int) -> str:
        lib = libraries[k]
        sub = dir / "programs" / f"{k:04d}"
        sub.mkdir(parents=True, exist_ok=True)
        l = programs[(lib.process, lib.colour)][0]
        l = uir.optimize(l) if optimize else l
        if options.single:
            objects = build_single_program(sub, k, lib, l, provider, exported_count, parameters, options=options, tools=tools)
            if not quiet:
                print(f"program {k} of {len(libraries)}: {lib.process} {lib.colour} {list(lib.permutation)}", flush=True)
            return objects
        so = build_umami_library(sub, lib, l, provider, exported_count, parameters, options=options, tools=tools,
                                 runtime_dir=dir)
        if not quiet:
            print(f"library {k} of {len(libraries)}: {lib.process} {lib.colour} {list(lib.permutation)}", flush=True)
        return so

    # the first failure is raised at once: the builds not started yet are cancelled
    with ThreadPoolExecutor(tools.jobs or os.cpu_count() or 1) as pool:
        futures = [pool.submit(build, k) for k in range(len(libraries))]
        try:
            sos = [f.result() for f in futures]
        except BaseException:
            pool.shutdown(wait=True, cancel_futures=True)
            raise
    table = {
        "kind": "pacrunner-umami-libraries", "schema_version": 1, "device": device, "precision": precision,
        "options": options.as_dict(),
        "gpu_slots": tools.gpu_slots if device in POOL_DEVICES else None,
        "gpu_memory": tools.gpu_memory if device in GPU_DEVICES else None,
        "artifact_id": d["artifact_id"], "export": export_path, "metadata": os.path.abspath(metadata),
        "particle_count": provider["particle_count"],
    }
    if _contract(options) == "-ffp-contract=fast":
        table["fastmath"] = True   # not the bits of the other builds
    if options.single:
        so = link_single_library(dir, [o for objects in sos for o in objects], channels, provider, len(libraries), options=options,
                                 tools=tools)
        table.update({
            "single": True,
            "libraries": [{"index": 0, "path": os.path.relpath(so, dir)}],
            "programs": [library_entry(k, lib, f"programs/{k:04d}") for k, lib in enumerate(libraries)],
            "channels": [{"flavor_libraries": [0] * len(fl), "libraries": [0], "flavor_programs": fl} for fl in channels],
        })
    else:
        table.update({
            "libraries": [library_entry(k, lib, os.path.relpath(so, dir)) for k, (lib, so) in enumerate(zip(libraries, sos))],
            "channels": [{"flavor_libraries": fl, "libraries": sorted(set(fl))} for fl in channels],
        })
    path = dir / "umami_pac.json"
    path.write_text(json.dumps(table, indent=2))
    return str(path)


def main(argv=None) -> int:
    """python -m pacrunner.umami EXPORT METADATA DIR [options]: umami_libraries from the command line (a
    python with pacrunner and symjit >= 2.30, for scripts that run in another one, such as MadGraph7's);
    prints umami_pac.json's path (an error: its message, exit status 1). --help lists the options"""
    import argparse
    ap = argparse.ArgumentParser(prog="python -m pacrunner.umami", description="PacRunner's UMAMI libraries of a provider")
    ap.add_argument("export")
    ap.add_argument("metadata")
    ap.add_argument("dir")
    ap.add_argument("--device", default="cpu",
                    help=f"one of {', '.join(DEVICES + tuple(DEVICE_ALIASES) + ('gpu',))}, or a SIMD device with -split")
    ap.add_argument("--precision", default="f64", choices=PRECISIONS)
    ap.add_argument("--target", action="store_true",
                    help="print the build's name for --device and --precision (a folder name: simd-avx512-split, "
                         "cuda-mixed, ...) and exit; EXPORT, METADATA and DIR are then not needed")
    ap.add_argument("--interpreter", action="store_true", help="the UIR interpreter's data instead of straight-line C")
    ap.add_argument("--single", action="store_true",
                    help="one library for the provider (libumami.so, every channel and flavour: the stock library's "
                         "interface); devices cpu, cpu-jit and the SIMD devices")
    ap.add_argument("--imported", action="store_true", help="the programs as imported (not optimized)")
    ap.add_argument("--quiet", action="store_true")
    ap.add_argument("--jobs", type=int, help="libraries built at a time (default: the CPUs)")
    ap.add_argument("--cc", help="the C compiler, possibly with arguments (default: CC, else cc)")
    ap.add_argument("--cflags", default=None,
                    help="the C compiler's flags (default: -O3, on an x86-64-v3 machine -O3 -march=x86-64-v3 -flto=auto)")
    ap.add_argument("--fastmath", action="store_true",
                    help="the C with -ffp-contract=fast (fused multiply-adds): faster, not the same bits")
    ap.add_argument("--nvcc", help="nvcc (default: NVCC, the PATH, else /usr/local/cuda/bin/nvcc)")
    ap.add_argument("--cuda-arch", default="native", help="nvcc's -arch (default: native, this machine's GPU)")
    ap.add_argument("--nvflags", default="-O3", help="nvcc's flags (default: -O3)")
    ap.add_argument("--gpu-slots", type=int, default=0, help="device cuda: the pool's slots (default 0: one per CPU)")
    ap.add_argument("--gpu-memory", type=int, default=GPU_MEMORY_DEFAULT, help="the device bytes of a slot (or a launch)")
    ap.add_argument("--hierarchical", type=int, default=0, metavar="N",
                    help="a straight-line GPU device's rows in functions of at most N calls (default 0: one function)")
    ap.add_argument("--fmad", action=argparse.BooleanOptionalAction, default=None,
                    help="nvcc's contracted multiply-adds (default: with precision mixed only)")
    if "--target" in (argv if argv is not None else sys.argv[1:]):
        t = argparse.ArgumentParser(prog="python -m pacrunner.umami --target")
        t.add_argument("--target", action="store_true")
        t.add_argument("--device", default="cpu")
        t.add_argument("--precision", default="f64")
        a, _ = t.parse_known_args(argv)
        try:
            print(_env.library_name(a.device, a.precision))
        except _env.PacRunnerError as e:
            print(f"python -m pacrunner.umami: {e}", file=sys.stderr)
            return 1
        return 0
    a = ap.parse_args(argv)
    try:
        path = umami_libraries(a.export, a.metadata, a.dir, device=a.device, precision=a.precision, interpreter=a.interpreter,
                               optimize_programs=not a.imported, quiet=a.quiet, jobs=a.jobs, cc=a.cc, cflags=a.cflags,
                               nvcc=a.nvcc, cuda_arch=a.cuda_arch, nvflags=a.nvflags, gpu_slots=a.gpu_slots,
                               gpu_memory=a.gpu_memory, fmad=a.fmad, single=a.single,
                               fastmath=a.fastmath, hierarchical=a.hierarchical)
    except (UmamiError, uir.ExportError, uir.InvalidLowered, uir.EncodeError, codegen.CompileError, kernels.KernelCError,
            kernels.MirError, OSError) as e:
        print(f"python -m pacrunner.umami: {e}", file=sys.stderr)
        return 1
    print(path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
