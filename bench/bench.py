"""bench.py: PacRunner's benchmark on this machine: every variant of the suite that this machine runs, on the
benchmark processes (MadGraph7 outputs, 100k events, all threads, 64k batches: make_outputs.sh). Usually
run through bench_full.sh or bench_cpu.sh (run.sh), which set the paths and write the summary.

  python bench.py --suite full|cpu|single --bench DIR --logs DIR --pacrunner DIR --runpy PYTHON --python PYTHON
                  [--names a,b] [--variants v,w] [--repeats 3] [--skip-prepare] [--list]

A variant is a profile of pacrunner (pacrunner/_options.py: PROFILES), with -unfused for fused=False (the reference
bits); it runs where the machine has it. The suites ("cpu": "full" without the GPUs; any other variant: --variants):

  stock                 the output's stock pyAmpliCol library (bin/generate_events)
  cpu-straight-unfused  PacRunner's straight-line C, the reference bits; cpu-straight: the same with fused multiply-adds
  cpu-jit               straight-line code by symjit, one event at a time (the reference bits)
  simd-<isa>, simd-<isa>-mixed   one symjit SIMD kernel per program (avx2, avx512, neon); mixed: an f64 and an f32 kernel
  cpu-cc, cpu-asm       the VM (the UIR interpreter), one event at a time: in C, and in assembly
  vm-<isa>, vm-<isa>-mixed       the packed assembly VM; the best <isa> of the machine is the profile "cpu", the default
  cuda-f64, cuda        CUDA libraries (the VM), f64 and mixed, MadSpace on the CPU (the GPU shared by its threads)
  cuda-straight-f64, cuda-straight     the same with the program's rows as straight-line code
  cuda-provider-f64, cuda-provider     everything on the GPU (MadSpace's GPU runtime): on NAME_gpu, a copy of the output
                        with run.device = ["cuda"], made here when missing; leading colour only (no full-colour process)
  metal, metal-straight Metal libraries (macOS: mixed f32/df64), MadSpace on the CPU
  single-<v>            (suite "single") v a straight-line CPU variant: PacRunner's single library in place of the
                        stock one (python -m pacrunner --replace-lib), run as the output's own generate_events, on
                        NAME_single-<v>, a copy of the output made here when missing

Passes: A (wall) REPEATS runs of every variant, uninstrumented; B (timer) one run each with PAC_UMAMI_TIMER
(the time inside umami_matrix_element; not cuda-provider, whose calls return once queued on MadSpace's stream);
C (cuda-provider only) its libraries on 64k-event batches on a CUDA context, synchronized after each call
(test/bench_libraries.py, best of 5; MadSpace's CUDA build and CuPy). Logs in LOGS/<name>/: wall-<v>-<r>.wall,
.dir (the run's Events folder), .log; timer-<v>.timer; points-<v>.log; summary.py reads them.

--runpy runs MadGraph7 (the outputs' python); --python builds PacRunner's libraries; pacrunner (the
--pacrunner tree) and symjit must be importable by both, through PYTHONPATH."""
import argparse
import glob
import os
import platform
import re
import shutil
import subprocess
import sys
import time

CPU = ["stock", "cpu-straight-unfused", "cpu-straight", "cpu-jit", "simd-avx2", "simd-avx2-mixed", "simd-avx512",
       "simd-avx512-mixed", "simd-neon", "simd-neon-mixed", "cpu-cc", "cpu-asm", "vm-avx2", "vm-avx2-mixed", "vm-avx512",
       "vm-avx512-mixed", "vm-neon", "vm-neon-mixed"]
GPU = ["cuda-f64", "cuda", "cuda-straight-f64", "cuda-straight", "metal", "metal-straight", "cuda-provider-f64",
       "cuda-provider"]
SUITES = {"cpu": CPU, "full": CPU + GPU,
          "single": ["stock", *(f"single-{v}" for v in CPU[1:10] if v != "cpu-straight")]}

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--suite", choices=SUITES, default="full")
ap.add_argument("--bench", required=True, help="the folder of the outputs (NAME, NAME_gpu)")
ap.add_argument("--logs", required=True)
ap.add_argument("--runpy", required=True)
ap.add_argument("--python", required=True)
ap.add_argument("--pacrunner", required=True)
ap.add_argument("--names", default="pp_zjj,pp_jjj,gg_ttgg,uu_zgggg,gg_4g")
ap.add_argument("--variants", default="", help="these variants instead of the suite's")
ap.add_argument("--repeats", type=int, default=3)
ap.add_argument("--skip-prepare", action="store_true")
ap.add_argument("--list", action="store_true", help="print the variants this machine runs, and stop")
a = ap.parse_args()

sys.path.insert(0, a.pacrunner)
from pacrunner import _options   # noqa: E402

MG7 = os.environ.get("PACRUNNER_MADGRAPH7", "")
MADSPACE_CUDA = os.path.join(MG7, "madspace", "install-cuda")


def resolve(v):
    """the build of a variant; None: the stock library. PacRunnerError: not a build of this machine"""
    if v == "stock":
        return None
    single = v.startswith("single-")
    profile = v.removeprefix("single-").removesuffix("-unfused")
    if profile not in _options.PROFILES:
        sys.exit(f"variant {v!r}: stock, or [single-]<profile>[-unfused], a profile one of {', '.join(_options.PROFILES)}")
    return _options.resolve(profile, fused=not v.endswith("-unfused"), **({"single": True} if single else {}))


def have(o):
    """whether a GPU build's compiler and MadSpace are here"""
    if o is None or o.backend != "cuda":
        return True
    return (shutil.which("nvcc") is not None and shutil.which("nvidia-smi") is not None
            and (o.madspace == "cpu" or os.path.isdir(MADSPACE_CUDA)))


build, skipped = {}, []   # variant: its build (None: stock)
for v in a.variants.split(",") if a.variants else SUITES[a.suite]:
    try:
        o = resolve(v)
        if not have(o):
            raise _options.PacRunnerError("no CUDA")
        build[v] = o
    except _options.PacRunnerError:
        skipped.append(v)
variants = list(build)


def show(path):
    """a path as printed into bench.out (which may be shared): relative to $BENCH or $LOGS, else ~-relative"""
    for root, name in ((a.logs, "$LOGS"), (a.bench, "$BENCH")):
        r = os.path.abspath(root)
        if path == r or path.startswith(r + os.sep):
            return name + path[len(r):]
    home = os.path.expanduser("~")
    return "~" + path[len(home):] if path.startswith(home + os.sep) else path


print(f"{time.strftime('%Y-%m-%d %H:%M')} | {platform.machine()} | suite {a.suite} | "
      f"variants {', '.join(variants)}" + (f" | not on this machine: {', '.join(skipped)}" if skipped else ""), flush=True)
if a.list:
    sys.exit()

DRV = [a.runpy, os.path.join(a.pacrunner, "test", "mg7_run.py")]
env0 = {k: v for k, v in os.environ.items() if k != "PAC_UMAMI_TIMER"}


def run(cmd, cwd, log, env):
    t = time.time()
    with open(log, "w") as f:
        r = subprocess.run(cmd, cwd=cwd, stdin=subprocess.DEVNULL, stdout=f, stderr=subprocess.STDOUT, env=env)
    return time.time() - t, r.returncode


def latest_run(out):
    runs = glob.glob(os.path.join(out, "Events", "run_*"))
    return max(runs, key=lambda p: int(p.rsplit("_", 1)[1])) if runs else ""


def single(v):
    return build[v] is not None and build[v].single


def on_gpu(v):
    return build[v] is not None and build[v].madspace == "gpu"


def output(name, v):
    if single(v):
        return os.path.join(a.bench, f"{name}_{v}")
    return os.path.join(a.bench, name + ("_gpu" if on_gpu(v) else ""))


def lc(out):
    return re.search(r'^color_accuracy = "lc"', open(os.path.join(out, "Cards", "run_card.toml")).read(), re.M)


def gpu_copy(name):
    """NAME_gpu: NAME without its runs and PacRunner builds, run.device = ["cuda"]"""
    src, dst = os.path.join(a.bench, name), os.path.join(a.bench, name + "_gpu")
    if os.path.isdir(dst):
        return dst
    shutil.copytree(src, dst, symlinks=True, ignore=lambda d, names: [
        n for n in names if (d == src and n == "Events") or (os.path.basename(d) == "lib" and n.startswith("pacrunner"))])
    card = os.path.join(dst, "Cards", "run_card.toml")
    text = re.sub(r"^device = .*$", 'device = ["cuda"]', open(card).read(), flags=re.M)
    open(card, "w").write(text)
    print(f"  made {show(dst)}", flush=True)
    return dst


def single_copy(name, v):
    """NAME_single-<v>: NAME without its runs and PacRunner builds (replace_lib changes its artifacts)"""
    src, dst = os.path.join(a.bench, name), output(name, v)
    if not os.path.isdir(dst):
        shutil.copytree(src, dst, symlinks=True, ignore=lambda d, names: [
            n for n in names if (d == src and n == "Events") or (os.path.basename(d) == "lib" and n.startswith("pacrunner"))])
        print(f"  made {show(dst)}", flush=True)
    return dst


def prepare_single(name, v, L):
    """replace_lib on the copy, then its [amplicol] subprocesses' own build (what generate_events would run first:
    the copy into lib/), so that no timed run builds"""
    out = single_copy(name, v)
    log = os.path.join(L, f"prepare-{v}.log")
    t, rc = run([a.python, "-m", "pacrunner", "--replace-lib", out, *_options.arguments(build[v])],
                out, log, env0)
    for sub in sorted(glob.glob(os.path.join(out, "SubProcesses", "A*", "makefile"))):
        if rc == 0:
            dt, rc = run(["make", "-s", "-C", os.path.dirname(sub)], out, log + ".make", env0)
            t += dt
    print(f"  prepare {v}: {t:.1f} s" + ("" if rc == 0 else f" FAILED ({rc}; {show(log)})"), flush=True)
    return rc


def one(name, v, key, timer, L):
    out = output(name, v)
    env = dict(env0)
    if timer:
        env["PAC_UMAMI_TIMER"] = os.path.join(L, f"{key}.timer")
        if os.path.exists(env["PAC_UMAMI_TIMER"]):
            os.remove(env["PAC_UMAMI_TIMER"])
    if v == "stock" or single(v):   # the output's own libraries (a single variant's: PacRunner's, in their place)
        cmd = DRV + ["run", ".", "--stock", "-f"] if timer else [a.runpy, "bin/generate_events", "-f"]
    else:
        cmd = DRV + ["run", ".", *_options.arguments(build[v]), "-f"]
    wall, rc = run(cmd, out, os.path.join(L, f"{key}.log"), env)
    if rc != 0:
        print(f"  {key}: FAILED ({rc}; {show(os.path.join(L, key + '.log'))})", flush=True)
        return
    open(os.path.join(L, f"{key}.wall"), "w").write(f"{wall:.2f}\n")
    open(os.path.join(L, f"{key}.dir"), "w").write(latest_run(out) + "\n")
    print(f"  {key}: {wall:.2f} s", flush=True)


def points(name, v, L):
    """pass C: the cuda-provider libraries on synchronized 64k-event batches (test/bench_libraries.py)"""
    for f in sorted(glob.glob(os.path.join(output(name, v), "lib", f"pacrunner-{build[v].name}", "*", "umami_pac.json"))):
        env = dict(env0, PYTHONPATH=os.pathsep.join(p for p in (MADSPACE_CUDA, env0.get("PYTHONPATH")) if p))
        t, rc = run([a.runpy, os.path.join(a.pacrunner, "test", "bench_libraries.py"), os.path.dirname(f),
                     "--events", "64000", "--repeats", "5", "--no-stock"], output(name, v),
                    os.path.join(L, f"points-{v}.log"), env)
        last = open(os.path.join(L, f"points-{v}.log")).read().strip().splitlines()[-1:] or [""]
        print(f"  points-{v}: " + (last[0] if rc == 0 else f"FAILED ({rc}; {show(os.path.join(L, f'points-{v}.log'))})"), flush=True)


for name in a.names.split(","):
    L = os.path.join(a.logs, name)
    os.makedirs(L, exist_ok=True)
    if not os.path.isdir(os.path.join(a.bench, name)):
        print(f"== {name}: no output in $BENCH", flush=True)
        continue
    here = [v for v in variants if not on_gpu(v) or lc(os.path.join(a.bench, name))]
    print(f"== {name}" + ("" if here == variants else f" (full colour: no {', '.join(v for v in variants if v not in here)})"),
          flush=True)
    if any(on_gpu(v) for v in here):
        gpu_copy(name)
    if not a.skip_prepare:
        failed = []
        for v in here:
            if v == "stock":
                continue
            if single(v):
                rc = prepare_single(name, v, L)
            else:
                t, rc = run(DRV + ["prepare", output(name, v), *_options.arguments(build[v]), "--python", a.python], output(name, v), os.path.join(L, f"prepare-{v}.log"), env0)
                print(f"  prepare {v}: {t:.1f} s" + ("" if rc == 0 else f" FAILED ({rc})"), flush=True)
            if rc != 0:
                failed.append(v)
        if failed:   # not timed: a single variant would time the stock libraries in its place
            print(f"  not timed (prepare failed): {', '.join(failed)}", flush=True)
            here = [v for v in here if v not in failed]
    for r in range(1, a.repeats + 1):
        for v in here:
            one(name, v, f"wall-{v}-{r}", False, L)
    for v in here:
        if on_gpu(v):
            points(name, v, L)
        else:
            one(name, v, f"timer-{v}", True, L)
print("ALL DONE", flush=True)
