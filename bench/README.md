# Benchmarks

PacRunner against the stock pyAmpliCol libraries in MadGraph7 `generate_events` runs, on five processes:
`p p > z j j`, `p p > j j j`, `g g > t t~ g g` (full colour), `u u~ > z g g g g` and `g g > g g g g`
(100k events, all threads, 64k batches; fixed scales, NNPDF23, seed 7; leading colour except `g g > t t~ g g`).

```sh
export MG7=/path/to/MadGraph7 RUNPY=/path/to/MadGraph7s/python    # WORK: default ~/pacrunner-bench
bench/make_outputs.sh               # the outputs in WORK/outputs, once (some minutes)
bench/bench_full.sh                 # every variant this machine runs
bench/bench_cpu.sh                  # the same without the GPU variants
bench/run.sh single                 # the single libraries (replace_lib)
```

Both benchmark this repository's HEAD (copied with `git archive` to `WORK/pacrunner-<commit>/`), or a checkout
or copied tree given as the first argument: `bench_full.sh PACRUNNER [TAG] [-- bench.py options]`, e.g.
`bench_cpu.sh . quick -- --names pp_zjj --repeats 1`. The table is `WORK/logs/<suite>-<commit>[-TAG]/summary.txt`,
the machine and revisions in `machine.txt` beside it. All paths and the pythons: `run.sh`; the options:
`python bench/bench.py --help`. Symbolica (pyAmpliCol) needs a writable `XDG_RUNTIME_DIR`.

A variant is a profile of `compile` (`python -m pacrunner.umami --help` lists them), with `-unfused` for
`fused=False`:

| Variant | Build | Suite |
| --- | --- | --- |
| `stock` | the output's stock pyAmpliCol library | all |
| `cpu-straight-unfused` | straight-line C without fused multiply-adds: the reference bits (the table's `C`) | cpu, full |
| `cpu-straight` | the same, fused | cpu, full |
| `cpu-jit` | straight-line code by symjit, one event at a time | cpu, full |
| `simd-<isa>`, `simd-<isa>-mixed` | one symjit SIMD kernel per program, for `avx2`, `avx512` or `neon`; f64, mixed | cpu, full |
| `cpu-cc`, `cpu-asm` | the VM (the UIR interpreter) one event at a time, in C and in assembly | cpu, full |
| `vm-<isa>`, `vm-<isa>-mixed` | the packed assembly VM; the machine's best `<isa>` is the profile `cpu`, the default | cpu, full |
| `cuda-f64`, `cuda` / `metal` | the VM on the GPU, f64 / mixed (Metal: mixed); MadSpace on the CPU | full |
| `cuda-straight-f64`, `cuda-straight` / `metal-straight` | the same with the program's rows as straight-line code | full |
| `cuda-provider-f64`, `cuda-provider` | everything on the GPU (MadSpace's GPU runtime), f64 / mixed | full |
| `single-<v>` | `v` a straight-line CPU variant: the single library in the stock one's place (`replace_lib`) | single |

A variant runs where the machine has it (`bench.py --list` shows which); `--variants` runs any others. `cuda-provider`
runs on `NAME_gpu`, a copy of the output with `run.device = ["cuda"]` that `bench.py` makes, for the leading-colour
processes only, and needs MadSpace's CUDA build (`MG7/madspace/install-cuda`) and CuPy.

The passes: A, the wall clock, 3 uninstrumented runs of each variant (`REPEATS`); B, the time inside the
matrix element, one run each with `PAC_UMAMI_TIMER` (`test/umami_timer.c`; summed over MadSpace's threads,
so a GPU variant's includes threads waiting for the shared GPU); C, for `cuda-provider`, whose calls return
once queued on MadSpace's stream: its libraries on synchronized 64k-event batches
(`test/bench_libraries.py`, best of 5), marked `*` in the table. The table also gives each variant's
cross section against stock's and whether its events are stock's or the reference C's bit for bit (the x86-64 VMs'
and, with `-unfused`, the symjit builds' in f64 are).
