# uirvm testbench

A standalone test and microbenchmark of the UIR interpreter (`pacrunner/c/uirvm.c`). It needs only
a C compiler: no Python, no generated program.

```bash
make                      # builds uirvm_test against ../../pacrunner/c
./uirvm_test              # 26 tests × 2000 random cases
./uirvm_test --bench      # ns per row, by row kind
make clean && make UIRVM_DIR=/path/to/optimised/c    # another uirvm.c (and its pacops.c)
make clean && make ASM=1   # uir_rows in x86-64 assembly (UIR_ASM, uirvm_x64.s; experimental, branch asm)
```

On aarch64 (Linux or macOS; experimental, branch `a64`, `plans/uirvm-asm/AARCH64.md`), `ASM=1` builds
`uirvm_a64.S`, whose complex products are FCMLA's: its reference is the C VM built the same way (`FCMLA=1`,
`PAC_FCMLA`), not the plain build. `fcmla_probe` checks that `PAC_FCMLA`'s product is the machine's, bit for bit
(FCMLA where the CPU has FCMA, the fallback without it):

```bash
make fcmla_probe && ./fcmla_probe
make clean && make FCMLA=1 && ./uirvm_test --save c-fcmla.txt
make clean && make ASM=1 && ./uirvm_test --compare c-fcmla.txt
make clean && make ARCH=aarch64 CC=aarch64-linux-gnu-gcc ASM=1   # a cross build (qemu-aarch64 -cpu max to run)
```

The packed VM (experimental, branch `asm`; `pacrunner/c/uirvm_x64_packed.S`) runs a block of 4 (AVX2) or
8 (AVX-512) points at once. `--lanes` runs every case on such a block (`ld` = the lanes) through
`uir_run_lanes`, each lane checked against the reference on that lane. The hashes differ from those of the
plain runs (other arenas), so the reference hashes come from the same lanes' path in C:

```bash
make clean && make PACKED=4 && ./uirvm_test --lanes --save c-lanes4.txt     # the C rows, lane by lane
make clean && make ASM=avx2 && ./uirvm_test --lanes --compare c-lanes4.txt  # the packed VM, 4 lanes
make clean && make PACKED=8 && ./uirvm_test --lanes --save c-lanes8.txt
make clean && make ASM=avx512 && ./uirvm_test --lanes --compare c-lanes8.txt
./uirvm_test --bench --lanes   # ns per row and point
```

## What a case is

A small program over random tables, with a random arena and random momenta:

- one row + `END` for each row kind (vertex ×6, propagator ×3, closure, scale, clear, source plain
  and embedded, clear-amplitude, copy, scatter, reduce, kernel, kernel-direct);
- vertex runs of 2–4 rows into one current (`FIRST`/`LAST`, `SET` or add on the first);
- a failing kernel among other rows (`uir_run` returns its status and stops);
- random mixes of 2–10 and 2–62 rows;
- the forms alone, through `uir_run` and through `uir_run_layout` with MadSpace's momentum layout.

The arena is strided about a third of the time (`ld` 1–5, the program run at a random point). The
VM's result is compared **bit for bit** with a reference that executes the same rows from their
fields (not from the encoded words), calling pacops' functions on the gathered operands. The
comparison covers the whole arena (every plane and amplitude, and every point of a strided arena),
so a row that writes outside its target fails too. Any two NaNs compare (and hash) as equal: a
NaN's sign and payload depend on the order in which the compiler takes an operation's operands.
Compile flags must keep `-ffp-contract=off`
(`PACFLAGS` in the Makefile).

The data is random but chosen to reach the special paths:
- factors 0, ±1, ±i, real and imaginary (copy's zero factor, scatter's shortcuts);
- ±0 and 1 in the arena;
- outgoing and crossed legs, massless and massive, some along z;
- mass 0 and mass > 0 sources, including longitudinal vectors;
- crossing on or off, and group factors other than 1.

## The output

```
test                       cases    fail  changed nonfinite  hash
vertex_weyl_vector_a        2000       0     1922         0  ...
...
```

- `fail`: cases that differ from the reference. The first three are printed with their rows, and
  `-v` prints all of them.
- `changed`: cases whose rows changed the arena or wrote a nonzero output. This catches a test
  that exercises nothing.
- `nonfinite`: cases that left an inf or NaN in the planes. These are mostly propagators on
  near-on-shell forms; they still compare by bits (NaNs as one value).
- `hash`: a hash of the VM's results. `--save FILE` records the hashes and `--compare FILE` checks
  them. The reference shares pacops with the VM, so if you change pacops' arithmetic, compare the
  hashes to see whether the values changed. A test missing from the file is reported as `(not in
  file)`, not as a change. Hashes saved before the tests were seeded by name (UIR 0.9's testbench
  and older) don't match: save them again from the unchanged VM.

`--seed S` changes the cases, `--cases N` sets how many, and `--only NAME` runs the tests whose
name contains NAME. Each test has its own random stream, seeded from `--seed` and the test's name,
so `--only` reproduces the same cases as the full run, and adding a test changes no other test's
cases. Adding a row kind does change the tests that draw from all kinds (`vertex_run`, the mixes).

## Kernel rows

The generated programs' `uir_stub` is constant code per stub. Here `vm_unit.c` defines a
data-driven stub instead (`tb.h`): its input codes (all seven kinds, real and imaginary parts),
output components and status are tables. Its "kernel" is a fixed function of the inputs, so the
reference can compute the same output pairs.

## The benchmark

`--bench [ROWS]` (4096 by default) builds, for each row kind, a program of ROWS random rows of that
kind, plus a mixed program, with `ld = 1`. It times `uir_rows` alone: the forms are computed once,
and the arena is restored before each run, with the restore subtracted. The operands are random
edges, so the numbers include the cache and branch behaviour of a scattered program.

## Checking the checker

Mutants of `uirvm.c` built with `UIRVM_DIR` were all detected (2026-12-10):
- a wrong closure count;
- `SET` ignored on a vertex run;
- a wrong imaginary-plane stride (only visible with `ld > 1`);
- scatter's mode swapped;
- the reduce scale's "none" value;
- `KERNEL_DIRECT` multiplying by the factor;
- an embedding's zero entry;
- the crossing sign dropped;
- a kernel's status ignored;
- copy with a wrong component count;
- the group factor skipped;
- a source's mass from the wrong part of the scale;
- the three-vector vertex reading the wrong form;
- the propagator reading the wrong form.
