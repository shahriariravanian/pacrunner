#!/bin/bash
# bench_cpu.sh [PACRUNNER [TAG]] [-- bench.py options]: the CPU-only benchmark: bench_full.sh without the GPU variants
# (stock, the straight-line C and symjit builds, the VMs: README.md). Paths: run.sh.
exec "$(dirname "$0")/run.sh" cpu "$@"
