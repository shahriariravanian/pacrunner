#!/bin/bash
# bench_full.sh [PACRUNNER [TAG]] [-- bench.py options]: the full benchmark: stock, the CPU builds (straight-line C and symjit,
# the VMs), the GPU with MadSpace on the CPU (cuda or metal) and everything on the GPU (cuda-provider), each where this
# machine has it (README.md). Paths: run.sh.
exec "$(dirname "$0")/run.sh" full "$@"
