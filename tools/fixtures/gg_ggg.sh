#!/bin/sh
# test/data/export/gg_ggg.json: `g g > g g g` of pyAmpliCol's built-in SM at leading colour, three of its colour
# flows, with reference values at gg_ggg_points.json (three RAMBO points at sqrt(s) = 1 TeV, beams along z).
# It holds the complete three-gluon vertex (color-ordered-three-vector-full), which test_three_vector_full.py
# checks. Made with the pyAmpliCol of MadGraph7 main dbcca73194 (0.4.0.1); run with that pyamplicol importable:
#   sh tools/fixtures/gg_ggg.sh
set -e
here=$(cd "$(dirname "$0")" && pwd)
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
python -m pyamplicol generate "g g > g g g" "$work/gg_ggg" --model built-in-sm --color-accuracy lc
python -m pyamplicol export-recurrence "$work/gg_ggg" -o "$here/../../test/data/export/gg_ggg.json" \
    --reference-points "$here/gg_ggg_points.json" \
    --color-flow flow:1,2,3,4,5 --color-flow flow:1,2,4,3,5 --color-flow flow:1,5,4,3,2
