"""The complete three-gluon vertex (three_vector_full: RustiCol's color-ordered-three-vector-full, the vertex of
pyAmpliCol since MadGraph7's import of pyAmpliCol upstream 975b88f64; three_vector is its transverse part), on
the fixture test/data/export/gg_ggg.json: `g g > g g g` of the built-in SM at leading colour, exported with
reference points by the pyAmpliCol of MadGraph7 main dbcca73194 (tools/fixtures/gg_ggg.sh).

  Import     every program loads, uses three_vector_full and not three_vector, and its rows encode and decode;
             with three_vector in its place the outputs are not RustiCol's bits
  Formula    pacops.c's vertex on random (non-conserved) currents against RustiCol's formula in numpy
  CRunner    the C runner (straight-line and interpreter, imported and optimized; `make test`) bit for bit
             RustiCol's reference values
  Straight   the interpreter with straight-line rows (devices cuda-straight, metal-straight), flat and
             hierarchical, bit for bit RustiCol's
  Simd       the SIMD kernel (symjit's JIT, scalar and SIMD lanes) bit for bit the C runner, on the reference
             points and random momenta, as exported and with a leg permutation
  MetalShim  the Metal interpreter (mixed f32/df64) on the CPU shim: the ME within f32 accuracy

    python -m unittest discover -s test/python -p test_three_vector_full.py
"""

import dataclasses
import json
import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from goldens import FIXTURE_EXPORTS

from pacrunner import codegen, kernels, uir, umami
from pacrunner.uir import Opcode

EXPORT = FIXTURE_EXPORTS / "gg_ggg.json"
HAVE_SYMJIT = kernels.symjit_problem() is None
HAVE_MAKE = bool(shutil.which("cc") and shutil.which("make"))
HAVE_CXX = bool(shutil.which("c++"))
VARIANTS = ("imported-straight", "imported-interpreter", "optimized-straight", "optimized-interpreter")


def programs():
    return uir.load_recurrence_export(EXPORT), uir.recurrence_references(EXPORT)


class Import(unittest.TestCase):
    def test_programs(self):
        ls, refs = programs()
        self.assertGreater(len(ls), 1)
        for k, l in enumerate(ls):
            with self.subTest(program=k):
                ops = [op.op for op in l.ops]
                self.assertIn(Opcode.V_THREE_VECTOR_FULL, ops)
                self.assertNotIn(Opcode.V_THREE_VECTOR, ops)
                self.assertIsNotNone(refs[k])
                for prog in (l, uir.optimize(l)):
                    self.assertEqual(uir.decode(uir.encode(prog), prog), prog)

    def test_the_transverse_vertex_is_not_the_full_one(self):
        """the fixture tells the vertices apart: with three_vector in place of three_vector_full the outputs are
        not RustiCol's bits. (Only its bits: in a pure-gluon amplitude the currents are conserved, l·u = r·v = 0,
        and the full vertex's extra terms (l·u) r - (r·v) l vanish but for rounding.)"""
        from test_simd import differing
        ls, refs = programs()
        k = 0
        l = ls[k]
        swapped = dataclasses.replace(l, ops=tuple(
            dataclasses.replace(op, op=Opcode.V_THREE_VECTOR) if op.op == Opcode.V_THREE_VECTOR_FULL else op
            for op in l.ops))
        with tempfile.TemporaryDirectory() as d:
            got = np.array(_c_outputs(swapped, refs[k][0], Path(d)))
        want = np.array(refs[k][1])
        self.assertGreater(differing(got, want), 0)
        np.testing.assert_allclose(got.sum(axis=1), want.sum(axis=1), rtol=1e-12)


@unittest.skipUnless(shutil.which("cc"), "no cc")
class Formula(unittest.TestCase):
    """pacops.c's vertex_three_vector_full on random currents (not conserved) against RustiCol's formula in numpy
    (recurrence_intrinsic_direct.rs: (l·r)(p0 - p1) + (l·(p0 + 2 p1)) r - (r·(2 p0 + p1)) l), and its difference
    from vertex_three_vector: (l·p0) r - (r·p1) l"""

    def test_formula(self):
        import ctypes
        from pacrunner import _env
        with tempfile.TemporaryDirectory() as d:
            so = Path(d) / "libpacops.so"
            subprocess.run(["cc", "-O2", "-ffp-contract=off", "-fPIC", "-shared", "-I", str(_env.C_DIR), "-o", str(so),
                            str(_env.C_DIR / "pacops.c"), "-lm"], check=True)
            lib = ctypes.CDLL(str(so))
            P = ctypes.POINTER(ctypes.c_double)
            ptr = lambda a: a.ctypes.data_as(P)
            rng = np.random.default_rng(20261212)
            metric = np.array([1.0, -1.0, -1.0, -1.0])
            dot = lambda a, b: (a * metric * b).sum()
            one = np.array([1.0, 0.0])
            for _ in range(200):
                l = rng.standard_normal(4) + 1j * rng.standard_normal(4)
                r = rng.standard_normal(4) + 1j * rng.standard_normal(4)
                u, v = rng.standard_normal(4) * 100, rng.standard_normal(4) * 100
                want = dot(l, r) * (u - v) + dot(l, u + 2 * v) * r - dot(r, 2 * u + v) * l
                out = {}
                for name, kind in (("full", 5), ("transverse", 4)):    # VERTEX_THREE_VECTOR(_FULL)
                    o = np.zeros(8)
                    lc, rc = np.ascontiguousarray(l.view(float)), np.ascontiguousarray(r.view(float))
                    lib.vertex(ptr(o), kind, 0, ptr(lc), ptr(rc), ptr(u), ptr(v), ptr(one), ptr(one))
                    out[name] = o.view(complex)
                scale = np.abs(want).max()
                self.assertLess(np.abs(out["full"] - want).max() / scale, 1e-13)
                extra = dot(l, u) * r - dot(r, v) * l
                self.assertLess(np.abs(out["full"] - out["transverse"] - extra).max() / scale, 1e-13)


def _c_outputs(l, momenta, folder):
    """the C runner's outputs at `momenta` ([point][leg][4])"""
    from test_simd import c_runner
    run = c_runner(l, folder)
    return [run(np.array(m, dtype=float).ravel()) for m in momenta]


@unittest.skipUnless(HAVE_SYMJIT and HAVE_MAKE, "no symjit >= 2.29, or no cc and make")
class CRunner(unittest.TestCase):
    def test_make_test(self):
        ls, refs = programs()
        with tempfile.TemporaryDirectory() as work:
            for k in range(len(ls)):
                for variant in VARIANTS:
                    prog = uir.optimize(ls[k]) if variant.startswith("optimized") else ls[k]
                    out = Path(work) / f"{k}-{variant}"
                    codegen.compile(out, prog, examples=codegen.Examples.of(ls[k], refs[k]),
                                    interpreter=variant.endswith("interpreter"))
                    r = subprocess.run(["make", "-s", "test"], cwd=out, capture_output=True, text=True)
                    with self.subTest(program=k, variant=variant):
                        self.assertEqual(r.returncode, 0, f"{r.stdout}{r.stderr}")
                        self.assertIn("worst 0)", r.stdout, "not bit for bit RustiCol's")

    def test_straight_rows(self):
        ls, refs = programs()
        with tempfile.TemporaryDirectory() as work:
            for k in range(len(ls)):
                for (optimized, leaf_rows) in ((False, 0), (True, 0), (True, 17)):
                    prog = uir.optimize(ls[k]) if optimized else ls[k]
                    out = Path(work) / f"{k}-{optimized}-{leaf_rows}"
                    with mock.patch.dict(os.environ, {"PACRUNNER_HIERARCHICAL": str(leaf_rows)}):
                        codegen.compile(out, prog, examples=codegen.Examples.of(ls[k], refs[k]), interpreter=True,
                                        straight_rows=True)
                    r = subprocess.run(["make", "-s", "test", "CFLAGS=-O1"], cwd=out, capture_output=True, text=True)
                    with self.subTest(program=k, optimized=optimized, leaf_rows=leaf_rows):
                        self.assertEqual(r.returncode, 0, f"{r.stdout}{r.stderr}")
                        self.assertIn("worst 0)", r.stdout, "not bit for bit RustiCol's")


@unittest.skipUnless(HAVE_SYMJIT and HAVE_MAKE, "no symjit >= 2.29, or no cc")
class Simd(unittest.TestCase):
    def test_kernels_are_the_c_runners_bits(self):
        import symjit
        from pacrunner.codegen.compile_simd import simd_application
        from test_simd import c_runner, differing, points
        ls, refs = programs()
        for k in range(len(ls)):
            prog = uir.optimize(ls[k])
            perm = list(range(prog.legs))
            perm[0], perm[-1] = perm[-1], perm[0]
            for variant, l in (("exported", prog), ("permuted", umami.permuted(prog, perm))):
                with self.subTest(program=k, variant=variant), tempfile.TemporaryDirectory() as d:
                    app, stats = simd_application(l)
                    g = symjit.load_json(json.dumps(app))
                    run = c_runner(l, d)
                    X = points(l.legs, refs[k] if variant == "exported" else None)
                    want = np.array([run(x) for x in X])
                    scalar = np.array([g(*x) for x in X])
                    simd = np.asarray(g(*X.T)).reshape(l.output_count(), len(X)).T
                    self.assertEqual(differing(scalar, want), 0, "scalar")
                    self.assertEqual(differing(simd, want), 0, "SIMD")
                    if variant == "exported":
                        ref = np.array(refs[k][1])
                        self.assertEqual(differing(want[:len(ref)], ref), 0, "the C runner against RustiCol's")


@unittest.skipUnless(HAVE_SYMJIT and HAVE_CXX, "no symjit >= 2.29 or no C++ compiler")
class MetalShim(unittest.TestCase):
    def test_programs(self):
        import test_metal as tm
        ls, refs = programs()
        me = []
        for k in range(len(ls)):
            l = uir.optimize(ls[k])
            with tempfile.TemporaryDirectory() as where:
                where = Path(where)
                codegen.compile_metal(where, l)
                lib = tm.build_shim(tm.ROOT / "test" / "metal_shim_run.cpp", where / "libshim_run.so",
                                    [tm.cm.METAL_DIR, where])
                out = tm.run_points(lib.shim_run, l, refs[k][0], (where / "program.bin").read_bytes())
                e, _ = tm.me_errors(l, out, refs[k][1])
            me += e
        self.assertLess(max(me), 1e-4)
        self.assertLess(float(np.median(me)), 1e-6)
