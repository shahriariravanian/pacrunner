"""pacrunner.kernels: the kernels' MIR through symjit's MIR JSON (symjit >= 2.31.2) and their C.

- the C of every kernel of the golden sets (goldens.py) equals pac-julia's, byte for byte, in full
  and in mixed precision, and so does its MSL (kernel_msl, the Metal runner's; or the refusal);
- the C, built with cc, gives the bits symjit's own native kernel gives (special inputs and random
  ones; any two NaNs count as the same: the sign of a NaN from 0/0 follows the operand order; +0 and
  -0 too: the C compiler may fold a negated fma, goldens.zero_sign_blind);
- julia_repr against Julia's repr (test/data/julia_repr.txt), and the C of hand-made MIR.

Skipped without symjit >= 2.31.2 (symjit.mir_json); the native comparison also without cc.

    python -m unittest discover -s test/python -p test_kernels.py
"""

import ctypes
import json
import shutil
import struct
import subprocess
import tempfile
import unittest
from unittest import mock
from pathlib import Path

from goldens import FIXTURE_EXPORTS, ROOT, golden_sets, same_bits

from pacrunner import kernels, uir
from pacrunner._literal import julia_repr, julia_repr_f32
from pacrunner.kernels.kernel_c import df64_pair, f32_msl

HAVE_MIR_JSON = kernels.symjit_problem() is None   # symjit >= 2.31.2 (its native library's version)
if HAVE_MIR_JSON:
    import symjit
CC = shutil.which("cc")


def _double(h: str) -> float:
    return struct.unpack("<d", struct.pack("<Q", int(h, 16)))[0]


@unittest.skipUnless(HAVE_MIR_JSON, "no symjit >= 2.31.2 (symjit.mir_json)")
class Goldens(unittest.TestCase):
    def test_kernel_c(self):
        compared = 0
        for (name, folder, export, _) in golden_sets():
            for sha, k in uir.export_kernels(uir.read_export(export)).items():
                mir = kernels.read_mir(k.application)
                for suffix, f in ((".c", kernels.kernel_c), (".mixed.c", kernels.kernel_c_mixed)):
                    golden = (folder / "kernels" / f"{sha}{suffix}").read_text()
                    self.assertEqual(f(k.name, mir), golden, f"{name}: {sha}{suffix}")
                    compared += 1
                msl = folder / "kernels" / f"{sha}.msl"
                if msl.is_file():
                    self.assertEqual(kernels.kernel_msl(k.name, mir), msl.read_text(), f"{name}: {sha}.msl")
                    compared += 1
                elif (folder / "kernels" / f"{sha}.msl.ERROR").is_file():
                    with self.assertRaises(kernels.KernelCError, msg=f"{name}: {sha}.msl refused"):
                        kernels.kernel_msl(k.name, mir)
        self.assertGreater(compared, 0)

    def test_header(self):
        k = next(iter(uir.export_kernels(uir.read_export(FIXTURE_EXPORTS / "pp_3j.json")).values()))
        mir = kernels.read_mir(k.application)
        self.assertTrue(mir.complexified and mir.is_complex() and mir.option("direct_arena"))
        self.assertEqual(mir.count_params, 0)
        self.assertGreater(mir.count_states, 0)
        self.assertEqual(kernels.read_mir(k.application), kernels.parse_mir(symjit.mir_json(k.application)))


@unittest.skipUnless(HAVE_MIR_JSON and CC, "no symjit >= 2.31.2 or no cc")
class Native(unittest.TestCase):
    """the C against symjit's native kernel (the reference sjb2obj's libraries were in pac-julia)"""

    POINTS = 300

    @staticmethod
    def special(n):
        return [[0.0] * n, [-0.0] * n, [-1.5 if j % 2 == 0 else 0.0 for j in range(n)],
                [0.0 if j % 2 == 0 else -2.0 for j in range(n)], [1e-300 if j % 2 == 0 else -1e300 for j in range(n)],
                [1.0] * n]

    def test_bit_for_bit(self):
        import numpy as np
        rng = np.random.default_rng(11)
        ks = uir.export_kernels(uir.read_export(FIXTURE_EXPORTS / "pp_3j.json"))
        ks.update(uir.export_kernels(uir.read_export(FIXTURE_EXPORTS / "zggg_union.json")))
        with tempfile.TemporaryDirectory() as work:
            for sha, k in ks.items():
                mir = kernels.read_mir(k.application)
                src, so = Path(work) / f"{k.name}.c", Path(work) / f"{k.name}.so"
                src.write_text(kernels.KERNEL_PRELUDE + kernels.kernel_c(k.name, mir) +
                               f"\nint c_{k.name}(double *mem) {{ return {k.name}(mem); }}\n")
                subprocess.run([CC, "-std=c99", "-O2", "-ffp-contract=off", "-Wall", "-Werror", "-shared", "-fPIC", "-o", str(so),
                                str(src), "-lm"], check=True)
                fn = getattr(ctypes.CDLL(str(so)), f"c_{k.name}")
                fn.restype = ctypes.c_int
                sjb = Path(work) / f"{sha}.sjb"
                sjb.write_bytes(k.application)
                f = symjit.load_func(str(sjb))
                c = f.complex_compiler or f.compiler
                (n, no) = (mir.count_states, mir.count_obs)
                self.assertEqual((c.states.size, c.obs.size), (n, no))
                points = [np.array(x) for x in self.special(n)]
                points += [rng.standard_normal(n) * 10.0 ** rng.integers(-3, 4, n) for _ in range(self.POINTS)]
                for x in points:
                    c.states[:] = x
                    c.execute()
                    mem = np.zeros(n + no + 1)
                    mem[:n] = x
                    self.assertEqual(fn(mem.ctypes.data_as(ctypes.POINTER(ctypes.c_double))), 0)
                    got, want = mem[n:n + no], np.asarray(c.obs)
                    same = same_bits(got, want, nan_equal=True)
                    self.assertTrue(same.all(), f"{k.name}: {x} gives {got}, symjit {want}")


class Literals(unittest.TestCase):
    def test_julia_repr(self):
        lines = (ROOT / "test" / "data" / "julia_repr.txt").read_text().splitlines()
        self.assertGreater(len(lines), 2000)
        for line in lines:
            (h, want) = line.split()
            self.assertEqual(julia_repr(_double(h)), want, h)

    def test_julia_repr_f32(self):
        """Julia's repr of Float32 (test/data/julia_repr_f32.txt), the digits of the MSL literals"""
        import numpy as np
        lines = (ROOT / "test" / "data" / "julia_repr_f32.txt").read_text().splitlines()
        self.assertGreater(len(lines), 20000)
        for line in lines:
            (h, want) = line.split()
            x = np.uint32(int(h, 16)).view(np.float32)
            if np.isfinite(x):
                self.assertEqual(julia_repr_f32(x), want, h)

    def test_msl_literals(self):
        import numpy as np
        self.assertEqual(f32_msl(0.5), "0.5e0f")
        self.assertEqual(f32_msl(1e-8), "1.0e-8f")
        self.assertEqual(f32_msl(-0.0), "-0.0e0f")
        self.assertEqual(f32_msl(float("inf")), "INFINITY")
        self.assertEqual(f32_msl(float("-inf")), "(-INFINITY)")
        self.assertEqual(f32_msl(np.uint32(0x7fc00000).view(np.float32)), "as_type<float>(0x7fc00000u)")
        hi, lo = df64_pair(0.1)
        self.assertLess(abs(float(hi) + float(lo) - 0.1), 0.1 * 2.0 ** -46)   # df64: about 48 bits
        self.assertEqual((float(hi), float(lo)), (float(np.float32(0.1)), float(np.float32(0.1 - float(np.float32(0.1))))))
        self.assertEqual(df64_pair(1e300), (np.float32(np.inf), np.float32(0.0)))

    def test_const_c(self):
        self.assertEqual(kernels.const_c(float("nan")), "sj_double(0x7ff8000000000000ull)")
        self.assertEqual(kernels.const_c(float("inf")), "HUGE_VAL")
        self.assertEqual(kernels.const_c(float("-inf")), "-HUGE_VAL")
        self.assertEqual(kernels.const_c(-0.0), "-0.0")
        self.assertEqual(kernels.const_c(1e-5), "1.0e-5")
        self.assertEqual(kernels.label_c("@complex_root"), "L__40_complex_root")


# a real kernel, by hand: mem[2] = mem[0] / consts[0] (through Ret), mem[3] = |mem[1]| via a funclet
def _mir_json(code, consts=("0x4000000000000000",), labels=None, **options):
    return json.dumps({
        "format": "symjit-application", "format_version": 1, "symjit_version": "2.29.0",
        "program": {"count_states": 2, "count_params": 0, "count_obs": 2, "count_diffs": 0, "count_loops": 0,
                    "config": {"ty": "native", "options": {"complex": False, "direct_arena": True, **options}},
                    "builder": {"count_loops": 0, "count_stack": 0, "consts": list(consts), "ft": []}},
        "prepared": {"compiled": True, "fast": False, "simd": False},
        "mir": {"complexified": False, "code": code, "consts": list(consts), "labels": labels or {}},
        "reals": [],
    })


REAL = [
    {"Load": {"dst": {"Gen": 0}, "loc": {"Mem": 0}}},
    {"LoadConstMath": {"op": "Divide", "dst": {"Gen": 1}, "s1": {"Gen": 0}, "idx": 0}},
    {"Save": {"src": {"Gen": 1}, "loc": {"Mem": 2}}},
    {"Call": {"label": "@abs", "num_args": 0}},
    {"Branch": {"label": "@over"}},
    {"Label": {"label": "@abs"}},
    {"Load": {"dst": {"Gen": 0}, "loc": {"Stack": 4}}},
    {"Load": {"dst": "Ret", "loc": {"Mem": 1}}},
    {"Uni": {"op": "Abs", "dst": {"Gen": 0}, "s1": "Ret"}},
    {"Save": {"src": {"Gen": 0}, "loc": {"Mem": 3}}},
    {"Branch": {"label": ".ret"}},
    {"Label": {"label": "@over"}},
    "End",
]


class HandMade(unittest.TestCase):
    def test_real_kernel(self):
        mir = kernels.parse_mir(_mir_json(REAL))
        c = kernels.kernel_c("k", mir)
        self.assertIn("r0 = 2.0; g1 = g0 / r0;", c)          # a real model: LoadConstMath through Ret
        self.assertIn("ret = 0; goto L__40_abs; R_0:;", c)
        self.assertIn("case 0: goto R_0;", c)
        self.assertIn("double stack4 = 0.0;", c)
        m = kernels.kernel_c_mixed("k", mir)
        self.assertIn("g1 = (double)g0_f / r0;", m)          # the division and its divisor f64, the numerator f32
        self.assertIn("r0 = 2.0;", m)
        self.assertIn("g0_f = (float)mem[0];", m)
        if CC:
            with tempfile.TemporaryDirectory() as work:
                for name, text in (("full", c), ("mixed", m)):
                    src = Path(work) / f"{name}.c"
                    src.write_text("#define PAC_FN\n" + kernels.KERNEL_PRELUDE + text)
                    # it compiles (not -Werror: this made-up kernel sets g0 and never reads it)
                    subprocess.run([CC, "-std=c99", "-O2", "-c", "-o",
                                    str(Path(work) / f"{name}.o"), str(src)], check=True)

    def test_msl_kernel(self):
        """kernel_msl: the funclet inlined (no goto), the division and its divisor df64"""
        msl = kernels.kernel_msl("k", kernels.parse_mir(_mir_json(REAL)))
        self.assertTrue(msl.startswith("/* the symjit kernel k in mixed precision (kernel_msl.jl): "), msl)
        self.assertIn("static inline int k(thread df64 *mem) {", msl)
        self.assertNotIn("goto", msl)
        self.assertIn("r0 = dd(2.0e0f, 0.0e0f);", msl)
        self.assertIn("g1 = dd_f(g0_f) / r0;", msl)
        self.assertIn("g0_f = fabs(r0_f);", msl)               # the funclet's body, f32
        self.assertTrue(msl.endswith("return 0;\n}\n"))
        inlined = kernels.inline_funclets("k", kernels.parse_mir(_mir_json(REAL)).code)
        # out: the call, the jump over, the funclet (label, 4 instructions, .ret), @over; in: the 4 at the call
        self.assertEqual(len(inlined), len(REAL) - 9 + 4)

    def test_msl_refusals(self):
        """straight-line only: a jump, a call of a math function or with arguments, a funclet that
        branches or does not return"""
        def refused(code, what):
            with self.assertRaises(kernels.KernelCError) as e:
                kernels.kernel_msl("k", kernels.parse_mir(_mir_json(code)))
            self.assertIn(what, str(e.exception))
        refused([{"Branch": {"label": "@x"}}, {"Label": {"label": "@x"}}, "End"], "MSL has no goto")
        refused([{"Call": {"label": "sin", "num_args": 0}}, "End"], "math functions")
        refused([{"Call": {"label": "@f", "num_args": 1}}, {"Label": {"label": "@f"}}, {"Branch": {"label": ".ret"}}, "End"],
                "with arguments")
        refused([{"Call": {"label": "@f", "num_args": 0}}, {"Label": {"label": "@f"}}, "End"], "does not return")
        refused([{"Call": {"label": "@f", "num_args": 0}}, {"Label": {"label": "@f"}},
                 {"BranchIf": {"cond": {"Gen": 0}, "label": "@f", "is_else": False}}, {"Branch": {"label": ".ret"}}, "End"],
                "not straight-line")

    def test_refusals(self):
        with self.assertRaises(kernels.KernelCError):
            kernels.kernel_c("k", kernels.parse_mir(_mir_json(REAL, direct_arena=False)))
        param = [{"Load": {"dst": {"Gen": 0}, "loc": {"Param": 0}}}]
        with self.assertRaises(kernels.KernelCError):
            kernels.kernel_c("k", kernels.parse_mir(_mir_json(param)))
        call = [{"Call": {"label": "sin", "num_args": 1}}]
        with self.assertRaises(kernels.KernelCError):
            kernels.kernel_c("k", kernels.parse_mir(_mir_json(call)))
        fused = [{"Fused": {"op": "Frobnicate", "dst": {"Gen": 0}, "a": {"Gen": 0}, "b": {"Gen": 0}, "c": {"Gen": 0}}}]
        for f in (kernels.kernel_c, kernels.kernel_c_mixed):   # an unknown operation: an error naming it, not a KeyError
            with self.assertRaises((kernels.KernelCError, kernels.MirError)) as e:
                f("k", kernels.parse_mir(_mir_json(fused)))
            self.assertIn("Frobnicate", str(e.exception))
        with self.assertRaises(kernels.MirError):
            kernels.parse_mir(_mir_json([{"Frobnicate": {}}]))
        with self.assertRaises(kernels.MirError):
            kernels.parse_mir(_mir_json([{"Mov": {"dst": {"Gen": 0}}}]))



class Selects(unittest.TestCase):
    """format 3's instructions, Select, Min and Max (symjit 2.31.2)"""

    LOADS = [{"Load": {"dst": {"Gen": 0}, "loc": {"Mem": 0}}}, {"Load": {"dst": {"Gen": 1}, "loc": {"Mem": 1}}}]
    # mem[2] = mem[0] <= mem[1] ? mem[1] : mem[0], the result over its condition
    SELECT = LOADS + [
        {"Bi": {"op": "LittleThanEqual", "dst": {"Gen": 2}, "s1": {"Gen": 0}, "s2": {"Gen": 1}}},
        {"Select": {"dst": {"Gen": 2}, "cond": {"Gen": 2}, "true_val": {"Gen": 1}, "false_val": {"Gen": 0}}},
        {"Save": {"src": {"Gen": 2}, "loc": {"Mem": 2}}}]
    MINMAX = LOADS + [
        {"Bi": {"op": "Min", "dst": {"Gen": 2}, "s1": {"Gen": 0}, "s2": {"Gen": 1}}},
        {"Bi": {"op": "Max", "dst": {"Gen": 3}, "s1": {"Gen": 0}, "s2": {"Gen": 1}}},
        {"Save": {"src": {"Gen": 2}, "loc": {"Mem": 2}}}, {"Save": {"src": {"Gen": 3}, "loc": {"Mem": 3}}}]

    @staticmethod
    def app(code):
        d = json.loads(_mir_json([*code, "End"]))
        return {**d, "format_version": 3, "symjit_version": "2.31.2"}

    @unittest.skipUnless(HAVE_MIR_JSON and CC, "no symjit >= 2.31.2 or no cc")
    def test_bits_of_symjit(self):
        import numpy as np
        from pacrunner.codegen import compile_vm_split as vs
        special = [0.0, -0.0, 1.5, -2.0, float("inf"), float("-inf"), float("nan"), 1e-310]
        points = [(x, y) for x in special for y in special]
        for name, code, nout in (("select", self.SELECT, 1), ("minmax", self.MINMAX, 2)):
            frag = {"name": name, "inputs": ["x0", "x1"], "outputs": nout, "count_stack": 80, "consts": [],
                    "symjit_version": "2.31.2", "code": code}
            f = symjit.load_json(json.dumps(vs.application(frag)))
            mir = kernels.parse_mir(self.app(code))
            fns = [kernels.kernel_c("full", mir), kernels.kernel_c_mixed("mixed", mir)]
            text = "#include <stdint.h>\n#include <math.h>\n" + kernels.KERNEL_PRELUDE + "\n".join(fns)
            text += f"\nint c_full(double *m) {{ return full(m); }}\nint c_mixed(double *m) {{ return mixed(m); }}\n"
            if name == "select":
                text += vs.C_HELPERS + vs.fragment_c(frag, "frag", "double")
                text += "\nint c_frag(double *m) { frag(m, m + 2); return 0; }\n"
            with tempfile.TemporaryDirectory() as work:
                src, so = Path(work) / "k.c", Path(work) / "k.so"
                src.write_text(text)
                subprocess.run([CC, "-std=c99", "-O2", "-ffp-contract=off", "-shared", "-fPIC", "-o", str(so), str(src), "-lm"],
                               check=True)
                lib = ctypes.CDLL(str(so))
                for fn in ["c_full", "c_mixed"] + ["c_frag"] * (name == "select"):
                    for p in points:
                        if fn == "c_mixed" and 1e-310 in p:
                            continue                                # not an f32
                        mem = np.zeros(5)
                        mem[:2] = p
                        getattr(lib, fn)(mem.ctypes.data_as(ctypes.POINTER(ctypes.c_double)))
                        want = np.asarray(f(*p), dtype=float).ravel()
                        self.assertTrue(same_bits(mem[2:2 + nout], want, nan_equal=True).all(), f"{fn} {name} {p}: {mem}, {want}")

    def test_split_steps(self):
        from pacrunner.simd import split_kernel
        mir = kernels.parse_mir(self.app(self.SELECT))
        split_kernel.check_steps("k", mir)
        self.assertIn("select", [s.kind for s in split_kernel.steps("k", mir)])
        self.assertIn("dd_true(g2) ? g1_f : g0_f", kernels.kernel_msl("k", mir))

    def test_refusals(self):
        with self.assertRaisesRegex(kernels.KernelCError, "Min"):           # no df64 form
            kernels.kernel_msl("k", kernels.parse_mir(self.app(self.MINMAX)))
        with self.assertRaisesRegex(kernels.MirError, "v1 to v3"):
            kernels.parse_mir({**self.app(self.SELECT), "format_version": 4})


class SymjitVersion(unittest.TestCase):
    """require_symjit: symjit >= 2.31.2, by its native library's version"""

    def problem(self, version):
        with mock.patch("pacrunner.kernels.mir.symjit_version", return_value=version):
            return kernels.symjit_problem()

    def test_versions(self):
        self.assertIn("not installed", self.problem(None))
        for old in ("2.31.1", "2.30.0", "2.29.6", "2.28.3", "2.9.0", "1.3.3", "symjit 1.3.3", "nonsense"):
            self.assertIn("too old", self.problem(old), old)
        if HAVE_MIR_JSON:   # the installed symjit has mir_json
            for ok in ("2.31.2", "2.32.0", "2.32", "3.0.0"):
                self.assertIsNone(self.problem(ok), ok)

    def test_require_raises(self):
        with mock.patch("pacrunner.kernels.mir.symjit_version", return_value="2.28.3"):
            with self.assertRaises(kernels.MirError) as e:
                kernels.require_symjit()
            self.assertIn("symjit>=2.31.2", str(e.exception))   # the hint: the pinned release

    @unittest.skipUnless(HAVE_MIR_JSON, "no symjit >= 2.31.2")
    def test_the_installed_symjit(self):
        self.assertEqual(kernels.require_symjit(), kernels.symjit_version())

    def test_the_mir_json_before_the_application_format(self):
        with self.assertRaises(kernels.MirError) as e:
            kernels.parse_mir(json.dumps({"format": "symjit-mir", "format_version": 1, "symjit_version": "2.29.0"}))
        self.assertIn("update symjit", str(e.exception))


if __name__ == "__main__":
    unittest.main()
