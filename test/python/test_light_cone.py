"""The fermion sources near the axis where the light-cone sum cancels (RustiCol's wavefunctions.rs since MadGraph7
main dbcca73194: within 29 degrees of it the forms without the cancellation, from pT = hypot(px, py); on the axis
below a tilt of 2^-500; massive spinors at rest chi = (1, 0)), on the fixture test/data/light_cone_spinors.npz:
RustiCol's own binary64 functions at 512 momenta, most of them near that axis (tools/fixtures/light_cone_spinors.py).

  Hypot      pacops' pac_hypot (simd/library.py's _hypot) is the C library's hypot bit for bit (glibc's, which
             Rust's f64::hypot calls on Linux)
  PacOps     pacops.c's quark_dirac, antiquark_dirac, their _massive forms and the Weyl spinors bit for bit RustiCol's
  Simd       the SIMD library's wave fragments (symjit, scalar and SIMD lanes) bit for bit RustiCol's

    python -m unittest discover -s test/python -p test_light_cone.py
"""

import ctypes
import ctypes.util
import platform
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from pacrunner import _env, kernels  # noqa: E402

FIXTURE = HERE.parent / "data" / "light_cone_spinors.npz"
HAVE_CC = bool(shutil.which("cc"))
HAVE_SYMJIT = kernels.symjit_problem() is None
GLIBC = platform.system() == "Linux" and platform.libc_ver()[0] == "glibc"
# glibc's hypot without fma, the one pac_hypot copies: where fma is fast (__FP_FAST_FMA: aarch64, ...) glibc
# builds another kernel, sqrt(fma(..)), which differs in the last bit for ~12% of arguments, as macOS's does
GLIBC_HYPOT_NO_FMA = GLIBC and platform.machine() in ("x86_64", "i686", "i386")
LIBM = ctypes.util.find_library("m") or ("libm.so.6" if GLIBC else None)

# the fixture's columns: for h = -1, 1 (48 doubles each): quark_dirac, antiquark_dirac, quark_dirac_massive,
# antiquark_dirac_massive (8 each), then for ch = -1, 1: weyl_particle, weyl_antiparticle (4 each)
DIRAC = {("part", "massless"): 0, ("anti", "massless"): 8, ("part", "massive"): 16, ("anti", "massive"): 24}


def weyl_column(anti, h, ch):
    return 48 * (h > 0) + 32 + 8 * (ch > 0) + 4 * anti


def fixture():
    d = np.load(FIXTURE)
    return d["momenta"], d["spinors"]


def bits(a):
    return np.ascontiguousarray(a, dtype=np.float64).view(np.uint64)


def differing(got, want):
    """rows whose bits differ (NaN payloads count)"""
    return np.nonzero((bits(got) != bits(want)).any(axis=-1))[0]


def build_pacops(folder):
    so = Path(folder) / "libpacops.so"
    subprocess.run(["cc", "-O2", "-std=c99", "-ffp-contract=off", "-fPIC", "-shared", "-I", str(_env.C_DIR),
                    "-o", str(so), str(_env.C_DIR / "pacops.c"), "-lm"], check=True)
    return ctypes.CDLL(str(so))


@unittest.skipUnless(HAVE_CC, "no cc")
class Hypot(unittest.TestCase):
    """pac_hypot is static: a copy of pacops.c with it exported"""

    @unittest.skipUnless(LIBM, "no C math library to compare with")
    def test_is_the_c_library_s(self):
        """the C library's hypot (Rust's f64::hypot calls it): bit for bit with glibc's without fma (x86 Linux),
        within 1 ulp elsewhere (glibc's fma kernel on Linux AArch64, macOS's): an accepted deviation"""
        with tempfile.TemporaryDirectory() as d:
            src = (_env.C_DIR / "pacops.c").read_text().replace(
                "PAC_FN static double pac_hypot(", "double pac_hypot(")
            Path(d, "h.c").write_text(src)
            so = Path(d) / "libh.so"
            subprocess.run(["cc", "-O2", "-std=c99", "-ffp-contract=off", "-fPIC", "-shared", "-I", str(_env.C_DIR),
                            "-o", str(so), str(Path(d, "h.c")), "-lm"], check=True)
            lib = ctypes.CDLL(str(so))
            libm = ctypes.CDLL(LIBM)
            for f in (lib.pac_hypot, libm.hypot):
                f.restype, f.argtypes = ctypes.c_double, [ctypes.c_double, ctypes.c_double]
            rng = np.random.default_rng(7)
            n = 20000
            y = np.ldexp(rng.uniform(0, 1, n), rng.integers(-1074, 1000, n)) * rng.choice([-1, 1], n)
            with np.errstate(over="ignore"):
                x = y * np.ldexp(rng.uniform(1, 2, n), rng.integers(0, 70, n)) * rng.choice([-1, 1], n)
            near = rng.uniform(-300, 300, (n, 2))
            pairs = [(a, b) for a, b in zip(x, y) if np.isfinite(a)] + [tuple(p) for p in near]
            pairs += [(0.0, 0.0), (-0.0, 3.0), (3.0, 4.0), (5e-324, 5e-324), (1.7e308, 1.7e308), (2.0 ** -507, 2.0 ** -505)]
            ours = np.array([lib.pac_hypot(a, b) for a, b in pairs])
            theirs = np.array([libm.hypot(a, b) for a, b in pairs])
            # ulps apart (hypot >= 0: the bits as integers are monotonic)
            ulps = np.abs(ours.view(np.int64) - theirs.view(np.int64))
            tolerance = 0 if GLIBC_HYPOT_NO_FMA else 1
            bad = [(pairs[k], ours[k], theirs[k]) for k in np.nonzero(ulps > tolerance)[0][:10]]
            self.assertEqual(bad, [], f"{int((ulps > tolerance).sum())} of {len(pairs)} more than {tolerance} ulp apart")
            if tolerance:
                print(f"\n  pac_hypot vs {LIBM}: {int((ulps > 0).sum())} of {len(pairs)} differ by 1 ulp", file=sys.stderr)


@unittest.skipUnless(HAVE_CC, "no cc")
class PacOps(unittest.TestCase):
    def test_sources_are_rusticol_s(self):
        k, want = fixture()
        with tempfile.TemporaryDirectory() as d:
            lib = build_pacops(d)
            P = ctypes.POINTER(ctypes.c_double)
            lib.quark_dirac_massive.argtypes = lib.antiquark_dirac_massive.argtypes = [P, P, ctypes.c_int, ctypes.c_double]
            got = np.zeros_like(want)
            for i, row in enumerate(k):
                p = np.ascontiguousarray(row[:4])
                pp = p.ctypes.data_as(P)
                for h in (-1, 1):
                    base = 48 * (h > 0)
                    o = np.zeros(8)
                    for f, col in ((lib.quark_dirac, 0), (lib.antiquark_dirac, 8)):
                        f(o.ctypes.data_as(P), pp, h)
                        got[i, base + col:base + col + 8] = o
                    for f, col in ((lib.quark_dirac_massive, 16), (lib.antiquark_dirac_massive, 24)):
                        f(o.ctypes.data_as(P), pp, h, row[4])
                        got[i, base + col:base + col + 8] = o
                    for ch in (-1, 1):
                        for f, anti in ((lib.weyl_particle, 0), (lib.weyl_antiparticle, 1)):
                            o = np.zeros(4)
                            f(o.ctypes.data_as(P), pp, h, ch)
                            c = weyl_column(anti, h, ch)
                            got[i, c:c + 4] = o
        self.assertEqual(list(differing(got, want)), [])


@unittest.skipUnless(HAVE_SYMJIT, "no symjit >= 2.31.2")
class Simd(unittest.TestCase):
    """the shipped fragments' trees compiled by symjit as library.compile_fragment does, called on all momenta at
    once (SIMD lanes and the scalar tail), and one momentum at a time"""

    def run_fragment(self, name, k, mass, h, anti):
        import sympy
        import symjit
        from pacrunner.codegen.compile_simd import source_constants
        from pacrunner.simd import library
        f, outs = library.build(name)
        syms = [sympy.Symbol(f"x{j}", real=True) for j in range(len(f.names))]
        obs = None
        if f.lets:
            obs = [sympy.Symbol(f"__t{j}") for j in range(len(f.lets))] + [sympy.Symbol(f"${j}") for j in range(len(outs))]
            outs = f.lets + outs
        fn = symjit.compile_func(syms, outs, obs=obs, fastmath=False, use_threads=False, opt_level=2)
        consts = source_constants(mass, h, anti)
        cols = [k[:, j] for j in range(4)]
        args = [cols[int(n[1])] if n in ("k0", "k1", "k2", "k3") else np.full(len(k), consts[n]) for n in f.names]
        lanes = np.asarray(fn(*args)).reshape(-1, len(k)).T
        single = np.array([np.asarray(fn(*[a[i] for a in args])).ravel() for i in range(0, len(k), 7)])
        return lanes, single

    def test_wave_fragments_are_rusticol_s(self):
        k_all, want = fixture()
        for anti_name, anti in (("part", False), ("anti", True)):
            for h in (-1, 1):
                for kind in ("massless", "massive"):
                    for mass in sorted(set(k_all[:, 4])):
                        sel = k_all[:, 4] == mass
                        k = k_all[sel]
                        # the assembler's choice (compile_simd.frag_name): massless below 1e-8
                        frag = "massless" if abs(mass) < 1.0e-8 or kind == "massless" else "massive"
                        name = f"wave:dirac:{anti_name}:{h}:{frag}"
                        col = 48 * (h > 0) + DIRAC[(anti_name, kind)]
                        w = want[sel, col:col + 8]
                        lanes, single = self.run_fragment(name, k, mass, h, anti)
                        with self.subTest(name=name, mass=mass, kind=kind):
                            self.assertEqual(list(differing(lanes, w)), [])
                            self.assertEqual(list(differing(single, w[::7])), [])
                for ch in (-1, 1):
                    name = f"wave:weyl:{anti_name}:{h}:{ch}"
                    c = weyl_column(anti, h, ch)
                    lanes, single = self.run_fragment(name, k_all, 0.0, h, anti)
                    with self.subTest(name=name):
                        self.assertEqual(list(differing(lanes, want[:, c:c + 4])), [])
                        self.assertEqual(list(differing(single, want[::7, c:c + 4])), [])


if __name__ == "__main__":
    unittest.main()
