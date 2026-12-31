"""The SIMD fragments compiled per ISA (pacrunner/simd/dagfrag.py, lib_hand_<isa>/): up to date with symjit's `dag`
(skipped with a symjit without the options `dag` and `avx512`, before 2.31.0), and lib/'s bits: each fragment run
by a small MIR interpreter (Python floats: IEEE doubles, the same operations one lane does) on random inputs equals
lib/'s fragment bit for bit; the registers stay in the ISA's pool. The fused builds' fragments (lib_fused_<isa>/)
are lib/'s bits too when their fused operations round twice, have every fused operation there is, and are no less
accurate."""
import json
import random
import struct
import unittest
from fractions import Fraction

from pacrunner.simd import dagfrag, library as L

OPS = {"Plus": lambda a, b: a + b, "Minus": lambda a, b: a - b, "Times": lambda a, b: a * b,
       "Divide": lambda a, b: a / b}


def twice(a, b, c):
    """a b + c, the product rounded too"""
    return a * b + c


def fma(a, b, c):
    return float(Fraction(a) * Fraction(b) + Fraction(c))


FUSED = {"MulAdd": (1, 1), "MulSub": (1, -1), "NegMulAdd": (-1, 1), "NegMulSub": (-1, -1)}   # the signs of a, c


def const(c):
    return c if isinstance(c, (float, Fraction)) else struct.unpack("<d", struct.pack("<Q", int(c, 16)))[0]


def run(frag, xs, fma=fma):
    """the outputs of a fragment's MIR on the inputs xs (one lane)"""
    mem = list(xs) + [0.0] * frag["outputs"]
    stack, regs = {}, {}

    def key(r):
        return r if isinstance(r, str) else tuple(r.items())[0]

    def load(loc):
        ((k, v),) = loc.items()
        return mem[v] if k == "Mem" else stack[v]

    for ins in frag["code"]:
        if isinstance(ins, str):
            continue
        ((k, v),) = ins.items()
        if k == "Load":
            regs[key(v["dst"])] = load(v["loc"])
        elif k == "LoadMath":
            regs[key(v["dst"])] = OPS[v["op"]](regs[key(v["s1"])], load(v["loc"]))
        elif k == "Bi":
            regs[key(v["dst"])] = OPS[v["op"]](regs[key(v["s1"])], regs[key(v["s2"])])
        elif k == "Fused":
            (sa, sc), (a, b, c) = FUSED[v["op"]], (regs[key(v[x])] for x in "abc")
            regs[key(v["dst"])] = fma(sa * a, b, sc * c)
        elif k == "Uni" and v["op"] == "Neg":
            regs[key(v["dst"])] = -regs[key(v["s1"])]
        elif k == "LoadConst":
            regs[key(v["dst"])] = const(frag["consts"][v["idx"]])
        elif k == "Save":
            ((lk, lv),) = v["loc"].items()
            (mem if lk == "Mem" else stack)[lv] = regs[key(v["src"])]
        else:
            raise ValueError(f"{frag['name']}: {k}")
    return mem[len(xs):]


def bits(x):
    return struct.pack("<d", x)


def registers(frag):
    out = set()
    for ins in frag["code"]:
        if isinstance(ins, dict):
            ((_, v),) = ins.items()
            out |= {r["Gen"] for r in v.values() if isinstance(r, dict) and "Gen" in r}
    return out


def comparable(frag):
    """a fragment without the version of the symjit that wrote it"""
    return {k: v for k, v in frag.items() if k != "symjit_version"}


class TestDagfrag(unittest.TestCase):
    def test_up_to_date(self):
        if not dagfrag.supported():
            self.skipTest("symjit without the options `dag` and `avx512` (before 2.31.0)")
        for isa in dagfrag.POOLS:
            for name in filter(L.hand_compiled, L.catalogue()):
                with self.subTest(isa=isa, fragment=name):
                    shipped = json.loads((L.hand_dir(isa) / L.file_of(name).name).read_text())
                    self.assertEqual(comparable(shipped), comparable(json.loads(json.dumps(dagfrag.fragment(name, isa)))),
                                     "regenerate: python -m pacrunner.simd.dagfrag")

    def test_fused_up_to_date(self):
        if not dagfrag.supported() or not dagfrag.fuses():
            self.skipTest("symjit's `dag` does not make every fused multiply-add (before 2.32.1)")
        for isa in dagfrag.POOLS:
            for name in filter(L.hand_compiled, L.catalogue()):
                with self.subTest(isa=isa, fragment=name):
                    shipped = json.loads((L.hand_dir(isa, True) / L.file_of(name).name).read_text())
                    now = json.loads(json.dumps(dagfrag.fragment(name, isa, fused=True)))
                    self.assertEqual(comparable(shipped), comparable(now), "regenerate: python -m pacrunner.simd.dagfrag")

    def test_fused(self):
        rng = random.Random(2)
        for isa in dagfrag.POOLS:
            for name in filter(L.hand_compiled, L.catalogue()):
                with self.subTest(isa=isa, fragment=name):
                    lib, hand = L.fragment(name), L.fragment(name, isa, fused=True)
                    self.assertEqual((hand["inputs"], hand["outputs"]), (lib["inputs"], lib["outputs"]))
                    self.assertLessEqual(registers(hand), set(dagfrag.POOLS[isa]))
                    self.assertEqual(dagfrag.missed(hand), 0)
                    self.assertGreater(dagfrag.missed(L.fragment(name, isa)), 0)
                    for _ in range(50):
                        xs = [rng.uniform(-2.0, 2.0) for _ in lib["inputs"]]
                        self.assertEqual([bits(y) for y in run(hand, xs, twice)], [bits(y) for y in run(lib, xs)])

    def test_fused_accuracy(self):
        """on average over the fragments' outputs the fused errors are no larger (exact values: rationals)"""
        rng = random.Random(3)
        errors = [0.0, 0.0]
        for name in filter(L.hand_compiled, L.catalogue()):
            frags = [L.fragment(name, "avx2", fused) for fused in (False, True)]
            for _ in range(10):
                xs = [rng.uniform(-2.0, 2.0) for _ in frags[0]["inputs"]]
                want = run({**frags[0], "consts": [Fraction(const(c)) for c in frags[0]["consts"]]}, [Fraction(x) for x in xs])
                scale = max(map(abs, want))
                for k, frag in enumerate(frags):
                    errors[k] += max(float(abs(Fraction(y) - w) / scale) for y, w in zip(run(frag, xs), want))
        self.assertLess(errors[1], errors[0])

    def test_bits_of_lib(self):
        rng = random.Random(1)
        for isa in dagfrag.POOLS:
            for name in filter(L.hand_compiled, L.catalogue()):
                with self.subTest(isa=isa, fragment=name):
                    lib, hand = L.fragment(name), L.fragment(name, isa)
                    self.assertEqual(hand["inputs"], lib["inputs"])
                    self.assertEqual(hand["outputs"], lib["outputs"])
                    self.assertLessEqual(registers(hand), set(dagfrag.POOLS[isa]))
                    for _ in range(100):
                        xs = [rng.uniform(-2.0, 2.0) for _ in lib["inputs"]]
                        self.assertEqual([bits(y) for y in run(hand, xs)], [bits(y) for y in run(lib, xs)])

    def test_kernels_take_their_isa(self):
        name = "vertex:weyl_vector_a:set"
        self.assertIn("hand", L.fragment(name, "avx512"))
        self.assertNotIn("hand", L.fragment(name))
        self.assertNotIn("hand", L.fragment("wave:gluon:1", "avx512"))
        self.assertNotEqual(L.fragment(name, "avx512", fused=True)["code"], L.fragment(name, "avx512")["code"])
        self.assertIs(L.fragment("wave:gluon:1", "avx512", fused=True), L.fragment("wave:gluon:1"))   # exact zeros


if __name__ == "__main__":
    unittest.main()
