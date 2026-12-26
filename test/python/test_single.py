"""The single library (umami_libraries(..., single=True), c/umami_single.h): every program of a provider in one
library whose dispatcher takes every channel and flavour, as pyAmpliCol's stock library.
  Single    against the per-program libraries through the UMAMI API (ctypes), bit for bit: each event's
            matrix element, colour and helicity are those of its (channel, flavour)'s program; batches
            mixing programs (gathered and scattered) and of one program (passed through), drawn and fixed
            helicities, an offset and a stride; cpu, cpu-jit and this machine's SIMD devices (f64 and split)
  Interface only the UMAMI functions exported; a channel or flavour the provider does not have, and a
            parameter other than the exported value, refused; an unknown parameter reported
  Units     the devices refused; the programs' names
Skipped without the corpus (goldens), symjit >= 2.31.2 or cc.

    python -m unittest discover -s test/python -p test_single.py
"""

import ctypes
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

from goldens import golden_sets

from pacrunner import _env, _options, kernels, umami

HAVE_SYMJIT = kernels.symjit_problem() is None
HAVE_CC = shutil.which("cc") is not None
SETS = {n.split("/")[-1]: (e, m) for (n, d, e, m) in golden_sets() if n.startswith("pacrunner-goldens/")}
DEVICES = _env.simd_devices()

IN_MOMENTA, IN_ALPHA_S, IN_FLAVOR_INDEX, IN_RANDOM_HELICITY, IN_HELICITY_INDEX, IN_CHANNEL_INDEX = 0, 1, 2, 4, 6, 8
OUT_MATRIX_ELEMENT, OUT_COLOR_INDEX, OUT_HELICITY_INDEX = 0, 2, 3
UMAMI_ERROR, UMAMI_ERROR_UNKNOWN_PARAMETER = 1, 8


class Library:
    """one UMAMI library through ctypes: call(momenta [events, particles, 4], ...) -> (me, colour, helicity)"""

    def __init__(self, path):
        self.so = ctypes.CDLL(str(path))
        self.handle = ctypes.c_void_p()
        if self.so.umami_initialize(ctypes.byref(self.handle), None) != 0:
            raise RuntimeError(f"{path}: umami_initialize failed")

    def status(self, p, channel=None, flavour=None, random=None, fixed=None, offset=2, pad=3):
        events, n = p.shape[0], p.shape[1]
        stride = events + offset + pad
        mom = np.zeros(stride * n * 4)
        for j in range(n):
            for k in range(4):
                mom[offset + stride * (n * k + j): offset + stride * (n * k + j) + events] = p[:, j, k]
        keys, ins, keep = [IN_MOMENTA], [mom.ctypes.data], [mom]

        def add(key, values, dtype):
            a = np.zeros(stride, dtype=dtype)
            a[offset:offset + events] = values
            keys.append(key)
            ins.append(a.ctypes.data)
            keep.append(a)
        if channel is not None:
            add(IN_CHANNEL_INDEX, channel, np.uint32)
        if flavour is not None:
            add(IN_FLAVOR_INDEX, flavour, np.int32)
        if random is not None:
            add(IN_RANDOM_HELICITY, random, np.float64)
        if fixed is not None:
            add(IN_HELICITY_INDEX, fixed, np.int32)
        me = np.full(stride, np.nan)
        colour = np.full(stride, -5, dtype=np.int32)
        hel = np.full(stride, -7, dtype=np.int32)
        okeys, outs = [OUT_MATRIX_ELEMENT, OUT_COLOR_INDEX], [me.ctypes.data, colour.ctypes.data]
        if fixed is None:
            okeys.append(OUT_HELICITY_INDEX)
            outs.append(hel.ctypes.data)
        K, V = ctypes.c_int * len(keys), ctypes.c_void_p * len(ins)
        OK, OV = ctypes.c_int * len(okeys), ctypes.c_void_p * len(outs)
        status = self.so.umami_matrix_element(self.handle, ctypes.c_size_t(events), ctypes.c_size_t(stride),
                                              ctypes.c_size_t(offset), ctypes.c_size_t(len(keys)), K(*keys), V(*ins),
                                              ctypes.c_size_t(len(okeys)), OK(*okeys), OV(*outs))
        # nothing written outside the call's events
        assert np.isnan(me[:offset]).all() and np.isnan(me[offset + events:]).all()
        return status, (me[offset:offset + events], colour[offset:offset + events], hel[offset:offset + events])

    def call(self, p, **kw):
        status, result = self.status(p, **kw)
        if status != 0:
            raise RuntimeError(f"umami_matrix_element: {status}")
        return result

    def close(self):
        self.so.umami_free(self.handle)


def momenta(rng, events, n):
    p3 = rng.uniform(-300, 300, (events, n, 3))
    return np.concatenate([np.linalg.norm(p3, axis=2)[:, :, None], p3], axis=2)


def same(a, b):
    return (np.array_equal(a[0].view(np.uint64), b[0].view(np.uint64)) and np.array_equal(a[1], b[1])
            and np.array_equal(a[2], b[2]))


def build(export, m, folder, device, precision="f64", single=False):
    path = umami.umami_libraries(export, m["metadata"], folder, device=device, precision=precision, quiet=True,
                                 single=single)
    return json.loads(Path(path).read_text())


def targets():
    """(device, precision) of this machine: cpu, cpu-jit and each SIMD device, f64 and split"""
    out = [("cpu", "f64")]
    if DEVICES:
        out += [("cpu-jit", "f64")] + [(d, p) for d in DEVICES for p in ("f64", "split")]
    return out


@unittest.skipUnless(SETS and HAVE_SYMJIT and HAVE_CC, "no corpus, symjit >= 2.31.2, or cc")
class Single(unittest.TestCase):
    def check(self, name, device, precision, events=300, seed=3):
        export, m = SETS[name]
        rng = np.random.default_rng(seed)
        meta = json.loads(Path(m["metadata"]).read_text())
        helicities = len(meta["helicities"])
        with tempfile.TemporaryDirectory() as out:
            per = build(export, m, Path(out) / "per", device, precision)
            one = build(export, m, Path(out) / "single", device, precision, single=True)
            self.assertTrue(one["single"])
            self.assertEqual([c["flavor_programs"] for c in one["channels"]],
                             [c["flavor_libraries"] for c in per["channels"]])
            n = int(per["particle_count"])
            flavours = [len(c["flavor_libraries"]) for c in per["channels"]]
            libraries = [Library(Path(out) / "per" / e["path"]) for e in per["libraries"]]
            single = Library(Path(out) / "single" / one["libraries"][0]["path"])
            p = momenta(rng, events, n)
            channel = rng.integers(0, len(flavours), events).astype(np.uint32)
            flavour = np.array([rng.integers(0, flavours[c]) for c in channel], dtype=np.int32)
            random = rng.uniform(0, 1, events)
            fixed = rng.integers(0, helicities, events).astype(np.int32)
            program = np.array([per["channels"][c]["flavor_libraries"][f] for c, f in zip(channel, flavour)])
            for kw in ({"random": random}, {"fixed": fixed}):
                got = single.call(p, channel=channel, flavour=flavour, **kw)
                want = (np.zeros(events), np.zeros(events, dtype=np.int32), np.full(events, -7, dtype=np.int32))
                for k in sorted(set(program)):
                    sel = program == k
                    sub = {key: v[sel] for key, v in kw.items()}
                    r = libraries[k].call(p[sel], **sub)
                    for w, x in zip(want, r):
                        w[sel] = x
                with self.subTest(set=name, device=device, precision=precision, inputs=list(kw), programs=len(set(program))):
                    self.assertTrue(same(got, want))
            # one program's events only: the call passed through as it is
            k = int(program[0])
            sel = program == k
            got = single.call(p[sel], channel=channel[sel], flavour=flavour[sel], random=random[sel], offset=0, pad=0)
            self.assertTrue(same(got, libraries[k].call(p[sel], random=random[sel])))
            # without channel and flavour: channel 0, flavour 0
            k0 = per["channels"][0]["flavor_libraries"][0]
            self.assertTrue(same(single.call(p[:20], random=random[:20]), libraries[k0].call(p[:20], random=random[:20])))
            for lib in (*libraries, single):
                lib.close()

    def test_several_flavours_per_channel(self):
        """pp_3j: 4 channels, 53 programs, up to 107 flavours a channel"""
        if "pp_3j" not in SETS:
            self.skipTest("no pp_3j")
        for (device, precision) in targets()[:3]:
            self.check("pp_3j", device, precision)

    def test_several_channels(self):
        """gg_3g: 4 channels of one flavour; every device and precision of this machine"""
        if "gg_3g" not in SETS:
            self.skipTest("no gg_3g")
        for (device, precision) in targets():
            self.check("gg_3g", device, precision, events=150)


@unittest.skipUnless(SETS and HAVE_SYMJIT and HAVE_CC and "gg_3g" in SETS, "no corpus, symjit >= 2.31.2, cc or gg_3g")
class Interface(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        export, m = SETS["gg_3g"]
        cls.table = build(export, m, cls.tmp.name, "cpu", single=True)
        cls.path = Path(cls.tmp.name) / cls.table["libraries"][0]["path"]
        cls.export = json.loads(Path(export).read_text())

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_only_the_umami_functions_are_exported(self):
        if sys.platform == "darwin":
            names = subprocess.run(["nm", "-gU", str(self.path)], capture_output=True, text=True, check=True).stdout
            exported = {line.split()[-1].lstrip("_") for line in names.splitlines() if line.strip()}
        else:
            names = subprocess.run(["nm", "-D", "--defined-only", str(self.path)], capture_output=True, text=True,
                                   check=True).stdout
            exported = {line.split()[-1] for line in names.splitlines() if line.strip()}
        self.assertEqual(exported, set(umami.UMAMI_FUNCTIONS))

    def test_unknown_channel_or_flavour_is_refused(self):
        lib = Library(self.path)
        p = momenta(np.random.default_rng(1), 4, int(self.table["particle_count"]))
        channels = len(self.table["channels"])
        self.assertEqual(lib.status(p, channel=[0, 1, channels, 0])[0], UMAMI_ERROR)
        self.assertEqual(lib.status(p, channel=[0, 0, 0, 0], flavour=[0, 1, 0, 0])[0], UMAMI_ERROR)
        self.assertEqual(lib.status(p, channel=[0, 0, 0, 0], flavour=[0, -1, 0, 0])[0], UMAMI_ERROR)
        self.assertEqual(lib.status(p, channel=[0, 1, 2, 3])[0], 0)
        lib.close()

    def test_parameters(self):
        lib = Library(self.path)
        so, h = lib.so, lib.handle
        so.umami_set_parameter.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_double, ctypes.c_double]
        so.umami_get_parameter.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.POINTER(ctypes.c_double),
                                           ctypes.POINTER(ctypes.c_double)]
        (name, value) = umami.export_parameters(self.export)[0]
        self.assertEqual(so.umami_set_parameter(h, name.encode(), value.real, value.imag), 0)
        self.assertEqual(so.umami_set_parameter(h, name.encode(), value.real * 1.5 + 1.0, value.imag), UMAMI_ERROR)
        self.assertEqual(so.umami_set_parameter(h, b"no_such_parameter", 1.0, 0.0), UMAMI_ERROR_UNKNOWN_PARAMETER)
        re_, im = ctypes.c_double(), ctypes.c_double()
        self.assertEqual(so.umami_get_parameter(h, name.encode(), ctypes.byref(re_), ctypes.byref(im)), 0)
        self.assertEqual((re_.value, im.value), (value.real, value.imag))
        lib.close()


# the corpus's gg_3g artifact (its stock bundle): the folder of its API/umami/metadata.json
ARTIFACT = Path(SETS["gg_3g"][1]["metadata"]).parents[2] if "gg_3g" in SETS else Path("/nonexistent")


def tree(folder):
    """{relative path: bytes} of a folder's files"""
    folder = Path(folder)
    return {str(f.relative_to(folder)): f.read_bytes() for f in sorted(folder.rglob("*")) if f.is_file()}


@unittest.skipUnless((ARTIFACT / "API" / "umami" / "Makefile").is_file() and shutil.which("make"),
                     "no corpus artifact (gg_3g) or make")
class Replace(unittest.TestCase):
    """replace_lib and restore_lib on a copy of an artifact, the build itself mocked (a stand-in library): the
    stock bundle kept whole and brought back, the Makefile's copy under the stock name, the stale copy deleted"""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.artifact = Path(self.tmp.name).resolve() / "gg_3g"   # resolved, as replace_lib's (macOS: /private/var)
        shutil.copytree(ARTIFACT, self.artifact)
        self.stock = tree(self.artifact / "API" / "umami")
        self.calls = []

        def compile_umami(a, folder=None, parameters=None, force=False, toolchain=None, optimize=True, **options):
            o = _options.resolve_options(**options)
            (device, precision) = _options.former_names(o)
            self.calls.append((a.provider, Path(folder), device, precision, parameters, o.single))
            Path(folder).mkdir(parents=True, exist_ok=True)
            (Path(folder) / "libumami.so").write_bytes(b"pacrunner " + device.encode())
        from unittest import mock
        from pacrunner import _artifacts
        self.patch = mock.patch.object(_artifacts.Artifact, "compile_umami", compile_umami)
        self.patch.start()

    def tearDown(self):
        self.patch.stop()
        self.tmp.cleanup()

    def test_replace_and_restore(self):
        from pacrunner import _replace, replace_lib, restore_lib
        from pacrunner._artifacts import Artifact
        umami = self.artifact / "API" / "umami"
        stale = self.artifact.parent / ".pyamplicol-api-build" / "gg_3g" / "umami" / "libumami.so"
        stale.parent.mkdir(parents=True)
        stale.write_bytes(b"the stock library, built before")
        (r,) = replace_lib(self.artifact, "cpu-straight")
        self.assertEqual(self.calls, [("p0", umami / "pacrunner" / "p0", "cpu", "f64", None, True)])
        self.assertEqual(r["removed"], [str(stale)])
        self.assertTrue(_replace.replaced(self.artifact))
        self.assertEqual(tree(self.artifact / "API" / "umami.stock"), self.stock)   # kept whole
        self.assertEqual(sorted(f.name for f in umami.iterdir()), ["Makefile", "metadata.json", "pacrunner"])
        self.assertEqual((umami / "metadata.json").read_bytes(), self.stock["metadata.json"])
        mark = json.loads((umami / "pacrunner" / "replace.json").read_text())
        self.assertEqual((mark["options"]["compiler"], mark["providers"]["p0"]["library"]), ("cc", "libumami.so"))
        # the Makefile: `make shared` as MadGraph7 runs it, and with the default BUILD_DIR
        build = Path(self.tmp.name) / "build"
        subprocess.run(["make", "-s", "-C", str(umami), "shared", f"BUILD_DIR={build}", "RUSTICOL_CONFIG=unused"],
                       check=True)
        self.assertEqual((build / "libumami.so").read_bytes(), b"pacrunner cpu")
        subprocess.run(["make", "-s", "-C", str(umami), "shared"], check=True)
        self.assertEqual(stale.read_bytes(), b"pacrunner cpu")
        # the stock library is built from umami.stock meanwhile
        a = Artifact(self.artifact)
        self.assertEqual(a.stock_umami, self.artifact / "API" / "umami.stock")
        self.assertEqual(a.stock_library_path.parent.name, "umami.stock")
        # again (another device): the stock bundle stays as it was
        (r,) = replace_lib(self.artifact, "cpu-jit" if DEVICES else "cpu-straight", force=True)
        self.assertEqual(r["removed"], [str(stale)])   # the first library's copy
        self.assertEqual(tree(self.artifact / "API" / "umami.stock"), self.stock)
        subprocess.run(["make", "-s", "-C", str(umami), "shared"], check=True)
        (r,) = restore_lib(self.artifact)
        self.assertEqual(r["removed"], [str(stale)])   # PacRunner's copy, from the make above
        self.assertEqual(tree(umami), self.stock)
        self.assertFalse((self.artifact / "API" / "umami.stock").exists())
        self.assertEqual(Artifact(self.artifact).stock_umami, umami)
        with self.assertRaises(_env.PacRunnerError):
            restore_lib(self.artifact)

    def test_defaults(self):
        from pacrunner import replace_lib
        (r,) = replace_lib(self.artifact)
        best = _options.resolve(single=True)   # the machine's SIMD kernels, or C: straight-line, f64
        self.assertEqual((best.vm, best.precision, best.compiler), (False, "f64", "symjit" if DEVICES else "cc"))
        self.assertEqual((r["build"], r["precision"]), (best.name, "f64"))
        mark = json.loads((self.artifact / "API" / "umami" / "pacrunner" / "replace.json").read_text())
        self.assertEqual(mark["options"], best.as_dict())
        self.assertEqual(self.calls[-1][2:4], _options.former_names(best))
        replace_lib(self.artifact, "cpu-straight", fused=False)
        self.assertEqual(self.calls[-1][2:4], ("cpu", "f64"))
        if DEVICES:
            replace_lib(self.artifact, precision="mixed")
            self.assertEqual(self.calls[-1][2:4], (_env.simd_device(), "split"))
            for (device, precision) in (("simd", "split"), ("cpu-jit", "f64")):   # the former argument, its defaults
                with self.assertWarns(DeprecationWarning) as w:
                    replace_lib(self.artifact, device=device)
                self.assertEqual(w.filename, __file__)
                self.assertEqual(self.calls[-1][2:4], (_env.device_name(device), precision))

    def test_generated_again(self):
        """a replacement keeps the stock bundle once; after the artifact's bundle is generated again (a stock
        API/umami), the next replacement keeps the new one"""
        from pacrunner import replace_lib, restore_lib
        umami, stock = self.artifact / "API" / "umami", self.artifact / "API" / "umami.stock"
        replace_lib(self.artifact, "cpu-straight")
        replace_lib(self.artifact, "cpu-straight", force=True)
        self.assertEqual(tree(stock), self.stock)                     # the second kept it as it was
        shutil.rmtree(umami)                                          # generated again: a newer stock bundle
        shutil.copytree(stock, umami)
        (umami / "umami.c").write_text("/* generated again */\n")
        newer = tree(umami)
        replace_lib(self.artifact, "cpu-straight")
        self.assertEqual(tree(stock), newer)
        self.assertEqual(sorted(f.name for f in umami.iterdir()), ["Makefile", "metadata.json", "pacrunner"])
        restore_lib(self.artifact)
        self.assertEqual(tree(umami), newer)

    def test_refusals(self):
        from pacrunner import replace_lib
        with self.assertRaises(_env.PacRunnerError):
            replace_lib(self.artifact, "cuda")
        with self.assertRaisesRegex(_env.PacRunnerError, "single"):
            replace_lib(self.artifact, single=False)
        with self.assertRaises(_env.PacRunnerError):   # no VM in a single library
            replace_lib(self.artifact, "cpu-cc")
        with self.assertRaises(_env.PacRunnerError):
            replace_lib(self.artifact, vm=True)
        with self.assertRaises(_env.PacRunnerError):   # a param card outside an mg7 output
            replace_lib(self.artifact, param_card=str(self.artifact / "artifact.json"))
        with self.assertRaises(_env.PacRunnerError):
            replace_lib(self.tmp.name)
        self.assertEqual(tree(self.artifact / "API" / "umami"), self.stock)   # nothing changed

    def test_command_line(self):
        from pacrunner.__main__ import main
        self.assertEqual(main(["--replace-lib", str(self.artifact), "--profile", "cpu-straight", "--no-fused", "--cc", "cc"]), 0)
        self.assertEqual(self.calls[-1][2:4], ("cpu", "f64"))
        self.assertEqual(main(["--replace-lib", str(self.artifact)]), 0)
        self.assertTrue((self.artifact / "API" / "umami.stock").is_dir())
        self.assertEqual(main(["--restore-lib", str(self.artifact)]), 0)
        self.assertEqual(tree(self.artifact / "API" / "umami"), self.stock)
        self.assertEqual(main(["--restore-lib", str(self.artifact)]), 1)


class Units(unittest.TestCase):
    def test_devices_refused(self):
        for kw in ({"device": "cuda"}, {"device": "metal"}, {"device": "cpu", "interpreter": True}):
            with self.subTest(**kw), self.assertRaises(umami.UmamiError):
                umami.umami_libraries("no-export.json", "no-metadata.json", "unused", single=True, **kw)

    def test_program_names(self):
        runner = ("const double scales[] = {\n};\nstatic const int outputs1[] = {0};\nvoid adapter_k1(double *out) {\n}\n"
                  "void forms(double *p, const double *momenta) {\n}\nint run(double *out, double *p, const double *m) {\n")
        h = umami.single_names_h("pac_p0003", runner)
        for name in ("scales", "adapter_k1", "forms", "run", "umami_initialize", "pac_kernel_a"):
            self.assertIn(f"#define {name} pac_p0003_{name}\n", h)
        self.assertNotIn("outputs1", h)
        self.assertIn("#define PAC_PROGRAM_TABLE pac_p0003_program\n", h)


if __name__ == "__main__":
    unittest.main()
