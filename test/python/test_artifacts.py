"""pacrunner.Artifact: information, the producing pyAmpliCol, the stock runtime, export and compile.

    PACRUNNER_MADGRAPH7=~/MadGraph7 PACRUNNER_TEST_ARTIFACT=ARTIFACT PACRUNNER_PYAMPLICOL=PYTHON \
        python -m unittest discover -s test/python

PACRUNNER_TEST_ARTIFACT: a stand-alone LC artifact with its API bundle (`pyamplicol generate ...
--color-accuracy lc --emit-api-bundle`); PACRUNNER_PYAMPLICOL: the pyAmpliCol that generated it (a
python, or an install folder). The compile test builds the libraries (~15 s). The
tests of the producer check and the provider choice need nothing."""

import json
import os
import sys
import shutil
import tempfile
import unittest
from pathlib import Path

import numpy as np

from goldens import all_same_bits

import pacrunner
from pacrunner import _env, _options, _pyamplicol

ARTIFACT = os.environ.get("PACRUNNER_TEST_ARTIFACT")


def same(a, b):
    """bit for bit, +0 and -0 counted equal (goldens.zero_sign_blind)"""
    return all_same_bits(a, b)


def fake_artifact(revision="0" * 40, providers=("p0",)):
    """an artifact folder with the files Artifact reads, none of pyAmpliCol's payloads"""
    d = Path(tempfile.mkdtemp()) / "fake"
    (d / "API" / "umami").mkdir(parents=True)
    (d / "artifact.json").write_text(json.dumps({"artifact_id": "f" * 64, "producer": {"version": "9.9", "git_revision": revision},
                                                 "processes": [{"id": "fake", "expression": "a > b"}]}))
    meta = {"kind": "pyamplicol-umami-metadata", "provider": {"id": "p0", "particle_count": 2, "masses": [0.0, 0.0],
            "color_accuracy": "lc"}, "channels": [{"processes": [{}]}]}
    if len(providers) == 1:
        (d / "API" / "umami" / "metadata.json").write_text(json.dumps(meta))
    else:
        (d / "API" / "umami" / "metadata.json").write_text(json.dumps({"kind": "pyamplicol-umami-provider-index",
            "providers": [{"id": p, "metadata": f"metadata_{p}.json"} for p in providers]}))
        for p in providers:
            (d / "API" / "umami" / f"metadata_{p}.json").write_text(json.dumps(meta))
    return d


class Producer(unittest.TestCase):
    def test_an_unknown_revision_is_refused_with_the_way_out(self):
        a = pacrunner.Artifact(fake_artifact())
        with self.assertRaises(pacrunner.PacRunnerError) as e:
            a.pyamplicol()
        self.assertIn("no installation of that revision", str(e.exception))
        self.assertIn("PACRUNNER_PYAMPLICOL", str(e.exception))

    def test_a_provider_must_be_picked(self):
        d = fake_artifact(providers=("p0", "p1"))
        with self.assertRaises(pacrunner.PacRunnerError):
            pacrunner.Artifact(d)
        a = pacrunner.Artifact(d, provider="p1")
        self.assertEqual((a.provider, a.providers), ("p1", ["p0", "p1"]))

    def test_a_configured_installation_must_exist(self):
        old = pacrunner.CONFIG.pyamplicol
        try:
            pacrunner.configure(pyamplicol=tempfile.mkdtemp())
            with self.assertRaises(pacrunner.PacRunnerError):
                _pyamplicol.candidates()
        finally:
            pacrunner.CONFIG.pyamplicol = old


@unittest.skipUnless(ARTIFACT, "PACRUNNER_TEST_ARTIFACT not set")
class Artifact(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # a copy: the stock library and the libraries are built beside it
        cls.dir = Path(tempfile.mkdtemp())
        shutil.copytree(ARTIFACT, cls.dir / Path(ARTIFACT).name, symlinks=True)
        cls.a = pacrunner.Artifact(cls.dir / Path(ARTIFACT).name)

    def test_information(self):
        a = self.a
        self.assertEqual(a.producer_revision, a.pyamplicol().revision)
        self.assertEqual(len(a.masses), a.particle_count)
        self.assertGreaterEqual(a.channels, 1)
        self.assertTrue(all(a.flavours(c) >= 1 for c in range(a.channels)))
        points = a.validation_points()
        self.assertTrue(points and all(p.shape == (a.particle_count, 4) for _, p in points))
        # the model's name for it: "alpha_s" (pyAmpliCol's models), "aS" (UFO models, MadGraph7 outputs)
        self.assertIn(a.metadata["provider"].get("alpha_s_parameter", "alpha_s"), a.parameters)

    def test_compile_is_the_stock_library(self):
        a = self.a
        libs = {"folder": self.dir / "libs", "fused": False}   # unfused: the stock library's bits
        lib = a.compile("cpu-straight", **libs)
        self.assertEqual((lib.device, lib.channels), ("cpu", a.channels))
        self.assertEqual(lib.options, _options.resolve("cpu-straight", fused=False))
        momenta = np.stack([p for _, p in a.validation_points()])
        n = len(momenta)
        r = np.linspace(0.05, 0.95, n)
        for c in range(a.channels):
            stock, ours = a.runtime(c), lib.runtime(c, threads=1)
            for f in range(a.flavours(c)):
                s, o = stock(momenta, f, random_helicity=r), ours(momenta, f, random_helicity=r)
                for name in ("matrix_element", "color_index", "helicity_index"):
                    self.assertTrue(same(getattr(s, name), getattr(o, name)), f"channel {c} flavour {f}: {name}")
                for h in range(len(a.metadata["helicities"])):
                    self.assertTrue(same(stock(momenta, f, helicity=h).matrix_element,
                                         ours(momenta, f, helicity=h).matrix_element), f"helicity {h}")
        # the stock provider is a Provider too: one library, called with each flavour
        sp = a.stock()
        self.assertTrue(sp.stock and not lib.stock)
        self.assertEqual((sp.channels, sp.library_count, sp.device), (a.channels, 1, "cpu"))
        self.assertEqual([sp.flavours(c) for c in range(a.channels)], [a.flavours(c) for c in range(a.channels)])
        self.assertIsNone(sp.subprocess)
        self.assertIs(a.stock(), sp)   # built and loaded once
        for c in range(a.channels):
            self.assertTrue(same(sp.runtime(c)(momenta, 0).matrix_element, a.runtime(c)(momenta, 0).matrix_element))
            self.assertEqual(sp.flavor_arguments(c)["flavor_remap"], list(range(a.flavours(c))))
        # device="gpu" on macOS: the Metal libraries (mixed f32/df64), the stock library's values to
        # mixed precision
        if sys.platform == "darwin":
            gpu = a.compile("gpu", folder=self.dir / "libs-gpu")
            self.assertEqual((gpu.device, gpu.precision), ("metal", "mixed"))
            for c in range(a.channels):
                for f in range(a.flavours(c)):
                    want = a.runtime(c)(momenta, f, random_helicity=r).matrix_element
                    got = gpu.runtime(c)(momenta, f, random_helicity=r).matrix_element
                    self.assertLess(float(np.max(np.abs(got / want - 1))), 1e-4, f"metal: channel {c} flavour {f}")
        # the defaults (the fastest VM, fused), and compile as compile_umami with a profile's options
        for provider in (a.compile_umami(folder=self.dir / "default"), a.compile(folder=self.dir / "default")):
            self.assertEqual(provider.options, _options.resolve("cpu"))
        mixed = a.compile_umami(precision="mixed", folder=self.dir / "mixed") if _env.simd_devices() else None
        for (p, error) in ((provider, 1e-9), (mixed, 1e-3)):
            for c in range(a.channels if p else 0):
                for f in range(a.flavours(c)):
                    want = a.runtime(c)(momenta, f, random_helicity=r).matrix_element
                    got = p.runtime(c)(momenta, f, random_helicity=r).matrix_element
                    self.assertLess(float(np.max(np.abs(got / want - 1))), error, f"{p.options}: {c} {f}")
        # unchanged: the stamp skips the build; force rebuilds
        stamp = (self.dir / "libs" / "pacrunner-build.json").stat().st_mtime_ns
        a.compile("cpu-straight", **libs)
        self.assertEqual((self.dir / "libs" / "pacrunner-build.json").stat().st_mtime_ns, stamp)
        a.compile("cpu-straight", **libs, force=True)
        self.assertNotEqual((self.dir / "libs" / "pacrunner-build.json").stat().st_mtime_ns, stamp)


if __name__ == "__main__":
    unittest.main()
