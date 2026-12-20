"""Artifact.compile_umami and compile: every keyword reaches the builder, compile is compile_umami with a profile's
options, and the stamp keeps a folder only for the same build. No compiler: the builder and the export are stand-ins."""

import json
import tempfile
import unittest
import warnings
from pathlib import Path
from unittest import mock

from pacrunner import Artifact, PacRunnerError, _libraries, _mad, _options, umami


class Compile(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        a = self.a = Artifact.__new__(Artifact)
        a.path, a.provider, a.id, a.metadata_path = Path(self.tmp.name) / "zgg", "p0", "an-id", "metadata.json"
        self.built = []

        def build(export, metadata, folder, options, *, tools, optimize, quiet):
            self.built.append((options, tools, optimize, Path(folder)))
            (Path(folder) / "umami_pac.json").write_text(json.dumps({"options": options.as_dict()}))
        for target, name, value in ((umami, "build_libraries", build), (Artifact, "export", lambda a, path, parameters: path),
                                    (_libraries, "Provider", lambda folder: folder),
                                    (_options._env, "simd_devices", lambda: ("simd-avx2", "simd-avx512")),
                                    (_options.platform, "machine", lambda: "x86_64")):
            p = mock.patch.object(target, name, value)
            p.start()
            self.addCleanup(p.stop)
        p = mock.patch("pacrunner._artifacts.source_revision", lambda: "abc")   # not a dirty clone's: nothing kept
        p.start()
        self.addCleanup(p.stop)

    def test_defaults(self):
        folder = self.a.compile_umami()
        (options, tools, optimize, where) = self.built[0]
        self.assertEqual(options, _options.resolve("cpu"))
        self.assertEqual((tools, optimize), (umami.Tools(), True))
        self.assertEqual(folder, where)
        self.assertEqual(folder, Path(self.tmp.name) / ".pacrunner-build" / "zgg" / "p0-cpu")
        self.assertEqual(self.a.default_folder(), folder)

    def test_every_keyword_reaches_the_builder(self):
        toolchain = {"cc": "gcc", "cflags": "-O1", "nvcc": "/n", "nvflags": "-O2", "cuda_arch": "sm_90", "jobs": 2}
        self.a.compile_umami(backend="cuda", vm=False, precision="f64", fused=False, toolchain=toolchain,
                             runtime={"gpu_slots": 3, "gpu_memory": 1 << 20}, hierarchical=50, optimize=False)
        (options, tools, optimize, _) = self.built[0]
        self.assertEqual(options, _options.resolve("cuda-straight-f64", fused=False))
        self.assertEqual(tools, umami.Tools(**toolchain, gpu_slots=3, gpu_memory=1 << 20, hierarchical=50))
        self.assertFalse(optimize)

    def test_compile_is_compile_umami_with_the_profiles_options(self):
        for args, options in (((), {}), (("cuda",), {}), (("cpu", "mixed"), {}), (("simd",), {"fused": False}),
                              (("cpu",), {"single": True})):
            self.a.compile(*args, **options, force=True)
            self.a.compile_umami(**_options.profile_options(*(args or ("cpu",)), **options), force=True)
            self.assertEqual(*self.built[-2:])
        self.a.compile("cuda", toolchain={"cuda_arch": "sm_90"}, runtime={"gpu_slots": 1}, optimize=False)
        (_, tools, optimize, _) = self.built[-1]
        self.assertEqual((tools.cuda_arch, tools.gpu_slots, optimize), ("sm_90", 1, False))

    def test_the_former_arguments(self):
        for kw in ({"device": "cpu"}, {"device": "cuda", "precision": "mixed"}, {"interpreter": True}, {"fastmath": True},
                   {"device": "simd-split", "single": True}):
            with self.assertWarns(DeprecationWarning) as w:
                self.a.compile(**kw, force=True)
            self.assertEqual(w.filename, __file__)
            self.assertEqual(self.built[-1][0], _options.from_device(**{"device": "cpu", **kw}))
        with self.assertRaisesRegex(PacRunnerError, "one or the other"), self.assertWarns(DeprecationWarning):
            self.a.compile("cuda", device="cuda")
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            self.a.compile("cuda", "f64", force=True)

    def test_errors(self):
        for message, kw in (("toolchain gcc: cc, cflags", {"toolchain": {"gcc": "x"}}), ("runtime slots", {"runtime": {"slots": 1}}),
                            ("hierarchical is", {"hierarchical": 50}), ("precision 'f32'", {"precision": "f32"})):
            with self.assertRaisesRegex(PacRunnerError, message):
                self.a.compile_umami(**kw)
        with self.assertRaisesRegex(PacRunnerError, "profile '.*/libs'"):   # the folder was the first argument
            self.a.compile(Path(self.tmp.name) / "libs")
        self.assertEqual(self.built, [])

    def test_a_folder_is_kept_only_for_the_same_build(self):
        folder = Path(self.tmp.name) / "libs"
        base = dict(backend="cuda", vm=False)
        changes = ({}, {"vm": True}, {"precision": "f64"}, {"fused": False}, {"hierarchical": 20}, {"optimize": False},
                   {"parameters": {"aS": 0.1}}, {"toolchain": {"cuda_arch": "sm_90"}}, {"toolchain": {"nvflags": ("-O2",)}},
                   {"runtime": {"gpu_slots": 1}}, {"backend": "cpu"}, {"backend": "cpu", "simd": "avx2"},
                   {"backend": "cpu", "single": True}, {"vm": True, "madspace": "gpu"})
        for k, change in enumerate(changes, 1):
            for _ in range(2):   # built once, then kept
                self.a.compile_umami(**{**base, **change}, folder=folder)
                self.assertEqual(len(self.built), k, change)
        self.a.compile_umami(**{**base, **changes[-1]}, toolchain={"jobs": 3}, folder=folder)   # the same libraries
        self.assertEqual(len(self.built), len(changes))
        self.a.compile_umami(**{**base, **changes[-1]}, folder=folder, force=True)
        self.assertEqual(len(self.built), len(changes) + 1)

    def test_an_output(self):
        s = _mad.SubProcess.__new__(_mad.SubProcess)
        s.output, s.artifact, s.library_name = mock.Mock(path=Path(self.tmp.name)), self.a, "A1_p0"
        with mock.patch.object(_mad.SubProcess, "parameters", {"aS": 0.1}):
            folder = s.compile("cuda", toolchain={"cuda_arch": "sm_90"})
            self.assertEqual(folder, Path(self.tmp.name) / "lib" / "pacrunner-cuda" / "A1_p0")
            self.assertEqual(self.built[0][1].cuda_arch, "sm_90")
            self.assertEqual(s.compiled("cuda"), folder)
            self.assertEqual(s.compile_umami(backend="cuda"), folder)
            with self.assertRaisesRegex(PacRunnerError, "param card"):
                s.compile_umami(parameters={"aS": 0.2})
            with self.assertRaisesRegex(PacRunnerError, "not compiled"):
                s.compiled("cpu")


class Tables(unittest.TestCase):
    def test_a_table_gives_its_build_back(self):
        with mock.patch.object(_options._env, "simd_devices", lambda: ("simd-avx2", "simd-avx512")):
            for p in ("cpu-straight", "cpu-jit", "simd", "simd-avx2-mixed", "cuda-f64", "cuda", "cuda-provider", "cuda-straight"):
                o = _options.resolve(p)
                (device, precision) = _options.former_names(o)
                self.assertEqual(_options.from_table({"device": device, "precision": precision, "options": o.as_dict()}), o)
                old = _options.from_table({"device": device, "precision": precision})   # an older build's table
                self.assertEqual(_options.former_names(old), (device, precision))
                self.assertEqual((old.backend, old.vm, old.simd, old.madspace), (o.backend, o.vm, o.simd, o.madspace))

        self.assertIsNone(_options.from_table({"device": "cpu", "precision": "mixed"}))   # 0.8.1's experimental VM


if __name__ == "__main__":
    unittest.main()
