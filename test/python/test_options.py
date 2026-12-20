"""pacrunner._options: the build options, their defaults on each kind of machine, the profiles, the errors."""

import os
import unittest
from contextlib import contextmanager
from unittest import mock

from pacrunner import PacRunnerError, _env, _options
from pacrunner._options import BuildOptions, PROFILE_ALIASES, PROFILES, from_device, resolve

# machine: (platform.machine(), sys.platform, the SIMD devices)
MACHINES = {
    "avx512": ("x86_64", "linux", ("simd-avx2", "simd-avx512")),
    "avx2": ("x86_64", "linux", ("simd-avx2",)),
    "old-x86": ("x86_64", "linux", ()),
    "pi": ("aarch64", "linux", ("simd-neon",)),
    "mac": ("arm64", "darwin", ("simd-neon",)),
    "riscv": ("riscv64", "linux", ()),
}


@contextmanager
def machine(name):
    arch, system, simd = MACHINES[name]
    with mock.patch("platform.machine", lambda: arch), mock.patch("sys.platform", system), \
            mock.patch.object(_env, "simd_devices", lambda: simd):
        yield


def build(backend="cpu", madspace="cpu", vm=True, compiler="cc", simd=False, precision="f64", fused=True, single=False):
    return BuildOptions(backend, madspace, vm, compiler, simd, precision, fused, single)


class Defaults(unittest.TestCase):
    def test_the_cpu_default_is_the_fastest_vm_in_f64(self):
        for m, compiler, simd in (("avx512", "asm", "avx512"), ("avx2", "asm", "avx2"), ("old-x86", "asm", False),
                                  ("pi", "asm", "neon"), ("mac", "asm", "neon"), ("riscv", "cc", False)):
            with self.subTest(m), machine(m):
                self.assertEqual(resolve(), build(compiler=compiler, simd=simd))

    def test_the_gpu_default_is_the_mixed_vm(self):
        with machine("avx512"):
            self.assertEqual(resolve("cuda"), build("cuda", precision="mixed"))
            self.assertEqual(resolve("cuda-provider"), build("cuda", "gpu", precision="mixed"))
            self.assertEqual(resolve("gpu"), resolve("cuda"))
            self.assertEqual(resolve("cuda", "f64"), resolve("cuda-f64"))
            self.assertEqual(resolve("cuda", "f64").precision, "f64")
        with machine("mac"):
            self.assertEqual(resolve("metal"), build("metal", precision="mixed"))
            self.assertEqual(resolve("gpu"), resolve("metal"))

    def test_a_single_library_is_the_fastest_straight_line_code(self):
        for m, compiler, simd in (("avx512", "symjit", "avx512"), ("mac", "symjit", "neon"), ("riscv", "cc", False)):
            with self.subTest(m), machine(m):
                self.assertEqual(resolve(single=True), build(vm=False, compiler=compiler, simd=simd, single=True))

    def test_none_is_the_default(self):
        with machine("avx512"):
            self.assertEqual(resolve("simd", None, vm=None, simd=None, fused=None), resolve("simd"))

    def test_no_environment_variable_changes_a_build(self):
        names = ("PACRUNNER_UIR_ASM", "PACRUNNER_UIR_FUSED", "PACRUNNER_UIR_FCMLA", "PACRUNNER_UIR_INLINE",
                 "PACRUNNER_UIR_MIXED_C", "PACRUNNER_UIR_MIXED_KERNELS", "PACRUNNER_HIERARCHICAL", "PACRUNNER_SIMD_LIB")
        with machine("avx512"):
            before = {p: resolve(p) for p in ("cpu", "cpu-mixed", "cpu-cc", "simd", "cuda")}
            for value in ("1", "avx2", "lib"):
                with mock.patch.dict(os.environ, {n: value for n in names}):
                    self.assertEqual({p: resolve(p) for p in before}, before)


class Profiles(unittest.TestCase):
    def test_every_profile_resolves_somewhere(self):
        made = set()
        for m in MACHINES:
            with machine(m):
                for p in PROFILES:
                    try:
                        resolve(p)
                        made.add(p)
                    except PacRunnerError:
                        pass
        self.assertEqual(made, set(PROFILES))

    def test_aliases(self):
        for m in ("avx512", "mac"):
            with machine(m):
                for alias, name in PROFILE_ALIASES.items():
                    self.assertNotIn(alias, PROFILES)
                    try:
                        want = resolve(name)
                    except PacRunnerError:
                        continue
                    self.assertEqual(resolve(alias), want)

    def test_named_builds(self):
        with machine("avx512"):
            for p, want in {
                "cpu-scalar": build(compiler="asm"),
                "cpu-asm": build(compiler="asm"),
                "cpu-cc": build(),
                "cpu-straight": build(vm=False),
                "cpu-jit": build(vm=False, compiler="symjit"),
                "simd": build(vm=False, compiler="symjit", simd="avx512"),
                "simd-avx2-split": build(vm=False, compiler="symjit", simd="avx2", precision="mixed"),
                "vm-avx2-mixed": build(compiler="asm", simd="avx2", precision="mixed"),
                "cuda-straight": build("cuda", vm=False, precision="mixed"),
            }.items():
                with self.subTest(p):
                    self.assertEqual(resolve(p), want)

    def test_options_override_the_profile(self):
        with machine("avx512"):
            self.assertEqual(resolve("cpu", "mixed"), resolve("vm-avx512-mixed"))
            self.assertEqual(resolve("cpu", "split"), resolve("cpu-mixed"))
            self.assertEqual(resolve("cpu", vm=False), resolve("simd"))
            self.assertEqual(resolve("simd", simd="avx2"), resolve("simd-avx2"))
            self.assertFalse(resolve("cuda", fused=False).fused)


class Names(unittest.TestCase):
    def test_names(self):
        with machine("avx512"):
            for args, options, name in ((("cpu",), {}, "cpu"), (("vm-avx512",), {}, "cpu"), (("cpu", "mixed"), {}, "cpu-mixed"),
                                        (("simd-avx512",), {}, "simd"), (("simd-avx2",), {}, "simd-avx2"),
                                        (("cpu",), {"fused": False}, "cpu-unfused"), (("cpu",), {"single": True}, "simd-single"),
                                        (("cuda",), {}, "cuda"), (("cuda", "f64"), {}, "cuda-f64")):
                self.assertEqual(resolve(*args, **options).name, name)

    def test_different_builds_have_different_names(self):
        for m in MACHINES:
            with machine(m):
                builds = set()
                for p in PROFILES:
                    for fused in (True, False):
                        for single in (True, False):
                            try:
                                builds.add(resolve(p, fused=fused, single=single))
                            except PacRunnerError:
                                pass
                self.assertEqual(len({b.name for b in builds}), len(builds), m)

    def test_a_build_of_another_machine(self):
        with machine("mac"):
            self.assertRegex(build(compiler="asm", simd="avx512").name, r"^custom-[0-9a-f]{8}$")


class Errors(unittest.TestCase):
    def refused(self, message, *args, on="avx512", **options):
        with self.subTest(args=args, on=on, **options), machine(on):
            with self.assertRaisesRegex(PacRunnerError, message):
                resolve(*args, **options)

    def test_values(self):
        self.refused("profile 'gpu9'", "gpu9")
        self.refused("unknown build options interpreter", interpreter=True)
        self.refused("backend 'tpu'", backend="tpu")
        self.refused("madspace 'cuda'", madspace="cuda")
        self.refused("compiler 'gcc'", compiler="gcc")
        self.refused("simd 'sse'", simd="sse")
        self.refused("precision 'f32'", "cpu", "f32")
        self.refused("vm 'yes'", vm="yes")
        self.refused("fused 1", fused=1)

    def test_combinations(self):
        self.refused("single=True is a CPU build", "cuda", single=True)
        self.refused("single=True is straight-line", "cpu", vm=True, single=True)
        self.refused("madspace='gpu' needs backend='cuda'", madspace="gpu")
        self.refused("compiler 'asm' is a CPU build's", "cuda", compiler="asm")
        self.refused("simd=True is a CPU build's", "cuda", simd=True)
        self.refused("madspace='gpu' is the VM's", "cuda-provider", vm=False)
        self.refused("Metal has no f64", "metal", "f64", on="mac")
        self.refused("compiler 'asm' is the VM's", vm=False, compiler="asm")
        self.refused("compiler 'symjit' makes straight-line code", compiler="symjit")
        self.refused("needs compiler='asm'", "cpu-cc", simd=True)
        self.refused("needs compiler='symjit'", "cpu-straight", simd="avx2")
        for p in ("cpu-scalar", "cpu-cc", "cpu-straight", "cpu-jit"):
            self.refused("precision 'mixed' on the CPU is a SIMD build's", p, "mixed")

    def test_machines(self):
        self.refused("macOS only", "metal")
        self.refused("simd 'neon' does not build", "simd-neon")
        self.refused("simd 'avx512' does not build.*it has: avx2", "vm-avx512", on="avx2")
        self.refused("no SIMD build", "vm-simd", on="old-x86")
        self.refused("symjit's kernels do not build", "cpu-jit", on="riscv")
        self.refused("no assembly VM", "cpu-asm", on="riscv")
        self.refused("precision 'mixed' on the CPU", "cpu", "mixed", on="riscv")


class FormerDevices(unittest.TestCase):
    def test_a_device_is_the_build_it_made(self):
        with machine("avx512"):
            straight = build(vm=False, fused=False)
            simd = build(vm=False, compiler="symjit", simd="avx512", fused=False)
            self.assertEqual(from_device("cpu"), straight)
            self.assertNotEqual(from_device("cpu"), resolve("cpu"))
            self.assertEqual(from_device("cpu", fastmath=True), build(vm=False))
            self.assertEqual(from_device("cpu", interpreter=True), build(fused=False))
            self.assertEqual(from_device("cpu", single=True), build(vm=False, fused=False, single=True))
            self.assertEqual(from_device("simd"), simd)
            self.assertEqual(from_device("simd-split"), from_device("simd-avx512", "mixed"))
            self.assertEqual(from_device("cuda"), build("cuda", fused=False))            # f64: unfused
            self.assertEqual(from_device("cuda", "mixed"), build("cuda", precision="mixed"))   # nvcc contracts
            self.assertFalse(from_device("cuda", "mixed", fmad=False).fused)
            self.assertEqual(from_device("cuda_full", "mixed"), resolve("cuda-provider"))
        with machine("mac"):
            self.assertEqual(from_device("metal"), build("metal", precision="mixed", fused=False))

    def test_every_device_is_covered(self):
        self.assertEqual(set(_options.DEVICE_BUILDS), set(_env.DEVICES))

    def test_a_library_built_elsewhere(self):
        with machine("mac"):
            with self.assertRaises(PacRunnerError):
                from_device("simd-avx512")
            self.assertEqual(from_device("simd-avx512", here=False).simd, "avx512")
        with machine("avx512"):
            self.assertEqual(from_device("metal", here=False).backend, "metal")


if __name__ == "__main__":
    unittest.main()
