"""Artifact: a pyAmpliCol artifact folder (`pyamplicol generate`, or the one MadGraph7's [amplicol]
writes in an mg7 output).

    a = Artifact("artifacts/zgg")
    a.id, a.producer_version, a.processes, a.particle_count, a.masses, a.channels, a.flavours(0), a.parameters
    process, momenta = a.validation_points()[0]
    stock = a.runtime(channel=0)                                  # the stock UMAMI library (built once)
    provider = a.compile(device="cpu")                            # export + umami_libraries -> Provider
    stock(momenta[None], 0).matrix_element, provider.runtime(0)(momenta[None], 0).matrix_element

The export and the stock library's build use the pyAmpliCol installation that produced the artifact
(pacrunner._pyamplicol: found by its revision, or configure(pyamplicol=...)). An artifact may hold
several UMAMI providers (API/umami/metadata.json an index): pick one with `provider=`."""

import hashlib
import json
import os
import subprocess
from pathlib import Path

import numpy as np

from . import _env, _pyamplicol

STAMP = "pacrunner-build.json"


def _read(path):
    with open(path) as f:
        return json.load(f)


def _git_revision(folder):
    """this repository's revision, '+' when its Python or C sources (pacrunner/) differ from it (None
    without git)"""
    try:
        head = subprocess.run(["git", "-C", os.fspath(folder), "rev-parse", "HEAD"], capture_output=True, text=True,
                              check=True).stdout.strip()
        dirty = subprocess.run(["git", "-C", os.fspath(folder), "status", "--porcelain", "--", "pacrunner"],
                               capture_output=True, text=True, check=True).stdout.strip()
        return head + ("+" if dirty else "")
    except (OSError, subprocess.CalledProcessError):
        return None


def _sources_digest():
    """pacrunner's version and a hash of its Python and C sources (an installed copy, or a clone without git)"""
    from . import __version__
    h = hashlib.sha256()
    for f in sorted(p for p in _env.PACKAGE.rglob("*") if p.is_file() and "__pycache__" not in p.parts):
        h.update(f.relative_to(_env.PACKAGE).as_posix().encode() + b"\0" + f.read_bytes() + b"\0")
    return f"{__version__}:{h.hexdigest()[:16]}"


def source_revision():
    """what pacrunner's builds are stamped with: the clone's git revision ('+' when dirty: builds are not
    reused), else the version and a hash of the sources"""
    folder = _env.repository()
    return (_git_revision(folder) if folder is not None else None) or _sources_digest()


class Artifact:
    """A pyAmpliCol artifact, one of its UMAMI providers.

    path             the artifact folder
    id               its artifact id
    producer         artifact.json's producer (version, git_revision, ...)
    processes        [{"id", "expression", ...}]
    providers        the UMAMI providers' ids; provider: the one used here
    metadata         the provider's UMAMI metadata (API/umami/...)
    particle_count, masses, pdg_ids, color_accuracy, helicity_count, incoming_count, supports_alpha_s
    channels         the provider's UMAMI channels' count; flavours(channel): a channel's flavours
    parameters       the model's external parameters at their defaults ({name: real part})"""

    def __init__(self, path, provider=None):
        self.path = Path(path).expanduser().resolve()
        manifest = self.path / "artifact.json"
        if not manifest.is_file():
            raise _env.PacRunnerError(f"{self.path}: not a pyAmpliCol artifact (no artifact.json)")
        self.manifest = _read(manifest)
        self.id = self.manifest["artifact_id"]
        self.producer = self.manifest.get("producer", {})
        self.processes = self.manifest.get("processes", [])
        entries = self.provider_metadata(self.path)
        self.providers = list(entries)
        if provider is None:
            if len(entries) != 1:
                raise _env.PacRunnerError(f"{self.path}: {len(entries)} UMAMI providers {self.providers}: pick one, "
                                          "Artifact(path, provider=...)")
            provider = self.providers[0]
        if str(provider) not in entries:
            raise _env.PacRunnerError(f"{self.path}: no UMAMI provider {provider!r} (there are {self.providers})")
        self.provider = str(provider)
        self.metadata_path = entries[self.provider]
        self.metadata = _read(self.metadata_path)
        p = self.metadata["provider"]
        self.particle_count = int(p["particle_count"])
        self.masses = [float(m) for m in p["masses"]]
        self.color_accuracy = p.get("color_accuracy")
        self.helicity_count = p.get("helicity_count")
        self.incoming_count = p.get("incoming_count", 2)
        self.supports_alpha_s = bool(p.get("supports_alpha_s", False))
        self.pdg_ids = self.metadata.get("pdg_ids")
        self.channels = len(self.metadata["channels"])
        params = self.path / "model" / "parameters.json"
        self.parameters = {k: float(v[0] if isinstance(v, list) else v) for k, v in _read(params)["parameters"].items()} \
            if params.is_file() else {}
        self._stock_apis = {}
        self._stock_providers = {}   # parameters (JSON) -> the stock Provider
        self._producer = None        # the pyAmpliCol to export with, when not the one found (replace_lib: MadGraph7's)

    @staticmethod
    def provider_metadata(path):
        """{provider id: its UMAMI metadata path} of the artifact at `path`"""
        umami = Path(path) / "API" / "umami"
        if not (umami / "metadata.json").is_file():
            raise _env.PacRunnerError(f"{path}: no UMAMI bundle (API/umami/metadata.json): generate with the API "
                                      "bundle (pyamplicol generate --emit-api-bundle)")
        index = _read(umami / "metadata.json")
        if index.get("kind") == "pyamplicol-umami-provider-index":
            return {str(p.get("id", p.get("provider"))): umami / p["metadata"] for p in index["providers"]}
        return {str(index["provider"].get("id")): umami / "metadata.json"}

    def __repr__(self):
        names = ", ".join(p.get("expression") or p["id"] for p in self.processes[:3])
        return f"<Artifact {self.path} ({names}; provider {self.provider}, {self.color_accuracy}, {self.channels} channels)>"

    @property
    def producer_version(self):
        return self.producer.get("version")

    @property
    def producer_revision(self):
        return self.producer.get("git_revision")

    def flavours(self, channel):
        """the provider's flavours of `channel`"""
        if not 0 <= channel < self.channels:
            raise IndexError(f"UMAMI channel {channel}: there are {self.channels}")
        return len(self.metadata["channels"][channel]["processes"])

    def validation_points(self):
        """the saved phase-space points (API/validation_points.dat): [(process id, momenta[particle, 4])]"""
        path = self.path / "API" / "validation_points.dat"
        points = []
        with open(path) as f:
            if f.readline().strip() != "RUSTICOL_VALIDATION_POINTS_V1":
                raise _env.PacRunnerError(f"{path}: not a RUSTICOL_VALIDATION_POINTS_V1 file")
            for line in f:
                fields = line.split()
                if fields:
                    n = int(fields[1])
                    points.append((fields[0], np.array([float(x) for x in fields[2:2 + 4 * n]]).reshape(n, 4)))
        return points

    # ---- pyAmpliCol

    def pyamplicol(self, strict=True):
        """the pyAmpliCol installation that produced the artifact (pacrunner._pyamplicol); one set in _producer
        (replace_lib: MadGraph7's, which its check-pyamplicol accepts for the output) first"""
        if self._producer is not None:
            return self._producer
        return _pyamplicol.producer_of(self.path / "artifact.json", near=self.path, strict=strict)

    # ---- the stock library

    @property
    def stock_umami(self):
        """the folder of the stock UMAMI bundle: API/umami, or API/umami.stock where replace_lib put PacRunner's
        library in its place"""
        stock = self.path / "API" / "umami.stock"
        return stock if stock.is_dir() else self.path / "API" / "umami"

    @property
    def stock_library_path(self):
        """the stock UMAMI library of the provider (the bundle's Makefile puts it in the sibling
        .pyamplicol-api-build/<artifact>/umami; umami.stock when replace_lib replaced API/umami)"""
        build = self.path.parent / ".pyamplicol-api-build" / self.path.name / self.stock_umami.name
        name = "libumami.so" if len(self.providers) == 1 else f"libumami_{self.provider}.so"
        for suffix in (".so", ".dylib"):
            candidate = build / (Path(name).stem + suffix)
            if candidate.is_file():
                return candidate
        return build / name

    def build_stock_library(self, force=False):
        """the stock library built (`make` in API/umami, the producer's rusticol-config); returns its path"""
        lib = self.stock_library_path
        if lib.is_file() and not force:
            return lib
        producer = self.pyamplicol()
        env = producer.env()
        env["RUSTICOL_CONFIG"] = producer.rusticol_config
        r = subprocess.run(["make", "-s", "-C", os.fspath(self.stock_umami), f"BUILD_DIR={lib.parent}"], env=env,
                           capture_output=True, text=True)
        if r.returncode != 0:
            raise _env.PacRunnerError(f"{self.path}: building the stock UMAMI library failed:\n{(r.stderr or r.stdout)[-3000:]}")
        lib = self.stock_library_path
        if not lib.is_file():
            raise _env.PacRunnerError(f"{self.path}: make built no {lib}")
        return lib

    def stock(self, parameters=None):
        """the stock provider (pyAmpliCol's library, built once) as a Provider (stock=True), the model at
        `parameters` over the artifact's defaults"""
        from ._libraries import Provider
        key = json.dumps(parameters or {}, sort_keys=True)
        if key not in self._stock_providers:
            lib = self.build_stock_library()
            self._stock_providers[key] = Provider._stock(lib, self.path, self.particle_count,
                                                         [self.flavours(c) for c in range(self.channels)],
                                                         parameters, name=f"{self.path.name}_{self.provider}")
        return self._stock_providers[key]

    def runtime(self, channel=0, threads=None, parameters=None):
        """the stock provider's `channel` as a pacrunner.Runtime (on the CPU): stock(parameters).runtime"""
        return self.stock(parameters).runtime(channel, threads)

    # ---- the export and PacRunner's libraries

    def export(self, path=None, parameters=None):
        """the recurrence export (`pyamplicol export-recurrence`, with the producing pyAmpliCol) to `path`
        (default: export.json in the default library folder), the model at `parameters` (default: the
        artifact's); returns the path"""
        path = Path(path) if path is not None else self.default_folder() / "export.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        args = ["export-recurrence", self.path, "-o", path]
        if parameters:
            params = path.with_name(path.stem + ".parameters.json")
            params.write_text(json.dumps(dict(parameters), indent=1))
            args += ["--model-parameters", params]
        self.pyamplicol().run(*args)
        return path

    def default_folder(self, device="cpu", precision="f64", single=False):
        """where compile puts the libraries by default: <parent>/.pacrunner-build/<artifact>/<provider>-<device>[-<precision>]
        (-single: a single library)"""
        device, precision = _env.compile_target(device, precision)
        name = f"{self.provider}-{device}" + ("" if precision == "f64" else f"-{precision}") + ("-single" if single else "")
        return self.path.parent / ".pacrunner-build" / self.path.name / name

    def compile(self, folder=None, device="cpu", precision="f64", parameters=None, interpreter=False, force=False,
                single=False, fastmath=False):
        """PacRunner's UMAMI libraries of this provider: the export (export()), then umami_libraries
        (pacrunner.umami) into `folder` (default: default_folder()); returns the Provider. Skipped when
        `folder` holds libraries of the same artifact, provider, parameters, device, precision, pacrunner
        revision and symjit (its pacrunner-build.json), unless `force`. device: "cpu", "cpu-jit" (the CPU runner
        made by symjit: a SIMD device's kernel as scalar code, the cpu bits), a SIMD device ("simd-avx2", "simd-avx512",
        "simd-neon", "simd"), "cuda" (an NVIDIA GPU, a
        CPU provider), "metal" (an Apple GPU, a CPU provider, macOS; always mixed f32/df64), "gpu" (this
        system's: metal on macOS, cuda elsewhere), "cuda_provider" or its alias "cuda_full" (MadSpace's GPU
        runtime); precision "f64", "mixed" (a GPU device) or "split" (a SIMD device). single: one library for the
        provider (umami_libraries(..., single=True): the stock library's interface; cpu, cpu-jit, SIMD devices).
        fastmath: the C compiled with -ffp-contract=fast (umami_libraries): faster, not the same bits."""
        from .kernels import require_symjit, symjit_fingerprint
        from .umami import umami_libraries
        require_symjit()   # symjit >= 2.30, before the export
        _env.c_sources()   # and the C sources
        device, precision = _env.compile_target(device, precision)
        from ._libraries import Provider
        folder = Path(folder) if folder is not None else self.default_folder(device, precision, single)
        stamp = {"artifact_id": self.id, "provider": self.provider, "device": device, "precision": precision,
                 "single": bool(single),
                 "interpreter": bool(interpreter), "parameters": dict(sorted((parameters or {}).items())),
                 "pacrunner": source_revision(), "symjit": symjit_fingerprint()}   # the kernels' C
        if fastmath:
            stamp["fastmath"] = True
        if not force and (folder / "umami_pac.json").is_file() and (folder / STAMP).is_file():
            if _read(folder / STAMP) == stamp and stamp["pacrunner"] is not None and not stamp["pacrunner"].endswith("+"):
                return Provider(folder)
        folder.mkdir(parents=True, exist_ok=True)
        (folder / STAMP).unlink(missing_ok=True)
        export = self.export(folder / "export.json", parameters)
        umami_libraries(export, self.metadata_path, folder, device=device, precision=precision, interpreter=interpreter,
                        quiet=True, single=single, fastmath=bool(fastmath))
        (folder / STAMP).write_text(json.dumps(stamp, indent=1))
        return Provider(folder)
