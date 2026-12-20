"""replace_lib: PacRunner's single library in place of pyAmpliCol's stock UMAMI library, with no change to
pyAmpliCol or MadGraph7.

pyAmpliCol's API bundle (an artifact's API/umami) builds the stock library with `make shared`, into BUILD_DIR;
MadGraph7's [amplicol] subprocesses build theirs with it (SubProcesses/<name>/makefile: make -C
lc/API/umami shared BUILD_DIR=..., then a copy to lib/libamplicol_<name>_<provider>.so). replace_lib puts
PacRunner's single library (compile(..., single=True): one library for every channel and flavour of
the provider, the stock library's interface) in its place:

    import pacrunner
    pacrunner.replace_lib("OUTPUT/SubProcesses/A1_pp_jjj/lc")        # an artifact,
    pacrunner.replace_lib("OUTPUT", precision="mixed")                        # or every one of an output
    pacrunner.restore_lib("OUTPUT")                                            # the stock bundle back

or from the shell: python -m pacrunner --replace-lib PATH [--profile NAME] [--precision P] [--param-card F] ... (default: this
machine's fastest straight-line code, its SIMD kernels in f64; C where it has none),
python -m pacrunner --restore-lib PATH.

For each provider of the artifact, replace_lib
  1. builds the single library in API/umami/pacrunner/<provider> (Artifact.compile_umami, single=True), from the
     recurrence export (in an mg7 output with MadGraph7's pyAmpliCol, once the output's check-pyamplicol accepts
     it, as for the stock library) at the model parameters: those of `parameters`, else of the param card (`param_card`,
     else Cards/param_card.dat of the mg7 output holding the artifact: what MadGraph7 sets), else the
     artifact's defaults;
  2. keeps the stock bundle whole in API/umami.stock (when API/umami holds one: the first time, or after the
     artifact was generated again; a later replace_lib keeps it), leaves only the metadata in API/umami
     (pacrunner, pyAmpliCol and MadGraph7 read it) and writes a Makefile whose `shared` (and `all`) copies
     the single library to BUILD_DIR under the stock library's name (default BUILD_DIR as the stock
     Makefile's), and pacrunner/replace.json (what was built);
  3. deletes the copies of the stock library that a build would otherwise reuse: in the default BUILD_DIR,
     and in an mg7 output its SubProcesses/<name>/build/lc and lib/libamplicol_<name>_<provider>.so
     (MadGraph7 builds the libraries only when that file is missing): the next generate_events copies
     PacRunner's library in.

restore_lib moves API/umami.stock back to API/umami (PacRunner's build goes) and deletes the same copies.
Artifact.stock() and the like build the stock library from API/umami.stock meanwhile.

The library carries the export's model parameters and refuses others (umami_set_parameter): after a change
to the param card, replace_lib again. The builds are the CPU's straight-line ones ("simd", "simd-avx2", "cpu-jit",
"cpu-straight", ...; a GPU build runs through Provider.run). The default is the building machine's best instruction set
(AVX-512 where the CPU has it): a library runs only where the CPU has it (umami_initialize refuses it elsewhere), so
build on the machines that run it, or name the instruction set (simd="avx2")."""

import json
import os
import shutil
import subprocess
from pathlib import Path

from . import _env, _options
from ._artifacts import Artifact, source_revision

STOCK = "umami.stock"          # API/<this>: the stock bundle, kept
FOLDER = "pacrunner"           # API/umami/<this>/<provider>: PacRunner's builds
MARK = "replace.json"          # API/umami/pacrunner/<this>: what replace_lib built

MAKEFILE = """\
# PacRunner's single UMAMI library in place of pyAmpliCol's stock one (python -m pacrunner --replace-lib;
# the stock bundle is ../umami.stock, python -m pacrunner --restore-lib puts it back). `make shared`
# copies the prebuilt library to BUILD_DIR under the stock library's name, as the stock Makefile builds it.
ARTIFACT_DIR := $(shell cd ../.. && pwd -P)
BUILD_DIR ?= $(shell dirname "$(ARTIFACT_DIR)")/.pyamplicol-api-build/$(shell basename "$(ARTIFACT_DIR)")/umami

.PHONY: all shared clean
all shared:
\tmkdir -p "$(BUILD_DIR)"
%(copies)s
clean:
\trm -rf "$(BUILD_DIR)"
"""


def artifacts_of(path) -> list:
    """the artifacts `path` names: an artifact (artifact.json), or every [amplicol] artifact of an mg7 output
    (SubProcesses/*/lc)"""
    p = Path(path).expanduser().resolve()
    if (p / "artifact.json").is_file():
        return [p]
    if (p / "bin" / "generate_events").is_file():
        found = sorted(d for d in (p / "SubProcesses").glob("*/lc") if (d / "artifact.json").is_file())
        if found:
            return found
        raise _env.PacRunnerError(f"{p}: an mg7 output without [amplicol] artifacts (SubProcesses/*/lc)")
    raise _env.PacRunnerError(f"{p}: neither a pyAmpliCol artifact (artifact.json) nor an mg7 output "
                              "(bin/generate_events)")


def replaced(artifact) -> bool:
    """whether replace_lib replaced the artifact's stock library"""
    return (Path(artifact) / "API" / STOCK).is_dir()


def is_ours(umami: Path) -> bool:
    """whether API/umami is replace_lib's (its Makefile copies PacRunner's library), not a stock bundle"""
    makefile = umami / "Makefile"
    return makefile.is_file() and makefile.read_text(errors="replace").startswith(MAKEFILE.splitlines()[0])


def _metadata_names(umami: Path) -> set:
    """the bundle's metadata files (metadata.json, and a provider index's metadata files)"""
    names = {"metadata.json"}
    index = json.loads((umami / "metadata.json").read_text())
    if index.get("kind") == "pyamplicol-umami-provider-index":
        names |= {Path(p["metadata"]).parts[0] for p in index["providers"]}
    return names


def _subprocess(path: Path, output, provider):
    """the mg7 SubProcess of the artifact at `path` with `provider` (None outside an mg7 output)"""
    if output is None:
        return None
    from ._mad import Output
    return Output(output).subprocess(path.parent.name, provider)


def _stale(path: Path, output, libraries: dict) -> list:
    """the copies of a provider library a build would reuse: the default BUILD_DIR's and, in an mg7 output, the
    subprocess build's and lib/libamplicol_<name>_<provider>.so ({provider: the library's name})"""
    files = [path.parent / ".pyamplicol-api-build" / path.name / "umami" / lib for lib in libraries.values()]
    if output is not None:
        files += [path.parent / "build" / "lc" / lib for lib in libraries.values()]
        files += [_subprocess(path, output, p).stock_library_path for p in libraries]
    return [f for f in files if f.is_file()]


def _mg7_pyamplicol(output: Path):
    """the pyAmpliCol of an mg7 output's MadGraph7 (MADGRAPH7/pyamplicol/install), the one MadGraph7 builds the
    [amplicol] libraries with, once the output's check-pyamplicol accepts it (as MadGraph7 checks before a build:
    the source it was generated with); the export is made with it, as the stock library is built"""
    from . import _pyamplicol
    check = output / "SubProcesses" / "check-pyamplicol"
    if check.is_file():
        env = dict(os.environ)
        env.setdefault("XDG_RUNTIME_DIR", os.path.expanduser("~/.cache/xdg-runtime"))
        r = subprocess.run([os.fspath(check)], cwd=check.parent, env=env, capture_output=True, text=True)
        if r.returncode != 0:
            raise _env.PacRunnerError(f"{output}: MadGraph7's check-pyamplicol refuses its pyAmpliCol (MadGraph7 would "
                                      f"not build the libraries either):\n{(r.stderr or r.stdout).strip()[-2000:]}")
    install = Path(_env.madgraph7_of_output(output)) / "pyamplicol" / "install"
    p = _pyamplicol.from_folder(install)
    if p is None:
        raise _env.PacRunnerError(f"{output}: no pyAmpliCol in {install} (MadGraph7's `install pyamplicol`)")
    return p


def single_options(profile=None, precision=None, device=None, **options) -> _options.BuildOptions:
    """the build of a replacement: compile(profile, precision, single=True, **options)'s (default: the fastest
    straight-line code of this machine). device= (deprecated): the former devices', split on a SIMD one"""
    if options.setdefault("single", True) is not True:
        raise _env.PacRunnerError("replace_lib builds a single library: single=True")
    if device is not None and precision is None and _env.device_name(device) in _env.SIMD_DEVICES:
        precision = "split"
    return _options.resolve_options(**_options.compile_options(profile, precision, device, stacklevel=5, **options))


def _replace_one(path: Path, options: _options.BuildOptions, param_card, parameters, force, how: dict) -> dict:
    umami, stock = path / "API" / "umami", path / "API" / STOCK
    output = _env.mg7_output_of(path)
    producer = _mg7_pyamplicol(output) if output is not None else None
    built = {}
    for p in Artifact.provider_metadata(path):
        a = Artifact(path, provider=p)
        a._producer = producer
        if parameters is not None:
            params = dict(parameters)
        elif output is not None:
            sub = _subprocess(path, output, p)
            if param_card is None:
                params = sub.parameters
            else:
                from ._mad import card_parameters
                params = card_parameters(param_card, sub.entries[0]["parameters"])
        elif param_card is not None:
            raise _env.PacRunnerError(f"{path}: a param card needs the artifact in an mg7 output (its parameters' "
                                      "blocks and codes): pass parameters={name: value} instead")
        else:
            params = None   # the artifact's defaults
        folder = umami / FOLDER / p
        a.compile_umami(**options.as_dict(), folder=folder, parameters=params, force=force, **how)
        built[p] = {"library": a.metadata["provider"]["library"], "folder": f"{FOLDER}/{p}",
                    "parameters": params or {}}
    if not is_ours(umami):   # a stock bundle in API/umami (the first replacement, or regenerated since): kept whole
        tmp = path / "API" / (STOCK + ".tmp")
        shutil.rmtree(tmp, ignore_errors=True)
        shutil.copytree(umami, tmp, ignore=shutil.ignore_patterns(FOLDER), symlinks=True)
        shutil.rmtree(stock, ignore_errors=True)   # an older stock bundle: the regenerated one replaces it
        tmp.rename(stock)
        keep = _metadata_names(umami) | {FOLDER}
        for f in umami.iterdir():
            if f.name not in keep:
                shutil.rmtree(f) if f.is_dir() and not f.is_symlink() else f.unlink()
    copies = "\n".join(f'\tcp "$(CURDIR)/{b["folder"]}/libumami.so" "$(BUILD_DIR)/{b["library"]}"' for b in built.values())
    (umami / "Makefile").write_text(MAKEFILE % {"copies": copies})
    (umami / FOLDER / MARK).write_text(json.dumps({
        "kind": "pacrunner-replace-lib", "options": options.as_dict(), "pacrunner": source_revision(), "providers": built}, indent=1))
    removed = _stale(path, output, {p: b["library"] for p, b in built.items()})
    for f in removed:
        f.unlink()
    return {"artifact": str(path), "build": options.name, "precision": options.precision, "providers": sorted(built),
            "removed": [str(f) for f in removed]}


def replace_lib(path, profile=None, precision=None, *, param_card=None, parameters=None, force=False, toolchain=None,
                optimize=True, device=None, **options) -> list:
    """PacRunner's single library in place of the stock UMAMI library of the artifact `path` (or of every
    [amplicol] artifact of the mg7 output `path`); see the module. `profile`, `precision`, `toolchain`, `optimize` and the
    build `options` as Artifact.compile's, with single=True: by default this machine's fastest SIMD kernels, f64.
    `parameters` ({name: value}) or `param_card` (in an mg7 output; default its Cards/param_card.dat) set the model;
    `force` builds again. device= is deprecated (the build it made).
    Returns one summary per artifact: {"artifact", "build" (its name), "precision", "providers", "removed"}."""
    build = single_options(profile, precision, device, **options)
    how = {"toolchain": toolchain, "optimize": optimize}
    return [_replace_one(p, build, param_card, parameters, force, how) for p in artifacts_of(path)]


def restore_lib(path) -> list:
    """the stock bundle back in API/umami (from API/umami.stock) for the artifact `path` (or every replaced
    artifact of the mg7 output `path`), PacRunner's build removed and the library copies deleted (the next
    build makes the stock library again). Returns one summary per artifact: {"artifact", "removed"}."""
    done = []
    for p in artifacts_of(path):
        umami, stock = p / "API" / "umami", p / "API" / STOCK
        if not stock.is_dir():
            continue
        mark = umami / FOLDER / MARK
        libraries = {k: b["library"] for k, b in json.loads(mark.read_text())["providers"].items()} \
            if mark.is_file() else {k: Artifact(p, provider=k).metadata["provider"]["library"]
                                    for k in Artifact.provider_metadata(p)}
        shutil.rmtree(umami)
        stock.rename(umami)
        removed = _stale(p, _env.mg7_output_of(p), libraries)
        for f in removed:
            f.unlink()
        done.append({"artifact": str(p), "removed": [str(f) for f in removed]})
    if not done:
        raise _env.PacRunnerError(f"{Path(path).expanduser().resolve()}: no artifact replaced by replace_lib (no "
                                  f"API/{STOCK})")
    return done
