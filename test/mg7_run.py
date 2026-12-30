"""An mg7 run of an output's [amplicol] subprocesses on PacRunner's UMAMI libraries, without
changing MadGraph7: the AmplicolSubprocess class is replaced, in this process only, by one that
loads the libraries of umami_libraries (one per program, flavour 0) and lets MadSpace split each
batch by flavour (one DifferentialCrossSection per library of the UMAMI channel).

  python mg7_run.py prepare OUTPUT [BUILD] [--python PYTHON]
      the recurrence export of every SubProcesses/*/lc artifact and, per UMAMI provider, the libraries in
      OUTPUT/lib/pacrunner-<build>/<name>_<provider>/umami_pac.json. BUILD: compile's options as flags (--profile cpu, the
      default, simd, cuda, cuda-provider, metal, ..., --precision, --no-fused: `python -m pacrunner.umami --help`);
      <build> is their name (cpu, simd-avx2-mixed, cuda-f64-unfused, ...; `--target` prints it)
  python mg7_run.py run OUTPUT [BUILD | --stock] [generate_events arguments, default -f]
      bin/generate_events with the replaced subprocess class (stock libraries still built: the
      full-colour pass keeps the stock ratio library); PAC_UMAMI_TIMER=LOG times every call of the
      PacRunner libraries (test/umami_timer.c). --stock: MadGraph7's own subprocess class
      and stock libraries, only (with PAC_UMAMI_TIMER) the stock library and the full-colour ratio
      library behind the timer, as "stock:<library>" and "ratio:<library>" lines (a wall-clock run
      should be bin/generate_events itself: the timer costs time on many small calls)

Run with the python of the output (the shebang of OUTPUT/bin/generate_events). The provider
libraries (prepare --profile cuda-provider) run in MadSpace's GPU runtime: run.device = ["cuda"] in
the run card, color_accuracy = "lc", and a CUDA build of MadSpace in MadGraph7's
madspace/install-cuda. The full-colour
pass gets MadSpace's matrix_element_flavor, the remapped flavour: with several flavours per UMAMI
channel only color_accuracy = "lc" is right for now (checked below)."""

import argparse
import json
import os
import re
import subprocess
import sys

PACRUNNER = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PACRUNNER)
from pacrunner import _options  # noqa: E402  (no numpy, no symjit: MadGraph7's python may have neither)

# the python that builds the libraries (pacrunner and symjit >= 2.31.2): PACRUNNER_PYTHON, else this one
PYTHON = os.environ.get("PACRUNNER_PYTHON", sys.executable)


def mg5_dir(output):
    text = open(os.path.join(output, "bin", "generate_events")).read()
    return re.search(r"sys\.path\.append\('([^']*)'\)", text).group(1)


def provider_metadata(lc):
    """The (provider id, metadata path) of an artifact's providers, as export_amplicol reads them."""
    root = os.path.join(lc, "API", "umami")
    index = json.load(open(os.path.join(root, "metadata.json")))
    if index.get("kind") != "pyamplicol-umami-provider-index":
        return [(None, os.path.join(root, "metadata.json"))]
    return [(p.get("id", p.get("provider")), os.path.join(root, p["metadata"])) for p in index["providers"]]


def table_dir(output, me_path, build):
    """lib/libamplicol_<name>_<provider>.so -> lib/pacrunner-<build>/<name>_<provider>"""
    stem = re.fullmatch(r"libamplicol_(.*)\.so", os.path.basename(me_path)).group(1)
    return os.path.join(output, "lib", f"pacrunner-{build}", stem)


def card_parameters(output, references):
    """{name: value} of the param card, as subprocess_amplicol.amplicol_parameters reads it."""
    if mg5_dir(output) not in sys.path:
        sys.path.append(mg5_dir(output))
    from madgraph.models.check_param_card import ParamCard
    card = ParamCard(os.path.join(output, "Cards", "param_card.dat"))
    parameters = {}
    for name, (block, code) in references.items():
        try:
            parameters[name] = float(card.get_value(block.lower(), tuple(code)))
        except (KeyError, ValueError):
            continue
    return parameters


def python_build(python=PYTHON):
    """build_libraries in a python process (python -m pacrunner.umami, this repository first on its
    path): (export, metadata, dir, options) -> None"""
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(p for p in (PACRUNNER, os.environ.get("PYTHONPATH")) if p))
    return lambda export, metadata, dir_, options: subprocess.check_call(
        [python, "-m", "pacrunner.umami", export, metadata, dir_, *_options.arguments(options), "--quiet"], env=env)


def prepare(output, options, python=PYTHON, build=None):
    """The recurrence export and the PacRunner libraries of every [amplicol] provider of `output`;
    `options` the build (BuildOptions); `build(export, metadata, dir, options)` makes them (default: a python
    process, python_build). Returns the libraries' folders."""
    build = build or python_build(python)
    folders = []
    output = os.path.abspath(output)
    entries = json.load(open(os.path.join(output, "SubProcesses", "subprocesses.json")))
    entries = entries.get("subprocesses", entries) if isinstance(entries, dict) else entries
    # one table per (artifact, provider): the entries of a provider share their me_path
    jobs = {}
    for entry in entries:
        if entry.get("backend") != "amplicol":
            continue
        lc = os.path.join(output, entry["artifact"])
        jobs.setdefault(entry["me_path"], (lc, entry["parameters"]))
    for me_path, (lc, references) in sorted(jobs.items()):
        dir_ = table_dir(output, me_path, options.name)
        os.makedirs(dir_, exist_ok=True)
        # resolved with the values mg7 gives umami_set_parameter (amplicol_parameters): the param
        # card's, which differ from the model defaults in the last digits
        parameters_path = os.path.join(dir_, "parameters.json")
        json.dump(card_parameters(output, references), open(parameters_path, "w"), indent=1)
        export = os.path.join(dir_, "export.json")
        env = dict(os.environ, PYTHONPATH=os.path.join(mg5_dir(output), "pyamplicol", "install"))
        subprocess.check_call([sys.executable, "-m", "pyamplicol", "export-recurrence", lc, "-o", export,
                               "--model-parameters", parameters_path], env=env)
        providers = provider_metadata(lc)
        stem = os.path.basename(dir_)
        match = [m for pid, m in providers if pid is None or stem.endswith("_" + str(pid))]
        if len(match) != 1:
            raise RuntimeError(f"{me_path}: no single provider metadata among {providers}")
        build(export, match[0], dir_, options)
        folders.append(dir_)
    return folders


def timed(path, name):
    """With PAC_UMAMI_TIMER=LOG: a shim (test/umami_timer.c) in front of the library, which appends
    "NAME pid calls events matrix_element_seconds initialize_seconds" to LOG at exit."""
    log = os.environ.get("PAC_UMAMI_TIMER")
    if not log:
        return path
    # one shim per library: the stock libraries share one folder (OUTPUT/lib)
    shim = os.path.join(os.path.dirname(path), "libumami_timer_" + os.path.basename(path))
    subprocess.check_call(["cc", "-O2", "-std=c11", "-fPIC", "-shared", f"-I{os.path.join(PACRUNNER, 'pacrunner', 'c')}",
                           f'-DREAL_LIB="{os.path.abspath(path)}"', f'-DLOG_FILE="{os.path.abspath(log)}"',
                           f'-DNAME="{name}"', os.path.join(PACRUNNER, "test", "umami_timer.c"), "-o", shim, "-ldl"])
    return shim


def install_stock(output):
    """MadGraph7's AmplicolSubprocess with its stock libraries, each loaded through the timer shim
    (PAC_UMAMI_TIMER): the stock library as "stock:<library>", the ratio library as "ratio:<library>"."""
    import madgraph.mg7.madgraph_process as mp
    from madgraph.mg7.subprocess_amplicol import AmplicolSubprocess

    class TimedStock(AmplicolSubprocess):
        def load(self, path, artifact, parameters):
            kind = "ratio" if path == self.meta.get("ratio_path") else "stock"
            return super().load(timed(path, f"{kind}:{os.path.basename(path)}"), artifact, parameters)

    if os.environ.get("PAC_UMAMI_TIMER"):
        mp.AmplicolSubprocess = TimedStock


def install(output, options):
    """Replace AmplicolSubprocess (in madgraph_process, which instantiates it) by PacSubprocess."""
    import madspace as ms
    import madgraph.mg7.madgraph_process as mp
    import madgraph.mg7.subprocess_madmatrix as smm
    from madgraph.mg7.subprocess_amplicol import AmplicolSubprocess, amplicol_parameters

    class PacSubprocess(AmplicolSubprocess):
        def load_matrix_elements(self, api_path_formats, member_metas):
            """AmplicolSubprocess.load_matrix_elements (its checks and attributes, the stock ratio
            library), with our libraries instead of the stock one (not loaded); on a CUDA device (the
            provider libraries) LC only, the stock ratio library being a CPU one."""
            process = self.process
            dir_ = table_dir(output, self.meta["me_path"], options.name)
            table = json.load(open(os.path.join(dir_, "umami_pac.json")))
            provider = options.madspace == "gpu"
            want = "cuda" if provider else "cpu"
            if any(d != want for d in process.device_types):
                raise RuntimeError(f"PacRunner's {options.name} libraries ({dir_}) need run.device = "
                                   f"[\"{want}\"], not {process.run_card['run']['device']}")
            lc = process.run_card["amplicol"]["color_accuracy"] == "lc"
            if provider and not lc:
                raise RuntimeError("PacRunner on a CUDA device: color_accuracy = \"lc\" only (the stock "
                                   "full-colour ratio library is a CPU one)")
            channel = table["channels"][self.meta["umami_channel"]]
            libs = channel["libraries"]
            flavors = self.meta["flavors"]
            if len(libs) > 1 and not lc:
                raise RuntimeError("PacRunner libraries: several flavours per UMAMI channel need "
                                   "color_accuracy = \"lc\" (the ratio pass gets the remapped flavour)")
            # mg7's own method, seeing CPU devices (its only refusal we lift) and not loading the
            # stock LC library
            real_load, types = self.load, process.device_types
            self.load = lambda path, artifact, parameters: (
                None if path == self.meta["me_path"] else real_load(path, artifact, parameters))
            process.device_types = ["cpu"] * len(types)
            try:
                super().load_matrix_elements(api_path_formats, member_metas)
            finally:
                process.device_types = types
                del self.load
            parameters = amplicol_parameters(self.meta, process)
            self.pac_libraries = libs
            self.pac_matrix_elements = [
                self.load(timed(os.path.join(dir_, table["libraries"][k]["path"]), f"{os.path.basename(dir_)}/{k}"),
                          self.meta["artifact"], parameters)
                for k in libs]
            # per mg7 flavour: its library's position among the channel's
            self.pac_diff_xs = [libs.index(channel["flavor_libraries"][f["index"]]) for f in flavors]
            self.matrix_elements = self.pac_matrix_elements[:1]   # what AmplicolSubprocess reads
            print(f"PacRunner: subprocess {self.subproc_id} channel {self.channel_index}: "
                  f"{len(flavors)} flavours on {len(libs)} libraries", flush=True)

        def integrand_matrix_elements(self):
            stock = super().integrand_matrix_elements()[0]
            return [ms.MatrixElement(api.index(), self.particle_count, stock.inputs(), stock.outputs(), 1,
                                     True, self.process.me_frame, self.process.incoming_count,
                                     self.channel_index)
                    for api in self.pac_matrix_elements]

        def build_integrands(self, *args, **kwargs):
            n = len(self.meta["flavors"])
            remap = [0] * n
            diff_xs = self.pac_diff_xs
            subproc = [self.subproc_id] * n
            per_subproc = list(range(n))
            stock_remap = [f["index"] for f in self.meta["flavors"]]
            real = ms.Integrand

            def integrand(*a, **kw):
                a = list(a)
                # positional flavor_remap, flavor_factors, flavor_mirror, flavor_diff_xs_indices,
                # flavor_subproc_indices, flavor_per_subproc_remap (subprocess_madmatrix.build_integrands)
                assert a[21] == stock_remap and a[24] == [] and a[25] == [] and a[26] == [], "Integrand layout"
                a[21] = remap
                if len(self.pac_matrix_elements) > 1:
                    a[24], a[25], a[26] = diff_xs, subproc, per_subproc
                return real(*a, **kw)

            smm.ms.Integrand = integrand
            try:
                return super().build_integrands(*args, **kwargs)
            finally:
                smm.ms.Integrand = real

    mp.AmplicolSubprocess = PacSubprocess


def run(output, args, options=None):
    """generate_events on the libraries of the build `options` (None: the stock ones)"""
    output = os.path.abspath(output)
    sys.path.append(mg5_dir(output))
    from madgraph.mg7 import bootstrap
    bootstrap.ensure_madspace(interactive=False)  # MadGraph7's madspace first on sys.path
    if options is not None and options.madspace == "gpu":
        # MadSpace built with CUDA (ENABLE_CUDA) beside the CPU build: madspace/install-cuda
        cuda = os.path.join(mg5_dir(output), "madspace", "install-cuda")
        if not os.path.isdir(os.path.join(cuda, "madspace")):
            sys.exit(f"{options.name} needs a CUDA build of MadSpace in {cuda}")
        sys.path.insert(0, cuda)
    install_stock(output) if options is None else install(output, options)
    from madgraph.mg7.launch import main
    os.chdir(output)
    sys.argv = [os.path.join(output, "bin", "generate_events")] + (args or ["-f"])
    main()


def command_line(argv):
    ap = argparse.ArgumentParser(prog="mg7_run.py", allow_abbrev=False, description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=("prepare", "run"))
    ap.add_argument("output")
    ap.add_argument("--python", default=PYTHON, help="prepare: the python that builds the libraries (PACRUNNER_PYTHON)")
    ap.add_argument("--stock", action="store_true", help="run: the stock libraries")
    _options.add_arguments(ap)
    a, rest = ap.parse_known_args(argv)
    if rest and a.command == "prepare":
        ap.error(f"unknown arguments {' '.join(rest)}")
    try:
        options = None if a.stock else _options.resolve_options(**_options.build_options(a))
    except _options.PacRunnerError as e:
        ap.error(str(e))
    if a.command == "run":
        run(a.output, rest, options)
    elif a.stock:
        ap.error("prepare --stock: MadGraph7 builds the stock libraries")
    else:
        prepare(a.output, options, a.python)


if __name__ == "__main__":
    command_line(sys.argv[1:])
