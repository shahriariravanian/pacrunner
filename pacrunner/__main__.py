"""python -m pacrunner --replace-lib PATH [options] | --restore-lib PATH: PacRunner's single UMAMI library in
place of pyAmpliCol's stock one, or the stock one back (pacrunner._replace). PATH is a pyAmpliCol artifact or
an mg7 output (every [amplicol] artifact of it). Prints what was done; an error: its message, exit status 1."""

import argparse
import sys


def main(argv=None) -> int:
    from . import _env, _options
    ap = argparse.ArgumentParser(prog="python -m pacrunner",
                                 description="PacRunner's single UMAMI library in place of pyAmpliCol's stock one")
    what = ap.add_mutually_exclusive_group(required=True)
    what.add_argument("--replace-lib", metavar="PATH", help="an artifact or an mg7 output: build PacRunner's single "
                      "library and put it in the stock library's place")
    what.add_argument("--restore-lib", metavar="PATH", help="an artifact or an mg7 output: the stock library back")
    _options.add_arguments(ap, former=True)
    ap.add_argument("--cc", help="the C compiler, possibly with arguments (default: CC, else cc)")
    ap.add_argument("--cflags", help="its flags (default: umami.default_cflags())")
    ap.add_argument("--jobs", type=int, help="programs built at a time (default: the CPUs)")
    ap.add_argument("--param-card", help="the model's parameters (default: the mg7 output's Cards/param_card.dat; "
                    "outside an output the artifact's defaults)")
    ap.add_argument("--force", action="store_true", help="build again even when built for the same settings")
    a = ap.parse_args(argv)
    from ._replace import replace_lib, restore_lib
    try:
        if a.replace_lib:
            if a.device and not a.precision and _env.device_name(a.device) in _env.SIMD_DEVICES:
                a.precision = "split"   # replace_lib's former default
            options = _options.build_options(a, single=True)
            for r in replace_lib(a.replace_lib, param_card=a.param_card, force=a.force, **options,
                                 toolchain={"cc": a.cc, "cflags": a.cflags, "jobs": a.jobs}):
                print(f"{r['artifact']}: PacRunner's {r['build']} library for "
                      f"{', '.join(r['providers'])}")
                for f in r["removed"]:
                    print(f"  removed {f}")
        else:
            for r in restore_lib(a.restore_lib):
                print(f"{r['artifact']}: the stock library back")
                for f in r["removed"]:
                    print(f"  removed {f}")
    except Exception as e:   # the build's errors are of several kinds: the message is what matters
        print(f"python -m pacrunner: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
