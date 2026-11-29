"""python -m pacrunner --replace-lib PATH [options] | --restore-lib PATH: PacRunner's single UMAMI library in
place of pyAmpliCol's stock one, or the stock one back (pacrunner._replace). PATH is a pyAmpliCol artifact or
an mg7 output (every [amplicol] artifact of it). Prints what was done; an error: its message, exit status 1."""

import argparse
import sys


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m pacrunner",
                                 description="PacRunner's single UMAMI library in place of pyAmpliCol's stock one")
    what = ap.add_mutually_exclusive_group(required=True)
    what.add_argument("--replace-lib", metavar="PATH", help="an artifact or an mg7 output: build PacRunner's single "
                      "library and put it in the stock library's place")
    what.add_argument("--restore-lib", metavar="PATH", help="an artifact or an mg7 output: the stock library back")
    ap.add_argument("--device", help="simd (default: this machine's SIMD device, cpu where it has none), a SIMD "
                    "device (simd-avx2, simd-avx512, simd-neon), with -split for the split kernels, cpu, or cpu-jit")
    ap.add_argument("--precision", choices=("f64", "split"), help="split (the default on a SIMD device) or f64 "
                    "(the default, and the only one, of cpu and cpu-jit)")
    ap.add_argument("--param-card", help="the model's parameters (default: the mg7 output's Cards/param_card.dat; "
                    "outside an output the artifact's defaults)")
    ap.add_argument("--force", action="store_true", help="build again even when built for the same settings")
    a = ap.parse_args(argv)
    from ._replace import replace_lib, restore_lib
    try:
        if a.replace_lib:
            for r in replace_lib(a.replace_lib, device=a.device, precision=a.precision, param_card=a.param_card,
                                 force=a.force):
                print(f"{r['artifact']}: PacRunner's {r['device']}"
                      f"{'' if r['precision'] == 'f64' else ' ' + r['precision']} library for "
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
