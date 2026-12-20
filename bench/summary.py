"""summary.py LOGDIR: the runs of bench.py. Wall: min and median of the uninstrumented runs (pass A); ×stock,
×C: the min walls' ratios, C the straight-line C with the reference bits
(cpu-straight-unfused; "cpu" in the logs before 0.10.0). ME µs/pt: the time inside umami_matrix_element per event (pass B, the timer
run; thread-µs summed over MadSpace's threads, so a GPU variant's includes threads waiting for the shared
GPU); cuda-provider (cuda-full): pass C, marked *, 64k-event batches, synchronized (µs/event over all channels). σ against
stock's; events: the same bits as stock's, as C's? (a single-<v> variant: also as <v>'s?)"""
import glob
import json
import os
import re
import statistics
import sys

import numpy as np

L = sys.argv[1]
REFERENCES = ("cpu-straight-unfused", "cpu")
ORDER = ["stock", *REFERENCES, "cpu-straight", "cpu-jit", "simd-avx2", "simd-neon", "simd-avx2-mixed", "simd-neon-mixed",
         "simd-split-avx2", "simd-split-neon", "simd-avx512", "simd-avx512-mixed", "simd-split-avx512", "cpu-cc", "cpu-asm",
         "vm-avx2", "vm-avx2-mixed", "vm-avx512", "vm-avx512-mixed", "vm-neon", "vm-neon-mixed", "cuda-f64", "cuda",
         "cuda-mixed", "metal", "metal-mixed", "cuda-straight-f64", "cuda-straight", "cuda-straight-mixed", "metal-straight",
         "metal-straight-mixed", "cuda-provider-f64", "cuda-provider", "cuda-full-f64", "cuda-full-mixed"]
ORDER = [w for v in ORDER for w in (v, f"single-{v}")]   # each single library after its per-program variant


def same(a, b):
    common = [c for c in a.dtype.names if c in b.dtype.names]
    return a.shape == b.shape and all(np.array_equal(a[c], b[c]) for c in common)


def me(d, v):
    t = os.path.join(d, f"timer-{v}.timer")
    if os.path.exists(t):
        rows = [l.split() for l in open(t) if l.strip() and not l.startswith("ratio:")]
        if rows:
            return f"{1e6 * sum(float(r[4]) for r in rows) / sum(int(r[3]) for r in rows):.3f}"
    p = os.path.join(d, f"points-{v}.log")
    if os.path.exists(p):
        m = re.search(r"µs/event runtime ([0-9.]+)", open(p).read())
        if m:
            return m.group(1) + "*"
    return ""


machine = os.path.join(L, "machine.txt")
if os.path.exists(machine):
    print(open(machine).read().rstrip())
for name in sorted(os.listdir(L)):
    d = os.path.join(L, name)
    if not os.path.isdir(d):
        continue
    present = {os.path.basename(f)[5:].rsplit("-", 1)[0] for f in glob.glob(os.path.join(d, "wall-*-[0-9].wall"))}
    print(f"\n{name}")
    print(f"  {'variant':26} {'wall min':>9} {'median':>8} {'×stock':>7} {'×C':>6} {'ME µs/pt':>9} {'σ (pb)':>22} "
          f"{'σ/σ_stock-1':>11}  events")
    ref = {}
    C = next((r for r in REFERENCES if r in present), None)
    for v in sorted(present, key=lambda v: (ORDER.index(v) if v in ORDER else len(ORDER), v)):
        walls = [float(open(f).read()) for f in sorted(glob.glob(os.path.join(d, f"wall-{v}-[0-9].wall")))]
        dirf = os.path.join(d, f"wall-{v}-1.dir")
        folder = open(dirf).read().strip() if os.path.exists(dirf) else ""
        if not walls or not folder:
            continue
        info, evf = os.path.join(folder, "info.json"), os.path.join(folder, "events.npy")
        if os.path.exists(info):
            p = json.load(open(info))["process"]
            sigma, err = float(p["mean"]), float(p["error"])
        else:   # the run's folder removed (e.g. a single variant's copy, to save disk): wall and ME only
            sigma = err = None
        ev = np.load(evf) if os.path.exists(evf) else None
        ref[v] = (min(walls), sigma, ev)
        sw, ss, sev = ref.get("stock", (None, None, None))
        cw, _, cev = ref.get(C, (None, None, None))
        tags = [] if ev is not None else ["(run folder removed)"]
        if ev is None:
            pass
        elif v != "stock" and sev is not None:
            tags.append("= stock" if same(ev, sev) else "≠ stock")
        if ev is not None and v not in ("stock", C) and cev is not None:
            tags.append("= C" if same(ev, cev) else "≠ C")
        base = v[len("single-"):] if v.startswith("single-") else None
        if ev is not None and base not in (None, C) and base in ref and ref[base][2] is not None:
            tags.append(f"= {base}" if same(ev, ref[base][2]) else f"≠ {base}")
        xs = f"{sw / min(walls):6.2f}x" if sw else ""
        xc = f"{cw / min(walls):5.2f}x" if cw and v != "stock" else ""
        rel = "" if v == "stock" or not ss or sigma is None else f"{sigma / ss - 1:+.1e}"
        sig = f"{sigma:14.6g} ± {err:<6.3g}" if sigma is not None else f"{'':22}"
        print(f"  {v:26} {min(walls):8.2f}s {statistics.median(walls):7.2f}s {xs:>7} {xc:>6} {me(d, v):>9}"
              f" {sig} {rel:>11}  {', '.join(tags)}")
