"""test/data/light_cone_spinors.npz: RustiCol's binary64 fermion sources (ext_quark_dirac, ext_antiquark_dirac,
their _massive forms and ext_quark/antiquark_weyl_array) at 512 momenta, most of them near the axis where the
light-cone sum cancels (within 29 degrees of it: the near-axis forms since MadGraph7 dbcca73194), some on it,
some at rest; test_light_cone.py checks pacops.c and the SIMD library against them bit for bit.

The functions are copied out of RustiCol's wavefunctions.rs into a small Rust program (rustc, no crates):

    python tools/fixtures/light_cone_spinors.py ~/mg7/pyamplicol/rust/crates/rusticol-core/src/wavefunctions.rs

Output order per momentum, for h = -1, 1: quark_dirac (4), antiquark_dirac (4), quark_dirac_massive (4),
antiquark_dirac_massive (4), then for ch = -1, 1: weyl_particle (2), weyl_antiparticle (2); complex values as
(re, im): 96 doubles.
"""
import math
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

FUNCTIONS = ("massive_chi_near_axis", "massless_chi_near_axis", "ext_quark_dirac", "ext_antiquark_dirac",
             "ext_quark_dirac_massive", "ext_antiquark_dirac_massive", "ext_quark_weyl_array",
             "ext_antiquark_weyl_array")
OUT = Path(__file__).resolve().parents[2] / "test" / "data" / "light_cone_spinors.npz"

PRELUDE = """#![allow(dead_code, unused)]
use std::io::Read;
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Complex<T> { re: T, im: T }
impl<T> Complex<T> { fn new(re: T, im: T) -> Self { Complex { re, im } } }
impl std::ops::Mul<f64> for Complex<f64> {
    type Output = Self;
    fn mul(self, x: f64) -> Self { Complex { re: self.re * x, im: self.im * x } }
}
"""

MAIN = """fn main() {
    let mut buf = Vec::new();
    std::io::stdin().read_to_end(&mut buf).unwrap();
    let v: Vec<f64> = buf.chunks(8).map(|c| f64::from_le_bytes(c.try_into().unwrap())).collect();
    let mut out: Vec<f64> = vec![];
    for row in v.chunks(5) {
        let p = [row[0], row[1], row[2], row[3]];
        let m = row[4];
        let mut z: Vec<Complex<f64>> = vec![];
        for h in [-1, 1] {
            z.extend(ext_quark_dirac(p, h));
            z.extend(ext_antiquark_dirac(p, h));
            z.extend(ext_quark_dirac_massive(p, h, m));
            z.extend(ext_antiquark_dirac_massive(p, h, m));
            for ch in [-1, 1] {
                z.extend(ext_quark_weyl_array(p, h, ch));
                z.extend(ext_antiquark_weyl_array(p, h, ch));
            }
        }
        for c in z { out.push(c.re); out.push(c.im); }
    }
    let bytes: Vec<u8> = out.iter().flat_map(|x| x.to_le_bytes()).collect();
    use std::io::Write;
    std::io::stdout().write_all(&bytes).unwrap();
}
"""


def extract(source: str) -> str:
    """the program: the prelude, c64, the two constants, FUNCTIONS, main"""
    def item(pattern):
        m = re.search(pattern, source, re.M | re.S)
        if not m:
            raise SystemExit(f"not found in wavefunctions.rs: {pattern}")
        return m.group(0)
    parts = [PRELUDE, item(r"^pub\(super\) fn c64\(.*?^}\n"),
             item(r"^pub\(super\) const LIGHT_CONE_AXIS_TILT: f64 =.*?;\n"),
             item(r"^const LIGHT_CONE_CANCELLATION: f64 = .*?;\n")]
    parts += [item(rf"^pub\(super\) fn {name}\(.*?^}}\n") for name in FUNCTIONS]
    return re.sub(r"^pub\(super\) ", "pub ", "\n".join(parts), flags=re.M) + MAIN


def momenta(n=512, seed=20261212):
    """(E, px, py, pz, mass) rows: directions near -z (most), anywhere, near +z, on the axes; massless and
    massive; on shell to a few ulp; E < 0 (crossed) for half; a few at rest"""
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n - 4):
        mass = float(rng.choice([0.0, 0.0, 4.7, 173.0, 1e-9]))
        kind = i % 8
        if kind < 3:
            th = math.pi - rng.uniform(0, 0.6)                 # the near-axis forms (29 degrees = 0.505)
        elif kind == 3:
            th = math.pi - 10 ** rng.uniform(-9, -1)
        elif kind == 4:
            th = rng.uniform(0, math.pi)
        elif kind == 5:
            th = 10 ** rng.uniform(-9, -1)
        else:
            th = float(rng.choice([math.pi, 0.0, math.pi - 1e-155, math.pi - 1e-149]))
        ph, P = rng.uniform(-math.pi, math.pi), 10 ** rng.uniform(-2, 3)
        px, py, pz = P * math.sin(th) * math.cos(ph), P * math.sin(th) * math.sin(ph), P * math.cos(th)
        if rng.uniform() < 0.1:
            px = 0.0
        E = math.sqrt(P * P + mass * mass) * (1 + float(rng.choice([0, 0, 1e-16, -3e-16, 1e-12])))
        if i % 2:
            E, px, py, pz = -E, -px, -py, -pz
        rows.append((E, px, py, pz, mass))
    rows += [(4.7, 0.0, 0.0, 0.0, 4.7), (-4.7, 0.0, 0.0, 0.0, 4.7), (173.0, 0.0, 0.0, 0.0, 173.0),
             (-173.0, -0.0, 0.0, -0.0, 173.0)]
    return np.array(rows, dtype=np.float64)


def main(path):
    k = momenta()
    with tempfile.TemporaryDirectory() as d:
        Path(d, "ref.rs").write_text(extract(Path(path).read_text()))
        subprocess.run(["rustc", "-O", "--edition", "2021", "ref.rs", "-o", "ref"], cwd=d, check=True)
        out = subprocess.run([str(Path(d, "ref"))], input=k.tobytes(), capture_output=True, check=True).stdout
    spinors = np.frombuffer(out, dtype=np.float64).reshape(len(k), 96)
    np.savez_compressed(OUT, momenta=k, spinors=spinors)
    print(f"{OUT}: {len(k)} momenta")


if __name__ == "__main__":
    main(sys.argv[1])
