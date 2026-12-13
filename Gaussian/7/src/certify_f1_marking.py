"""Check the three pairs of six roots on the loop around the D4 divisor."""

import argparse
import json
from math import lcm
from pathlib import Path

import numpy as np
import sympy as sp

from certify_braids import Polynomial
from certify_marking import track
from f1_filling import coefficients


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    data = json.loads(args.input.read_text())
    t, s = sp.symbols("t s")
    q = (357 + 596 * sp.I) / 1000
    a = t**3 + t**2 + (2 + 2 * q) * t + q
    d = t**6 - t**5 - t - 1 + q * (t**4 + 2 * t**3 + t**2 + 3 * t)
    f = a * a - d
    w0 = (-15 + 300j) / complex(np.exp(0.326j))
    w = sp.Rational(w0.real) + sp.I * sp.Rational(w0.imag)
    p = sp.Poly(a * a - s * (f - w), t, s)
    denom = lcm(*(int(z.q) for c in p.coeffs() for z in c.as_real_imag()))
    poly = Polynomial(denom * p.as_expr(), t, s)
    path = [complex(*z) for z in data["mesh"]]
    assert path[0] == path[-1] == 1 + 0j
    permutation, segments, splits = track(poly, path)
    a_square, d0, f0 = coefficients()
    computed = a_square - f0
    computed[-1] += w0
    baseline = np.roots(computed)
    first = np.roots(poly.first_u(1))
    ids = np.argmin(abs(first[:, None] - baseline[None, :]), axis=1)
    assert sorted(ids) == list(range(6)) and max(abs(first - baseline[ids])) < 1e-9
    actual = ids[permutation][np.argsort(ids)].tolist()
    assert actual == data["six"]
    assert sp.gcd(sp.Poly(a, t), sp.Poly(sp.diff(a, t), t)).degree() == 0
    assert sp.gcd(sp.Poly(a, t), sp.Poly(f - w, t)).degree() == 0
    assert sp.gcd(sp.Poly(f - w, t), sp.Poly(sp.diff(f, t), t)).degree() == 0
    print(
        "D4 vanishing permutation",
        actual,
        "arc segments",
        segments,
        "subdivisions",
        splits,
        flush=True,
    )
    args.output.write_text(
        json.dumps({"six": actual, "segments": segments, "subdivisions": splits})
    )


if __name__ == "__main__":
    main()
