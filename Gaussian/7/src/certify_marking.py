"""Certify the six-sheeted covering on the unmarked chart's meridians."""

import argparse
import json
from pathlib import Path

import numpy as np
import sympy as sp

from braid_monodromy import best_matching
from certify_braids import Polynomial, add, high, low, midpoint, neg, point, reliable_root, rouche


def track(polynomial, path):
    first = np.roots(polynomial.first_u(path[0]))
    accepted = subdivisions = 0

    def single(a, b, start, depth):
        nonlocal accepted, subdivisions
        aa, bb = point(a), point(b)
        mm = midpoint(aa, bb)
        width = max(high(add(aa, neg(mm))), high(add(bb, neg(mm))))
        rm = best_matching(start, np.roots(polynomial.first_u((a + b) / 2)))
        rb = best_matching(rm, np.roots(polynomial.first_u(b)))
        enclosures = []
        for t0, t1, tm in zip(start, rb, rm):
            left, right, mid = point(t0), point(t1), point(tm)
            r0 = reliable_root(polynomial.centre_Taylor(left, aa))
            r1 = reliable_root(polynomial.centre_Taylor(right, bb))
            r = rouche(polynomial.centre_Taylor(mid, mm), width)
            if (
                r is None
                or r0 is None
                or r1 is None
                or high(add(left, neg(mid))) + r0 >= r
                or high(add(right, neg(mid))) + r1 >= r
                or any(low(add(mid, neg(p))) <= k + r for p, k in enclosures)
            ):
                break
            enclosures.append((mid, r))
        else:
            accepted += 1
            return rb
        if depth >= 45:
            raise ArithmeticError("Root separation exhausted", a, b)
        subdivisions += 1
        m = (a + b) / 2
        return single(m, b, single(a, m, start, depth + 1), depth + 1)

    roots = first
    for a, b in zip(path, path[1:]):
        if a != b:
            roots = single(a, b, roots, 0)
    permutation = np.argmin(abs(roots[:, None] - first[None, :]), axis=1)
    assert np.array_equal(roots, first[permutation])
    return permutation.tolist(), accepted, subdivisions


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    data = json.loads(args.data.read_text())
    t, w = sp.symbols("t w")
    u = (357 + 596 * sp.I) / 1000
    a = t**3 + t**2 + (2 + 2 * u) * t + u
    d = t**6 - t**5 - t - 1 + u * (t**4 + 2 * t**3 + t**2 + 3 * t)
    axis = complex(np.exp(0.326j))

    def critical(poly):
        coeff = np.asarray(sp.Poly(poly, t).all_coeffs(), dtype=np.complex128)
        return np.polyval(coeff, np.roots(np.polyder(coeff)))

    holes = np.r_[-critical(d), critical(a * a - d)]
    holes = holes[np.argsort((holes * axis).real)]
    actual = Polynomial(1000 * (d + w), t, w)
    # Root order is that used by the numerical mark in braid_monodromy.
    z_base = -15 + 300j
    start = np.roots(
        np.asarray(sp.Poly(d + sp.sympify(z_base / axis), t).all_coeffs(), dtype=np.complex128)
    )
    first = np.roots(actual.first_u(z_base / axis))
    remap = np.argmin(abs(first[:, None] - start[None, :]), axis=1)
    assert sorted(remap) == list(range(6)) and max(abs(first - start[remap])) < 1e-10
    results = []
    for i, puncture in enumerate(holes):
        v = puncture * axis
        r = 0.08 * min(abs(puncture - q) for q in holes if abs(puncture - q) > 1e-12)
        highpoint = v.real + 300j
        ring = [v + 1j * r * np.exp(2j * np.pi * k / 50) for k in range(51)]
        ring[-1] = ring[0]
        path = [z / axis for z in [z_base, highpoint, *ring, highpoint, z_base]]
        perm, accepted, splits = track(actual, path)
        perm = np.asarray(remap)[perm][np.argsort(remap)].tolist()
        assert perm == data["six"][i], (i, perm, data["six"][i])
        print(i, perm, accepted, splits, flush=True)
        results.append(
            {
                "puncture": i + 1,
                "permutation": perm,
                "accepted": accepted,
                "splits": splits,
                "path": [[p.real, p.imag] for p in path],
            }
        )
    args.output.write_text(json.dumps(results))


if __name__ == "__main__":
    main()
