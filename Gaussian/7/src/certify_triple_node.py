"""Certify the isolated cluster and identify its translations in J."""

import argparse
from itertools import combinations
import json
from math import lcm
from pathlib import Path

import numpy as np
import sympy as sp

from certify_braids import Polynomial, S, ZERO, add, bound, high, low, neg, point, rouche, tderv


def main():
    p = argparse.ArgumentParser()
    p.add_argument("transport", type=Path)
    p.add_argument("meridian_certificate", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    tr = json.loads(args.transport.read_text())
    cert = json.loads(args.meridian_certificate.read_text())
    t, s, lam = sp.symbols("t s lam")
    u = (357 + 596 * sp.I) / 1000
    n = (u - sp.Rational(1, 4)) / 2
    b = t**3 - t**2 / 2 + n * t + (2 * u + n) / 2
    a = t**3 + t**2 + (2 + 2 * u) * t + u
    d0 = t**6 - t**5 - t - 1 + u * (t**4 + 2 * t**3 + t**2 + 3 * t)
    d = sp.expand(b * b + s * (d0 - b * b))
    f = sp.expand(a * a - d)
    assert sp.gcd(sp.Poly(b, t), sp.Poly(sp.diff(b, t), t)).degree() == 0

    # At the square, the twelve a-line values are three transverse double
    # contacts and six simple intersections. Nonzero leading terms ensure
    # none of the twelve meridians is lost to infinity in the smoothing.
    c = t**2 + 2 * t + 3 + lam * (t**2 + t + 1)
    factors = [
        sp.Poly(p, lam)
        for p in (
            sp.discriminant(c, t),
            sp.discriminant(sp.expand(2 * b + c), t),
            sp.resultant(b, c, t),
        )
    ]
    assert [k.degree() for k in factors] == [2, 4, 3]
    assert all(sp.gcd(k, k.diff()).degree() == 0 for k in factors)
    assert all(sp.gcd(p, q).degree() == 0 for p, q in combinations(factors, 2))

    unit = lcm(
        *(int(z.q) for e in (d, f) for c0 in sp.Poly(e, t, s).coeffs() for z in c0.as_real_imag())
    )
    eps = tr["path"][-1][0]
    assert eps == 1 / 512 and tr["path"][-1][1] == 0
    width = S // 512
    inside = []
    outside = []
    for expression, is_d in ((d, True), (f, False)):
        polynomial = Polynomial(unit * expression, t, s)
        roots = polynomial.roots_at(0)
        separated = []
        for z in roots:
            centre = point(z)
            expansion = polynomial.centre_Taylor(centre, ZERO)
            r = rouche(tderv(expansion), width)
            assert r is not None
            assert all(low(add(centre, neg(z0))) > r + r0 for z0, r0 in separated)
            separated.append((centre, r))
            val = expansion[0][0]
            error = bound(expansion, r, width, skip=((0, 0),))
            if (
                is_d
                and abs(np.polyval(np.asarray(sp.Poly(b, t).all_coeffs(), dtype=np.complex128), z))
                < 1e-9
            ):
                inside.append(high(val) + error)
            else:
                outside.append(low(val) - error)
    assert len(inside) == 3 and len(outside) == 6
    assert max(inside) < min(outside)

    Z = cert["retraction"]["Z"]
    H = cert["retraction"]["H"]
    identity = list(range(27))
    inv = [H.index(i) for i in identity]
    actions = {6: Z, -6: Z, 8: H, -8: inv}

    def evaluate(word):
        result = identity
        for g in word:
            result = [actions[g][i] for i in result]
        return result

    coords = [evaluate(r) for r in tr["words"]]
    assert len({tuple(c) for c in coords}) == 3
    assert evaluate([8, 8] + tr["words"][0] + tr["words"][2]) == identity
    print(
        "Cluster radius below",
        max(inside) / (S * unit),
        "outside distances above",
        min(outside) / (S * unit),
        flush=True,
    )
    print("Fibre contacts: three double and six simple; H^2=delta_1^-1 delta_3^-1", flush=True)
    args.output.write_text(
        json.dumps(
            {
                "cluster_radius_bound": max(inside) / (S * unit),
                "outside_distance_bound": min(outside) / (S * unit),
                "nodes": [c[0] for c in coords],
                "H2": [0, 2],
                "factor_degrees": [2, 4, 3],
            }
        )
    )


if __name__ == "__main__":
    main()
