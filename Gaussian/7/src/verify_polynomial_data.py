"""Recompute projection discriminants and the fixed-curve local model exactly."""

import argparse
import json
from pathlib import Path
import sympy as sp
from generic_chart_braids import polys, polynomial_data


def main():
    p = argparse.ArgumentParser()
    p.add_argument("data", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    t, u, w, d, f = polys()
    actual = polynomial_data(t, u, w, d, f, None)
    expected = json.loads((args.data / "generic_projection.json").read_text())
    assert len(actual) == len(expected) == 6
    for row in actual:
        (candidate,) = [
            e
            for e in expected
            if (e["kind"], e["power"], e["degree"]) == (row["kind"], row["power"], row["degree"])
        ]
        assert all(
            sp.expand(sp.sympify(a) - sp.sympify(b)) == 0
            for a, b in zip(row["coefficients"], candidate["coefficients"])
        )
        assert len(row["coefficients"]) == len(candidate["coefficients"])
    lam = sp.Symbol("lambda")
    b = t * (t - 1) * (t - 2)
    a = b + t * t + 2 * t + 3 + lam * (t * t + t + 1)
    local = (
        144
        * (lam + 2) ** 2
        * (lam + 3) ** 2
        * (7 * lam + 11) ** 2
        * (3 * lam * lam + 12 * lam + 8)
        * (3 * lam**4 - 78 * lam**3 + 287 * lam * lam + 2944 * lam + 3540)
    )
    assert sp.expand(sp.discriminant(a * a - b * b, t) - local) == 0
    parts = [
        lam + 2,
        lam + 3,
        7 * lam + 11,
        3 * lam * lam + 12 * lam + 8,
        3 * lam**4 - 78 * lam**3 + 287 * lam * lam + 2944 * lam + 3540,
    ]
    assert all(sp.gcd(p, sp.diff(p, lam)) == 1 for p in parts)
    assert all(sp.gcd(p, q) == 1 for i, p in enumerate(parts) for q in parts[:i])
    report = {
        "projection_factors_recomputed": 6,
        "degrees_and_multiplicities": [[e["kind"], e["degree"], e["power"]] for e in actual],
        "fixed_curve_discriminant_degree": 12,
        "all_polynomial_identities_exact": True,
    }
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
