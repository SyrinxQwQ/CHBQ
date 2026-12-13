#!/usr/bin/env python3
"""Exact L3/Hessian-to-quartic discriminant model; no global descent inference."""

from pathlib import Path
import json
import sympy as sp

HERE = Path(__file__).resolve().parent


def main():
    x, y, z, om, u = sp.symbols("x y z om u")
    xx, yy, zz = x**3, y**3, z**3
    sig1, sig2, sig3 = xx + yy + zz, xx * yy + yy * zz + zz * xx, xx * yy * zz
    c6 = sig1**2 - 12 * sig2
    c9 = (xx - yy) * (yy - zz) * (zz - xx)
    c12 = sig1 * (sig1**3 + 216 * sig3)
    invariants = (c6, c9, c12)
    omega_polynomial = sp.Poly(om**2 + om + 1, om)

    def reduce_omega(expr):
        return sp.expand(sp.Poly(sp.expand(expr), om).rem(omega_polynomial).as_expr())

    # In the orthogonal frame (r1,-r3,-nu), the simple triflections
    # are two coordinate multiplications and I+(omega-1)J/3.
    delta = (om - 1) * (x + y + z) / 3
    generators = ({x: om * x}, {y: om * y}, {x: x + delta, y: y + delta, z: z + delta})
    invariant_checks = []
    for number, generator in enumerate(generators, 1):
        for degree, polynomial in zip((6, 9, 12), invariants):
            assert reduce_omega(polynomial.subs(generator, simultaneous=True) - polynomial) == 0
            invariant_checks.append({"generator": number, "degree": degree, "passed": True})

    aa, bb, cc = -2 * c6, -32 * c9, (4 * c12 - c6**2) / 3
    quartic = sp.expand(u**4 + aa * u**2 + bb * u + cc)
    hesse = x * y * z * (sig1**3 - 27 * sig3)
    discriminant = sp.discriminant(quartic, u)
    assert sp.expand(discriminant - 2**20 * hesse**3) == 0

    jac = sp.det(sp.Matrix(invariants).jacobian((x, y, z)))
    jac_ratio = sp.cancel(jac / hesse**2)
    assert not jac_ratio.free_symbols and jac_ratio != 0

    # On each coordinate mirror the repeated quartic root is explicit.
    repeated = (zz - yy, xx - zz, yy - xx)
    specializations = []
    for variable, repeated_root in zip((x, y, z), repeated):
        polynomial = sp.expand(quartic.subs(variable, 0))
        assert sp.expand(polynomial.subs(u, repeated_root)) == 0
        assert sp.expand(sp.diff(polynomial, u).subs(u, repeated_root)) == 0
        specializations.append(
            {
                "mirror": str(variable) + "=0",
                "repeated_root": str(repeated_root),
                "factorization": str(sp.factor(polynomial)),
            }
        )
    assert sp.expand(quartic.subs({x: 0, y: 0}) - (u - zz) ** 2 * (u + zz) ** 2) == 0
    assert quartic.subs({x: 0, y: 0, z: 0}) == u**4

    result = {
        "status": "passed",
        "scope": "exact local invariant model; it does not prove global cover descent",
        "invariants": {
            "C6": str(sp.expand(c6)),
            "C9": str(sp.expand(c9)),
            "C12": str(sp.expand(c12)),
        },
        "triflection_invariance": invariant_checks,
        "quartic": str(quartic),
        "discriminant_identity": "Disc_u(F)=2^20 * [xyz*((x^3+y^3+z^3)^3-27*x^3*y^3*z^3)]^3",
        "jacobian_ratio_over_hesse_squared": str(jac_ratio),
        "coordinate_mirrors": specializations,
        "strict_triple": "at x=y=z=0 the quartic is u^4; coarse equality of repeated roots does not identify inertia labels",
    }
    (HERE / "hessian_quartic.json").write_text(json.dumps(result, indent=2) + "\n")
    print(
        "PASS: 9 invariant identities, full discriminant identity, nonzero Jacobian, all three mirror factorizations."
    )


if __name__ == "__main__":
    main()
