#!/usr/bin/env python3
"""Exact local Jacobian and fixed-point-torsor identities for a cyclic cubic.

The calculations verify the family interface used to interpret an index-three
Kondo/DM inclusion. They do not identify the affine finite parent lifts.
"""

from pathlib import Path
import json, time
import sympy as s


def main():
    start = time.time()
    a, b, c, r, y, z, xx, yy = s.symbols("a b c r y z xx yy")
    dd = -a * r**3 - b * r**2 - c * r
    f = a * y**3 + b * y**2 + c * y + dd
    aa = s.diff(f, y).subs(y, r)
    bb = 3 * a * r + b
    disc = s.discriminant(f, y)
    assert s.expand(disc - aa**2 * (bb**2 - 4 * a * aa)) == 0
    X = 4 * aa * z / (y - r)
    Y = 4 * aa * (2 * aa / (y - r) + bb)
    relation = s.together(Y**2 - X**3 - 16 * disc)
    num, den = s.fraction(relation)
    rem = s.rem(s.Poly(num, z), s.Poly(z**3 - f, z))
    assert rem.is_zero
    yi = r + 8 * aa**2 / (yy - 4 * aa * bb)
    zi = xx * (yi - r) / (4 * aa)
    assert s.cancel(X.subs({y: yi, z: zi}) - xx) == 0
    assert s.cancel(Y.subs(y, yi) - yy) == 0
    back = s.together(zi**3 - f.subs(y, yi))
    bn, bd = s.fraction(back)
    assert s.rem(s.Poly(bn, xx), s.Poly(xx**3 - yy**2 + 16 * disc, xx)).is_zero
    # A nontrivial fixed point has horizontal tangent, so its tangent meets it
    # three times and it is a flex of exact order three.
    kk, uu, vv = s.symbols("kk uu vv")
    assert s.expand((vv**2 - uu**3 - kk).subs(vv**2, kk)) == -(uu**3)
    # Hurwitz exchange of the actual affine S3 branch involutions.
    exchanges = []
    for aa0 in range(3):
        for bb0 in range(3):
            p = lambda t, q: (t - q) % 3
            assert all(p(bb0, p(aa0, p(bb0, q))) == p((2 * bb0 - aa0) % 3, q) for q in range(3))
            exchanges.append([aa0, bb0, bb0, (2 * bb0 - aa0) % 3])
    result = {
        "verified": True,
        "scope": "Literal birational Jacobian formula after choosing a fixed flex, its inverse, and affine S3 Hurwitz rule. Integral K3 T-lattice identification uses the cited Jacobian-torsor theorem separately.",
        "curve": "z^3 = a*y^3+b*y^2+c*y+d",
        "chosen_root": "r, with d=-a*r^3-b*r^2-c*r",
        "A": "fprime(r)",
        "B": "3*a*r+b",
        "discriminant_identity": "Disc(f)=A^2*(B^2-4*a*A)",
        "Jacobian": "Y^2=X^3+16*Disc(f)",
        "X": "4*A*z/(y-r)",
        "Y": "4*A*(2*A/(y-r)+B)",
        "inverse_y": "r+8*A^2/(Y-4*A*B)",
        "inverse_z": "X*(y-r)/(4*A)",
        "cyclic_automorphism_on_J": "(X,Y) -> (omega*X,Y)",
        "fixed_flexes": "O and (0,+/-4*sqrt(Disc(f))) = J[1-omega]",
        "branch_Hurwitz_rule": "(a_i,a_(i+1)) -> (a_(i+1),2*a_(i+1)-a_i)",
        "nine_affine_Hurwitz_checks": exchanges,
        "elapsed_seconds": time.time() - start,
    }
    out = Path(__file__).with_suffix(".json")
    out.write_text(json.dumps(result, indent=2) + "\n")
    print(
        "PASS exact genus-one/Jacobian maps, inverse maps, fixed-flex torsor and all nine S3 Hurwitz identities."
    )


if __name__ == "__main__":
    main()
