#!/usr/bin/env python3
"""Exact ordinary-node chart for the Fi22 divisor: four traceless 3x3 matrices.

The script verifies the determinant identity, an explicit smooth genus-four
complete intersection over F101, a smooth cubic surface, and maximal chart
Jacobian rank24. The line-bundle/Prym statements are proved separately.
"""

from pathlib import Path
import itertools, json, time
import sympy as sp

HERE = Path(__file__).resolve().parent


def main():
    started = time.monotonic()
    x = sp.symbols("x1:5")
    z = sp.symbols("x0")
    p = 101
    basis = []
    for i, j in itertools.product(range(3), repeat=2):
        if i != j:
            e = sp.zeros(3)
            e[i, j] = 1
            basis.append(e)
    basis.extend([sp.diag(1, -1, 0), sp.diag(0, 1, -1)])
    matrices = [
        sp.Matrix(a)
        for a in [
            [[1, 2, -1], [0, -2, 3], [2, 1, 1]],
            [[-2, 1, 3], [2, 1, -1], [-1, 2, 1]],
            [[0, -2, 1], [1, 3, 2], [3, -1, -3]],
            [[3, 1, 2], [-2, -1, 1], [1, 3, -2]],
        ]
    ]
    assert all(a.trace() == 0 for a in matrices)
    B = sum((v * a for v, a in zip(x, matrices)), sp.zeros(3))
    Q = sp.expand(-sp.trace(B * B) / 2)
    C = sp.expand(B.det())
    F = sp.expand((z * sp.eye(3) + B).det() - z**3)
    assert sp.expand(F - z * Q - C) == 0
    assert all(sp.Poly(f, *x).domain == sp.ZZ for f in [Q, C])
    smooth = []
    for label, polys in [("cubic_surface", [C]), ("canonical_curve", [Q, C])]:
        jac = sp.Matrix([[sp.diff(f, v) for v in x] for f in polys])
        minors = (
            [jac[0, j] for j in range(4)]
            if len(polys) == 1
            else [sp.expand(jac[:, list(js)].det()) for js in itertools.combinations(range(4), 2)]
        )
        for i in range(4):
            xx = [v for j, v in enumerate(x) if j != i]
            eq = [sp.Poly(f.subs(x[i], 1), *xx, modulus=p).as_expr() for f in polys + minors]
            gb = sp.groebner(eq, *xx, modulus=p)
            assert list(gb) == [sp.Integer(1)]
            smooth.append(
                {"object": label, "patch_nonzero_coordinate": str(x[i]), "groebner_basis": ["1"]}
            )
        print("PASS smooth", label, "in all four projective patches over F101")
    mons2 = [v for v in itertools.product(range(3), repeat=4) if sum(v) == 2]
    mons3 = [v for v in itertools.product(range(4), repeat=4) if sum(v) == 3]
    rows = []
    for i in range(4):
        for e in basis:
            dB = x[i] * e
            dQ = sp.Poly(-sp.trace(B * dB), *x)
            dC = sp.Poly(sp.trace(B.adjugate() * dB), *x)
            rows.append(
                [int(dQ.coeff_monomial(v)) % p for v in mons2]
                + [int(dC.coeff_monomial(v)) % p for v in mons3]
            )
    J = sp.Matrix(rows).T

    # Exact modular row reduction records pivot columns and gives a 24x24
    # nonzero minor by a second row-reduction of the selected columns.
    def pivots(a):
        a = [list(map(lambda v: int(v) % p, row)) for row in a.tolist()]
        nr = len(a)
        nc = len(a[0])
        rr = 0
        cols = []
        for cc in range(nc):
            kk = next((i for i in range(rr, nr) if a[i][cc]), None)
            if kk is None:
                continue
            a[rr], a[kk] = a[kk], a[rr]
            inv = pow(a[rr][cc], -1, p)
            a[rr] = [(inv * v) % p for v in a[rr]]
            for i in range(nr):
                if i != rr and a[i][cc]:
                    v = a[i][cc]
                    a[i] = [(u - v * w) % p for u, w in zip(a[i], a[rr])]
            cols.append(cc)
            rr += 1
            if rr == nr:
                break
        return cols

    pc = pivots(J)
    pr = pivots(J[:, pc].T)
    assert len(pc) == len(pr) == 24
    det = int(J.extract(pr, pc).det()) % p
    assert det
    # Simultaneous conjugation supplies exactly the eight-dimensional kernel.
    tangent = []
    for e in basis:
        columns = []
        for a in matrices:
            da = e * a - a * e
            columns.extend(
                [int(da[i, j]) for i, j in itertools.product(range(3), repeat=2) if i != j]
            )
            columns.extend([int(da[0, 0]), int(-da[2, 2])])
        tangent.append(columns)
    T = sp.Matrix(tangent).T
    assert len(pivots(T)) == 8
    assert all(int(v) % p == 0 for v in J * T)
    print(
        "PASS parameter Jacobian rank24; 24x24 minor=",
        det,
        "mod101; kernel is simultaneous conjugation",
    )
    B2 = B * B
    petri = sp.Matrix(
        [
            [
                int(sp.Poly(B2[i, j], *x).coeff_monomial(v)) % p
                for i, j in itertools.product(range(3), repeat=2)
            ]
            for v in mons2
        ]
    )
    qcol = sp.Matrix([int(sp.Poly(Q, *x).coeff_monomial(v)) % p for v in mons2])
    assert len(pivots(petri)) == 9 and len(pivots(petri.row_join(qcol))) == 9
    print(
        "PASS Prym-canonical Petri multiplication rank8 modulo the canonical quadric; kernel dimension1"
    )
    data = {
        "verified": True,
        "scope": "Exact algebraic ordinary-node chart and explicit genericity witnesses; no identification of competing restricted reflection covers is claimed.",
        "matrices": [a.tolist() for a in matrices],
        "Q": str(Q),
        "C": str(C),
        "F": "x0*Q+C",
        "finite_field_prime": p,
        "smoothness_checks": smooth,
        "parameter_Jacobian_rank": 24,
        "parameter_Jacobian_mod101": J.tolist(),
        "minor_rows": pr,
        "minor_columns": pc,
        "minor_determinant_mod101": det,
        "conjugation_tangent_matrix": T.tolist(),
        "conjugation_kernel_dimension": 8,
        "Petri_quadratic_coefficients_mod101": petri.tolist(),
        "canonical_quadric_coefficients_mod101": list(qcol),
        "Petri_rank_after_quotient_by_quadric": 8,
        "Petri_kernel_dimension": 1,
        "moduli_dimension": 32 - 8 - 16,
        "curve_degree": 6,
        "curve_genus": 4,
        "seconds": time.monotonic() - started,
    }
    (HERE / "nodal_determinantal_eight_chart.json").write_text(
        json.dumps(data, indent=2, default=int) + "\n"
    )
    print("seconds", round(data["seconds"], 3))


if __name__ == "__main__":
    main()
