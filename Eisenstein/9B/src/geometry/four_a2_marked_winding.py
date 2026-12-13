#!/usr/bin/env python3
"""Exact G4 quotient jets for the oriented chordal base noose.

This verifies the polynomial part of the accompanying analytic lemma.
The selected fixed-vector branch is identified geometrically by c beta=-beta.
It does not identify a zero-section base lift with this chordal lift.
"""

from pathlib import Path
import json
import sympy as s

D = Path(__file__).resolve().parent
omega, x, y, z, q, U, V, u1, v1 = s.symbols("omega x y z q U V u1 v1")
modulus = omega**2 + omega + 1
theta = 1 + 2 * omega


def nf(value):
    numerator, denominator = s.fraction(s.cancel(value))
    return s.rem(s.expand(numerator * s.invert(denominator, modulus, omega)), modulus, omega)


def mnf(matrix):
    return matrix.applyfunc(nf)


R = s.Matrix([[omega, 1 + omega], [0, 1]])
S = s.Matrix([[1, 0], [-1 - omega, omega]])
G = s.Matrix([[3, -theta], [theta, 3]])
delta = s.Matrix([omega, 1])
beta = s.Matrix([s.Rational(1, 2), s.Rational(1, 2)])
P = s.Matrix.hstack(delta, beta)
c = mnf(R * S)
cbasis = mnf(P.inv() * c * P)
assert cbasis == s.diag(1 + omega, -1)  # 1+omega=-omega^2
assert mnf(cbasis**2) == s.diag(omega, 1)
barP = P.applyfunc(lambda a: nf(a.subs(omega, -1 - omega)))
assert mnf(barP.T * G * P) == s.diag(3, s.Rational(3, 2))

# The old G4 coordinates are (X,Y)=x delta + y beta.
X, Y = P * s.Matrix([x, y])
A4 = nf(X * Y * (X * X - theta * X * Y - Y * Y))
B6 = nf(
    (X * X + Y * Y)
    * (X**4 - 2 * theta * X**3 * Y - 6 * X * X * Y * Y + 2 * theta * X * Y**3 + Y**4)
)
assert nf(A4 + theta * x**3 * y / 2 + theta * y**4 / 16) == 0
assert nf(B6 - x**6 - s.Rational(5, 2) * x**3 * y**3 + y**6 / 8) == 0
Azy = -theta * z * y / 2 - theta * y**4 / 16
Bzy = z * z + s.Rational(5, 2) * z * y**3 - y**6 / 8
assert nf(A4 - Azy.subs(z, x**3)) == 0
assert nf(B6 - Bzy.subs(z, x**3)) == 0

# t=q^2 is the oriented base parameter.  Set z=q U, y=q V.
# If A4(t)=u1 t+O(t^2), B6(t)=v1 t+O(t^2), v1!=0,
# the leading equations are (-theta U V/2,U^2)=(u1,v1).
rescaledA = nf(Azy.subs({z: q * U, y: q * V}) / q**2)
rescaledB = nf(Bzy.subs({z: q * U, y: q * V}) / q**2)
assert nf(rescaledA + theta * U * V / 2 + theta * q**2 * V**4 / 16) == 0
assert nf(rescaledB - U**2 - s.Rational(5, 2) * q**2 * U * V**3 + q**4 * V**6 / 8) == 0
jac = s.Matrix(
    [[s.diff(rescaledA, U), s.diff(rescaledA, V)], [s.diff(rescaledB, U), s.diff(rescaledB, V)]]
)
jac0 = mnf(jac.subs(q, 0))
assert nf(jac0.det() - theta * U**2) == 0
assert nf(Azy.subs({z: -z, y: -y}) - Azy) == 0
assert nf(Bzy.subs({z: -z, y: -y}) - Bzy) == 0

out = {
    "verified": True,
    "ring": "Q[omega]/(omega^2+omega+1)",
    "delta": [str(a) for a in delta],
    "beta": [str(a) for a in beta],
    "Coxeter_on_delta_beta": [[str(a) for a in row] for row in cbasis.tolist()],
    "Coxeter_square_on_delta_beta": [["omega", "0"], ["0", "1"]],
    "G4_degree4_in_fixed_beta_coordinates": str(Azy),
    "G4_degree6_in_fixed_beta_coordinates": str(Bzy),
    "C3_quotient_coordinate": "z=x^3",
    "oriented_base_parameter": "t=q^2",
    "rescaled_degree4": str(rescaledA),
    "rescaled_degree6": str(rescaledB),
    "IFT_Jacobian_at_q_zero": str(nf(jac0.det())),
    "IFT_nonvanishing": "theta*U(0)^2=theta*v1 != 0",
    "selected_branch": "z=q*unit(q^2), y=q*analytic(q^2)",
    "positive_q_noose_z_winding": 1,
    "four_block_noose": "delta_1 delta_2 delta_3 delta_4 in the completed local C2^4",
    "scope": "The chordal-neighborhood lift only; no identification with the zero-section lift or deletion of mu3.",
}
(D / "four_a2_marked_winding.json").write_text(json.dumps(out, indent=2) + "\n")
print("PASS: exact G4 invariants in (delta,beta) coordinates")
print("PASS: c=diag(-omega^2,-1), c^2=diag(omega,1)")
print("PASS: oriented-branch IFT determinant theta*v1 is nonzero")
print("CONCLUSION: each selected local ordinary coordinate has positive winding one")
