#!/usr/bin/env python3
"""Exact singularity type of the 279 nodal D30 projection events."""

from pathlib import Path
import flint, sympy as s, json, itertools, time, sys

sys.set_int_max_str_digits(0)
P = Path(__file__).resolve().parent
t = time.monotonic()
D = json.loads((P / "determinantal_dual_plane.json").read_text())
C = json.loads((P / "determinantal_dual_plane_projection_crt.json").read_text())
fact = next(f for f in C["squarefree_factors"] if f["exponent"] == 2)
possible = set(range(280))
witness = []
for p in (103, 107, 109, 113):
    f = flint.nmod_poly([int(c) % p for c in fact["coefficients_ascending"]], p)
    assert f.degree() == 279 and f.gcd(f.derivative()).degree() == 0
    fs = f.factor()[1]
    degrees = [int(g.degree()) for g, m in fs]
    assert all(m == 1 for g, m in fs)
    ss = {0}
    for d in degrees:
        ss |= {x + d for x in list(ss)}
    possible &= ss
    witness.append(
        {
            "prime": p,
            "factor_degrees": degrees,
            "remaining_possible_factor_degrees": sorted(possible),
        }
    )
assert possible == {0, 279}
p = 103
f = flint.nmod_poly([int(c) % p for c in fact["coefficients_ascending"]], p)
lin = next(g for g, m in f.factor()[1] if g.degree() == 1)
v = int(-lin[0] / lin[1]) % p
poly = flint.nmod_poly(
    [sum(int(c) * pow(v, m[1], p) for m, c in D["terms"] if m[0] == i) % p for i in range(31)], p
)
g = poly.gcd(poly.derivative())
assert g.degree() == 1
u = int(-g[0] / g[1]) % p
for ff in C["squarefree_factors"]:
    if ff["exponent"] != 2:
        assert sum(int(c) * pow(v, k, p) for k, c in enumerate(ff["coefficients_ascending"])) % p
x = s.symbols("x0:5")
Q = s.sympify(json.loads((P / "six_node_chart_pencil.json").read_text())["Q"])
a = [1, 3, 7, 11, 0]
b = [2, 5, 13, 23, 0]
ell = [(u + 2 + a[i] + v * b[i]) % p for i in range(5)]
eq = [s.diff(Q, z) - 3 * ell[i] for i, z in enumerate(x)] + [Q - 1]
gb = s.groebner(eq, *x, order="grevlex", modulus=p)
leading = [g.LM(order=gb.order).exponents for g in gb.polys]
std = []
for degree in range(10):
    new = []
    for mm in itertools.product(range(degree + 1), repeat=5):
        if sum(mm) != degree or any(all(a >= b for a, b in zip(mm, l)) for l in leading):
            continue
        new.append(mm)
    std += new
    if not new:
        break
assert len(std) == 2
where = {mm: i for i, mm in enumerate(std)}
mon = [s.prod(z**a for z, a in zip(x, mm)) for mm in std]


def mat(poly):
    M = s.zeros(2)
    for j, m in enumerate(mon):
        rr = gb.reduce(s.expand(poly * m))[1]
        for mm, c in s.Poly(rr, *x, modulus=p).terms():
            M[where[mm], j] = int(c) % p
    return M


mx = mat(x[4])
cp = s.Poly(mx.charpoly().as_expr(), mx.charpoly().gen, modulus=p)
discr = int(s.discriminant(cp.as_expr(), cp.gen)) % p
assert discr
hdet = s.hessian(Q, x).det()
MH = mat(hdet)
hnorm = int(MH.det()) % p
assert hnorm
# Two distinct slopes certify a transverse node and a good Hensel lift.
MS = mat(sum(x))
MB = mat(sum(b[i] * x[i] for i in range(5)))
assert int(MS.det()) % p
SL = (-MB * MS.inv_mod(p)).applyfunc(lambda a: int(a) % p)
sp = s.Poly(SL.charpoly().as_expr(), SL.charpoly().gen, modulus=p)
slope_discriminant = int(s.discriminant(sp.as_expr(), sp.gen)) % p
assert slope_discriminant
out = {
    "verified": True,
    "node_factor_degree": 279,
    "irreducible_over_Q": True,
    "irreducibility_witnesses": witness,
    "sample_prime": p,
    "sample_v": v,
    "sample_u": u,
    "local_polar_dimension": 2,
    "sample_local_groebner_basis": [str(g.as_expr()) for g in gb.polys],
    "sample_x4_polynomial": str(cp.as_expr()),
    "sample_x4_discriminant_mod_p": discr,
    "norm_of_Hessian_determinant_mod_p": hnorm,
    "slope_polynomial_mod_p": str(sp.as_expr()),
    "slope_discriminant_mod_p": slope_discriminant,
    "conclusion": "Every characteristic-zero nodal event is two distinct nondegenerate A1 singularities of F, not one A3 singularity.",
    "seconds": time.monotonic() - t,
}
(P / "determinantal_node_singularity_type.json").write_text(json.dumps(out, indent=2) + "\n")
print("PASS ALL279 TWO A1", out, flush=True)
