#!/usr/bin/env python3
"""Exact A2/A3 test for all 84 cusp critical values via Galois irreducibility."""

from pathlib import Path
import flint, sympy as s, json, itertools, time, sys

sys.set_int_max_str_digits(0)
P = Path(__file__).resolve().parent
t = time.monotonic()
D = json.loads((P / "determinantal_dual_plane.json").read_text())
C = json.loads((P / "determinantal_dual_plane_projection_crt.json").read_text())
fact = next(f for f in C["squarefree_factors"] if f["exponent"] == 3)
possible = {0, 84}
modfacts = []
for p in (107, 109):
    f = flint.nmod_poly([int(c) % p for c in fact["coefficients_ascending"]], p)
    assert f.degree() == 84 and f.gcd(f.derivative()).degree() == 0
    fs = f.factor()[1]
    degrees = [int(g.degree()) for g, m in fs]
    assert all(m == 1 for g, m in fs)
    subs = {0}
    for d in degrees:
        subs |= {x + d for x in list(subs)}
    if len(modfacts) == 0:
        possible = subs
    else:
        possible &= subs
    modfacts.append(
        {"prime": p, "factor_degrees": degrees, "possible_subset_degrees": sorted(subs)}
    )
assert possible == {0, 84}
p = 101
f = flint.nmod_poly([int(c) % p for c in fact["coefficients_ascending"]], p)
linear = [g for g, m in f.factor()[1] if g.degree() == 1]
assert linear
v = int(-linear[0][0] / linear[0][1]) % p
poly = flint.nmod_poly(
    [sum(int(c) * pow(v, m[1], p) for m, c in D["terms"] if m[0] == i) % p for i in range(31)], p
)
g = poly.gcd(poly.derivative())
assert g.degree() == 1
u = int(-g[0] / g[1]) % p
print("rational cusp mod", p, "v", v, "u", u, flush=True)
x = s.symbols("x0:5")
Q = s.sympify(json.loads((P / "six_node_chart_pencil.json").read_text())["Q"])
a = [1, 3, 7, 11, 0]
b = [2, 5, 13, 23, 0]
ell = [(u + 2 + a[i] + v * b[i]) % p for i in range(5)]
eq = [s.diff(Q, z) - 3 * ell[i] for i, z in enumerate(x)] + [Q - 1]
gb = s.groebner(eq, *x, order="grevlex", modulus=p)
leading = [g.LM(order=gb.order).exponents for g in gb.polys]
std = []
for deg in range(10):
    new = []
    for mm in itertools.product(range(deg + 1), repeat=5):
        if sum(mm) != deg or any(all(a >= b for a, b in zip(mm, ll)) for ll in leading):
            continue
        new.append(mm)
    std += new
    if not new:
        break
print("local polar algebra dimension", len(std), "gb", list(gb), flush=True)
assert len(std) == 2
where = {mm: i for i, mm in enumerate(std)}
mon = [s.prod(z**a for z, a in zip(x, mm)) for mm in std]


def mat(poly):
    M = s.zeros(len(std))
    for j, m in enumerate(mon):
        r = gb.reduce(s.expand(poly * m))[1]
        for mm, c in s.Poly(r, *x, modulus=p).terms():
            M[where[mm], j] = int(c) % p
    return M


point = [int(s.trace(mat(z))) * pow(2, -1, p) % p for z in x]
assert all(int(e.subs(dict(zip(x, point)))) % p == 0 for e in eq)
H = s.hessian(Q, x).subs(dict(zip(x, point)))
HF = flint.nmod_mat([[int(H[i, j]) % p for j in range(5)] for i in range(5)], p)
rank = HF.rank()
assert rank == 4
# Exact modular RREF to find kernel.
A = [[int(H[i, j]) % p for j in range(5)] for i in range(5)]
piv = []
r = 0
for col in range(5):
    pivot = next((i for i in range(r, 5) if A[i][col]), None)
    if pivot is None:
        continue
    A[r], A[pivot] = A[pivot], A[r]
    inv = pow(A[r][col], -1, p)
    A[r] = [v * inv % p for v in A[r]]
    for i in range(5):
        if i != r:
            c = A[i][col]
            A[i] = [(z - c * w) % p for z, w in zip(A[i], A[r])]
    piv.append(col)
    r += 1
free = next(i for i in range(5) if i not in piv)
ker = [0] * 5
ker[free] = 1
for i, col in enumerate(piv):
    ker[col] = -A[i][free] % p
assert all(sum(int(H[i, j]) * ker[j] for j in range(5)) % p == 0 for i in range(5))
# A nonsingular seven-equation lifting avoids relying on a possibly bad
# specialization of a rational-function identity.
U, V = s.symbols("U V")
Hpoly = s.hessian(Q, x)
E7 = [s.diff(Q, x[i]) - 3 * (U + 2 + a[i] + V * b[i]) for i in range(5)] + [Q - 1, Hpoly.det()]
pnt = dict(zip(x, point))
pnt.update({U: u, V: v})
J7 = s.Matrix(E7).jacobian(x + (U, V)).subs(pnt)
J7det = int(J7.det()) % p
assert J7det != 0
for ff in C["squarefree_factors"]:
    if ff["exponent"] != 3:
        assert (
            sum(int(c) * pow(v, k, p) for k, c in enumerate(ff["coefficients_ascending"])) % p != 0
        )
value = int(Q.subs(dict(zip(x, ker)))) % p
assert value != 0, (point, ker)
assert sum(ell[i] * ker[i] for i in range(5)) % p == 0
out = {
    "verified": True,
    "cusp_factor_degree": 84,
    "irreducible_over_Q": True,
    "irreducibility_factor_degree_witnesses": modfacts,
    "remaining_possible_factor_degrees": sorted(possible),
    "sample_prime": p,
    "sample_v": v,
    "sample_u": u,
    "sample_ell": ell,
    "sample_critical_point": point,
    "local_polar_algebra_dimension": 2,
    "sample_Hessian_rank": rank,
    "sample_Hessian_kernel": ker,
    "Q_of_kernel_mod_p": value,
    "Hensel_7x7_Jacobian_determinant_mod_p": J7det,
    "conclusion": "All 84 characteristic-zero cusp singularities have A2, not A3, in F=Q-ell^3.",
    "scope": "Uses unique critical point over each cusp value, local polar length2, nonzero Q(kernel), and irreducibility of the degree84 cusp factor.",
    "seconds": time.monotonic() - t,
}
(P / "determinantal_cusp_singularity_type.json").write_text(json.dumps(out, indent=2) + "\n")
print("PASS ALL84 A2", value, "seconds", time.monotonic() - t, flush=True)
