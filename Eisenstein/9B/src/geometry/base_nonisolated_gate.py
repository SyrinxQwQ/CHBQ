import json, sympy as s, itertools, time
from pathlib import Path

start = time.time()
D = Path(__file__).resolve().parent.parent
x = s.symbols("x0:5")
q = s.symbols("q0:5")
b = [
    s.sympify(z, locals=dict(zip(map(str, x), x)))
    for z in json.load(open(D / "presentation/six_node_chart_pencil.json"))["five_cubics"]
]
A = s.Matrix([[s.diff(f, t) for f in b] for t in x])
r = s.Matrix([z * (3 * z - sum(x)) for z in x])
v = s.Matrix(
    [s.cancel((-1) ** j * A.minor_submatrix(0, j).det(method="domain-ge") / r[0]) for j in range(5)]
)
print("kernel", list(map(s.factor, v)), flush=True)
assert all(s.expand(z) == 0 for z in A * v)
assert all(s.expand(z) == 0 for z in r.T * A)
adj = A.adjugate()
assert all(s.expand(adj[i, j] - v[i] * r[j]) == 0 for i in range(5) for j in range(5))
print("adj PASS", time.time() - start, flush=True)
delta = s.sympify(
    json.load(open(D / "global/base_hessians.json"))["gcd"], locals=dict(zip(map(str, q), q))
)
vps = [s.Poly(z, *x, domain=s.ZZ) for z in v]
terms = []
for es, c in s.Poly(delta, *q).terms():
    p = s.Poly(c, *x, domain=s.ZZ)
    for vp, e in zip(vps, es):
        if e:
            p *= vp**e
    terms.append(p)
res = sum(terms, s.Poly(0, *x))
assert res.is_zero
print("delta(v)=0 PASS", time.time() - start, flush=True)
parts = [
    ((1, 3, 5), (0, 2, 4)),
    ((1, 2, 5), (0, 3, 4)),
    ((0, 3, 5), (1, 2, 4)),
    ((0, 2, 5), (1, 3, 4)),
    ((0, 1, 5), (2, 3, 4)),
]
z = list(x) + [s.Integer(0)]
for vv, part in zip(v, parts):
    prod = s.prod(z[i] - z[j] for block in part for i, j in itertools.combinations(block, 2))
    assert s.expand(vv - prod) == 0 or s.expand(vv + prod) == 0
partitions = []


def gen(a):
    if len(a) == 6:
        partitions.append(a)
        return
    for k in range(max(a) + 2):
        gen(a + [k])


gen([0])
assert len(partitions) == 203
partition_records = []
for a in partitions:
    vanishing = all(any(len({a[j] for j in I}) < 3 for I in p) for p in parts)
    large = max(a.count(k) for k in set(a)) >= 3
    assert vanishing == large
    partition_records.append({"partition": a, "all_five_products_zero": vanishing})
# All zeros of r are projective triple-indicator points, already in the
# union of the twenty planes given by a repeated triple among z_0,...,z_5.
for I in itertools.combinations(range(5), 3):
    pt = {x[j]: int(j in I) for j in range(5)}
    assert all(rr.subs(pt) == 0 for rr in r)
    assert all(vv.subs(pt) == 0 for vv in v)
Q = s.expand(sum(a * f for a, f in zip(q, b)))
walls = []
for I in itertools.combinations(range(5), 3):
    coeff = s.Poly(Q, *x).coeff_monomial(s.prod(x[j] for j in I))
    pt = {x[j]: int(j in I) for j in range(5)}
    grad = [s.expand(s.diff(Q, y).subs(pt)) for y in x]
    assert grad == [coeff if j in I else -coeff for j in range(5)]
    walls.append(
        {"triple": list(I), "linear_wall": str(coeff), "point": [int(j in I) for j in range(5)]}
    )
out = {
    "verified": True,
    "gradient_matrix": [[str(t) for t in row] for row in A.tolist()],
    "right_kernel": [str(s.factor(t)) for t in v],
    "left_kernel": [str(s.factor(t)) for t in r],
    "adjugate_equals_outer_product": True,
    "Delta_of_right_kernel_identically_zero": True,
    "all_203_equality_partitions": partition_records,
    "rank_at_most_three_locus": "the twenty planes on which three of (x0,x1,x2,x3,x4,0) agree",
    "ten_extra_node_walls": walls,
    "geometric_conclusion": "For Delta nonzero every singular point lies among the six fixed nodes and the ten triple-indicator points; in particular no cubic has a positive-dimensional singular locus.",
    "plane_argument": "On each plane through three old nodes, a singular curve would be a common factor of two quadrics and must meet an old node, contradicting its nonzero Hessian.",
    "seconds": time.time() - start,
}
(D / "geometry/base_nonisolated_gate.json").write_text(json.dumps(out, indent=2) + "\n")
print(
    "PASS: complete rank-drop locus; all Delta-nonzero cubics have isolated singularities.",
    flush=True,
)
