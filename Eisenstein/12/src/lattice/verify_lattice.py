#!/usr/bin/env python3
"""Exact preliminary lattice/combinatorial checks; not a 12-ball proof.

Uses only Python's standard library. Eisenstein numbers are pairs a+b*w,
w^2+w+1=0. Hermitian forms are conjugate-linear in the first argument.
No based-meridian, geometric-generation, or global-descent assertion is
made by this verifier.
"""

from fractions import Fraction
from itertools import permutations, product, combinations
from pathlib import Path
import json

Z = (0, 0)
ONE = (1, 0)
W = (0, 1)
TH = (1, 2)


def add(x, y):
    return (x[0] + y[0], x[1] + y[1])


def neg(x):
    return (-x[0], -x[1])


def mul(x, y):
    a, b = x
    c, d = y
    return (a * c - b * d, a * d + b * c - b * d)


def conj(x):
    return (x[0] - x[1], -x[1])


def herm(v, g, u):
    ans = Z
    for i, a in enumerate(v):
        if a == Z:
            continue
        for j, b in enumerate(u):
            if b != Z and g[i][j] != Z:
                ans = add(ans, mul(mul(conj(a), g[i][j]), b))
    return ans


def basis(n, k):
    v = [Z] * n
    v[k] = ONE
    return v


def scale(v, a):
    return [mul(a, x) for x in v]


def gram(blocks):
    n = sum(blocks) + 2
    g = [[Z] * n for _ in range(n)]
    off = 0
    for d in blocks:
        for k in range(d):
            g[off + k][off + k] = (3, 0)
        for k in range(d - 1):
            g[off + k][off + k + 1] = neg(TH)
            g[off + k + 1][off + k] = TH
        off += d
    g[-2][-1] = TH
    g[-1][-2] = neg(TH)
    return g


def real_gram(g):
    n = len(g)
    bs = []
    for k in range(n):
        v = basis(n, k)
        bs.extend([v, scale(v, W)])
    out = []
    for v in bs:
        row = []
        for u in bs:
            a, b = herm(v, g, u)
            q, r = divmod(2 * a - b, 3)
            assert r == 0
            row.append(q)
        out.append(row)
    return out


def det_int(a):
    a = [row[:] for row in a]
    n = len(a)
    prev = 1
    sign = 1
    for k in range(n - 1):
        p = next((i for i in range(k, n) if a[i][k]), None)
        if p is None:
            return 0
        if p != k:
            a[k], a[p] = a[p], a[k]
            sign = -sign
        pivot = a[k][k]
        for i in range(k + 1, n):
            for j in range(k + 1, n):
                q, r = divmod(a[i][j] * pivot - a[i][k] * a[k][j], prev)
                assert r == 0
                a[i][j] = q
            a[i][k] = 0
        prev = pivot
    return sign * a[-1][-1]


def rank(a):
    a = [[Fraction(x) for x in row] for row in a]
    m = len(a)
    n = len(a[0])
    r = 0
    for c in range(n):
        p = next((i for i in range(r, m) if a[i][c]), None)
        if p is None:
            continue
        a[r], a[p] = a[p], a[r]
        d = a[r][c]
        a[r] = [x / d for x in a[r]]
        for i in range(r + 1, m):
            d = a[i][c]
            if d:
                a[i] = [x - d * y for x, y in zip(a[i], a[r])]
        r += 1
        if r == m:
            break
    return r


g = gram([4, 4, 3])
n = len(g)
assert n == 13
roots = {}
a = [Z] * n
a[-2] = ONE
a[-1] = mul(W, W)
roots["a"] = a
for arm, off, d in [(1, 0, 4), (2, 4, 4), (3, 8, 3)]:
    b = [Z] * n
    b[off + d - 1] = (-1, 0)
    b[-1] = (-1, 0)
    roots[f"b{arm}"] = b
    roots[f"c{arm}"] = basis(n, off + d - 2)
    roots[f"d{arm}"] = scale(basis(n, off + d - 3), (-1, 0))
    if d == 4:
        roots[f"e{arm}"] = basis(n, off)
        f = [Z] * n
        f[off : off + 4] = [neg(TH), (-2, 0), TH, ONE]
        roots[f"f{arm}"] = f
chains = [
    ["a", "b1", "c1", "d1", "e1", "f1"],
    ["a", "b2", "c2", "d2", "e2", "f2"],
    ["a", "b3", "c3", "d3"],
]
expected = {frozenset((a, b)) for ch in chains for a, b in zip(ch, ch[1:])}
for k, v in roots.items():
    assert herm(v, g, v) == (3, 0), k
for a, b in combinations(roots, 2):
    q = herm(roots[a], g, roots[b])
    edge = frozenset((a, b)) in expected
    assert (q != Z) == edge, (a, b, q)
    if edge:
        assert mul(q, conj(q)) == (3, 0)
cols = []
for v in roots.values():
    cols.extend([[x for ab in v for x in ab], [x for ab in scale(v, W) for x in ab]])
real_rank = rank(list(map(list, zip(*cols))))
assert real_rank == 26
real_det = det_int(real_gram(g))
assert real_det == 3
integral_basis_columns = []
for name, v in roots.items():
    if name == "f2":
        continue
    integral_basis_columns.extend(
        [[x for ab in v for x in ab], [x for ab in scale(v, W) for x in ab]]
    )
root_basis_det = det_int(list(map(list, zip(*integral_basis_columns))))
assert abs(root_basis_det) == 1

ga = gram([4, 4, 4])
nu = [Z] * 14
nu[8:12] = [ONE, neg(TH), (-2, 0), TH]


def lift(v):
    return v[:11] + [Z] + v[11:]


assert herm(nu, ga, nu) == (3, 0)
for v in roots.values():
    assert herm(nu, ga, lift(v)) == Z


def primitive_minor(vs, coords):
    columns = []
    for v in vs:
        columns.extend([v, scale(v, W)])
    minor = []
    for c in coords:
        minor.append([v[c][0] for v in columns])
        minor.append([v[c][1] for v in columns])
    ans = det_int(minor)
    assert abs(ans) == 1
    return ans


parent_minor = primitive_minor([lift(roots["f1"]), lift(roots["f2"]), nu], [3, 7, 8])
edge_minor = primitive_minor([lift(roots["e1"]), lift(roots["e2"]), nu], [0, 4, 8])
names = set(roots) - {"f1", "f2"}
assert len(names) == 12
pairs = {frozenset(x) for x in combinations(names, 2)}
old = {frozenset(x) for omitted in ["e1", "e2"] for x in combinations(names - {omitted}, 2)}
missing = pairs - old
assert missing == {frozenset(("e1", "e2"))}
local = []
for deg in range(2, 6):
    s = list(range(deg))
    s[0], s[1] = s[1], s[0]
    central = [p for p in permutations(range(deg)) if all(p[s[i]] == s[p[i]] for i in range(deg))]
    local.append(
        {
            "ambient_block": f"L{deg - 1}",
            "symmetric_degree": deg,
            "centralizer_order": len(central),
            "effective_order": len(central) // 2,
        }
    )
assert [x["centralizer_order"] for x in local] == [2, 2, 4, 12]
iso = {}
for d in [2, 3]:
    vectors = [v for v in product(range(3), repeat=d) if any(v) and sum(x * x for x in v) % 3 == 0]
    iso[str(d)] = len(vectors) // 2
assert iso == {"2": 0, "3": 4}
result = {
    "status": "preliminary exact lattice and finite-local checks passed",
    "scope": "Does not prove based-meridian identities, a geometric upper map, overlap descent, or the Monster theorem.",
    "N": "2L4 + L3 + H",
    "eisenstein_rank": 13,
    "complex_ball_dimension": 12,
    "underlying_real_determinant": real_det,
    "root_graph": "Y553",
    "root_count": len(roots),
    "real_span_rank": real_rank,
    "all_root_norms": 3,
    "integral_basis_omitting_f2_determinant": root_basis_det,
    "ambient_fixed_normal": nu,
    "roots_in_N": roots,
    "primitive_parent_frame_minor": parent_minor,
    "primitive_missing_edge_frame_minor": edge_minor,
    "Y443_candidate_nodes": sorted(names),
    "pair_count": len(pairs),
    "pairs_covered_by_two_Y433_subdiagrams": len(old),
    "missing_pair": sorted(next(iter(missing))),
    "fixed_normal_local_centralizers": local,
    "isotropic_lines_for_kL1_discriminants": iso,
    "next_geometric_gate": "Bind both inherited parent covers to these actual roots and based meridians, transport E7/spider identities, certify the e1/e2 access fan, and establish whole-source generation.",
}
path = Path(__file__).with_name("initial_structure_checks.json")
path.write_text(json.dumps(result, indent=2) + "\n")
print(
    json.dumps(
        {k: v for k, v in result.items() if k not in ["ambient_fixed_normal", "roots_in_N"]},
        indent=2,
    )
)
