#!/usr/bin/env python3
"""Exact Gaussian nine-ball lattice and finite root-configuration certificate.

Run from any working directory: python /path/to/package/code/verify_q9_lattice.py
Requires SymPy; all calculations use exact Gaussian integers/rationals.

Conventions: conjugate-linear first argument; p=1+i. The 32 roots are
transcribed from Basak, PJM 307 (2020), Lemma 5.2. This program certifies the
finite root configuration, its connected incidence graph, lattice generation,
and the explicit interchange of two orthogonal Gaussian D4 blocks.

The finite connected graph alone does NOT prove transitivity on all roots.
The Q9 proof additionally uses Basak's global height reduction (Lemmas 4.5,
4.6 and the proof of Theorem 5.9), as stated in the accompanying proof.
"""

import json
from collections import deque
from pathlib import Path
import sympy as S
from sympy.matrices.normalforms import hermite_normal_form

I = S.I
p = 1 + I
pb = 1 - I
PACKAGE = Path(__file__).resolve().parents[1]
OUT = PACKAGE / "results"


def simp(M):
    return M.applyfunc(S.simplify)


def star(M):
    return S.conjugate(M.T)


def enc(x):
    a, b = S.expand(x).as_real_imag()
    return [int(a), int(b)] if a.q == b.q == 1 else [str(a), str(b)]


def encmat(M):
    return [[enc(M[j, k]) for k in range(M.cols)] for j in range(M.rows)]


# Basak's standard-coordinate realization of 4D4^G + H_p.
Hstd = S.diag(*([1] * 8), 1, 1)
Hstd[8:10, 8:10] = S.Matrix([[0, pb], [p, 0]])
B = S.zeros(10)
for j in range(4):
    B[2 * j, 2 * j] = 1
    B[2 * j + 1, 2 * j] = 1
    B[2 * j + 1, 2 * j + 1] = pb
B[8, 8] = 1
B[9, 9] = 1
G9 = simp(star(B) * Hstd * B)
Binv = B.inv()

root = {}
point = {}
plane = {}
a = (1, 1, 1, 1)
z = (0, 0, 0, 0)


def vec(entries):
    return S.Matrix(entries)


root["a"] = vec([0] * 8 + [-1, -1])
point["a"] = a
root["z"] = -vec([1] * 8 + [-1 + 2 * I, 1])
point["z"] = z
for j in range(4):
    j1 = j + 1
    c = [0] * 10
    c[2 * j : 2 * j + 2] = [-1, 1]
    root[f"c{j1}"] = vec(c)
    point[f"c{j1}"] = tuple(int(k != j) for k in range(4))
    g = [-1] * 8 + [-2 * I, -2]
    g[2 * j : 2 * j + 2] = [0, -2]
    root[f"g{j1}"] = vec(g)
    point[f"g{j1}"] = tuple(int(k == j) for k in range(4))
    b = [0] * 8 + [-1, 0]
    b[2 * j + 1] = p
    root[f"b{j1}"] = vec(b)
    plane[f"b{j1}"] = (tuple(int(k != j) for k in range(4)), 1)
    d = [0] * 10
    d[2 * j] = -p
    root[f"d{j1}"] = vec(d)
    plane[f"d{j1}"] = (tuple(int(k == j) for k in range(4)), 0)
    f = [0] * 8 + [I * p, p]
    for k in range(4):
        if k != j:
            f[2 * k + 1] = p
    root[f"f{j1}"] = vec(f)
    plane[f"f{j1}"] = (tuple(int(k != j) for k in range(4)), 0)
    h = [0] * 8 + [p - 3, p]
    for k in range(4):
        h[2 * k + 1] = p
    h[2 * j] = p
    root[f"h{j1}"] = vec(h)
    plane[f"h{j1}"] = (tuple(int(k == j) for k in range(4)), 1)
for j in range(4):
    for k in range(j + 1, 4):
        e = [0] * 8 + [-I, -1]
        for q in (j, k):
            e[2 * q : 2 * q + 2] = [-1, -1]
        name = f"e{j + 1}{k + 1}"
        root[name] = vec(e)
        point[name] = tuple(int(q not in (j, k)) for q in range(4))
names = list(point) + list(plane)
R = S.Matrix.hstack(*(root[n] for n in names))
C = simp(Binv * R)
assert all(x.as_real_imag()[0].is_Integer and x.as_real_imag()[1].is_Integer for x in C)
Gram = simp(star(R) * Hstd * R)


def expected(u, v):
    if u == v:
        return 2
    if u in point and v in point:
        return -2 if tuple(x ^ 1 for x in point[u]) == point[v] else 0
    if u in plane and v in plane:
        nu, eu = plane[u]
        nv, ev = plane[v]
        return -2 if nu == nv and eu != ev else 0
    if u in point:
        nv, ev = plane[v]
        return p if sum(x * y for x, y in zip(point[u], nv)) % 2 == ev else 0
    return S.conjugate(expected(v, u))


for j, u in enumerate(names):
    for k, vv in enumerate(names):
        assert S.expand(Gram[j, k] - expected(u, vv)) == 0
assert Gram.rank() == 10 and G9.det() == -32


def gaussian_lattice_index(C):
    re = C.applyfunc(lambda x: S.expand(x).as_real_imag()[0])
    im = C.applyfunc(lambda x: S.expand(x).as_real_imag()[1])
    ZZ = re.row_join(-im).col_join(im.row_join(re))
    HH = hermite_normal_form(ZZ)
    assert HH.rows == HH.cols
    return abs(int(HH.det()))


index32 = gaussian_lattice_index(C)
xnames = ["a"] + [f"{q}{j}" for j in range(1, 5) for q in ("b", "c", "d")]
X = R[:, [names.index(n) for n in xnames]]
GX = simp(star(X) * Hstd * X)
assert GX.rank() == 10
index13 = gaussian_lattice_index(simp(Binv * X))


# Nine-ball assertions and an explicit connected spanning tree.
assert len(names) == 32 and len(set(names)) == 32
assert all(Gram[j, j] == 2 for j in range(32))
assert index32 == 1 and index13 == 1
D = S.Matrix([[2, pb], [p, 2]])
H = S.Matrix([[0, pb], [p, 0]])
assert G9 == S.diag(D, D, D, D, H)
# Each D block is positive definite (principal minors 2 and 2), and H
# has eigenvalues +/-sqrt(2); hence the Hermitian signature is (9,1).
assert D[0, 0] == 2 and D.det() == 2 and H.det() == -2

adjacency = {n: [] for n in names}
edges = []
for j, u in enumerate(names):
    for k in range(j + 1, len(names)):
        w = names[k]
        pairnorm = S.expand(Gram[j, k] * S.conjugate(Gram[j, k]))
        if pairnorm == 2:
            adjacency[u].append(w)
            adjacency[w].append(u)
            edges.append([u, w])
seen = {names[0]}
queue = deque([names[0]])
spanning_tree = []
while queue:
    u = queue.popleft()
    for w in adjacency[u]:
        if w not in seen:
            seen.add(w)
            queue.append(w)
            spanning_tree.append([u, w])
assert len(seen) == 32 and len(spanning_tree) == 31
assert len(edges) == 128 and all(len(adjacency[n]) == 8 for n in names)

# The first and second rank-two D4 blocks are literally interchanged.
swap_indices = [2, 3, 0, 1, 4, 5, 6, 7, 8, 9]
P = S.eye(10)[:, swap_indices]
assert P * P == S.eye(10)
assert simp(star(P) * G9 * P) == G9
assert all(P[:, j] == S.eye(10)[:, swap_indices[j]] for j in range(10))
assert abs(int(P.det())) == 1

certificate = {
    "scope": "Nine-ball lattice and finite configuration only; global root transitivity also uses Basak height reduction.",
    "field": "Q(i), computed exactly",
    "coefficient_ring": "Z[i]",
    "inner_product_convention": "conjugate-linear in first argument",
    "primary_source": {
        "author": "Tathagata Basak",
        "title": "A new complex reflection group in PU(9,1) and the Barnes-Wall lattice",
        "publication": "Pacific Journal of Mathematics 307 (2020), 13-50",
        "doi": "10.2140/pjm.2020.307.13",
        "root_coordinates": "Lemma 5.2",
        "global_orbit_input": "Lemmas 4.5, 4.6 and proof of Theorem 5.9",
        "url": "https://msp.org/pjm/2020/307-1/pjm-v307-n1-p02-p.pdf",
    },
    "lattice": {
        "decomposition": "4 D4^G orthogonal H_(1+i)",
        "gaussian_rank": 10,
        "hermitian_signature": [9, 1],
        "gram_determinant": int(G9.det()),
        "basis_in_standard_coordinates": encmat(B),
        "standard_hermitian_matrix": encmat(Hstd),
        "gram_matrix": encmat(G9),
    },
    "root_configuration": {
        "names": names,
        "count": len(names),
        "all_norms_equal_two": True,
        "coordinate_columns_in_lattice_basis": encmat(C),
        "coordinate_columns_in_standard_basis": encmat(R),
        "gram_matrix": encmat(Gram),
        "gram_rank": int(Gram.rank()),
        "generated_lattice_index": index32,
        "thirteen_root_names": xnames,
        "thirteen_root_gram_rank": int(GX.rank()),
        "thirteen_root_generated_lattice_index": index13,
    },
    "incidence_graph": {
        "edge_rule": "distinct roots with squared absolute inner product 2",
        "edge_count": len(edges),
        "all_degrees_equal_eight": True,
        "connected": len(seen) == 32,
        "edges": edges,
        "spanning_tree_root": names[0],
        "spanning_tree": spanning_tree,
        "global_scope_note": "This connectivity concerns 32 roots. The infinite root set is handled by the separately cited global height-reduction theorem.",
    },
    "block_swap": {
        "zero_based_basis_permutation": swap_indices,
        "matrix": [[int(P[j, k]) for k in range(10)] for j in range(10)],
        "integral_unitary": True,
        "square_is_identity": True,
        "exchanged_blocks": [[0, 1], [2, 3]],
        "fixed_basis_indices": [4, 5, 6, 7, 8, 9],
        "interpretation": "Exchanges D_A and D_B and fixes L5, so the induced Q9 automorphism transports c_B to a conjugate of c_A.",
    },
}
OUT.mkdir(parents=True, exist_ok=True)
target = OUT / "q9_lattice_certificate.json"
target.write_text(json.dumps(certificate, ensure_ascii=False, indent=2) + "\n")
summary = {
    "lattice_rank": 10,
    "signature": [9, 1],
    "gram_determinant": int(G9.det()),
    "root_count": 32,
    "all_root_norms": 2,
    "root_gram_rank": int(Gram.rank()),
    "generated_lattice_index": index32,
    "thirteen_root_generated_lattice_index": index13,
    "incidence_edges": len(edges),
    "incidence_connected": True,
    "spanning_tree_edges": len(spanning_tree),
    "block_swap_integral_unitary": True,
    "block_swap_order": 2,
    "certificate": "results/q9_lattice_certificate.json",
    "global_root_orbit": "Uses separately cited Basak height reduction; not claimed from finite connectivity alone.",
}
print(json.dumps(summary, ensure_ascii=False, indent=2))
print("All exact nine-ball lattice checks passed.")
