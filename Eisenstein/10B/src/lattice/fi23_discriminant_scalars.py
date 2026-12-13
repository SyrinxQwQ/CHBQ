#!/usr/bin/env python3
"""Exact discriminant-module and projective discriminant-kernel comparison."""

from pathlib import Path
import sys, json, itertools
import numpy as np
import sympy as sp
from sympy.matrices.normalforms import smith_normal_form

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "nine_b/lattice"))
import lattice_basics as ar

j = json.loads((HERE / "fi23_lattice_exact.json").read_text())
emb = json.loads((HERE / "fi23_ambient_embedding.json").read_text())
pj = json.loads((HERE / "fi23_pair_primitivity.json").read_text())
G = np.array(j["N_Gram"], dtype=np.int64)
Q = ar.real_gram(G)
Qi = Q.inv()
classes = {tuple([sp.Rational(0)] * 22): sp.zeros(22, 1)}
for i in range(22):
    x = Qi[:, i]
    for y in list(classes.values()):
        z = y.copy()
        for k in range(12):
            classes.setdefault(ar.frac_key(z), z.copy())
            z += x
            if ar.frac_key(z) == ar.frac_key(y):
                break
keys = sorted(classes)
X = [sp.Matrix(k) for k in keys]
idx = {k: i for i, k in enumerate(keys)}
n = len(X)
assert n == 12
zero = idx[tuple([0] * 22)]
add = [[idx[ar.frac_key(x + y)] for y in X] for x in X]
neg = [idx[ar.frac_key(-x)] for x in X]
q = [(x.T * Q * x)[0] % 2 for x in X]
T2 = [i for i in range(n) if add[i][i] == zero]
T3 = [i for i in range(n) if add[add[i][i]][i] == zero]
assert len(T2) == 4 and len(T3) == 3
assert {q[i] for i in T2 if i != zero} == {sp.Integer(1)}
assert {q[i] for i in T3 if i != zero} == {sp.Rational(4, 3)}
S2 = [i for i in T2 if i != zero]
S3 = [i for i in T3 if i != zero]
all_aut = []
for p in itertools.permutations(S2):
    for flip in [False, True]:
        map2 = dict(zip(S2, p))
        map2[zero] = zero
        map3 = {i: neg[i] if flip else i for i in T3}
        f = [None] * n
        for a in T2:
            for b in T3:
                f[add[a][b]] = add[map2[a]][map3[b]]
        assert all(f[add[a][b]] == add[f[a]][f[b]] for a in range(n) for b in range(n))
        assert all(q[f[a]] == q[a] for a in range(n))
        all_aut.append(tuple(f))
assert len(set(all_aut)) == 12
O = sp.diag(*([sp.Matrix([[0, -1], [1, -1]])] * 11))
assert O.T * Q * O == Q and O**3 == sp.eye(22)
omega = tuple(idx[ar.frac_key(O * x)] for x in X)


def compose(a, b):
    return tuple(a[b[i]] for i in range(n))


unitary_aut = {a for a in all_aut if compose(a, omega) == compose(omega, a)}
scalar = []
for s, k in itertools.product([1, -1], range(3)):
    f = tuple(idx[ar.frac_key(s * O**k * x)] for x in X)
    scalar.append({"minus_sign": s == -1, "omega_power": k, "permutation": f})
assert len(unitary_aut) == 6 and {tuple(x["permutation"]) for x in scalar} == unitary_aut
assert len({tuple(x["permutation"]) for x in scalar}) == 6

AZ = sp.Matrix(pj["Allcock_basis_real_columns"])
AZi = AZ.inv()
raw = sp.diag(*([sp.Matrix([[-2, 1], [1, -2]]) / 3] + [sp.Matrix([[2, -1], [-1, 2]]) / 3] * 13))
AQ = AZ.T * raw * AZ
assert all(z.q == 1 for z in AQ) and all(AQ[i, i] % 2 == 0 for i in range(28))
assert AQ.det() == 1
primitive = {}
for name, key in [("M", "M_to_Allcock_columns"), ("N", "N_to_Allcock_columns")]:
    V = np.array(emb[key], dtype=np.int64)
    co = AZi * ar.e_to_z(V)
    assert all(z.q == 1 for z in co)
    S = smith_normal_form(co, domain=sp.ZZ)
    snf = [abs(int(S[i, i])) for i in range(co.cols)]
    assert snf == [1] * co.cols
    primitive[name] = snf
out = {
    "verified": True,
    "discriminant_group_order": 12,
    "two_primary_quadratic_values": ["0", "1", "1", "1"],
    "three_primary_quadratic_values": ["0", "4/3", "4/3"],
    "discriminant_representatives": [[str(z) for z in x] for x in X],
    "addition_table": add,
    "quadratic_values": [str(z) for z in q],
    "full_quadratic_automorphism_order": 12,
    "omega_permutation": omega,
    "E_linear_quadratic_automorphism_order": 6,
    "scalar_actions": scalar,
    "scalar_mu6_maps_isomorphically_to_full_E_linear_discriminant_automorphism_group": True,
    "Allcock_even_unimodular_Gram": [list(map(int, AQ.row(i))) for i in range(28)],
    "ambient_primitive_Smith_invariants": primitive,
    "conclusion": "U(N)_disc maps isomorphically onto PU(N): every projective unitary has a unique representative fixing D(N). Via the primitive unimodular gluing, U(N)_disc is exactly the restrictions of Allcock unitaries fixing M pointwise.",
    "scope": "Arithmetic-group comparison only; normal-stack rigidification and global ball-complement group remain separate.",
}
(HERE / "fi23_discriminant_scalars.json").write_text(json.dumps(out, indent=2) + "\n")
print("PASS D(N): 2-part q=1 on three nonzero classes, 3-part q=4/3 on two nonzero classes.")
print(
    "PASS full quadratic automorphisms 12; E-linear centralizer 6; all six are distinct scalar actions."
)
print("PASS actual Allcock real lattice even unimodular; M,N primitive.")
print("Hence U(N)_disc is canonically isomorphic to full PU(N).")
