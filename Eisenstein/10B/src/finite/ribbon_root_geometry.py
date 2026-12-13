#!/usr/bin/env python3
"""Actual integral roots for the eight explicit orthogonal-ribbon words.
This verifies lattice placement; topological use requires the already chosen
based Y532 braid/commutation homotopies, rather than arbitrary mirror paths.
"""

from pathlib import Path
import json, sys
import numpy as np
import sympy as sp

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "nine_b/lattice"))
import lattice_basics as ar

D = json.loads((ROOT / "ten_b/lattice/fi23_lattice_exact.json").read_text())
S = json.loads((HERE / "orthogonal_ribbon_generators.json").read_text())
G = np.array(D["Y532_Gram"], dtype=np.int64)
B = np.array(D["Y532_root_columns"], dtype=np.int64)
finite_to_lattice = {1: 0, 2: 1, 3: 2, 4: 3, 5: 4, 6: 6, 7: 7, 8: 8, 9: 9, 10: 10, 11: 5}
units = np.array([[1, 0], [-1, 0], [0, 1], [0, -1], [-1, -1], [1, 1]], dtype=np.int64)


def reflect(v, idx, power=1):
    j = finite_to_lattice[idx]
    ip = ar.mul(G[j], v).sum(axis=0)
    c = ar.mul(np.array([1, -1] if power == 1 else [2, 1]), ip)
    assert np.all(c % 3 == 0)
    w = v.copy()
    w[j] -= c // 3
    return w


def vector(seed, word):
    v = np.zeros((11, 2), dtype=np.int64)
    v[finite_to_lattice[seed], 0] = 1
    for idx in reversed(word):
        v = reflect(v, idx)
    return v


rows = []
roots = []
a = np.zeros((11, 2), dtype=np.int64)
a[0, 0] = 1
f1 = np.zeros((11, 2), dtype=np.int64)
f1[5, 0] = 1
for j, k, u in S["selected_j_k_transport"]:
    v = vector(k, u)
    roots.append(v)
    assert np.array_equal(ar.hp(v, v, G), [3, 0])
    assert np.array_equal(ar.hp(a, v, G), [0, 0])
    assert np.array_equal(ar.hp(f1, v, G), [0, 0])
    w = ar.mul(B, v[None, :, :]).sum(axis=1)
    rows.append(
        {
            "j": j,
            "seed": k,
            "transport": u,
            "source_word": u + [k] + [-i for i in reversed(u)],
            "Y532_coordinates": v.tolist(),
            "N_coordinates": w.tolist(),
        }
    )
C = np.stack(roots, axis=1)
H = ar.mm(ar.mm(ar.bar(C).transpose(1, 0, 2), G), C)
real = ar.real_gram(H)
rank = ar.e_to_z(C).rank()
# Add the two normal columns: their sum with the selected root columns may have glue,
# so record exact Smith factors rather than inferring primitivity.
from sympy.matrices.normalforms import smith_normal_form

full = np.concatenate([f1[:, None, :], a[:, None, :], C], axis=1)
snf = smith_normal_form(ar.e_to_z(full), domain=sp.ZZ)
invariants = [abs(int(snf[i, i])) for i in range(min(snf.shape)) if snf[i, i] != 0]
result = {
    "scope": __doc__,
    "normal_roots": ["f1", "a"],
    "roots": rows,
    "selected_root_Gram": H.tolist(),
    "selected_real_rank": rank,
    "selected_Gram_determinant": int(real.det()),
    "selected_Gram_eigenvalues_approx": np.linalg.eigvalsh(np.array(real, dtype=float)).tolist(),
    "selected_plus_normals_smith_factors": invariants,
}
(HERE / "ribbon_root_geometry.json").write_text(json.dumps(result, indent=2) + "\n")
print("PASS all eight roots have norm3 and are exactly perpendicular to f1,a")
print("REAL_RANK", rank, "GRAM_DET", real.det())
print("GRAM_EIGENVALUES", result["selected_Gram_eigenvalues_approx"])
print("ROOTS_PLUS_NORMALS_SNF", invariants)
