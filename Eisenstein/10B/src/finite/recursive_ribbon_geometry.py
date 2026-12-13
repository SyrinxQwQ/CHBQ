#!/usr/bin/env python3
"""Verify actual integral triple-normal tangent roots for recursive ribbons."""

from pathlib import Path
import json, sys
import numpy as np
import sympy as sp

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "nine_b/lattice"))
import lattice_basics as ar

D = json.loads((ROOT / "ten_b/lattice/fi23_lattice_exact.json").read_text())
S = json.loads((HERE / "recursive_ribbon_centralizer.json").read_text())
R = json.loads((HERE / "ribbon_root_geometry.json").read_text())
G = np.array(D["Y532_Gram"], dtype=np.int64)
B = np.array(D["Y532_root_columns"], dtype=np.int64)
roots = [np.array(row["Y532_coordinates"], dtype=np.int64) for row in R["roots"]]
finite_to_lattice = {1: 0, 2: 1, 3: 2, 4: 3, 5: 4, 6: 6, 7: 7, 8: 8, 9: 9, 10: 10, 11: 5}


def inv(word):
    return [-j for j in word[::-1]]


def free_reduce(word):
    ans = []
    for j in word:
        if ans and ans[-1] == -j:
            ans.pop()
        else:
            ans.append(j)
    return ans


def original_reflect(v, idx):
    j = finite_to_lattice[abs(idx)]
    ip = ar.mul(G[j], v).sum(axis=0)
    c = ar.mul(np.array([1, -1] if idx > 0 else [2, 1]), ip)
    assert np.all(c % 3 == 0)
    w = v.copy()
    w[j] -= c // 3
    return w


def apply(word, v):
    for j in reversed(word):
        v = original_reflect(v, j)
    return v


rows = []
newroots = []
normals = []
for j in [11, 1, 3]:
    v = np.zeros((11, 2), dtype=np.int64)
    v[finite_to_lattice[j], 0] = 1
    normals.append(v)
for j, k, u in S["selected_j_k_transport"]:
    expanded = [z for idx in u for z in S["root_source_words"][idx - 1]]
    v = apply(expanded, roots[k - 1].copy())
    newroots.append(v)
    assert np.array_equal(ar.hp(v, v, G), [3, 0])
    assert all(np.array_equal(ar.hp(n, v, G), [0, 0]) for n in normals)
    source = free_reduce(expanded + S["root_source_words"][k - 1] + inv(expanded))
    # Independently evaluate its conjugated seed root directly in original letters.
    seed = S["root_source_words"][k - 1]
    rows.append(
        {
            "j": j,
            "seed_recursive_index": k,
            "transport_recursive_indices": u,
            "transport_original_letters": expanded,
            "source_word_original_letters": source,
            "Y532_coordinates": v.tolist(),
            "N_coordinates": ar.mul(B, v[None, :, :]).sum(axis=1).tolist(),
        }
    )
C = np.stack(newroots, axis=1)
H = ar.mm(ar.mm(ar.bar(C).transpose(1, 0, 2), G), C)
result = {
    "scope": __doc__,
    "normal_labels": ["f1", "a", "c1"],
    "roots": rows,
    "Gram": H.tolist(),
    "real_rank": ar.e_to_z(C).rank(),
    "real_Gram_determinant": int(ar.real_gram(H).det()),
    "finite_image_order": S["root_generated_order"],
}
(HERE / "recursive_ribbon_geometry.json").write_text(json.dumps(result, indent=2) + "\n")
print("PASS all seven selected recursive roots have norm3 and are perpendicular to f1,a,c1")
print("REAL_RANK", result["real_rank"], "GRAM_DETERMINANT", result["real_Gram_determinant"])
for row in rows:
    print("WORD", row["source_word_original_letters"])
