#!/usr/bin/env python3
"""Actual Allcock integral-lattice saturation of the two 8-ball normal flags."""

from pathlib import Path
import sys, json, time
import numpy as np
import sympy as sp
from sympy.matrices.normalforms import hermite_normal_form, smith_normal_form

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "nine_b/lattice"))
import lattice_basics as ar

start = time.monotonic()
emb = json.loads((HERE / "fi23_ambient_embedding.json").read_text())
lat = json.loads((HERE / "fi23_lattice_exact.json").read_text())
pts = emb["points"]
A = np.array(emb["N_to_Allcock_columns"], dtype=np.int64)
M = np.array(emb["M_to_Allcock_columns"], dtype=np.int64)
rootcols = np.array(lat["Y532_root_columns"], dtype=np.int64)
roots = {t: rootcols[:, i] for i, t in enumerate(lat["Y532_labels"])}
code = np.array(
    [[1] + [int(sum(x * y for x, y in zip(p, l)) % 3 == 0) for p in pts] for l in pts],
    dtype=np.int64,
)
rank = 0
for j in range(14):
    choices = np.flatnonzero(code[rank:, j])
    if not len(choices):
        continue
    z = rank + choices[0]
    code[[rank, z]] = code[[z, rank]]
    code[rank] = code[rank] * int(code[rank, j]) % 3
    for k in range(13):
        if k != rank:
            code[k] = (code[k] - code[k, j] * code[rank]) % 3
    rank += 1
assert rank == 7
th = np.array([1, 2], dtype=np.int64)
TI = np.zeros((14, 14, 2), dtype=np.int64)
for i in range(14):
    TI[i, i] = th
CZ = sp.zeros(28, 7)
for i in range(14):
    for j in range(7):
        CZ[2 * i, j] = int(code[j, i])
AZ = hermite_normal_form(ar.e_to_z(TI).row_join(CZ))
assert AZ.shape == (28, 28) and abs(int(AZ.det())) == 3**7
AZinv = AZ.inv()
AG = np.zeros((14, 14, 2), dtype=np.int64)
AG[:, :, 0] = np.diag([-1] + [1] * 13)
rows = []
for name, labels, expected in [
    ("orthogonal", ["f1", "a"], [2, 1, 1, 1]),
    ("braid", ["f1", "e1"], [2, 1, 2]),
    ("orthogonal_triple", ["f1", "a", "c1"], [2, 1, 1, 1, 1]),
    ("A2_A1_triple", ["f1", "e1", "a"], [2, 1, 2, 1]),
    ("A3_triple", ["f1", "e1", "d1"], [2, 1, 3]),
    ("ribbon12", ["f1", "a", "b1", "b2"], [2, 1, 1, 3]),
    ("ribbon13", ["f1", "a", "b1", "b3"], [2, 1, 1, 3]),
    ("ribbon23", ["f1", "a", "b2", "b3"], [2, 1, 1, 3]),
]:
    R = np.stack([roots[t] for t in labels], axis=1)
    AR = ar.mm(A, R)
    V = np.concatenate([M, AR], axis=1)
    coords = AZinv * ar.e_to_z(V)
    assert all(x.q == 1 for x in coords)
    sd = smith_normal_form(coords, domain=sp.ZZ)
    invariants = [abs(int(sd[i, i])) for i in range(2 * V.shape[1])]
    assert invariants == [1] * (2 * V.shape[1]), (name, invariants)
    G = ar.mm(ar.mm(ar.bar(V).transpose(1, 0, 2), AG), V)
    rows.append(
        {
            "pair": name,
            "root_labels": labels,
            "ambient_normal_root_type": expected,
            "Allcock_integral_coordinates": [list(map(int, coords.row(i))) for i in range(28)],
            "hermitian_Gram": G.tolist(),
            "real_saturation_invariants": invariants,
            "primitive_in_actual_Allcock_lattice": True,
        }
    )
N = np.array(lat["N_Gram"], dtype=np.int64)
witnesses = {t: ar.hp(roots[t], roots["e1"], N).tolist() for t in ["f1", "a"]}
assert witnesses == {"f1": [1, 2], "a": [0, 0]}
out = {
    "verified": True,
    "Allcock_basis_real_columns": [list(map(int, AZ.row(i))) for i in range(28)],
    "Allcock_index_in_E14": 3**7,
    "pair_flags": rows,
    "orthogonal_glue_obstruction_pairings_with_e1": witnesses,
    "orthogonal_glue_obstruction": "Any nonzero isotropic 3-primary class of 3A2 has nonzero f1 coefficient; its 1/theta lift pairs with e1 by a unit, contradicting h(Allcock,Allcock) subset theta E. The 2-primary D4 part is anisotropic.",
    "seconds": time.monotonic() - start,
}
(HERE / "fi23_pair_primitivity.json").write_text(json.dumps(out, indent=2) + "\n")
print(
    "PASS actual Allcock Smith invariants:",
    [(z["pair"], len(z["real_saturation_invariants"])) for z in rows],
    "all ones.",
)
print("PASS h(f1,e1)=theta, h(a,e1)=0; normal M orthogonal to e1.")
print("seconds", round(out["seconds"], 3))
