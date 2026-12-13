#!/usr/bin/env python3
"""Exact audits for the root-class homomorphism rigidity theorem.

No finite upper bound on the source group is asserted or needed. The
source has a genuine SU(6,2) quotient, so it is not identified with PSU.
"""

from pathlib import Path
import json, itertools, time
import numpy as np
from source_short_rewrite import free

P = Path(__file__).resolve().parent
t0 = time.monotonic()
short = json.loads((P / "preview_all249_short.json").read_text())
iv = json.loads((P / "preview_all249_invol.json").read_text())
fit = json.loads((P / "d24_u6_fit.json").read_text())
model = json.loads((P / "u6_fischer_action.json").read_text())
ui = json.loads((P / "unitary_fischer_identification.json").read_text())
su = json.loads((P / "su6_lift_check.json").read_text())
assert (
    fit["allows_equal_images_in_order_divides_3_constraints"]
    and fit["exhaustive_with_fixed_standard_E6"]
)
assert len(fit["solutions"]) == 2 and short["generators"] == 12
pairs = {}
pair_witness = {}
for ri, w in enumerate(short["relators"]):
    w = list(map(abs, w))
    if len(w) in (4, 6) and len(set(w)) == 2 and all(w[k] == w[k % 2] for k in range(len(w))):
        key = tuple(sorted(set(w)))
        pairs[key] = len(w) // 2
        pair_witness[key] = ri
axes = [1, 2, 3, 6, 7, 10]
edges = [(i, j) for i, j in itertools.combinations(axes, 2) if pairs[i, j] == 3]
assert len(edges) == 5
collapse = []
for a, b in edges:
    same = {a, b}
    steps = []
    while len(same) < 6:
        progress = False
        for j in axes:
            if j in same:
                continue
            u = next((i for i in sorted(same) if pairs.get(tuple(sorted((i, j)))) == 2), None)
            v = next((i for i in sorted(same) if pairs.get(tuple(sorted((i, j)))) == 3), None)
            if u is not None and v is not None:
                steps.append([j, u, v])
                same.add(j)
                progress = True
        assert progress
    collapse.append({"equal_edge": [a, b], "forced_equal_steps": steps})
same = set(axes)
extra = []
for j in range(1, 13):
    if j in same:
        continue
    u = next(i for i in axes if pairs.get(tuple(sorted((i, j)))) == 2)
    v = next(i for i in axes if pairs.get(tuple(sorted((i, j)))) == 3)
    extra.append([j, u, v])
H = np.array(
    [[0 if i == j or pairs[tuple(sorted((i, j)))] == 2 else 1 for j in axes] for i in axes],
    dtype=np.uint8,
)
assert H.tolist() == ui["Hermitian_Gram"] == su["Hermitian_Gram"]
M = np.array([[0, 0, 0, 0], [0, 1, 2, 3], [0, 2, 3, 1], [0, 3, 1, 2]], dtype=np.uint8)
bar = np.array([0, 1, 3, 2], dtype=np.uint8)
A = H.copy()
det = 1
for k in range(6):
    row = next(i for i in range(k, 6) if A[i, k])
    A[[row, k]] = A[[k, row]]
    pivot = int(A[k, k])
    det = int(M[det, pivot])
    A[k] = M[bar[pivot], A[k]]
    for i in range(6):
        if i != k:
            A[i] ^= M[A[i, k], A[k]]
assert det == 1 and np.array_equal(A, np.eye(6, dtype=np.uint8))
# Explicit raw-meridian conjugacy for all twelve retained Tietze generators.
meridian_audit = []
for i, w in enumerate(short["new_generator_preimages"], 1):
    assert len(w) == 1 and w[0] > 0
    old_label = iv["generators"][w[0] - 1]
    raw = free(iv["new_generator_preimages"][str(old_label)])
    assert len(raw) % 2 == 1 and raw == raw[::-1]
    k = len(raw) // 2
    u = list(raw[:k])
    r = raw[k]
    assert list(raw) == u + [r] + u[::-1]
    meridian_audit.append(
        {
            "short_generator": i,
            "retained_involution_label": old_label,
            "raw_meridian": r,
            "raw_conjugator": u,
            "raw_word": list(raw),
        }
    )


# Build the exact field automorphism between the two normalized solutions.
def norm(v):
    return int(np.bitwise_xor.reduce(M[np.bitwise_xor.reduce(M[v[:, None], H], axis=0), bar[v]]))


V = np.array(
    [
        x
        for x in itertools.product(range(4), repeat=6)
        if next((z for z in x if z), 0) == 1 and norm(np.array(x, dtype=np.uint8)) == 0
    ],
    dtype=np.uint8,
)
assert len(V) == 693
where = {tuple(v): i for i, v in enumerate(V)}
frobenius = np.array([where[tuple(bar[v])] for v in V], dtype=np.int32)
map0 = np.array(
    next(
        z["mapping_zero_based"]
        for z in ui["intertwiners"]
        if z["finite_fit"] == 0 and z["unitary_fit"] == 0
    ),
    dtype=np.int32,
)
map1 = np.array(
    next(
        z["mapping_zero_based"]
        for z in ui["intertwiners"]
        if z["finite_fit"] == 1 and z["unitary_fit"] == 1
    ),
    dtype=np.int32,
)
sigma = np.argsort(map1)[frobenius[map0]]
rp = np.array(model["root_permutations"], dtype=np.int32) - 1
assert len(set(map(int, sigma))) == 693
for r in range(693):
    assert np.array_equal(sigma[rp[r]], rp[sigma[r]][sigma])
for i in range(1, 13):
    assert sigma[fit["solutions"][0][str(i)] - 1] == fit["solutions"][1][str(i)] - 1
assert np.array_equal(sigma[sigma], np.arange(693))
# All 693 Fischer labels really are the Hermitian isotropic root lines.
HV = np.bitwise_xor.reduce(M[H[None, :, :], bar[V][:, None, :]], axis=2)
orth = np.bitwise_xor.reduce(M[HV[:, None, :], V[None, :, :]], axis=2) == 0
fixed = rp == np.arange(693)[None, :]
assert np.array_equal(fixed, orth[np.ix_(map0, map0)])
out = {
    "verified_algebraic_rigidity": True,
    "scope": "Every homomorphism from the 12-generator source to PSU(6,2) sending each generator into the 693 transvection class is either constant of image C2, or belongs to a single Aut(PSU(6,2)) orbit of surjections. No order upper bound on the source is used.",
    "source": "preview_all249_short.json",
    "source_relators": len(short["relators"]),
    "E6_axes": axes,
    "E6_edges": edges,
    "Hermitian_Gram": H.tolist(),
    "Gram_determinant_F4": det,
    "edge_equality_forces_E6_collapse": collapse,
    "E6_collapse_forces_all12": extra,
    "normalized_exhaustive_search_visited": fit["visited"],
    "normalized_solutions": fit["solutions"],
    "equality_allowed_in_m3_constraint": True,
    "raw_meridian_conjugacy": meridian_audit,
    "Aut_equivalence_permutation_zero_based": sigma.tolist(),
    "Aut_equivalence_order": 2,
    "Aut_verified_Fischer_edges": 693 * 693,
    "root_class_Hermitian_orthogonality_verified_pairs": 693 * 693,
    "seconds": time.monotonic() - t0,
}
(P / "homomorphism_rigidity.json").write_text(json.dumps(out, indent=2) + "\n")
print(
    "PASS ROOT-CLASS HOMOMORPHISM RIGIDITY: 2 normalized solutions, Aut-equivalent; all12 meridian conjugacy audited; seconds",
    out["seconds"],
    flush=True,
)
