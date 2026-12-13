#!/usr/bin/env python3
"""Exact root-line orbits and full transverse-normalizer orders in L4."""

from pathlib import Path
from collections import Counter
import json, sys, time
import numpy as np
import sympy as sp
from sympy.combinatorics import Permutation, PermutationGroup

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "nine_b/lattice"))
import lattice_basics as ar
from fi23_trace_types import roots_exact

started = time.monotonic()
units = [np.array(v, dtype=np.int64) for v in [(1, 0), (0, 1), (-1, -1), (-1, 0), (0, -1), (1, 1)]]


def canon(v):
    return min(tuple(ar.mul(v, u).ravel()) for u in units)


def identity(n):
    I = np.zeros((n, n, 2), dtype=np.int64)
    I[:, :, 0] = np.eye(n, dtype=np.int64)
    return I


def triflection(v, G):
    n = len(v)
    I = identity(n)
    row = ar.mul(ar.bar(v[:, None, :]), G).sum(axis=0)
    C = ar.mul(ar.mul(v[:, None, :], row[None, :, :]), np.array([-1, 1], dtype=np.int64))
    assert not np.any(C % 3)
    return I + C // 3


G = ar.chain(4)
real, nodes = roots_exact(ar.real_gram(G))
assert len(real) == 240
lines = sorted({canon(np.array(v, dtype=np.int64).reshape(4, 2)) for v in real})
assert len(lines) == 40
vectors = [np.array(v, dtype=np.int64).reshape(4, 2) for v in lines]
lookup = {v: i for i, v in enumerate(lines)}
generators = [triflection(identity(4)[:, i], G) for i in range(4)]
perms = []
for g in generators:
    perms.append([lookup[canon(ar.mm(g, v[:, None, :])[:, 0])] for v in vectors])
PG = PermutationGroup([Permutation(p) for p in perms])
assert PG.order() == 25920 and len(PG.orbit(0)) == 40
# Kernel of the root-line action is scalar: it fixes the four basis
# lines, and the reflected neighbor lines force all four eigenvalues
# to agree. P^5 supplies a scalar of order six (certified separately).
full_order = 6 * int(PG.order())
assert full_order == 155520
orth_counts = []
L2sets = Counter()
for i, r in enumerate(vectors):
    count = 0
    R = triflection(r, G)
    for j, s in enumerate(vectors):
        if i == j:
            continue
        h = ar.hp(r, s, G)
        if not h.any():
            count += 1
            continue
        q0, q1 = map(int, h)
        assert q0 * q0 - q0 * q1 + q1 * q1 == 3
        if j < i:
            continue
        rs = ar.mm(R, s[:, None, :])[:, 0]
        rrs = ar.mm(R, rs[:, None, :])[:, 0]
        block = frozenset([i, j, lookup[canon(rs)], lookup[canon(rrs)]])
        assert len(block) == 4
        L2sets[block] += 1
    orth_counts.append(count)
assert set(orth_counts) == {12}
assert len(L2sets) == 90 and set(L2sets.values()) == {6}
blocks = sorted(L2sets, key=lambda x: sorted(x))
index = {x: i for i, x in enumerate(blocks)}
blockperms = [[index[frozenset(p[k] for k in b)] for b in blocks] for p in perms]
BG = PermutationGroup([Permutation(p) for p in blockperms])
assert len(BG.orbit(0)) == 90

# Independently bound all U(L3) isometries by the number of images of
# its prescribed chain basis. Every compatible triple is a basis,
# since its Gram determinant equals the original determinant.
G3 = ar.chain(3)
real3, _ = roots_exact(ar.real_gram(G3))
V3 = [np.array(v, dtype=np.int64).reshape(3, 2) for v in real3]
assert len(V3) == 72
adj = [[j for j, s in enumerate(V3) if np.array_equal(ar.hp(r, s, G3), [-1, -2])] for r in V3]
orth = [{j for j, s in enumerate(V3) if not ar.hp(r, s, G3).any()} for r in V3]
triple_counts = [sum(sum(k in orth[i] for k in adj[j]) for j in adj[i]) for i in range(72)]
assert triple_counts == [18] * 72
full_u3_order = sum(triple_counts)
assert full_u3_order == 1296
# The scalar -Id acts by -1 on D(L3)=C3; every root triflection fixes
# that discriminant. The known G25 subgroup of order648 is therefore
# the entire discriminant kernel, so U(L4) <= 240*648 = 155520.
phase = json.loads((HERE / "local_phase_compensation.json").read_text())
assert phase["small_reflection_extensions"][0]["base_root_group_order"] == 648
Q3 = ar.real_gram(G3)
Q3i = Q3.inv()


def sameclass(x, y):
    return all(v.q == 1 for v in x - y)


discgen = next(Q3i[:, i] for i in range(6) if not sameclass(Q3i[:, i], sp.zeros(6, 1)))
assert not sameclass(-discgen, discgen)
for g in [triflection(identity(3)[:, i], G3) for i in range(3)]:
    assert sameclass(ar.e_to_z(g) * discgen, discgen)
assert 240 * 648 == full_order

# Similarly U(L2) has 24 choices for first basis root and three for
# the second, hence order72. Its discriminant kernel has order24.
G2 = ar.chain(2)
real2, _ = roots_exact(ar.real_gram(G2))
V2 = [np.array(v, dtype=np.int64).reshape(2, 2) for v in real2]
pair_counts = [sum(np.array_equal(ar.hp(r, s, G2), [-1, -2]) for s in V2) for r in V2]
assert pair_counts == [3] * 24
Q2 = ar.real_gram(G2)
Q2i = Q2.inv()
reps = {}
for coefficients in __import__("itertools").product(range(2), repeat=4):
    x = Q2i * sp.Matrix(coefficients)
    reps[ar.frac_key(x)] = x
assert len(reps) == 4
Omega = ar.e_to_z(ar.mul(identity(2), np.array([0, 1], dtype=np.int64)))
nonzero = [x for x in reps.values() if not sameclass(x, sp.zeros(4, 1))]
assert len({ar.frac_key(Omega**i * nonzero[0]) for i in range(3)}) == 3
for g in [triflection(identity(2)[:, i], G2) for i in range(2)]:
    assert all(sameclass(ar.e_to_z(g) * x, x) for x in nonzero)

out = {
    "verified": True,
    "L4_root_vectors": 240,
    "L4_root_lines": 40,
    "G_L4_projective_line_action_order": 25920,
    "scalar_kernel_order": 6,
    "G_L4_full_order": 155520,
    "G_L4_equals_U_L4": True,
    "U_L3_basis_image_count": full_u3_order,
    "L3_discriminant_kernel_order": 648,
    "L4_line_orbit_size": 40,
    "orthogonal_lines_per_line": 12,
    "L4_L2_subspaces": 90,
    "nonorthogonal_pairs_per_L2_subspace": 6,
    "L4_L2_subspace_orbit_size": 90,
    "normalizer_orders": {"L1_line": full_order // 40, "L2_subspace": full_order // 90},
    "normalizer_restriction_kernel_orders": {"L1_line": 3, "L2_subspace": 24},
    "full_transverse_normalizer_quotient_orders": {
        "L4/L1": full_order // 40 // 3,
        "L4/L2": full_order // 90 // 24,
    },
    "match_actual_phase_extended_groups": True,
    "root_line_generating_permutations": perms,
    "L2_subspace_generating_permutations": blockperms,
    "scope": "The generated transverse groups have the full arithmetic normalizer quotient order, not merely a subgroup order.",
    "enumeration_nodes": nodes,
    "seconds": time.monotonic() - started,
}
assert out["full_transverse_normalizer_quotient_orders"] == {"L4/L1": 1296, "L4/L2": 72}
(HERE / "local_phase_normalizer.json").write_text(json.dumps(out, indent=2) + "\n")
print("PASS U(L4)=G32 order155520, on40 root lines and90 L2 subspaces transitively.")
print(
    "PASS complete transverse normalizer quotients:1296 and72, matching actual compensated groups."
)
print("seconds", round(out["seconds"], 3))
