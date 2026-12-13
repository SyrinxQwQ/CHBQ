#!/usr/bin/env python3
"""Independent audit of the certified-383 source centralizer proof.

Only the 383 certified fiber branches, ten involution squares, rho^3,
and twenty certified seven-node-wall relations are geometric inputs.
The last four branches of the original 387 list are not used.

The upper index uses completed exact Todd--Coxeter enumeration, not just
existence of the checked permutation action.  The second enumeration
reverses both relator and subgroup-generator order.
"""

from pathlib import Path
from collections import deque
import json, time, sys
import numpy as np

D = Path(__file__).resolve().parent
P = D.parent / "presentation"
started = time.monotonic()
rawpath = P / "determinantal_global_input_certified_partial.json"
raw = json.loads(rawpath.read_text())
assert raw["verified_geometric_source"] is True
assert raw["certified_branch_ids"] == list(range(383))
assert raw["missing_branch_ids"] == [383, 384, 385, 386]
assert len(raw["relators"]) == 414
sourcepath = D / "relation383_keep.json"
source = json.loads(sourcepath.read_text())
assert source["generators"] == 11
assert source["old_generator_images"] == [[i] for i in range(1, 12)]
assert source["new_generator_preimages"] == [[i] for i in range(1, 12)]
rels = source["relators"]
assert len(rels) == 231
proofpath = D / "relation383_centralizer_primary_rewrites.json"
proof = json.loads(proofpath.read_text())
proofrels = rels
assert proof["relators"] == proofrels
assert len(proof["passed"]) == 41


def normalize(w):
    out = []
    for letter in w:
        if abs(letter) <= 10:
            letter = abs(letter)
            if out and out[-1] == letter:
                out.pop()
            else:
                out.append(letter)
        else:
            assert abs(letter) == 11
            exponent = 1 if letter > 0 else 2
            if out and abs(out[-1]) == 11:
                old = out.pop()
                exponent = (exponent + (1 if old > 0 else 2)) % 3
            if exponent:
                out.append(11 if exponent == 1 else -11)
    return tuple(out)


def inverse(w):
    return normalize([-x for x in w[::-1]])


def cyclic(w):
    w = normalize(w)
    if not w:
        return ()
    choices = []
    for v in (w, inverse(w)):
        for shift in range(len(v)):
            choices.append(normalize(v[shift:] + v[:shift]))
    return min(choices, key=lambda t: (len(t), t))


steps = 0
used = set()
for rec in proof["passed"]:
    w = rec["word"]
    current = cyclic([8] + w + [8] + list(inverse(w)))
    for pos, (ri, sign, shift, k) in rec["trace"]:
        assert 0 <= ri < len(proofrels) and sign in (1, -1)
        relation = normalize(proofrels[ri])
        if sign == -1:
            relation = inverse(relation)
        rotated = normalize(relation[shift:] + relation[:shift])
        lhs = rotated[:k]
        rhs = inverse(rotated[k:])
        assert current[pos : pos + k] == lhs, (rec["i"], pos, ri)
        current = cyclic(current[:pos] + rhs + current[pos + k :])
        steps += 1
        used.add(ri)
    assert not current and not rec["remaining"], rec["i"]
print("PASS: 41 centralizer-word commutators;", steps, "exact rewrite steps", flush=True)

# Prove that all ten involutions are conjugate into <<x8>>.
# The new presentation need not display the same spanning tree as the old one.
edges = set()
for r in rels:
    n = normalize(r)
    if len(n) == 6 and n[:2] * 3 == n and all(1 <= x <= 10 for x in n) and n[0] != n[1]:
        edges.add(tuple(sorted(n[:2])))
parent = {8: None}
q = deque([8])
while q:
    a = q.popleft()
    for x, y in sorted(edges):
        b = y if x == a else x if y == a else None
        if b is not None and b not in parent:
            parent[b] = a
            q.append(b)
assert set(parent) == set(range(1, 11))
assert [11, 11, 11] in raw["relators"]
print("PASS: connected direct braid graph, hence G/<<x8>> is a quotient of C3", flush=True)

# Finite model checks are logically separate from the upper-bound TC runs.
fit = json.loads((D / "fi22_full_fit_certificate.json").read_text())
rootperms = np.load(D / "fi22_all_root_permutations.npy")
models = [rootperms[i] for i in fit["old_root_indices_zero_based"]]
models.append(
    np.array(json.loads((D / "fi22_tuple_rho_v2_solutions.json").read_text())["answers"][0][1]) - 1
)
modelrows = []
for p in models:
    modelrows.extend([np.asarray(p, dtype=np.int64), np.argsort(p)])
modelrows = np.array(modelrows)
whole = np.arange(3510)
row = lambda x: 2 * (abs(x) - 1) + (x < 0)
for relator in raw["relators"] + rels:
    points = whole
    for letter in relator:
        points = modelrows[row(letter), points]
    assert np.array_equal(points, whole)
print("PASS: all raw414 and simplified231 relators in the actual Fischer action", flush=True)


def verify_table(path, expected_words, relator_list):
    data = json.loads(path.read_text())
    assert data["subgroup_words"] == expected_words
    table = np.asarray(data["table"], dtype=np.int64) - 1
    assert table.shape == (22, 3510) and table.min() == 0 and table.max() == 3509
    for i in range(11):
        assert np.array_equal(table[2 * i + 1, table[2 * i]], whole)
        assert np.array_equal(table[2 * i, table[2 * i + 1]], whole)
    for w in relator_list:
        points = whole
        for letter in w:
            points = table[row(letter), points]
        assert np.array_equal(points, whole)
    for w in expected_words:
        point = 0
        for letter in w:
            point = int(table[row(letter), point])
        assert point == 0
    match = np.full(3510, -1, dtype=np.int64)
    match[0] = 0
    q = deque([0])
    while q:
        i = q.popleft()
        for j in range(22):
            k = int(table[j, i])
            image = int(modelrows[j, match[i]])
            if match[k] < 0:
                match[k] = image
                q.append(k)
            else:
                assert match[k] == image
    assert np.array_equal(np.sort(match), whole)
    for j in range(22):
        assert np.array_equal(match[table[j]], modelrows[j, match])
    return {
        "file": path.name,
        "cosets": 3510,
        "relator_cells": len(relator_list) * 3510,
        "labelled_edges": 22 * 3510,
        "Fischer_action_match": True,
    }, match


words = [r["word"] for r in proof["passed"]]
tables = []
maps = []
for name, expected_words, relator_list in [
    ("relation383_centralizer_table.json", words, rels),
    ("relation383_centralizer_independent_table.json", words[::-1], rels[::-1]),
]:
    result, mapping = verify_table(D / name, expected_words, relator_list)
    tables.append(result)
    maps.append(mapping)
    print(
        "PASS:",
        name,
        ";",
        result["relator_cells"],
        "relator cells;",
        result["labelled_edges"],
        "labelled edges",
        flush=True,
    )
for logfile in ["relation383_centralizer_tc.out", "relation383_centralizer_independent_tc.out"]:
    assert "INDEX 3510" in (D / logfile).read_text()

report = {
    "verified": True,
    "geometric_input_branches": 383,
    "omitted_branches": [383, 384, 385, 386],
    "raw_relators": 414,
    "Tietze_relators": 231,
    "generator_images_identity": True,
    "centralizer_words": 41,
    "commutator_steps": steps,
    "used_proof_relators": sorted(used),
    "normal_closure_tree": parent,
    "direct_braid_edges": sorted(edges),
    "tables": tables,
    "two_completed_exact_TC_runs": True,
    "upper_bound_basis": "Two completed exact Todd-Coxeter runs with reversed relator/subgroup order. Merely checking an action is not used as an upper-bound argument.",
    "seconds": time.monotonic() - started,
}
(D / "relation383_independent_check.json").write_text(json.dumps(report, indent=2) + "\n")
np.savez_compressed(D / "relation383_coset_Fischer_maps.npz", maps=np.asarray(maps))
print("PASS: complete relation383 centralizer certificate; seconds", report["seconds"], flush=True)
