#!/usr/bin/env python3
"""Independent exact replay of the geometry-to-G383 word compiler.

The interval continuation is a separate certificate. This checker reads its
completed actual branch words, never the preview branch word list, and
reconstructs all 414 raw relators from those words and the certified nooses.
"""

from pathlib import Path
import json
import time

D = Path(__file__).resolve().parent
R = D.parent
P = R / "presentation"
start = time.monotonic()


def read(name):
    return json.loads((P / name).read_text())


def c2(word):
    result = []
    for v in word:
        assert 1 <= abs(v) <= 30
        v = abs(v)
        if result and result[-1] == v:
            result.pop()
        else:
            result.append(v)
    return result


def mixed(word):
    result = []
    for v in word:
        assert 1 <= abs(v) <= 11
        if abs(v) < 11:
            v = abs(v)
            if result and result[-1] == v:
                result.pop()
            else:
                result.append(v)
        elif result and abs(result[-1]) == 11:
            r = result.pop()
            exponent = ((1 if r > 0 else -1) + (1 if v > 0 else -1)) % 3
            if exponent:
                result.append(11 if exponent == 1 else -11)
        else:
            result.append(v)
    return result


def subst(word, images, reducer):
    return reducer(v for a in word for v in images[abs(a) - 1])


star = read("determinantal_mu3_star_certified.json")
forward = star["adapted_basis_words"]
backward = star["old_generators_in_adapted_basis"]
assert len(forward) == len(backward) == 30
for i in range(30):
    assert subst(forward[i], backward, c2) == [i + 1]
    assert subst(backward[i], forward, c2) == [i + 1]

adapted = []
for j in range(30):
    k, exponent = divmod(j, 3)
    adapted.append(mixed([11] * exponent + [k + 1] + [-11] * exponent))
old = [subst(w, adapted, mixed) for w in backward]
for i, w in enumerate(star["action"]):
    assert mixed([11] + old[i] + [-11]) == subst(w, old, mixed)

strict = read("determinantal_completed_braids_strict_partial.json")
raw = read("determinantal_global_input_certified_partial.json")
ids = raw["certified_branch_ids"]
assert ids == list(range(383))
branches = {b["id"]: b for b in strict["branches"]}
assert set(ids) <= set(branches)
relators = [[i, i] for i in range(1, 11)] + [[11, 11, 11]]
for index in ids:
    branch = branches[index]
    image = [[i + 1] for i in range(30)]
    for letter in branch["braid"]:
        j = abs(letter) - 1
        assert 0 <= j < 29
        a, b = image[j : j + 2]
        image[j : j + 2] = [c2(a + b + a), a] if letter > 0 else [b, c2(b + a + b)]
    i, j = branch["adjacent_pair"]
    assert j == i + 1 and branch["exponent"] in (1, 2, 3)
    relation30 = c2((image[i - 1] + image[j - 1]) * branch["exponent"])
    relators.append(subst(relation30, old, mixed))

local = read("determinantal_seventh_wall_local.json")
assert len(local["ten_walls"]) == 10
extra = []
for wall in local["ten_walls"]:
    # The local certifier transports these actual based meridians. Their
    # order may differ from a presentation choice; equality is symmetric.
    meridians = [subst(w, old, mixed) for w in wall["three_local_meridians"]]
    extra.append(meridians)
certified_extra = read("determinantal_seventh_wall_relators_certified.json")
for certified, actual in zip(certified_extra["wall_records"], extra):
    assert sorted(certified["three_meridians_in_11"]) == sorted(actual)
    a, b, c = certified["three_meridians_in_11"]
    relators.extend([mixed(a + b), mixed(b + c)])

assert len(relators) == 414 and relators == raw["relators"]
keep = json.loads((R / "global/relation383_keep.json").read_text())
assert keep["old_generator_images"] == [[i] for i in range(1, 12)]
assert keep["new_generator_preimages"] == [[i] for i in range(1, 12)]

sources = [
    "presentation/determinantal_mu3_star_certified.json",
    "presentation/determinantal_completed_braids_strict_partial.json",
    "presentation/determinantal_seventh_wall_local.json",
    "presentation/determinantal_seventh_wall_relators_certified.json",
    "presentation/determinantal_global_input_certified_partial.json",
    "global/relation383_keep.json",
]
out = {
    "verified": True,
    "both_free_C2_basis_compositions_checked": 60,
    "actual_C3_conjugation_actions_checked": 30,
    "actual_strict_branch_actions_rebuilt": 383,
    "actual_seventh_wall_meridians_matched": 30,
    "raw_relators_reconstructed_literally": 414,
    "omitted_preview_relations_used": 0,
    "Tietze_generator_labels_unchanged": True,
    "scope": "Word compiler only; interval geometry and GAP Tietze "
    "equivalence have their separate certificates.",
    "seconds": time.monotonic() - start,
}
(D / "geometric_input_chain_audit.json").write_text(json.dumps(out, indent=2) + "\n")
print("PASS 60 inverse-basis checks; 30 rho actions; 383 actual branch words", flush=True)
print("PASS 30 actual wall meridians; all 414 raw relators literal; labels unchanged", flush=True)
print("SECONDS", out["seconds"], flush=True)
