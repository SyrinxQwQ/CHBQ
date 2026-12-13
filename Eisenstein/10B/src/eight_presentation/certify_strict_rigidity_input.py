#!/usr/bin/env python3
"""Bind the finite rigidity presentation to all 249 strict geometric braids."""

from pathlib import Path
import json, collections, time
from compile_fiber_relators import compile_branch

P = Path(__file__).resolve().parent
R = P.parent
t0 = time.monotonic()
base = json.loads((R / "eight_direct_initial_roots.json").read_text())
assert base["verified"] and base["root_count"] == 24
preview = json.loads((P / "braids_preview_all249.json").read_text())["branches"]
outbranches = []
sources = []
steps = 0
for i in range(249):
    p = R / f"eight_direct_transport_branch{i}.json"
    b = json.loads(p.read_text())
    assert (
        b["id"] == b["branch"] == i
        and b["algorithm_version"] == 3
        and b["verified"]
        and b["verified_braid"]
        and b["verified_tubes"]
    )
    assert b["base_v"] == [0, 1 / 64] and b["projection_rotation"] == [1, 1.25]
    A = compile_branch(b, 24)
    B = compile_branch(preview[i], 24)
    assert A["pulled_pair"] == B["pulled_pair"] and A["relator"] == B["relator"]
    outbranches.append({k: b[k] for k in ["id", "exponent", "adjacent_pair", "braid"]})
    outbranches[-1]["certified"] = True
    sources.append({"path": str(p.relative_to(P.parent.parent)), "accepted_segments": b["steps"]})
    steps += b["steps"]
joined = {
    "verified": True,
    "preview_only": False,
    "fiber_degree": 24,
    "base_v": [0, 1 / 64],
    "projection_rotation": [1, 1.25],
    "branches": outbranches,
    "source_files": sources,
    "accepted_segments": steps,
}
(P / "braids_certified_all249.json").write_text(json.dumps(joined, indent=2) + "\n")
raw = [[i, i] for i in range(1, 25)] + [
    compile_branch(b, 24)["relator"] for b in outbranches if compile_branch(b, 24)["relator"]
]
oldraw = json.loads((P / "preview_all249_relators.json").read_text())
assert raw == oldraw["relators"]


# Independently replay the complete first-stage free-product/Tietze moves.
def reduce(w):
    a = []
    for z in w:
        assert z > 0
        if a and a[-1] == z:
            a.pop()
        else:
            a.append(z)
    return a


def canonical(w):
    w = reduce(w)
    while len(w) > 1 and w[0] == w[-1]:
        w = w[1:-1]
    if not w:
        return ()
    return min(tuple(v[k:] + v[:k]) for v in [w, w[::-1]] for k in range(len(w)))


def clean(rr):
    return [list(w) for w in sorted({canonical(w) for w in rr} - {()}, key=lambda x: (len(x), x))]


def subst(w, im):
    return reduce(j for i in w for j in im.get(i, [i]))


iv = json.loads((P / "preview_all249_invol.json").read_text())
rels = clean(w for w in raw if len(set(w)) > 1)
gens = list(range(1, 25))
images = [[i] for i in gens]
preimages = {i: [i] for i in gens}
for step, m in enumerate(iv["moves"]):
    i = m["i"]
    if m["op"] == "partial_conjugation":
        j = m["j"]
        im = {i: [j, i, j]}
        rels = clean(subst(w, im) for w in rels)
        images = [subst(w, im) for w in images]
        preimages[i] = reduce(preimages[j] + preimages[i] + preimages[j])
    elif m["op"] == "eliminate":
        ri = m["relator_index"]
        rhs = m["rhs"]
        assert rels[ri].count(i) == 1 and not reduce(rhs + rhs)
        im = {i: rhs}
        assert not canonical(subst(rels[ri], im))
        rels = clean(subst(w, im) for k, w in enumerate(rels) if k != ri)
        images = [subst(w, im) for w in images]
        gens.remove(i)
        del preimages[i]
    else:
        raise AssertionError(m)
assert rels == iv["relators"] and gens == iv["generators"] and images == iv["old_generator_images"]
assert {str(k): v for k, v in preimages.items()} == iv["new_generator_preimages"]
sg = (P / "preview_all249_short.g").read_text()
relabel = {g: i + 1 for i, g in enumerate(iv["generators"])}
gap_input = json.loads(sg.split("integerrels:=", 1)[1].split(";;", 1)[0])
expected_gap = [[relabel[x] for x in w] for w in iv["relators"]] + [
    [i, i] for i in range(1, len(relabel) + 1)
]
assert gap_input == expected_gap
assert "TzInitGeneratorImages" in sg and "TzSearch" in sg and "TzEliminateGens" in sg
short = json.loads((P / "preview_all249_short.json").read_text())
assert short["generators"] == 12
bound = {
    "verified": True,
    "accepted_segments": steps,
    "strict_pulled_pairs_identical_to_preview": 249,
    "raw_relators_identical": len(raw),
    "independently_replayed_first_stage_moves": len(iv["moves"]),
    "remaining_stage": "GAP Tietze script preview_all249_short.g, with both generator maps retained; standard exact GAP Tietze operations",
    "certified_rigidity_source": "preview_all249_short.json",
    "source_generators": 12,
    "source_relators": len(short["relators"]),
    "branch_types": dict(collections.Counter(b["exponent"] for b in outbranches)),
    "seconds": time.monotonic() - t0,
}
(P / "strict_rigidity_input_certificate.json").write_text(json.dumps(bound, indent=2) + "\n")
print(
    "PASS STRICT GEOMETRY -> 12-GENERATOR RIGIDITY SOURCE",
    249,
    "branches",
    steps,
    "segments",
    len(raw),
    "raw relators",
    len(iv["moves"]),
    "independently replayed moves",
    "seconds",
    bound["seconds"],
    flush=True,
)
