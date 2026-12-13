#!/usr/bin/env python3
"""Literal chain: strict polar braids -> C2 words -> 10+C3 -> 20 walls.

The optional subset mode never imports an unproved branch relation.  Full mode
also binds the historical GAP input and the identity-generator 230-relator
Tietze output; equivalence there is proved by the separately replayable GAP
Tietze calculation, not inferred from a finite matrix representation.
"""

from pathlib import Path
import argparse, json

P = Path(__file__).resolve().parent
R = P.parent
ap = argparse.ArgumentParser()
ap.add_argument("--partial", action="store_true")
a = ap.parse_args()
join_name = (
    "determinantal_completed_braids_strict_partial.json"
    if a.partial
    else "determinantal_all_braids_strict.json"
)
j = json.loads((P / join_name).read_text())
q = json.loads((P / "determinantal_mu3_star_certified.json").read_text())
w = json.loads((P / "determinantal_seventh_wall_relators_certified.json").read_text())
assert j["verified"] and j["all_overlap_check_complete"]
assert q["verified"] and q["rho_order"] == 3 and not q["rho_is_killed"]
assert w["verified"] and not w["rho_is_killed"] and w["number_extra_relators"] == 20
ids = [b["id"] for b in j["branches"]]
assert ids == sorted(set(ids))
if not a.partial:
    assert ids == list(range(387)) and not j["partial"]


def red2(*words):
    out = []
    for word in words:
        for x in word:
            assert x > 0
            if out and out[-1] == x:
                out.pop()
            else:
                out.append(x)
    return tuple(out)


def red11(*words):
    out = []
    for word in words:
        for x in word:
            if abs(x) <= 10:
                x = abs(x)
                if out and out[-1] == x:
                    out.pop()
                else:
                    out.append(x)
            else:
                assert abs(x) == 11
                if out and abs(out[-1]) == 11:
                    e = ((1 if out.pop() > 0 else -1) + (1 if x > 0 else -1)) % 3
                    if e:
                        out.append(11 if e == 1 else -11)
                else:
                    out.append(x)
    return tuple(out)


new30 = []
for i in range(30):
    k, e = divmod(i, 3)
    new30.append(red11([11] * e, [k + 1], [-11] * e))
old30 = [red11(*(new30[i - 1] for i in word)) for word in q["old_generators_in_adapted_basis"]]
for i, word in enumerate(q["action"]):
    assert red11([11], old30[i], [-11]) == red11(*(old30[k - 1] for k in word))

rows = []
branch_relators = []
preview = json.loads((P / "determinantal_all_relators_preview.json").read_text())
mu3candidate = json.loads((P / "determinantal_mu3_semidirect_candidate.json").read_text())
for b in j["branches"]:
    T = [(i + 1,) for i in range(30)]
    for z in b["braid"]:
        i = abs(z) - 1
        x, y = T[i : i + 2]
        T[i : i + 2] = (red2(x, y, x), x) if z > 0 else (y, red2(y, x, y))
    i, k = [x - 1 for x in b["adjacent_pair"]]
    r30 = red2(*([T[i], T[k]] * b["exponent"]))
    r11 = red11(*(old30[x - 1] for x in r30))
    assert list(r30) == preview["relators"][b["id"]]
    assert list(r11) == mu3candidate["old_387_relators_in_new_11"][b["id"]]
    rows.append(
        {
            "branch_id": b["id"],
            "exponent": b["exponent"],
            "relation_30": list(r30),
            "relation_11": list(r11),
        }
    )
    branch_relators.append(list(r11))

powers = [[i, i] for i in range(1, 11)] + [[11, 11, 11]]
rels = powers + branch_relators + w["extra_relators_11"]
historical = json.loads((R / "global/preview_seventh_input.json").read_text())
assert len(historical["relators"]) == 418
assert (
    rels
    == historical["relators"][:11]
    + [historical["relators"][11 + i] for i in ids]
    + historical["relators"][-20:]
)
tag = "partial" if a.partial else "all"
raw = {
    "verified_geometry": True,
    "verified_geometric_source": True,
    "partial_387_family": a.partial,
    "generators": 11,
    "involution_generators": list(range(1, 11)),
    "order_three_generator": 11,
    "rho_is_killed": False,
    "certified_branch_ids": ids,
    "missing_branch_ids": [i for i in range(387) if i not in ids],
    "relators": rels,
    "source_branch_relation_count": len(ids),
    "seventh_wall_relation_count": 20,
    "scope": "An upper presentation mapping onto the actual nine-ball group; no unsupported rho=1 relation is imposed.",
}
rawpath = P / f"determinantal_global_input_certified_{tag}.json"
rawpath.write_text(json.dumps(raw, indent=2) + "\n")
chain = {
    "verified": True,
    "all_387_closed": not a.partial,
    "certified_branch_count": len(ids),
    "number_total_relators": len(rels),
    "all_30_to_11_words_recomputed": True,
    "all_historical_raw_relators_literally_match": True,
    "rho_is_killed": False,
    "branch_records": rows,
    "old_30_generators_in_11": [list(x) for x in old30],
}
if not a.partial:
    keep = json.loads((R / "global/preview_seventh_keep.json").read_text())
    assert keep["generators"] == 11 and len(keep["relators"]) == 230
    assert keep["old_generator_images"] == [[i] for i in range(1, 12)]
    assert keep["new_generator_preimages"] == [[i] for i in range(1, 12)]
    gap = (R / "global/preview_seventh_keep.g").read_text()
    relations = (R / "global/preview_seventh_relations.g").read_text()
    gap_input = json.loads(relations.split("integerrels:=", 1)[1].split(";;", 1)[0])
    # The generic wrapper repeats ten already-present square relators.
    assert gap_input == rels + [[i, i] for i in range(1, 11)]
    assert "TzOptions(p).generatorsLimit:=11;;" in gap
    chain.update(
        {
            "GAP_input_428_equals_418_plus_duplicate_squares": True,
            "Tietze_output_relations": 230,
            "Tietze_generator_maps_are_identity": True,
            "Tietze_equivalence_gate": "Compare the GAP relations with the transported words.",
        }
    )
(P / f"determinantal_global_input_chain_{tag}.json").write_text(json.dumps(chain, indent=2) + "\n")
print(
    "PASS strict geometry input chain",
    len(ids),
    "branches + 11 powers + 20 walls =",
    len(rels),
    "relations; rho retained",
    flush=True,
)
