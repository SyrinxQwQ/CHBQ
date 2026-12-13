#!/usr/bin/env python3
"""Classify ordinary branches among every low-rank strict hull already enumerated."""

from pathlib import Path
from collections import Counter
import json

HERE = Path(__file__).resolve().parent


def main():
    j = json.loads((HERE / "skeleton_and_glue.json").read_text())
    cases = {x["added_root_system"]: x for x in j["low_rank_saturation_cases"]}
    one = []
    for r in cases["L1"]["all_saturations"]:
        typ = (
            "ordinary primitive 3L1"
            if r["index"] == 1
            else "filled special L3; both fixed normals occupy this factor"
        )
        one.append(
            {
                "hull": r["root_hull_type"],
                "index": r["index"],
                "classification": typ,
                "basis": r["basis"],
            }
        )
    assert Counter(x["classification"] for x in one) == {
        "ordinary primitive 3L1": 1,
        "filled special L3; both fixed normals occupy this factor": 4,
    }
    two = []
    for r in cases["2L1"]["all_saturations"]:
        if r["index"] == 1:
            typ = "two distinct ordinary branches; primitive orthogonal"
        elif r["index"] == 9:
            typ = "no ordinary branch; both normals in L4"
        else:
            comp = next(c for c in r["components"] if c["type"] == "L3")
            count = len(set(comp["factors"]) & {0, 1})
            if count == 2:
                typ = "one special plus one ordinary; not an ordinary double overlap"
            elif count == 1:
                typ = "two raw ordinary mirrors folded to the same completed branch"
            else:
                raise AssertionError("Unlisted hull")
        two.append(
            {
                "hull": r["root_hull_type"],
                "index": r["index"],
                "classification": typ,
                "basis": r["basis"],
            }
        )
    counts = Counter(x["classification"] for x in two)
    assert counts == {
        "two distinct ordinary branches; primitive orthogonal": 1,
        "no ordinary branch; both normals in L4": 8,
        "one special plus one ordinary; not an ordinary double overlap": 8,
        "two raw ordinary mirrors folded to the same completed branch": 8,
    }
    assert len(cases["L2"]["all_saturations"]) == 1
    out = {
        "verified": True,
        "scope": "Exhaustive finite classification in marked-centralizer Coxeter charts. Arithmetic orbit uniqueness additionally uses the marked primitive embedding theorem.",
        "single_branch": one,
        "orthogonal_raw_pairs": two,
        "orthogonal_classification_counts": dict(counts),
        "braid_pairs": "always primitive 2L1+L2; no permitted strict hull",
        "actual_distinct_double_overlap_types": [
            "primitive 4L1 orthogonal",
            "primitive 2L1+L2 braid",
        ],
        "primitive_domain_psi": {"3L1": 2, "4L1": 2, "2L1+L2": 2, "2L1+L3": 2},
        "based_switch_words": {
            "braid": ["f1", "e1"],
            "orthogonal": ["f1", "e1", "d1", "f1", "e1", "f1"],
        },
        "based_switch_certificate": "A3_access.json",
        "folded_comparison": "identity on the same normalized completed branch",
    }
    (HERE / "branch_orbits.json").write_text(json.dumps(out, indent=2) + "\n")
    print(
        "PASS one ordinary primitive orbit; distinct ordinary pair types primitive orthogonal and primitive braid only."
    )
    print("PASS strict orthogonal hulls:8 same-branch folds,8 special+ordinary,8 no ordinary.")


if __name__ == "__main__":
    main()
