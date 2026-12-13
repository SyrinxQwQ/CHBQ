"""Exact low-rank discriminant audit with primitive, ordered fixed 2L2.

F4^r is the discriminant of r D4 factors. The quadratic value in F2 is
the parity of the number of nonzero entries. Its polar form is recovered
from q(x+y)-q(x)-q(y). Fixed factors are coordinates 0 and 1.
"""

from pathlib import Path
from itertools import product, combinations
import json

P = Path(__file__).resolve().parent


def omega(x):
    return [0, 2, 3, 1][x]


def plus(x, y):
    return tuple(a ^ b for a, b in zip(x, y))


def line(x):
    wx = tuple(omega(a) for a in x)
    return frozenset((x, wx, plus(x, wx)))


def q2(x):
    return sum(a != 0 for a in x) % 2


def isotropic_lines(r):
    return sorted(
        {tuple(sorted(line(x))) for x in product(range(4), repeat=r) if any(x) and not q2(x)}
    )


def audit(r):
    lines = isotropic_lines(r)
    planes = []
    for a, b in combinations(lines, 2):
        if a == b:
            continue
        full_a = [(0,) * r] + list(a)
        full_b = [(0,) * r] + list(b)
        span = {plus(x, y) for x in full_a for y in full_b}
        if len(span) == 16 and all(q2(x) == 0 for x in span):
            planes.append(span)
    assert not planes
    forbidden = [x for x in lines if all(v == 0 for v in x[0][2:])]
    permitted = [x for x in lines if x not in forbidden]
    return {
        "F4_rank": r,
        "isotropic_lines": lines,
        "no_totally_isotropic_planes": True,
        "forbidden_by_fixed_2L2_primitivity": forbidden,
        "permitted": permitted,
    }


two, three = audit(2), audit(3)
assert len(two["isotropic_lines"]) == 3 and not two["permitted"]
assert len(three["isotropic_lines"]) == 9
assert len(three["forbidden_by_fixed_2L2_primitivity"]) == 3
assert len(three["permitted"]) == 6
support_counts = {}
for l in three["permitted"]:
    support = tuple(i for i, x in enumerate(l[0]) if x)
    support_counts[str(support)] = support_counts.get(str(support), 0) + 1
assert support_counts == {"(0, 2)": 3, "(1, 2)": 3}
three_part = {}
for r in (1, 2):
    isotropic = [
        x for x in product(range(3), repeat=r) if any(x) and sum(a * a for a in x) % 3 == 0
    ]
    assert not isotropic
    three_part[str(r)] = {"nonzero_isotropic_vectors": isotropic}
result = {
    "verified": True,
    "fixed_normal": "primitive ordered 2L2",
    "D4_square": two,
    "D4_cube": three,
    "allowed_braid_glue_support_counts": support_counts,
    "A2_discriminant_checks": three_part,
    "single_ordinary_branch": "2L2+L1 primitive",
    "orthogonal_pair": "2L2+2L1 primitive; no permitted strict hull",
    "braid_pair": "3L2 primitive or L4+L2; six allowed index-four glues",
    "fold_interpretation": "Each strict pair hull uses one fixed L2 and the new L2. Its Coxeter commutant is C2, so both raw labels are one completed branch.",
    "scope": "Discriminant and hull audit, not the global generation assertion.",
}
(P / "braid_source_glue.json").write_text(json.dumps(result, indent=2) + "\n")
print("PASS: fixed primitive 2L2; no orthogonal strict hull; 6 braid folds in two marked families.")
