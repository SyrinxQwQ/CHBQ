#!/usr/bin/env python3
"""Exact discriminant audit for M+L1 = L2+3L1.

This checks the finite calculation used in the marked mirror-orbit lemma.
The geometric embedding theorem is cited separately; no finite orbit
calculation is substituted for that theorem.
"""

import itertools
import json
from pathlib import Path

here = Path(__file__).resolve().parent
elements = list(itertools.product(range(4), range(3), range(3), range(3)))


def q6(v):
    # Three times the discriminant norm, taken modulo six.
    # D4: all three nonzero classes have norm 1 mod 2.
    # A2: a nonzero class has norm 2/3 mod 2.
    return (3 * (v[0] != 0) + 2 * sum(x * x for x in v[1:])) % 6


isotropic = [v for v in elements if q6(v) == 0 and any(v)]
assert len(elements) == 108
assert len(isotropic) == 8
assert all(v[0] == 0 and all(v[1:]) for v in isotropic)
lines = sorted({min(v[1:], tuple((-x) % 3 for x in v[1:])) for v in isotropic})
assert len(lines) == 4
for a, b in itertools.combinations(lines, 2):
    span = {
        tuple((i * a[k] + j * b[k]) % 3 for k in range(3))
        for i, j in itertools.product(range(3), repeat=2)
    }
    assert len(span) == 9
    assert any(q6((0,) + x) != 0 for x in span)

data = {
    "lattice": "L2+3L1, underlying D4+3A2",
    "discriminant_order": len(elements),
    "nonzero_isotropic_elements": [list(v) for v in isotropic],
    "isotropic_lines": [list(v) for v in lines],
    "no_two_dimensional_totally_isotropic_subspace": True,
    "only_possible_strict_hull": "L2+L3; glue uses all three L1 axes",
    "primitive_for_N_ordinary_delta": "A glue vector (n1 +/- n2 +/- delta)/theta would imply h(delta,N) subset 3E.",
    "embedding_parameter": {"k1": 3, "k2": 1, "k3": 0, "k4": 0, "psi": 2, "m": 3},
    "primary_theorem": "Looijenga arXiv:2310.20124v3, Lemma 5.4 (embeddings as maps)",
    "PASS": True,
}
(here / "ordinary_mirror_orbit_certificate.json").write_text(json.dumps(data, indent=2) + "\n")
print(json.dumps({"discriminant_order": 108, "isotropic_lines": 4, "psi": 2, "PASS": True}))
