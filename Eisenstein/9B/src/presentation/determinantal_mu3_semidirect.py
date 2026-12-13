#!/usr/bin/env python3
"""Candidate 10 involutions + rho(order3) presentation, without killing rho."""

from pathlib import Path
import json

P = Path(__file__).resolve().parent
q = json.loads((P / "determinantal_mu3_star_certified.json").read_text())
r = json.loads((P / "determinantal_all_relators_preview.json").read_text())
assert (
    q["verified"]
    and q["candidate_action_exactly_confirmed"]
    and q["candidate_adapted_basis_exactly_confirmed"]
)


def red(*ps):
    a = []
    for p in ps:
        for x in p:
            if abs(x) <= 10:
                x = abs(x)
                if a and a[-1] == x:
                    a.pop()
                else:
                    a.append(x)
            else:
                assert abs(x) == 11
                if a and abs(a[-1]) == 11:
                    n = ((1 if a.pop() > 0 else -1) + (1 if x > 0 else -1)) % 3
                    if n:
                        a.append(11 if n == 1 else -11)
                else:
                    a.append(x)
    return tuple(a)


images = []
for j in range(30):
    k, ell = divmod(j, 3)
    images.append(red([11] * ell, [k + 1], [-11] * ell))
old = [red(*(images[j - 1] for j in w)) for w in q["old_generators_in_adapted_basis"]]
rel = [red(*(old[j - 1] for j in w)) for w in r["relators"]]
# Check the explicit candidate action becomes inner conjugation by rho.
a = json.loads((P / "determinantal_mu3_action_candidate.json").read_text())
for i, word in enumerate(a["action"]):
    assert red([11], old[i], [-11]) == red(*(old[j - 1] for j in word))
out = {
    "verified_mu3_geometry": True,
    "branch_relations_preview": True,
    "rho_is_killed": False,
    "generators": 11,
    "involution_generators": list(range(1, 11)),
    "order_three_generator": 11,
    "exact_basis_and_action_replay": True,
    "old_30_generators_in_new_11": [list(w) for w in old],
    "old_387_relators_in_new_11": [list(w) for w in rel],
    "relators": [[i, i] for i in range(1, 11)] + [[11, 11, 11]] + [list(w) for w in rel],
    "source_branch_ids": [b["id"] for b in r["branch_relations"]],
    "branch_exponents": [b["exponent"] for b in r["branch_relations"]],
    "max_length": max(map(len, rel)),
    "total_length": sum(map(len, rel)),
    "scope": "Candidate upper bound after adjoining actual order-three inertia rho. Its action is preserved, NOT set to identity. The C3 action and adapted basis are geometrically certified; the 387 original branch relations retain their separate extraction gate.",
}
(P / "determinantal_mu3_semidirect_candidate.json").write_text(json.dumps(out, indent=2) + "\n")
print(
    "10+C3 exact algebraic reduction PASS",
    "max",
    out["max_length"],
    "total",
    out["total_length"],
    flush=True,
)
