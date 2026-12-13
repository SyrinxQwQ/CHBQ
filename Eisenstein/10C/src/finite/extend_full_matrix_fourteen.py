#!/usr/bin/env python3
"""Extend each whole-Mat normalized branch with the actual labelled Prym action."""

from pathlib import Path
import json, time
import numpy as np
import e6_finite_model as m
from full_matrix_tools import full_root_solve
from search_y333 import P

ROOT = Path(__file__).parent
TAGS = ["a", "b1", "c1", "d1", "b2", "c2", "d2", "b3", "c3", "d3"]
NEW = [
    ("s", ["a"], {"a": "b1"}),
    ("e12", ["c1", "c2"], {"c1": "d1", "c2": "d2"}),
    ("e13", ["c1", "c3"], {"c1": "d1", "c3": "d3"}),
    ("e23", ["c2", "c3"], {"c2": "d2", "c3": "d3"}),
]


def main():
    start = time.monotonic()
    ys = np.load(ROOT / "search_y333.npz")["coxeter_tuples"]
    reference = np.load(ROOT / "k4_fourteen_generators.npz")["tuples"]
    geometry_path = ROOT.parent / "relations/k33_prym_phase.json"
    geometry = json.loads(geometry_path.read_text())
    S = np.array(geometry["finite_certificate_basis_change"], dtype=np.uint8)
    assert np.array_equal(m.mm(S, S.T), np.eye(6, dtype=np.uint8))
    phases = []
    alltags = TAGS + ["s", "e12", "e13", "e23"]
    for gamma, ref in zip([3, 2], reference):
        model = next(x for x in geometry["models"] if x["gamma"] == gamma)
        matrices = {
            t: m.mm(m.mm(S, np.array(g, dtype=np.uint8)), S.T) for t, g in model["matrices"].items()
        }
        assert set(matrices) == set(alltags) - {"c3", "d3"}
        for tag, u in matrices.items():
            assert np.array_equal(u, ref[alltags.index(tag)][np.ix_(P, P)])
        phases.append((gamma, matrices))
    print(
        "All 24 labelled Prym blocks independently matched to the K3,3 geometry JSON.", flush=True
    )
    out = []
    full = []
    for branch, y in enumerate(ys):
        for phase, (gamma, prym) in enumerate(phases):
            tab = dict(zip(TAGS, y))
            states = [tab]
            stages = []
            for t, g in tab.items():
                if t in prym:
                    assert np.array_equal(g[np.ix_(P, P)], prym[t])
            print("Branch", branch, "geometric Prym gamma", gamma, flush=True)
            for pos, (name, adj, opps) in enumerate(NEW):
                following = []
                records = []
                for state in states:
                    solutions, stats = full_root_solve(state, adj, opps, prym[name])
                    records.append(stats)
                    for g in solutions:
                        following.append(dict(state, **{name: g}))
                states = following
                stages.append({"name": name, "slices": records, "remaining_states": len(states)})
                print(" ", name, records, "states", len(states), flush=True)
                if not len(states):
                    break
            matches = []
            for tab in states:
                whole = np.array([tab[t] for t in TAGS + ["s", "e12", "e13", "e23"]])
                ix = [i for i, r in enumerate(reference) if np.array_equal(whole, r)]
                full.append(whole)
                matches.append(ix)
            out.append(
                {
                    "branch": branch,
                    "Prym_gamma": gamma,
                    "Prym_reference": phase,
                    "stages": stages,
                    "complete_extensions": len(states),
                    "standard_matches": matches,
                }
            )
    assert [x["complete_extensions"] for x in out] == [1, 0, 0, 0, 0, 1]
    assert [x["standard_matches"] for x in out if x["complete_extensions"]] == [[[0]], [[1]]]
    (ROOT / "full_matrix_fourteen_certificate.json").write_text(
        json.dumps(
            {
                "cases": out,
                "seconds": time.monotonic() - start,
                "geometric_Prym_source": str(geometry_path.relative_to(ROOT.parent)),
                "Prym_exact_label_matches_verified": 24,
                "scope": "Exhaustive extensions in all Mat27(F4), with unitary rank-six involutions and exact labelled six-dimensional Prym blocks. No cubic or E6-Lie constraint imposed.",
            },
            indent=2,
        )
        + "\n"
    )
    np.savez_compressed(
        ROOT / "full_matrix_fourteen_data.npz", tuples=np.array(full, dtype=np.uint8)
    )
    print("All cases saved; seconds", round(time.monotonic() - start, 3), flush=True)


if __name__ == "__main__":
    main()
