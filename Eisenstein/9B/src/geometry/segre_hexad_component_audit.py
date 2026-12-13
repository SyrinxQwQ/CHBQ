import itertools, json
from pathlib import Path
import sympy as sp

ROOT = Path(__file__).resolve().parent
labels = list(itertools.combinations(range(1, 6), 2))
P = sp.Matrix([[1] + [1 if j in edge else -1 for j in range(1, 6)] for edge in labels])
assert all(sum(P[i, j] for j in range(6)) == 0 for i in range(10))
code = set()
for a in itertools.product(range(3), repeat=5):
    av = tuple(a) + ((-sum(a)) % 3,)
    code.add(tuple(int(sum(av[j] * P[i, j] for j in range(6))) % 3 for i in range(10)))
assert len(code) == 81
weights = {w: sum(sum(x != 0 for x in c) == w for c in code) for w in (0, 6, 9)}
assert weights == {0: 1, 6: 60, 9: 20}
supports = sorted(
    {tuple(i for i, x in enumerate(c) if x) for c in code if sum(x != 0 for x in c) == 6}
)
assert len(supports) == 30
planes = [I for I in itertools.combinations(range(10), 4) if P[list(I), :].rank() == 3]
assert len(planes) == 15
records = []
for I in supports:
    Q = P[list(I), :]
    minors = [int(Q[list(J), :5].det()) for J in itertools.combinations(range(6), 5)]
    r = Q.rank()
    gp = all(x != 0 for x in minors)
    contained = [list(K) for K in planes if set(K).issubset(I)]
    assert (gp and r == 5 and not contained) or (not gp and r == 4 and len(contained) == 3)
    records.append(
        {
            "support": list(I),
            "edge_labels": [list(labels[i]) for i in I],
            "rank_over_Q": r,
            "five_point_minors": minors,
            "general_position": gp,
            "contained_plane_node_sets": contained,
        }
    )
assert sum(r["general_position"] for r in records) == 15
result = {
    "nodes": [list(map(int, P[i, :])) for i in range(10)],
    "node_labels": [list(x) for x in labels],
    "code_definition": "a in F3^6, sum(a)=0; c_i=a dot p_i; 81 distinct evaluations",
    "code_weight_enumerator": weights,
    "weight_six_supports": records,
    "plane_node_sets": [list(x) for x in planes],
    "general_position_hexads": 15,
    "defect_two_hexads": 15,
    "scope": "This identifies the two geometric classes in the standard Segre model. An arbitrary lattice-code identification still requires its mod-theta radical/H3 marking to choose between them.",
}
(ROOT / "segre_hexad_component_audit.json").write_text(json.dumps(result, indent=2) + "\n")
print(
    json.dumps(
        {
            "nodes": 10,
            "code_size": 81,
            "weights": weights,
            "weight6_supports": 30,
            "GP": 15,
            "rank4_threeplane": 15,
            "PASS": True,
        }
    )
)
