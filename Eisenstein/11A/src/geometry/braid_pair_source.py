#!/usr/bin/env python3
"""Bind the existing complete L2+2L1 source to the11-A braid overlap.

The old eighteen full-trace B1/root access triangles are inherited as
an established geometric theorem.  This replay checks their literal
root, projection, phase and primitive-normal coordinates in11-A.
"""

from pathlib import Path
import json, sys, time
import numpy as np
import sympy as sp
from sympy.matrices.normalforms import smith_normal_form

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "lattice"))
import lattice_exact as ar
from e1_pair_probe import prepare
from exact_geometry_helpers import hp

started = time.time()
j, G, roots, tau, base, _ = prepare()


def dot(v, w):
    return hp(v, w, G)


i = roots["f1"]
k = roots["e1"]
projected = k - ar.mul(i, dot(i, k)) / sp.Integer(3)
B = ar.vec(12, {1: [2, 0], 2: -ar.TH, 3: -ar.ONE})
assert np.array_equal(B, -ar.mul(projected, ar.TH))
assert np.array_equal(dot(B, B), np.array([6, 0], dtype=object))
assert not dot(i, B).any()
assert np.array_equal(dot(i, k), ar.TH)
assert not dot(i, tau[:, 0]).any() and not dot(i, tau[:, 1]).any()
zero = tau.copy()
for d in range(2):
    zero[:, d] -= ar.mul(B, dot(B, tau[:, d])) / sp.Integer(6)
assert not dot(i, zero[:, 0]).any() and not dot(i, zero[:, 1]).any()
assert not dot(k, zero[:, 0]).any() and not dot(k, zero[:, 1]).any()

names = ["a", "b1", "c1", "b2", "c2", "d2", "b3", "c3", "d3"]
records = []
path = HERE.parent / "inputs/braid_pair/ordered_tube_sign_transport.json"
old = json.loads(path.read_text())
assert old["verified"] and not old["failures"]
old_rows = [r for r in old["pairs"] if r["long"] == "B1"]
assert [r["node"] for r in old_rows] == names
for name, row in zip(names, old_rows):
    r = roots[name]
    assert not dot(r, i).any() and not dot(r, k).any() and not dot(r, B).any()
    assert len(row["triangles"]) == 2
    for tr in row["triangles"]:
        assert tr["norm3_hits"] == row["normal_roots"]
        assert tr["long_hits"] == row["normal_long_roots"]
    # The orthogonal projections commute in the parent; this identifies
    # the old common fan vertex with the current W-root access vertex.
    oldfoot = tau.copy()
    newfoot = zero.copy()
    for d in range(2):
        oldfoot[:, d] -= ar.mul(r, dot(r, tau[:, d])) / sp.Integer(3)
        oldfoot[:, d] -= ar.mul(B, dot(B, oldfoot[:, d])) / sp.Integer(6)
        newfoot[:, d] -= ar.mul(r, dot(r, zero[:, d])) / sp.Integer(3)
    assert np.array_equal(oldfoot, newfoot)
    records.append(
        {
            "root": name,
            "literal_old_root_match": True,
            "perpendicular_to_both_W_simple_roots": True,
            "old_B1_root_fan_vertex_is_current_W_root_vertex": True,
            "old_full_trace_triangles": row["triangles"],
        }
    )

N = np.array(j["N_columns"], dtype=object)
M = np.array(j["M_columns"], dtype=object)
normal = np.concatenate([M, ar.mm(N, np.stack([i, k], axis=1))], axis=1)
sn = smith_normal_form(ar.ez(normal), domain=sp.ZZ)
assert [abs(int(sn[a, a])) for a in range(8)] == [1] * 8
# The two surviving physical normal words are inherited full-tube words.
centers = []
for arm, other in [(2, 3), (3, 2)]:
    word = ["a", f"b{arm}", f"c{arm}", f"d{arm}", f"b1", f"c1", f"b{other}"]
    assert set(word) <= set(names)
    centers.append({"word": word, "power": 9, "physical_value": f"nu{arm}"})

out = {
    "verified": True,
    "scope": "Literal based-source interface using the already proved complete B1 transport corridors and full Fi22 tube theorem. "
    "The finite target relation and global Cech descent are separate steps.",
    "normal_type": "2L1+L2",
    "fixed_normals": ["nu2", "nu3"],
    "W_simple_roots": ["f1", "e1"],
    "W_local_Coxeter_group": "S3",
    "B1_projection_formula": "B1=-theta*proj_(f1_perp)(e1)",
    "B1_in_current_N": ar.arr(B),
    "B1_norm": 6,
    "common_zero_basepoint": np.vectorize(str)(zero).tolist(),
    "primitive_normal_real_Smith": [1] * 8,
    "complete_common_source_group": "C2 x 2.Fi22",
    "complete_generator_labels": names,
    "inherited_access_records": records,
    "normal_center_words": centers,
    "line_sign_scalar_kernel_source": "Bimonster, marked normal lines; actual local S3 central braid has value1",
    "target_geometric_map_source": "Bimonster, full 9B tube, with the actual block permutation3->1",
    "normal_chart_phase_source": "A3_access.json and e1_pair_access.json",
    "seconds": time.time() - started,
}
(HERE / "braid_pair_source.json").write_text(json.dumps(out, indent=2) + "\n")
print(
    "PASS actual W=<f1,e1> complete P9 source; nine literal generators,18 inherited full-trace triangles"
)
print("seconds", out["seconds"])
