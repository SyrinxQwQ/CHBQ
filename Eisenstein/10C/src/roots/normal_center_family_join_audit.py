#!/usr/bin/env python3
"""Independent joins and frame-equivariance checks of completed families.
Unknown global source cells remain explicit; they are never silently zero.
"""

from pathlib import Path
import json, numpy as np

D = Path(__file__).resolve().parent
Q = D.parent
P = Q / "chart/seed12_matching"
raw = np.load(Q / "chart/relative11_model.npz")
states = raw["states"].copy()
states[[0, 27050]] = states[[27050, 0]]
zeta = np.array([0, 0, 0, 0, 0, 1, 2, 0, 0, 2, 1])
pk = 3 ** np.arange(11, dtype=np.int64)
bykey = np.full(3**11, -1, dtype=np.int64)
bykey[states @ pk] = np.arange(len(states))
shift = bykey[((states + zeta) % 3) @ pk]
neg = bykey[((-states) % 3) @ pk]
assert np.all(shift >= 0) and np.all(neg >= 0)
pair = np.load(D / "normal_center_pair_full_refined.npz")["normal_bits"]
tri = np.load(D / "normal_geometry_all_triangles.npz")["central_codes"]
pows = np.load(D / "normal_center_local_power_full.npz")
power = pows["normal_bits"]
valid = pows["valid_power"]
assert pair.shape == (120, 177144) and tri.shape == (110, 177144) and power.shape == (16, 177144)
# eta -> eta+zeta rotates physical normals1->3->2->1;
# eta -> -eta swaps normals1,2 and fixes3.
rot = lambda a: (a >> 1) | ((a & 1) << 2)
swap = lambda a: ((a & 1) << 1) | ((a & 2) >> 1) | (a & 4)
for table in [pair, power]:
    assert np.array_equal(table[:, shift], rot(table)) and np.array_equal(
        table[:, neg], swap(table)
    )
assert np.array_equal(tri[:, shift], np.array([0, 3, 1, 2], dtype=np.uint8)[tri])
assert np.array_equal(tri[:, neg], np.array([0, 2, 1, 3], dtype=np.uint8)[tri])
assert np.array_equal(valid[:, shift], valid) and np.array_equal(valid[:, neg], valid)
A = lambda x: (int(x) & 3) ^ ((int(x) >> 2) * 3)
finite = {
    abs(r["SLP_word"]): r
    for r in json.loads((P / "special_local_central_batch.json").read_text())["results"]
}
prov = json.loads((P / "special_local_provenance.json").read_text())
results = []
for target in prov["targets"]:
    sums = {"pairs": 0, "triangles": 0, "local_powers": 0, "nonlocal": 0}
    counts = dict.fromkeys(sums, 0)
    unknown = []
    for c in target["two_cells"]:
        k, m = c["kind"], c["mark"]
        if k < 120:
            sums["pairs"] ^= A(pair[k, m])
            counts["pairs"] += 1
        elif k < 230:
            sums["triangles"] ^= int(tri[k - 120, m])
            counts["triangles"] += 1
        elif k >= 248:
            label = c["original_word"][0] - 1
            pw = len(c["original_word"])
            assert c["original_word"] == [label + 1] * pw and pw == valid[label, m]
            sums["local_powers"] ^= A(power[label, m])
            counts["local_powers"] += 1
        else:
            file = Q / "relations" / f"normal_geometry_fullcell_{c['cell_id']}.json"
            if not file.exists():
                unknown.append({"cell_id": c["cell_id"], "kind": k, "mark": m})
            else:
                fc = json.loads(file.read_text())
                assert fc["verified"] and not fc["bad_edges_or_vertices"]
                for key in ["cell_id", "kind", "mark", "original_word", "base_to_cell_word"]:
                    assert fc["cell"][key] == c[key]
                bit0, bit1 = fc["normal_A_bits"]
                assert bit0 in [0, 1] and bit1 in [0, 1]
                sums["nonlocal"] ^= bit0 + 2 * bit1
                counts["nonlocal"] += 1
    computed = sums["pairs"] ^ sums["triangles"] ^ sums["local_powers"] ^ sums["nonlocal"]
    expected = finite[abs(target["SLP_word"])]["central_code"]
    if not unknown:
        assert computed == expected
    results.append(
        {
            "SLP_target": target["SLP_word"],
            "family_counts": counts,
            "computed_family_A_codes": sums,
            "completed_family_total_A_code": computed,
            "finite1706_A_code": expected,
            "uncomputed_source_cells": unknown,
            "full_chain_verified": not unknown,
            "required_unknown_XOR_for_compatibility": computed ^ expected,
        }
    )
    print(
        target["SLP_word"],
        sums,
        "finite",
        expected,
        "remaining full cells",
        len(unknown),
        "COMPLETE" if not unknown else "PARTIAL",
    )
out = {
    "normal_frame_S3_equivariance_all_states": "PASS for complete pair,triangle,local-power arrays",
    "pair_A_value_counts": np.bincount(
        ((pair & 3) ^ ((pair >> 2) * 3)).ravel(), minlength=4
    ).tolist(),
    "triangle_A_value_counts": np.bincount(tri.ravel(), minlength=4).tolist(),
    "special_target_comparisons": results,
    "scope": "Independent finite-table join. All seven special target chains are complete after reading and validating the five separate nonlocal-cell certificates. No absent nonlocal cell is assigned zero.",
}
(D / "normal_center_family_join_audit.json").write_text(json.dumps(out, indent=2) + "\n")
assert all(r["full_chain_verified"] for r in results)
print(
    "PASS all frame equivariance and all seven complete special chains, including five explicit nonlocal-cell certificates."
)
