#!/usr/bin/env python3
"""Independent assembly/index/normal-frame checks of the 18 source tables.

This rederives every table from its saved integer mirror linkings, checks
all constant-band transports, and compares six separately enumerated
complete 68-letter paths mirror by mirror. It does not replace the exact
lattice enumeration and geometric-path certificates which supply those
integer linkings.
"""

from pathlib import Path
import json
import numpy as np

P = Path(__file__).resolve().parent
Q = P.parent
raw = np.load(Q / "chart/relative11_model.npz")
states = raw["states"].astype(int)
assert states.shape == (177144, 11)
assert states[27050].tolist() == [0, 1, 1, 0, 1, 0, 0, 2, 2, 2, 2]
lookup = {tuple(v): i for i, v in enumerate(states)}
assert len(lookup) == 177144
z = np.array(
    json.load(open(Q / "roots/normal_center_common_gauge.json"))["radical_generator_mod_theta"]
)
for g in raw["generators"]:
    assert np.array_equal((g @ z) % 3, z)
shift = np.array([lookup[tuple((v + z) % 3)] for v in states])
neg = np.array([lookup[tuple(-v % 3)] for v in states])
perm_shift = np.array([0, 3, 1, 2])
perm_neg = np.array([0, 2, 1, 3])
names = [f"nonlocal_{i}" for i in range(1, 17)] + ["projective80", "PGL48"]
tables = np.load(P / "normal_geometry_all18_cocycle_tables.npy")
assert tables.shape == (18, 177144) and tables.dtype == np.uint8
meta = json.load(open(P / "normal_geometry_all18_cocycle_certificate.json"))

S = np.ones((1, 1), dtype=np.int64)
for _ in range(5):
    S = np.kron(S, np.array([[1, -1], [0, 1]], dtype=np.int64))
B = (S + S.T)[:22, :22]
summaries = []
for j, name in enumerate(names):
    stem = P / f"normal_geometry_{name}_cocycle"
    d = json.load(open(stem.with_suffix(".json")))
    assert d["verified"] and not d["short_bad_polygons"]

    t = np.load(Path(str(stem) + "_table.npy"))
    assert np.array_equal(t, tables[j])
    rebuilt = np.zeros(177144, dtype=np.uint8)
    seen = set()
    inactive = 0
    for item in d["nonzero_windings"]:
        key = tuple(item["root_T_real"])
        assert key not in seen
        seen.add(key)
        r = np.array(key, dtype=np.int64)
        assert int(r @ B @ r) == 4
        value = item["winding"]
        assert type(value) is int and value != 0
        if value % 2 == 0:
            continue
        u = (r[::2] + r[1::2]) % 3
        if any(np.array_equal(u, k * z % 3) for k in range(3)):
            inactive += 1
            continue
        for sign in (1, 2):
            for shift0, bit in ((0, 3), (1, 2), (2, 1)):
                rebuilt[lookup[tuple((sign * u + shift0 * z) % 3)]] ^= bit
    assert np.array_equal(rebuilt, t), (name, "root-linking reconstruction")
    assert np.array_equal(t[shift], perm_shift[t]), (name, "radical-shift equivariance")
    assert np.array_equal(t[neg], perm_neg[t]), (name, "sign equivariance")
    distribution = {str(i): int(np.count_nonzero(t == i)) for i in range(4)}
    assert distribution == d["normal_table_distribution"]
    summaries.append(
        {
            "kind": 230 + j,
            "name": name,
            "reassembled_all177144_entries": True,
            "all_roots_norm6": True,
            "S3_equivariance": True,
            "distribution": distribution,
            "inactive_radical_only_odd_roots": inactive,
        }
    )
    print("TABLE PASS", 230 + j, name, distribution, flush=True)
direct_checks = []
probe = json.load(open(P / "normal_center_global_relator_probe.json"))
for cid, n in ((485, 1), (497, 2), (510, 3), (59355, 1), (62247, 5), (113765, 12)):
    version = "normal_center" if cid == 62247 else "normal_geometry"
    path = P / f"{version}_fullcell_{cid}.json"
    d = json.load(open(path))
    a = np.array(d["mark_vector"])
    assert d["cell"]["original_word"] == probe[f"nonlocal_{n}"]["word"]
    source = json.load(open(P / f"normal_geometry_nonlocal_{n}_cocycle.json"))
    found = {}
    for item in source["nonzero_windings"]:
        r = np.array(item["root_T_real"])
        u = (r[::2] + r[1::2]) % 3
        if any(np.array_equal(u, (s * a + c * z) % 3) for s in (1, 2) for c in range(3)):
            found[tuple(item["root_T_real"])] = item["winding"]
    expected = {
        tuple(item["root_T_real"]): item["projective_winding"] for item in d["nonzero_windings"]
    }
    assert found == expected, (cid, "integer mirror linking")
    idx = lookup[tuple(a)]
    bits = d["normal_A_bits"]
    assert int(tables[n - 1, idx]) == bits[0] + 2 * bits[1]
    direct_checks.append(
        {
            "cell_id": cid,
            "kind": 229 + n,
            "old_mark": idx,
            "source_word_identical": True,
            "every_integer_mirror_linking_identical": True,
            "nonzero_mirrors": len(found),
            "normal_code": int(tables[n - 1, idx]),
        }
    )
    print("DIRECT FULL68 PASS", cid, "mark", idx, "nonzero mirrors", len(found), flush=True)
delta_checks = []
for i in range(5):
    path = P / f"normal_geometry_delta{i}_linking.json"
    d = json.load(open(path))
    assert d["verified"] and not d["bad_polygons"]
    assert d["candidate_count"] == d["zero_winding_count"] + len(d["nonzero_windings"])
    delta_checks.append(
        {
            "delta": i,
            "candidate_count": d["candidate_count"],
            "nonzero_integer_windings": len(d["nonzero_windings"]),
        }
    )
result = {
    "verified": True,
    "table_shape": list(tables.shape),
    "kind_order": "230..245 nonlocal1..16;246 projective80;247 PGL48",
    "mark_order": "Original relative11_model.npz states. For TC-renumbered mark exchange0 and27050 only.",
    "normal_codes": "1=nu1,2=nu2,3=nu3, modulo111.",
    "all16_arrows_fix_radical_generator": True,
    "all18_tables": summaries,
    "six_independent_complete68_checks": direct_checks,
    "five_delta_inputs": delta_checks,
    "nonzero_marked_cells": int(np.count_nonzero(tables)),
    "checker_scope": "Independent exact assembly and frame/index audit. Geometry and full-lattice completeness remain supplied by the executed generating scripts, not inferred from this table check.",
}
(P / "normal_geometry_all18_independent_audit.json").write_text(json.dumps(result, indent=2) + "\n")
print(
    "ALL18 INDEPENDENT AUDIT PASS; nonzero marked cells", result["nonzero_marked_cells"], flush=True
)
