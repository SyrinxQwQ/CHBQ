#!/usr/bin/env python3
"""Join exact TC chains, independently computed geometry, and1706 values.

This is an exact composition check of the saved certificates.  It does not
claim to repeat their root enumerations or1706 matrix products.  Every full
cell must have its own completed geometry certificate; absent data remain
explicitly pending and are never silently assigned zero.
"""

from pathlib import Path
import json, time
from collections import Counter
import numpy as np

ROOT = Path(__file__).resolve().parent
Q = ROOT.parents[1]
DR = Q / "roots"
DP = Q / "relations"
started = time.monotonic()


def read(p):
    return json.loads(p.read_text())


pairfile = DR / "normal_center_pair_full_refined.npz"
trifile = DR / "normal_geometry_all_triangles.npz"
powerfile = DR / "normal_center_local_power_full.npz"
pair = np.load(pairfile)["normal_bits"]
tri = np.load(trifile)
power = np.load(powerfile)
assert pair.shape == (120, 177144)
assert tri["central_codes"].shape == (110, 177144)
assert np.array_equal(tri["source_kinds"], np.arange(120, 230))
assert read(pairfile.with_suffix(".json"))["verified_pair_types"] == 120
tinfo = read(trifile.with_suffix(".json"))
assert tinfo["completed"] == tinfo["total"] == 110
assert read(powerfile.with_suffix(".json"))["standard_stems_and_feet_all_long_regular"]
full = {}
fullpaths = {}
for path in sorted(DP.glob("normal_*_fullcell_*.json")):
    data = read(path)
    if not data.get("verified"):
        continue
    c = data["cell"]
    key = (c["kind"], c["mark"])
    bits = data["normal_A_bits"]
    code = bits[0] + 2 * bits[1]
    if key in full:
        assert full[key][1] == code
    full[key] = (c, code)
    fullpaths[key] = path

finite = {}
for filename in ["first_odd_central_slp.json", "special_local_central_batch.json"]:
    for r in read(ROOT / filename)["results"]:
        finite[abs(r["SLP_word"])] = r["central_code"]
chosen = []
for name in ["selected_central_provenance", "special_local_provenance"]:
    audit = read(ROOT / (name + "_audit.json"))
    assert audit["passed"]
    audited = {abs(r["SLP_word"]): r for r in audit["targets"]}
    for target in read(ROOT / (name + ".json"))["targets"]:
        index = abs(target["SLP_word"])
        if index not in finite:
            continue
        assert audited[index]["all_positive_arrow_boundary_bits_verified"]
        chosen.append((target, audited[index]))

usedfull = set()
results = []


def A(mask):
    return (mask & 3) ^ ((mask >> 2) * 3)


for target, audit in chosen:
    index = abs(target["SLP_word"])
    counts = Counter()
    sums = Counter()
    pending = []
    for c in target["two_cells"]:
        k, m = c["kind"], c["mark"]
        if k < 120:
            family = "pair"
            code = A(int(pair[k, m]))
        elif k < 230:
            family = "triangle"
            code = int(tri["central_codes"][k - 120, m])
        elif k < 248:
            family = "full"
            key = (k, m)
            if key not in full:
                pending.append(c)
                continue
            actual, code = full[key]
            for field in ["kind", "mark", "original_word", "base_to_cell_word"]:
                assert actual[field] == c[field]
            usedfull.add(fullpaths[key])
        else:
            g, offset = divmod(k - 248, 3)
            order = offset + 1
            family = "local" + str(order)
            assert int(power["valid_power"][g, m]) == order
            assert c["original_word"] == [g + 1] * order
            code = A(int(power["normal_bits"][g, m]))
        assert 0 <= code < 4
        counts[family] += 1
        sums[family] ^= code
    total = 0
    for x in sums.values():
        total ^= x
    result = dict(
        SLP_word=target["SLP_word"],
        length_parity=audit["total_length_parity"],
        two_cells=target["odd_two_cell_count"],
        family_counts=dict(counts),
        geometric_family_A_sums=dict(sums),
        known_geometric_A_sum=total,
        finite_1706_A=finite[index],
        pending_full_cells=pending,
        complete=not pending,
        matched=None if pending else total == finite[index],
    )
    if not pending:
        assert result["matched"], result
    results.append(result)
    print(
        index,
        "families",
        dict(sums),
        "geometry",
        total,
        "finite",
        finite[index],
        "PASS" if not pending else f"PENDING {len(pending)} full cells",
        flush=True,
    )
out = dict(
    complete_targets=sum(r["complete"] for r in results),
    total_targets=len(results),
    all_complete_targets_match=all(r["matched"] for r in results if r["complete"]),
    results=results,
    seconds=time.monotonic() - started,
    scope="Eight selected complete central-defect comparisons only. Matching does not assert a global all-trace4.G cover.",
)
(ROOT / "joint_central_geometry_check.json").write_text(json.dumps(out, indent=2) + "\n")
print(
    "DONE complete",
    out["complete_targets"],
    "of",
    out["total_targets"],
    "seconds",
    out["seconds"],
    flush=True,
)
