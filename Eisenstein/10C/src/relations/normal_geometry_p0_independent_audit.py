#!/usr/bin/env python3
"""Audit the precise claim that the geometric upper bound uses no special relation.
This checks saved exact geometry, all local root divisibilities, and the
independent no-special TC replay. It does not re-enumerate lattice balls.
"""

from pathlib import Path
import json, sys

D = Path(__file__).resolve().parent
Q = D.parent
R = Q / "roots"
P = Q / "chart/seed12_matching"
sys.path.insert(0, str(Q / "root_orbits"))
import root_invariants as e


def read(p):
    return json.loads(p.read_text())


def ordinary(row):
    v = [e.E(*z) for z in row]
    assert e.h(v, v, e.G) == e.E(3)
    return any(not (e.h(v, b, e.G) / 3).integral() for b in e.ee)


no = read(P / "generation_without_special.json")
assert no["passed"] and no["special_sidecar_omitted"] and no["order_one_relator_applications"] == 0
assert no["independent_checker"]["verified"] and no["independent_checker"]["index"] == 1
# A length2 local relation cannot have been used at a special mark in the
# original replay either: valid() requires exact length==order, and the
# original special sidecar gives order1. Global source relators have
# lengths4,6,8,48,68,80, never2.
checker = "".join((Q / "check_marked_coset_v2.cpp").read_text().split())
assert "r.size()==(size_t)order(mark[root(c)],r[0])" in checker
assert "special[g*n+label])return1" in checker

base = read(Q / "root_orbits/root_invariants.json")
assert all(ordinary(r) for r in base["N_coordinates_of_14_roots"])
fans = []
for name in ["central_word_fan_exact", "spider_fan_exact"]:
    x = read(R / (name + ".json"))
    assert not x["bad_intersections"] and not x["bad_boundary_intersections"]
    assert all(ordinary(r) for r in x["fixed_root_columns"])
    fans.append(
        {
            "name": name,
            "fixed_ordinary_mirrors": len(x["fixed_root_columns"]),
            "outside_and_boundary_obstructions": 0,
        }
    )
transports = []
total_local = 0
for name in [
    "intrinsic_fourteen_recovery_transport",
    "intrinsic_fourteen_recovery_s_transport",
    "marked_kernel_seed12_transport",
]:
    x = read(R / (name + ".json"))
    count = 0
    for step in x["steps"]:
        assert not step["blocked_sides"]
        local = step["normal_root_indices"]
        assert len(local) == 4
        assert all(ordinary(step["candidate_roots_N"][j]) for j in local)
        count += len(local)
        for tri in step["triangles"]:
            # The explicit blocked list is checked above; these fields retain all
            # mirror hits and do not exempt special mirrors.
            for key in ["nonlocal_hits", "outside_hits", "outside_normal_hits"]:
                if key in tri:
                    assert not tri[key]
    transports.append(
        {
            "name": name,
            "steps": len(x["steps"]),
            "ordinary_local_root_occurrences": count,
            "blocked_sides": 0,
        }
    )
    total_local += count
fer = read(R / "marked_kernel_fermat_transport.json")
special = set(fer["special_indices"])
assert len(fer["triangles"]) == 24
assert all(
    not t["special_other_hits"] and not t["ordinary_other_hits"] and len(t["mirror_hits"]) == 1
    for t in fer["triangles"]
)
assert all(not (special & set(t["hits"])) for t in fer["paths"])
assert fer["paths"][0]["hits"] == []
ct = read(R / "ct3_braid_certificate.json")
assert not ct["outside_mirror_hits"] and len(ct["normal_L2_root_indices"]) == 4
c = [e.ZERO] * 11
c[7] = e.ONE
t = [e.ZERO] * 11
t[6] = e.ONE
t[7] = -e.th
t[8] = -e.ONE
assert ordinary([[int(z.a), int(z.b)] for z in c]) and ordinary([[int(z.a), int(z.b)] for z in t])
assert e.h(c, t, e.G).norm() == 3
# Any special norm3 root in a positive L2 plane would have h divisible3
# with every distinct local norm3 root; positivity forces all such
# pairings zero, contradicting that those local roots span the plane.
art = read(R / "standard_pair_inherited_triangles.json")
assert art["pair_count"] == 91 and not art["failures"]
assert all(not any(p["inherited_long_triangle_hits"]) for p in art["pairs"])
out = {
    "verified": True,
    "ordinary_standard_roots": 14,
    "fan_checks": fans,
    "rank2_transports": transports,
    "ordinary_local_root_occurrences_total": total_local,
    "Fermat_transport_cones": 24,
    "Fermat_special_hits": 0,
    "c3_t3_local_plane_ordinary": True,
    "all_trace_standard_Artin_relations": 91,
    "TC_special_onefold_or_square_relations_used": 0,
    "interpretation": "All geometric relations used to obtain the ten/fourteen simple subgroup and the twelve based membership words already hold before imposing any special meridian relation. The no-special TC generation proof then gives Q0=G. Its actual framed central extension P0 still requires the separate upper-bound and global lower-bound arguments.",
    "scope": "Independent scope and divisibility audit of completed certificates; does not claim to regenerate their root enumerations or prove the final4.G lower bound.",
}
(D / "normal_geometry_p0_independent_audit.json").write_text(json.dumps(out, indent=2) + "\n")
print(
    "PASS no special onefold/square input;14 ordinary nodes;",
    total_local,
    "ordinary local root occurrences;",
    len(fer["triangles"]),
    "Fermat cones;91 all-trace Artin relations.",
)
