#!/usr/bin/env python3
"""An actual collineation switch of the two three-normal parents.

The symbol is g, not the different A3 path lambda.  It swaps L4,L8,
fixes the vectors L6,L10, and fixes the common base vector a4 exactly.
This proves agreement on the four normal and twelve canonical meridians
for the parent transported by g.  It does not assert whole-source
agreement or identify g with the pre-existing A3 return path.
"""

from collections import deque
from pathlib import Path
import argparse, json, sys, time

HERE = Path(__file__).resolve().parent
p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--mmgroup-path", type=Path)
p.add_argument("--generate", action="store_true")
args = p.parse_args()
if args.mmgroup_path:
    sys.path.insert(0, str(args.mmgroup_path.resolve()))
elif (HERE.parents[1] / "runtime_mmgroup").is_dir():
    sys.path.insert(0, str(HERE.parents[1] / "runtime_mmgroup"))
import numpy as np
import sympy as sp
from mmgroup import MM
from mmgroup.bimm import BiMM, AutP3, AutP3_BiMM

D = {0, 1, 3, 9}
IDENTITY = tuple(range(13))


def cycles(cs):
    p = list(range(13))
    for c in cs:
        for x, y in zip(c, c[1:] + c[:1]):
            p[x] = y
    return tuple(p)


def main():
    start = time.perf_counter()
    s = cycles([[0, 1, 9], [2, 12, 11, 4, 5, 6], [7, 8]])
    t = cycles([[0, 1, 10], [2, 11, 9], [3, 4, 6], [5, 8, 7]])
    seen = {IDENTITY}
    queue = deque([IDENTITY])
    while queue:
        a = queue.popleft()
        for b in [s, t]:
            c = tuple(b[a[i]] for i in range(13))
            if c not in seen:
                seen.add(c)
                queue.append(c)
    assert len(seen) == 5616
    candidates = [p for p in seen if (p[4], p[6], p[8], p[10]) == (8, 6, 4, 10)]
    assert len(candidates) == 1
    line = candidates[0]
    point = []
    for i in range(13):
        image = {line[j] for j in range(13) if (i + j) % 13 in D}
        hits = [k for k in range(13) if {j for j in range(13) if (k + j) % 13 in D} == image]
        assert len(hits) == 1
        point.append(hits[0])
    assert all(line[line[j]] == j and point[point[j]] == j for j in range(13))
    assert sorted(point[i] for i in [0, 2, 11]) == [0, 2, 11]
    # Coordinate zero is timelike; all positive point coordinates are
    # permuted with coefficient exactly +1.  Thus root-vector phases are fixed.
    E = sp.zeros(14)
    E[0, 0] = 1
    for i in range(13):
        E[point[i] + 1, i + 1] = 1
    J = sp.diag(-1, *([1] * 13))
    assert E.T * J * E == J

    def root(kind, j):
        if kind == "P":
            # Divide point roots by theta, harmless for checking the permutation.
            v = sp.zeros(14, 1)
            v[j + 1] = 1
            return v
        return sp.Matrix([1] + [int((i + j) % 13 in D) for i in range(13)])

    assert all(E * root("L", j) == root("L", line[j]) for j in range(13))
    assert all(E * root("P", j) == root("P", point[j]) for j in range(13))
    lattice = json.loads((HERE.parent / "lattice/baby_4l1_q222_lattice.json").read_text())
    B = sp.Matrix(lattice["ambient_point_line_Z_basis"])
    EZ = sp.kronecker_product(E, sp.eye(2))
    integral = B.inv() * EZ * B
    assert all(x.q == 1 for x in integral)
    assert integral * integral == sp.eye(28)
    delta = sp.Matrix([4] + [1] * 13)
    unmarked = [j for j in range(13) if j not in [4, 6, 8, 10]]
    summ = sum((root("L", j) for j in unmarked), sp.zeros(14, 1))
    assert E * delta == delta and E * summ == summ
    # a4=delta-sum/(4+sqrt(3)), so both rational coefficients are fixed.
    a4coeff = [delta - sp.Rational(4, 13) * summ, sp.Rational(1, 13) * summ]
    assert all(E * v == v for v in a4coeff)
    atomfile = HERE / "parent_collineation_switch_model.json"
    if args.generate:
        g = AutP3_BiMM(AutP3("l", line))
        g.reduce()
        atoms = {
            "m1": [int(x) for x in g.m1.mmdata],
            "m2": [int(x) for x in g.m2.mmdata],
            "swap": int(g.alpha),
        }
        atomfile.write_text(
            json.dumps({"line_permutation": line, "BiMM_atoms": atoms}, indent=2) + "\n"
        )
    frozen = json.loads(atomfile.read_text())
    assert tuple(frozen["line_permutation"]) == line
    a = frozen["BiMM_atoms"]
    g = BiMM(
        MM("a", np.array(a["m1"], dtype=np.uint32)),
        MM("a", np.array(a["m2"], dtype=np.uint32)),
        a["swap"],
    )
    model = json.loads((HERE / "mmgroup_thirteen_lines_model.json").read_text())
    nodes = {
        x: BiMM(
            MM("a", np.array(v["m1"], dtype=np.uint32)),
            MM("a", np.array(v["m2"], dtype=np.uint32)),
            v["swap"],
        )
        for x, v in model["nodes"].items()
    }
    assert g * g == BiMM(1)
    for j in range(13):
        assert nodes["L" + str(j)] ** g == nodes["L" + str(line[j])]
        assert nodes["P" + str(j)] ** g == nodes["P" + str(point[j])]
    origin = json.loads((HERE.parent / "geometry/parent_origin.json").read_text())
    parent = json.loads((HERE / "parent_six_inertia.json").read_text())
    assert origin["verified"] and parent["all_passed"]
    oldroot = {v["root"]: x for x, v in origin["fourteen_dictionary"].items()}
    common = [rec["current_root"] for rec in origin["twelve_commuting_access_calibrations"]]

    def image(name):
        return name[0] + str((point if name[0] == "P" else line)[int(name[1:])])

    assert set(image(name) for name in common) == set(common)
    comparisons = []
    for name in common:
        preimage = image(name)  # g is an involution
        assert preimage in oldroot
        assert nodes[preimage] ** g == nodes[name]
        comparisons.append(
            {
                "common_root": name,
                "g_inverse_root": preimage,
                "old_A_label_for_preimage": oldroot[preimage],
                "transported_parent_B_value_equals_parent_A_value": True,
            }
        )
    for name in ["L4", "L6", "L8", "L10"]:
        assert nodes[image(name)] ** g == nodes[name]
    report = {
        "scope": "Actual collineation g and equality of the transported parent on the four physical normal and twelve canonical meridians. This g is not identified with the pre-existing A3 path lambda; whole-source equality remains separate.",
        "point_permutation": point,
        "line_permutation": line,
        "arithmetic_order": 2,
        "BiMM_order": 2,
        "ambient_E_coordinate_matrix": [[int(x) for x in row] for row in E.tolist()],
        "ambient_integral_Z_matrix": [[int(x) for x in row] for row in integral.tolist()],
        "preserves_ambient_integral_lattice": True,
        "fixes_L6_and_L10_root_vectors": True,
        "swaps_L4_and_L8_root_vectors": True,
        "all_root_vector_phases": 1,
        "fixes_common_a4_vector_exactly": True,
        "normal_affine_chart_denominator": "h(a4,gz)=h(g^-1 a4,z)=h(a4,z), so the common normal frame acquires no scalar phase.",
        "parent_A_normal_lines": ["L4", "L6", "L10"],
        "transported_parent_B_normal_lines": ["L8", "L6", "L10"],
        "all_26_finite_generator_conjugations_verified": True,
        "canonical_meridian_comparisons": comparisons,
        "four_normal_values_match": True,
        "cover_transport_formula": "rho_B(gamma)=rho_A(g_*^-1 gamma)^g, with the second father cover defined by transport along the actual isometry g.",
        "geometric_reason": "Complex-linear isometries carry positive nooses and their geodesic access paths equivariantly; g fixes a4 exactly and all involved normal root vectors have unit phase one.",
        "all_passed": True,
        "elapsed_seconds": round(time.perf_counter() - start, 3),
    }
    (HERE / "parent_collineation_switch.json").write_text(json.dumps(report, indent=2) + "\n")
    print(
        json.dumps(
            {
                k: report[k]
                for k in [
                    "point_permutation",
                    "line_permutation",
                    "fixes_common_a4_vector_exactly",
                    "canonical_meridian_comparisons",
                    "four_normal_values_match",
                    "all_passed",
                    "elapsed_seconds",
                ]
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
