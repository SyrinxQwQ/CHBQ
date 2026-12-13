#!/usr/bin/env python3
"""Mixed Čech centralizers in one actual old parent gauge.

For the ordinary isolated branch f1 and braid branches d2,c2, nine actual
canonical tangent meridians already suffice.  The invariant forms give
upper bounds only; no characterization of their full stabilizer is used.
"""

from pathlib import Path
from itertools import product
import json, time
import numpy as np
import sympy as sp
import q222_unitary_six_model as q
from cech_commutant27 import commutant, invariant_forms, cubic_coefficients

HERE = Path(__file__).resolve().parent


def main():
    start = time.time()
    I = np.eye(27, dtype=np.uint8)
    old = np.load(HERE / "golay_source_values.npz")["old14_matrices27"]
    labels = ["a", "b1", "c1", "d1", "b2", "c2", "d2", "b3", "c3", "d3", "s", "e12", "e13", "e23"]
    physical = [
        "P0",
        "L0",
        "P1",
        "L8",
        "L1",
        "P2",
        "L7",
        "L3",
        "P11",
        "L5",
        "L9",
        "L12",
        "L2",
        "L11",
    ]
    tangent = [0, 1, 2, 3, 7, 8, 9, 10, 12]
    J = old[6]
    K = old[5]
    for t in tangent:
        assert np.array_equal(q.mm(J, old[t]), q.mm(old[t], J))
        assert np.array_equal(q.mm(K, old[t]), q.mm(old[t], K))
    S3 = [I, J, K, q.mm(J, K), q.mm(K, J), q.mm(q.mm(J, K), J)]
    assert len({g.tobytes() for g in S3}) == 6
    assert all(any(np.array_equal(q.mm(g, h), k) for k in S3) for g in S3 for h in S3)
    H, cubic = invariant_forms()
    target, _ = cubic_coefficients(I, cubic)

    def unitary(g):
        return np.array_equal(q.mm(q.mm(q.BAR[g].T, H), g), H)

    def norm_preserving(g):
        return np.array_equal(cubic_coefficients(g, cubic)[0], target)

    assert all(unitary(g) and norm_preserving(g) for g in old)
    results = []
    spaces = {}
    for name, idx, expected in [
        ("tangent", tangent, S3),
        ("tangent_plus_j", tangent + [6], [I, J]),
        ("tangent_plus_j_k", tangent + [6, 5], [I]),
    ]:
        B, dims = commutant([old[t] for t in idx])
        spaces[name] = B
        unit = []
        norm = []
        matrices = []
        for co in product(range(4), repeat=B.shape[1]):
            g = np.bitwise_xor.reduce(
                q.MUL[np.array(co, dtype=np.uint8)[None, :], B], axis=1
            ).reshape(27, 27)
            if unitary(g):
                unit.append(list(co))
                if norm_preserving(g):
                    norm.append(list(co))
                    matrices.append(g)
        expect = [q.MUL[z, g] for g in expected for z in [1, 2, 3]]
        assert {g.tobytes() for g in matrices} == {g.tobytes() for g in expect}
        results.append(
            {
                "name": name,
                "old14_indices": idx,
                "linear_commutant_dimension_steps": dims,
                "linear_commutant_dimension": B.shape[1],
                "unitary_units": len(unit),
                "cubic_unitary_units": len(norm),
                "unitary_coefficients": unit,
                "cubic_unitary_coefficients": norm,
                "projective_centralizer_bound": {
                    "tangent": "<d2,c2>=S3",
                    "tangent_plus_j": "<d2>=C2",
                    "tangent_plus_j_k": "identity",
                }[name],
            }
        )
    assert [
        (r["linear_commutant_dimension"], r["unitary_units"], r["cubic_unitary_units"])
        for r in results
    ] == [(5, 54, 18), (3, 18, 6), (2, 9, 3)]
    # An actual phase-one PG collineation carries the original prototype
    # (isolated d2; braid f1,e1) to this parent chart.
    line = [0, 8, 3, 2, 7, 5, 6, 4, 1, 12, 10, 11, 9]
    point = [1, 0, 5, 3, 4, 2, 12, 10, 8, 9, 7, 11, 6]
    D = {0, 1, 3, 9}
    assert all(
        ((i + j) % 13 in D) == ((point[i] + line[j]) % 13 in D)
        for i, j in product(range(13), repeat=2)
    )
    assert [line[i] for i in [7, 4, 6, 10]] == [4, 7, 6, 10] and point[5] == 2
    E = sp.zeros(14)
    E[0, 0] = 1
    for i in range(13):
        E[point[i] + 1, i + 1] = 1
    data = json.loads((HERE.parent / "lattice/baby_4l1_q222_lattice.json").read_text())
    BA = sp.Matrix(data["ambient_point_line_Z_basis"])
    integral = BA.inv() * sp.kronecker_product(E, sp.eye(2)) * BA
    assert all(x.q == 1 for x in integral) and integral * integral == sp.eye(28)
    assert E * sp.Matrix([4] + [1] * 13) == sp.Matrix([4] + [1] * 13)
    out = {
        "verified": True,
        "old14_labels": labels,
        "physical_root_lines": physical,
        "isolated_ordinary_branch": "f1=L4",
        "braid_branch_labels": ["d2", "c2"],
        "braid_branch_root_lines": ["L7", "P2"],
        "tangent_labels": [labels[t] for t in tangent],
        "tangent_root_lines": [physical[t] for t in tangent],
        "bounds": results,
        "prototype_collineation": {
            "source_isolated_branch": "d2=L7",
            "source_braid_branches": ["f1=L4", "e1=P5"],
            "line_permutation": line,
            "point_permutation": point,
            "ambient_integral_Z_matrix": [[int(x) for x in row] for row in integral.tolist()],
            "fixes_nu2_nu3_vectors_and_negative_Segre_line": True,
            "all_root_vector_phases": 1,
        },
        "projective_commutation_lifts_to_linear": "For an involution A, XAX^-1=lambda A implies lambda^2=1; F4* has order3, hence lambda=1.",
        "full_parent_bounds": ["Z(H_f1) times S3", "Z(H_f1) times <d2>", "Z(H_f1)"],
        "scope": "Finite bounds for the indicated actual parent values. The local marked-source argument places the nine tangent nooses in the mixed overlap and uses this explicit S3 bound to calibrate adjoint inertia. The bound does not rely on all units of a matrix algebra belonging to the finite parent.",
        "seconds": time.time() - start,
    }
    np.savez_compressed(HERE / "cech_mixed_bounds.npz", **spaces)
    (HERE / "cech_mixed_bounds.json").write_text(json.dumps(out, indent=2) + "\n")
    print("PASS mixed tangent/one-normal/two-normal commutants: dimensions5,3,2.")
    print("PASS invariant-form units projectively S3,C2,1 respectively.")
    print("PASS phase-one integral collineation from the original mixed prototype.")
    print("seconds", out["seconds"])


if __name__ == "__main__":
    main()
