#!/usr/bin/env python3
"""Primitive marked Čech flags and all strict hulls of a raw five-L1 frame.

The complete ternary isotropic-code enumeration is only a lattice statement.
Completed branches in strict hulls are handled by the ambient Coxeter charts.
"""

from pathlib import Path
from itertools import product, combinations
import json, time
import numpy as np
import sympy as sp
from sympy.matrices.normalforms import smith_normal_form
import lattice_exact as a
from baby_4l1_q222_lattice import old_model, efromz

HERE = Path(__file__).resolve().parent


def normline(v):
    v = np.array(v, dtype=int) % 3
    return tuple((v * int(v[np.flatnonzero(v)[0]]) % 3).tolist())


def span(v, w):
    return tuple(
        sorted(
            tuple((i * np.array(v) + j * np.array(w)) % 3) for i, j in product(range(3), repeat=2)
        )
    )


def main():
    started = time.time()
    data = json.loads((HERE / "segre_thirteen_line_frame.json").read_text())
    roots = np.array(data["all_line_columns_in_old_ambient"], dtype=object)
    ag, _, _, _, _, _, _ = old_model()
    labels = [6, 10, 4, 8, 7, 5]
    frame = roots[:, labels]
    assert np.array_equal(a.gram(frame, ag), a.mul(a.identity(6), [3, 0]))
    sf = smith_normal_form(a.ez(frame), domain=sp.ZZ)
    invariants = [abs(int(sf[i, i])) for i in range(12)]
    assert invariants == [1] * 12
    faces = []
    for omitted in range(6):
        keep = [i for i in range(6) if i != omitted]
        sm = smith_normal_form(a.ez(frame[:, keep]), domain=sp.ZZ)
        vals = [abs(int(sm[i, i])) for i in range(10)]
        assert vals == [1] * 10
        faces.append(
            {
                "omitted_line": labels[omitted],
                "remaining_lines": [labels[i] for i in keep],
                "real_Smith": vals,
            }
        )
    # A genuine ordinary A3 chain can be extended by one more isolated
    # ordinary branch without changing the two marked normals.
    model = json.loads((HERE / "baby_4l1_q222_lattice.json").read_text())
    T = np.array(model["old_3L4_H_to_point_line_E_columns"], dtype=object)
    Ti = efromz(a.ez(T).inv())
    point5 = a.mm(Ti, a.vec(14, {6: a.TH})[:, None, :])[:, 0]
    A3flag = np.stack(
        [roots[:, 6], roots[:, 10], roots[:, 7], roots[:, 4], point5, roots[:, 8]], axis=1
    )
    Gflag = a.gram(A3flag, ag)
    assert np.array_equal(Gflag[:3, :3], a.mul(a.identity(3), [3, 0]))
    assert not Gflag[:3, 3:].any() and not Gflag[3:, :3].any()
    assert Gflag[3, 5].tolist() == [0, 0]

    def norm(z):
        return z[0] * z[0] - z[0] * z[1] + z[1] * z[1]

    assert norm(Gflag[3, 4]) == 3 and norm(Gflag[4, 5]) == 3
    A3smith = smith_normal_form(a.ez(A3flag), domain=sp.ZZ)
    A3invariants = [abs(int(A3smith[i, i])) for i in range(12)]
    assert A3invariants == [1] * 12
    # Primitive support 5L1 has F3^5 discriminant, q proportional to sum x_i^2.
    # Every nonzero isotropic vector therefore has support exactly3.
    lines = sorted(
        {
            normline(v)
            for v in product(range(3), repeat=5)
            if any(v) and sum(x * x for x in v) % 3 == 0
        }
    )
    assert len(lines) == 40 and all(np.count_nonzero(v) == 3 for v in lines)
    planes = set()
    for v, w in combinations(lines, 2):
        if sum(x * y for x, y in zip(v, w)) % 3 == 0:
            planes.add(span(v, w))
    assert len(planes) == 40
    records = []
    for C in sorted(planes):
        support = [i for i in range(5) if any(v[i] for v in C)]
        assert len(support) == 4
        assert all(np.count_nonzero(v) in [0, 3] for v in C)
        records.append({"support": support, "codewords": [[int(x) for x in v] for v in C]})
    a3glue = sorted(
        {
            normline(v)
            for v in product(range(3), repeat=3)
            if any(v) and (v[0] * v[0] + v[1] * v[1] - v[2] * v[2]) % 3 == 0
        }
    )
    assert len(a3glue) == 4
    assert all(v[2] and np.count_nonzero(v) == 2 for v in a3glue)
    assert all((v[0] * w[0] + v[1] * w[1] - v[2] * w[2]) % 3 for v, w in combinations(a3glue, 2))
    # A maximal isotropic subspace in a nondegenerate 5-space has dimension2.
    # Thus the list is complete and no root-free weight6 glue can occur.
    types = [
        {"root_type": "5L1", "psi": 3, "primitive_embedding_orbit": "one marked orbit"},
        {
            "root_type": "6L1",
            "psi": 3,
            "primitive_embedding_orbit": "one marked orbit only within the primitive locus",
        },
        {"root_type": "3L1+L2", "psi": 2, "primitive_embedding_orbit": "one marked orbit"},
        {"root_type": "2L1+L3", "psi": 2, "primitive_embedding_orbit": "one marked orbit"},
        {"root_type": "3L1+L3", "psi": 3, "primitive_embedding_orbit": "one marked orbit"},
    ]
    out = {
        "verified": True,
        "six_normal_physical_lines": [f"L{i}" for i in labels],
        "six_normal_names": ["nu2", "nu3", "f1", "d1", "d2", "d3"],
        "root_line_phases": "The stored positive standard lines differ from some named vectors by units; primitivity and line marking are unaffected.",
        "six_normal_real_Smith": invariants,
        "five_faces": faces,
        "primitive_three_L1_plus_L3_flag": {
            "physical_lines": ["L6", "L10", "L7", "L4", "P5", "L8"],
            "fixed_normals": ["L6", "L10"],
            "isolated_extra_ordinary": "L7",
            "A3_chain": ["L4", "P5", "L8"],
            "real_Smith": A3invariants,
            "Hermitian_Gram": a.arr(Gflag),
        },
        "strict_two_L1_plus_L3_hulls": {
            "discriminant_quadratic_form": "(+,+,-) over F3",
            "isotropic_lines": [list(v) for v in a3glue],
            "number": 4,
            "hull_type": "L4+L1",
            "each_glue_joins_exactly_one_fixed_normal_to_L3": True,
        },
        "strict_raw_5L1_hulls": [
            {"code_dimension": 1, "number_of_codes": 40, "index": 3, "root_lattice": "L3+2L1"},
            {"code_dimension": 2, "number_of_codes": 40, "index": 9, "root_lattice": "L4+L1"},
        ],
        "isotropic_lines": [list(v) for v in lines],
        "isotropic_planes": records,
        "primitive_marked_orbits": types,
        "embedding_theorem": "Looijenga arXiv:2310.20124v1 Lemma9.1 (AppendixC), psi<=3. Embeddings as maps are unitary equivalent; apply it to j and j composed with a domain permutation fixing the marked first two axes.",
        "common_access_reference": "the canonical thirteen-line polydisc has only its coordinate mirrors, so all these line flags share one product chart.",
        "scope": "The primitive orbit theorem is not applied to root-free nonprimitive6L1 hulls. The enumeration of raw5L1 hulls does not identify distinct branches after Coxeter completion.",
        "seconds": time.time() - started,
    }
    (HERE / "cech_primitive_flags.json").write_text(json.dumps(out, indent=2) + "\n")
    print("PASS primitive6L1 flag and all six primitive5L1 faces.")
    print("PASS all strict5L1 hulls:40 index3 L3+2L1 and40 index9 L4+L1.")
    print("seconds", out["seconds"])


if __name__ == "__main__":
    main()
