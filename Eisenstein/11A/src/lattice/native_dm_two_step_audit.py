#!/usr/bin/env python3
"""Independent actual-P, native-Kondo, and equivariant DM inclusion audit."""

from pathlib import Path
import json
import numpy as np
import sympy as sp
from sympy.matrices.normalforms import smith_normal_form
import lattice_exact as a
from baby_4l1_q222_lattice import old_model
from baby_4l1_dm_embedding import einverse, modtheta, rank3
from golay_marked_isometry import decode, encode

HERE = Path(__file__).resolve().parent


def main():
    raw = json.loads((HERE / "native_dm_two_step.json").read_text())
    gd = json.loads((HERE / "parent_collineation_glue.json").read_text())
    ag, _, _, _, M, P, pg = old_model()
    basis_change = a.identity(10)
    basis_change[:2, :2] = np.array([[[0, 0], [-1, 0]], [[1, 0], [0, 0]]], dtype=object)
    PP = a.mm(P, basis_change)
    pg = a.gram(PP, ag)
    eye = a.identity(10)
    B = a.vec(10, {2: a.ONE, 3: -a.TH, 4: -2 * a.ONE})
    C = a.vec(10, {5: a.ONE, 6: -a.TH, 7: -2 * a.ONE})
    num = np.stack([eye[:, 0], eye[:, 1], B, C], axis=1)
    lines = {
        "A": gd["parent_A_native_Kondo_line"],
        "gB": gd["g_transported_parent_B_Kondo_line"],
        "C": raw["intermediate_line"],
    }
    lattices = {}
    reports = []
    for name, line in lines.items():
        v = np.array([x if x < 2 else -1 for x in line], dtype=object)
        numerator = sum((int(v[k]) * num[:, k] for k in range(4)), np.zeros((10, 2), dtype=object))
        glue = a.mul(numerator, -a.TH) / sp.Integer(3)
        pivot = next(i for i in (0, 1) if v[i])
        L = eye.copy()
        L[:, pivot] = glue
        inc = einverse(L)
        assert all(sp.Rational(x).q == 1 for x in inc.flat)
        assert abs(a.ez(inc).det()) == 3
        gram = a.gram(L, pg)
        assert a.real_gram(gram).det() == 9
        sym = modtheta(a.mul(gram, -a.TH) / sp.Integer(3))
        assert rank3(sym) == 8 and np.array_equal(sym.T % 3, -sym % 3)
        eta = a.mm(inc, eye[:, pivot : pivot + 1])[:, 0]
        ev = modtheta(eta)
        assert np.any(ev @ sym % 3)
        assert not ((ev @ sym) @ modtheta(inc) % 3).any()
        assert rank3(modtheta(inc)) == 9
        lattices[name] = L
        reports.append(
            {
                "native_Kondo": name,
                "line": line,
                "basis_in_actual_P": encode(L),
                "basis_in_old_ambient": encode(a.mm(PP, L)),
                "real_determinant": 9,
                "P_index": 3,
                "theta_quotient_dimension": 10,
                "theta_radical_dimension": 2,
                "P_constraint_relative_vector": ev.tolist(),
                "P_equals_modtheta_perpendicular_of_nonradical_vector": True,
            }
        )
    # These are literal inclusions, not an abstract signature comparison.
    inclusion_records = []
    DM = {}
    for route in raw["routes"]:
        name = route["parent"]
        dm = decode(route["DM_basis_in_P_rational"])
        DM[name] = dm
        assert a.real_gram(a.gram(dm, pg)).det() == 1
        for child in (name, "C"):
            inc = a.mm(einverse(dm), lattices[child])
            assert all(sp.Rational(x).q == 1 for x in inc.flat)
            assert abs(a.ez(inc).det()) == 3
            smith = smith_normal_form(a.ez(inc), domain=sp.ZZ)
            ds = sorted(abs(int(smith[i, i])) for i in range(20))
            assert ds == [1] * 19 + [3]
            inclusion_records.append(
                {
                    "DM": name,
                    "Kondo": child,
                    "inclusion_index": 3,
                    "inclusion_Smith": ds,
                    "integral_columns": a.arr(inc),
                }
            )
    g = np.array(gd["g_in_P_basis"], dtype=object)
    for source, target in [("A", "gB"), ("gB", "A"), ("C", "C")]:
        iso = a.mm(a.mm(einverse(lattices[target]), g), lattices[source])
        assert all(sp.Rational(x).q == 1 for x in iso.flat) and abs(a.ez(iso).det()) == 1
    dmiso = a.mm(a.mm(einverse(DM["gB"]), g), DM["A"])
    assert all(sp.Rational(x).q == 1 for x in dmiso.flat) and abs(a.ez(dmiso).det()) == 1
    out = {
        "verified": True,
        "scope": "Independent actual ambient marking, index-three inclusions, and g-equivariance. A canonical Jacobian/Prym family comparison is not inferred from these lattice inclusions.",
        "actual_P_in_old_ambient": a.arr(PP),
        "native_Kondo_lattices": reports,
        "DM_Kondo_inclusions": inclusion_records,
        "g_preserves_intermediate_Kondo_lattice": True,
        "g_exchanges_the_two_actual_DM_overlattices": True,
        "g_DM_A_to_DM_gB_integral_columns": a.arr(dmiso),
        "remaining_family_gate": "Bind the native Kondō cyclic-cover lattice and its full relative marking to the same family as the DM Jacobian index-three map. The actual arithmetic g-equivariance then has a fixed lattice dictionary.",
    }
    (HERE / "native_dm_two_step_audit.json").write_text(json.dumps(out, indent=2) + "\n")
    print(
        "PASS actual-P three nativeKondo index3 lattices, realdet9, radical2, full relative-vector constraints."
    )
    print("PASS four literal Kondo->DM index3 inclusions, Smith1^19,3.")
    print(
        "PASS g preserves the intermediate Kondo lattice and exchanges the two actual DM overlattices."
    )


if __name__ == "__main__":
    main()
