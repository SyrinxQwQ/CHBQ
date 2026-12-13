#!/usr/bin/env python3
"""Actual independent root-line signs for the eleven-ball orthogonal pair.

Certifies the ambient integral sign matrices, the marked sign half-loop
phases, and primitive simultaneous supports. The group-theoretic proof
that the new completion does not kill the framed source is in
the corresponding section of the paper, using the previously proved actual v5 target.
"""

from pathlib import Path
import json
import numpy as np
import sympy as sp
from sympy.matrices.normalforms import smith_normal_form
from cross_pair_certificate import hp, mul, bar, ez

HERE = Path(__file__).resolve().parent


def mm(a, b):
    return mul(a[:, :, None, :], b[None, :, :, :]).sum(axis=1)


def main():
    lat = json.loads((HERE / "inherited_inputs/fi24_lattice_exact.json").read_text())
    inp = json.loads((HERE / "ordered_pair_input.json").read_text())
    G = np.array(lat["N_Gram"], dtype=object)
    A = np.array(lat["N_to_Allcock_columns"], dtype=object)
    M = np.array(lat["M_to_Allcock_columns"], dtype=object)
    B = np.array(lat["Y552_root_columns"], dtype=object)
    rr = {s: B[:, i] for i, s in enumerate(lat["Y552_labels"])}
    AZ = sp.Matrix(inp["Allcock_basis_real_columns"])
    AZi = AZ.inv()
    F = ez(np.concatenate([M, A], axis=1))
    Fi = F.inv()
    E = np.zeros((12, 12, 2), dtype=object)
    E[:, :, 0] = np.eye(12, dtype=int)
    omminus = np.array([-1, 1], dtype=object)

    def refl(r):
        row = mul(bar(r[:, None, :]), G).sum(axis=0)
        T = E + mul(mul(r[:, None, :], row[None, :, :]), omminus) / sp.Integer(3)
        assert all(sp.Rational(a).q == 1 for a in T.flat)
        assert np.array_equal(mm(mm(bar(T).transpose(1, 0, 2), G), T), G)
        return T

    def mv(T, x):
        return mul(T, x[None, :, :]).sum(axis=1)

    results = []
    gg = []
    vv = []
    for i, j in [(1, 2), (2, 1)]:
        r, e = rr[f"f{i}"], rr[f"e{i}"]
        Rf, Re = refl(r), refl(e)
        p = mm(Rf, Re)
        g = mm(mm(p, p), p)
        v = mm(mm(Re, mm(Rf, Rf)), Re)
        assert np.array_equal(mv(g, r), -r) and np.array_equal(mv(g, e), -e)
        assert np.array_equal(mv(g, rr[f"f{j}"]), rr[f"f{j}"])
        assert np.array_equal(mv(v, r), mul(r, np.array([0, -1], dtype=object)))
        assert np.array_equal(mv(v, rr[f"f{j}"]), rr[f"f{j}"])
        assert np.array_equal(mm(v, Rf), mm(Rf, v))
        integral = []
        for name, T in [("sign_matrix", g), ("half_loop_arithmetic", v)]:
            TZ = AZi * F * sp.diag(sp.eye(4), ez(T)) * Fi * AZ
            assert all(a.q == 1 for a in TZ) and abs(TZ.det()) == 1
            integral.append(
                {
                    "name": name,
                    "Allcock_integral_matrix": [[int(a) for a in row] for row in TZ.tolist()],
                }
            )
        gg.append(g)
        vv.append(v)
        results.append(
            {
                "axis": f"f{i}",
                "other_axis": f"f{j}",
                "sign_matrix_word": f"(R_f{i} R_e{i})^3",
                "sign_matrix_phase": "-1",
                "actual_sign_half_loop_word": f"e{i} f{i}^2 e{i}",
                "actual_sign_half_loop_phase": "-omega",
                "completed_sign_half_loop_value": "1 in the S3 factor",
                "other_normal_fixed": True,
                "M_fixed_pointwise": True,
                "integral_certificates": integral,
            }
        )
    assert np.array_equal(mm(gg[0], gg[1]), mm(gg[1], gg[0]))
    assert np.array_equal(mm(vv[0], vv[1]), mm(vv[1], vv[0]))
    supports = {}
    for name, tags in [
        ("one_sign_f1", ["f1", "e1", "f2"]),
        ("one_sign_f2", ["f1", "f2", "e2"]),
        ("both_signs", ["f1", "e1", "f2", "e2"]),
    ]:
        R = np.stack([rr[s] for s in tags], axis=1)
        AR = mul(A[:, :, None, :], R[None, :, :, :]).sum(axis=1)
        full = np.concatenate([M, AR], axis=1)
        coords = AZi * ez(full)
        assert all(a.q == 1 for a in coords)
        S = smith_normal_form(coords, domain=sp.ZZ)
        diag = [abs(int(S[i, i])) for i in range(coords.cols)]
        assert diag == [1] * coords.cols
        supports[name] = {
            "normal_and_tangent_labels": ["M_1", "M_2"] + tags,
            "real_Smith_invariants": diag,
        }
    # New feature relative to the old discriminant-12 ten-ball: the
    # pointwise-M arithmetic group has the projective scalar kernel
    # kappa=+I_M + (-I_N).  It identifies the two sign characters.
    kappa_AZ = AZi * F * sp.diag(sp.eye(4), -sp.eye(24)) * Fi * AZ
    assert all(a.q == 1 for a in kappa_AZ) and kappa_AZ**2 == sp.eye(28)
    AG = np.zeros((14, 14, 2), dtype=object)
    AG[:, :, 0] = np.diag([-1] + [1] * 13)
    EA = np.zeros((14, 14, 2), dtype=object)
    EA[:, :, 0] = np.eye(14, dtype=int)

    def ambient_reflection(r):
        row = mul(bar(r[:, None, :]), AG).sum(axis=0)
        return EA + mul(mul(r[:, None, :], row[None, :, :]), omminus) / sp.Integer(3)

    Rm = [ambient_reflection(M[:, i]) for i in range(2)]
    pm = mm(Rm[0], Rm[1])
    zm = mm(mm(pm, pm), pm)
    zm_AZ = AZi * ez(zm) * AZ
    assert zm_AZ == -kappa_AZ
    assert all(a.q == 1 for a in zm_AZ)
    assert np.array_equal(mm(zm, A), A) and np.array_equal(mm(zm, M), -M)
    scalar = {
        "linear_kernel": "kappa=+I_M direct-sum -I_N11",
        "kernel_order": 2,
        "linear_pair_phase": "(-1,-1)",
        "projectively_equal_representative": "z_M=-I_M direct-sum +I_N11",
        "exact_ambient_word": "z_M=(R_m1 R_m2)^3",
        "Allcock_integral_kappa": [[int(a) for a in row] for row in kappa_AZ.tolist()],
        "z_M_fixes_both_pair_normal_vectors": True,
        "local_Artin_identity": "(m1 m2)^3 = m1^2 (m2 m1^2 m2)",
        "local_completed_value": "1: m1^2=1 and the actual normal-L2 sign half-loop is filled",
        "physical_pair_normal_product_killed": False,
    }
    out = {
        "verified": True,
        "scope": "Actual arithmetic sign representatives, projective scalar compensation, and primitive local supports; preservation of the completed source follows from the actual target injection, not from these matrices alone.",
        "linear_sign_quotient": "C2 x C2",
        "projective_sign_quotient": "(C2 x C2)/diagonal = C2",
        "projective_scalar_compensation": scalar,
        "signs": results,
        "two_sign_matrices_commute": True,
        "two_actual_sign_half_loops_have_commuting_arithmetic_images": True,
        "primitive_supports": supports,
    }
    (HERE / "ordered_pair_signs.json").write_text(json.dumps(out, indent=2) + "\n")
    print(
        "PASS both independent line signs: g_i phase -1; actual v_i=e_i f_i^2 e_i phase -omega; other normal fixed."
    )
    print(
        "PASS all four matrices integral in actual Allcock basis; simultaneous supports primitive:",
        {k: v["real_Smith_invariants"] for k, v in supports.items()},
    )
    print(
        "PASS kappa projectively equals the normal-L2 central Artin word; its Coxeter value is1. Effective arithmetic sign quotient is C2, not C2^2."
    )


if __name__ == "__main__":
    main()
