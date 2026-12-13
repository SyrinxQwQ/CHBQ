#!/usr/bin/env python3
"""Bind the exact old 74 transports and four-normal flags to the new slice.

No old path is replaced by a Gram-isometric but unmarked path. The parent
embedding and every old named triflection are checked literally in the
same Allcock model. The new fourth normal f2 is exactly the old common
normal that was rigidified. The direct integer Smith computation also
checks the three fourfold flags actually used in the new descent.
"""

from pathlib import Path
import json
import numpy as np
import sympy as sp
from sympy.matrices.normalforms import smith_normal_form
from cross_pair_certificate import hp, mul, bar, ez

HERE = Path(__file__).resolve().parent
IN = HERE / "inherited_inputs"


def mm(a, b):
    return mul(a[:, :, None, :], b[None, :, :, :]).sum(axis=1)


def main():

    read = lambda name: json.loads((IN / name).read_text())
    new = read("fi24_lattice_exact.json")
    old = read("old_fi23_lattice_exact.json")
    emb = read("old_fi23_ambient_embedding.json")
    prim = read("old_fi23_pair_primitivity.json")
    G = np.array(new["N_Gram"], dtype=object)
    A = np.array(new["N_to_Allcock_columns"], dtype=object)
    M = np.array(new["M_to_Allcock_columns"], dtype=object)
    R = np.array(new["Y552_root_columns"], dtype=object)
    rr = {s: R[:, i] for i, s in enumerate(new["Y552_labels"])}
    Go = np.array(old["N_Gram"], dtype=object)
    Ao = np.array(emb["N_to_Allcock_columns"], dtype=object)
    Mo = np.array(emb["M_to_Allcock_columns"], dtype=object)
    keep = new["old_Fi23_keep_indices"]
    J = np.zeros((12, 11, 2), dtype=object)
    for j, i in enumerate(keep):
        J[i, j, 0] = 1
    assert np.array_equal(mm(A, J), Ao)
    ambient_f2 = mul(A, rr["f2"][None, :, :]).sum(axis=1)
    assert np.array_equal(Mo, np.concatenate([M, ambient_f2[:, None, :]], axis=1))
    assert np.array_equal(mm(mm(bar(J).transpose(1, 0, 2), G), J), Go)
    oldroots = np.array(old["Y532_root_columns"], dtype=object)
    phases = []

    def refl(r, gg):
        E = np.zeros_like(gg)
        E[:, :, 0] = np.eye(len(gg), dtype=int)
        row = mul(bar(r[:, None, :]), gg).sum(axis=0)
        return E + mul(
            mul(r[:, None, :], row[None, :, :]), np.array([-1, 1], dtype=object)
        ) / sp.Integer(3)

    for i, s in enumerate(old["Y532_labels"]):
        ro = oldroots[:, i]
        rn = rr[s]
        assert np.array_equal(mul(J, ro[None, :, :]).sum(axis=1), rn)
        To, Tn = refl(ro, Go), refl(rn, G)
        assert np.array_equal(mm(Tn, J), mm(J, To))
        assert np.array_equal(mul(Tn, rr["f2"][None, :, :]).sum(axis=1), rr["f2"])
        phases.append(
            {
                "label": s,
                "literal_root_equality": True,
                "triflection_restriction_equality": True,
                "f2_fixed": True,
            }
        )
    AZ = sp.Matrix(prim["Allcock_basis_real_columns"])
    AZi = AZ.inv()
    flags = []
    for typ, tags in [
        ("A1^4", ["f2", "f1", "a", "c1"]),
        ("A2+2A1", ["f2", "f1", "e1", "a"]),
        ("A3+A1", ["f2", "f1", "e1", "d1"]),
    ]:
        V = np.stack([rr[s] for s in tags], axis=1)
        AV = mm(A, V)
        B = np.concatenate([M, AV], axis=1)
        co = AZi * ez(B)
        assert all(x.q == 1 for x in co)
        SN = smith_normal_form(co, domain=sp.ZZ)
        diag = [abs(int(SN[i, i])) for i in range(co.cols)]
        assert diag == [1] * 12
        oldtags = tags[1:]
        matches = [x for x in prim["pair_flags"] if set(x["root_labels"]) == set(oldtags)]
        assert len(matches) == 1
        # The equality of complete column spaces is literal, up to ordering
        # the displayed old simple root labels.
        oc = sp.Matrix(matches[0]["Allcock_integral_coordinates"])
        fullcols = {tuple(co[:, j]) for j in range(co.cols)}
        oldcols = {tuple(oc[:, j]) for j in range(oc.cols)}
        assert fullcols == oldcols
        flags.append(
            {
                "type": typ,
                "labels": tags,
                "Allcock_Smith": diag,
                "old_flag_labels": matches[0]["root_labels"],
                "old_complete_normal_columns_equal_up_to_order": True,
                "normal_root_Gram": [[hp(rr[s], rr[t], G).tolist() for t in tags] for s in tags],
            }
        )
    tr = read("old_triple_transport_exact.json")
    mix = read("old_mixed_ribbon_transport_exact.json")
    pr = read("old_triple_transport_primitivity.json")
    assert tr["verified"] and not tr["failures"] and tr["triangle_count"] == 56
    assert (
        mix["verified"]
        and not mix["failures"]
        and mix["ordinary_and_long_all_trace_triangle_count"] == 18
    )
    assert pr["verified"] and len(pr["primitive_supports"]) == 17
    for x in pr["primitive_supports"]:
        assert all(v == 1 for v in x["Allcock_Smith"])
    assert (
        pr["all_eight_pair_root_lines_match_finite_source_words"]
        and pr["all_seven_recursive_root_lines_match_finite_source_words"]
    )
    for x in tr["triangles"] + mix["triangles"]:
        assert not x["bad_indices"] and not x["bad_boundary"]
    op = read("old_orthogonal_ribbon_generators.json")
    mt = read("old_mixed_triple_root_generators.json")
    ot = read("old_recursive_ribbon_centralizer.json")
    assert op["all_root_generated_order"] == op["expected_centralizer_order"] == 36787322880
    assert mt["A2_A1_root_generated_order"] == 13063680 and ot["root_generated_order"] == 53084160
    out = {
        "verified": True,
        "scope": "Literal parent embedding and marked path-word transfer with the old common normal f2 retained; exact fourfold flag primitivity. Global homotopy and descent use the compact/full-local-chart lemma stated in the companion audit.",
        "old_M_equals_new_M_plus_f2": True,
        "old_N_equals_f2_perpendicular_literally": True,
        "all_old_root_and_reflection_identities": phases,
        "old_compact_triangles": 74,
        "old_primitive_supports": 17,
        "fourfold_flags": flags,
        "central_bit_rule": "In H_f2=C2 x Fi23 the new full image of any old meridian word w is (length(w) mod2,old_image(w)); retained f2=(1,1).",
        "new_triple_image_orders": {"orthogonal": 2 * 36787322880, "mixed": 2 * 4585351680},
        "new_fourfold_monodromy_orders_from_old_74": {"A1^4": 2 * 53084160, "A2+2A1": 2 * 13063680},
    }
    (HERE / "retained_normal_transport.json").write_text(json.dumps(out, indent=2) + "\n")
    print("PASS old M = new M + f2 and all11 old roots/triflections match literally; all fixf2.")
    print("PASS three new fourfold flags match old complete columns; all12 Smith entries are1.")
    print("PASS bound74 old exact triangles and17 primitive supports; no based word/phase change.")


if __name__ == "__main__":
    main()
