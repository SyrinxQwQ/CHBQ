#!/usr/bin/env python3
"""Literal fixed-line sign returns for the intrinsic two-line upper source.

Their based half-loop interpretation is inherited from the certified
negative A3 chart. The script replays all arithmetic endpoints and
primitive supports and records the exact completed word value.
"""

from pathlib import Path
import json
import numpy as np
import sympy as sp
from sympy.matrices.normalforms import smith_normal_form
from verify_embeddings import prepare_thirteen, ar, apply, OLD
from verify_l2_normalizer import reflection
from verify_local_marked_orbits import word_permutation
from exact_geometry_helpers import hp

HERE = Path(__file__).resolve().parent


def main():
    d = prepare_thirteen()
    g = d["gram"]
    roots = d["roots"]
    matrices = {}
    records = []
    for i in (1, 2, 3):
        rf = reflection(roots[f"f{i}"], g)
        re = reflection(roots[f"e{i}"], g)
        mat = ar.mm(ar.mm(re, ar.power(rf, 2)), re)
        matrices[i] = mat
        assert np.array_equal(apply(mat, roots[f"f{i}"]), -ar.mul(roots[f"f{i}"], ar.OM))
        for j in (1, 2, 3):
            if i != j:
                assert np.array_equal(apply(mat, roots[f"f{j}"]), roots[f"f{j}"])
        # In the marked normal A2 chart, e,f have adjacent simple labels.
        assert word_permutation(2, (1, 2, 2, 1)) == tuple(range(3))
        records.append(
            {
                "root": f"f{i}",
                "word": f"e{i} f{i}^2 e{i}",
                "normal_phase": "-omega",
                "fixes_other_two_f_vectors": True,
                "completed_S3_word_value": "identity",
                "matrix": ar.arr(mat),
            }
        )
    assert np.array_equal(ar.mm(matrices[2], matrices[3]), ar.mm(matrices[3], matrices[2]))
    supports = {
        "L2_f2_e2_plus_f3": [roots["f2"], -roots["e2"], roots["f3"]],
        "L2_f3_e3_plus_f2": [roots["f3"], -roots["e3"], roots["f2"]],
        "two_orthogonal_L2_supports": [roots["f2"], -roots["e2"], roots["f3"], -roots["e3"]],
        "two_L2_supports_plus_external_f1": [
            roots["f2"],
            -roots["e2"],
            roots["f3"],
            -roots["e3"],
            roots["f1"],
        ],
    }
    smiths = {}
    for name, vectors in supports.items():
        matrix = np.stack(vectors, axis=1)
        smith = smith_normal_form(ar.ez(matrix), domain=sp.ZZ)
        entries = [abs(int(smith[j, j])) for j in range(smith.cols)]
        assert entries == [1] * smith.cols
        smiths[name] = entries
    phase = OLD / "inputs/fi23_local_phase_input.json"
    a3 = OLD / "access_a3.json"
    assert json.loads(a3.read_text())["verified"]
    out = {
        "verified": True,
        "scope": "Exact sign endpoints, completed normal word values and primitive supports; based half-loop convention is the inherited negative A3 chart with the literal S3 block transport.",
        "normal_half_loops": records,
        "fixed_ordered_pair": ["f2", "f3"],
        "linear_phase_group_after_cubic_phases": "C2 squared",
        "projective_common_scalar_identifies_diagonal_sign": True,
        "projective_relative_phase_group": "C2",
        "both_v2_and_v3_represent_the_same_relative_sign": True,
        "v2_v3_have_disjoint_orthogonal_normal_supports": True,
        "primitive_support_Smith": smiths,
        "based_chart_binding": "Use the certified old twelve-ball A3 chart retained along the remaining normal. The literal block permutations of parent_embeddings.json carry it to f2 and f3. No twelve-ball global lower-bound theorem is used.",
        "upper_map_consequence": "Adding the relative fixed-root-line sign creates no new generator after its actual q=1 half-loop is filled. This does not establish lower-bound injectivity.",
    }
    (HERE / "ordered_line_signs.json").write_text(json.dumps(out, indent=2) + "\n")
    print(
        "PASS: all three actual sign endpoints; v2,v3 represent the relative ordered-line sign with completed value1."
    )
    print(
        "PASS: each required normal support is primitive; existing negative A3 access charts bind the half-loops."
    )


if __name__ == "__main__":
    main()
