#!/usr/bin/env python3
"""Exact arithmetic return for a strict three-axis L3 fold.

This verifies the integral arrow and its genuinely local support. It does
not replace the separate normalized-groupoid argument by a matrix equality.
"""

from collections import deque
from pathlib import Path
import json
import sys
import numpy as np
import sympy as sp

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "inputs"))
import eleven_a_lattice_exact as ar
from exact_geometry_helpers import hp


def apply(matrix, vector):
    return ar.mul(matrix, vector[None, :, :]).sum(axis=1)


def matrix_key(matrix):
    return tuple(map(int, matrix.flat))


def main():
    gram3, gram4 = ar.chain(3), ar.chain(4)
    gamma3 = np.zeros((3, 3, 2), dtype=object)
    gamma3[2, 0] = gamma3[0, 2] = [-1, 0]
    gamma3[1, 1] = [1, 0]
    nu3 = ar.vec(3, {0: ar.ONE, 1: -ar.TH, 2: [-1, 0]})
    axes = ar.identity(3)
    assert np.array_equal(ar.gram(gamma3, gram3), gram3)
    assert np.array_equal(ar.power(gamma3, 2), ar.identity(3))
    assert np.array_equal(apply(gamma3, nu3), nu3)
    assert np.array_equal(apply(gamma3, axes[:, 0]), -axes[:, 2])
    assert np.array_equal(apply(gamma3, axes[:, 2]), -axes[:, 0])
    marked = np.stack([nu3, axes[:, 0], axes[:, 2]], axis=1)
    assert np.array_equal(ar.gram(marked, gram3), 3 * ar.identity(3))
    assert abs(ar.ez(marked).det()) == 3

    q3 = ar.real_gram(gram3)
    assert q3.det() == 3
    disc_negative = (ar.ez(gamma3) + sp.eye(6)) * q3.inv()
    assert all(x.q == 1 for x in disc_negative)
    disc_nontrivial = (ar.ez(gamma3) - sp.eye(6)) * q3.inv()
    assert any(x.q != 1 for x in disc_nontrivial)

    # The first three standard roots of L4 have orthogonal root eta.
    eta = ar.vec(4, {0: ar.ONE, 1: -ar.TH, 2: [-2, 0], 3: ar.TH})
    basis = np.concatenate([ar.identity(4)[:, :3], eta[:, None, :]], axis=1)
    assert abs(ar.ez(basis).det()) == 3
    diagonal = ar.identity(4)
    diagonal[:3, :3] = gamma3
    diagonal[3, 3] = [-1, 0]
    gamma4z = ar.ez(basis) * ar.ez(diagonal) * ar.ez(basis).inv()
    assert all(x.q == 1 for x in gamma4z)
    gamma4 = np.array(
        [[[gamma4z[2 * i, 2 * j], gamma4z[2 * i + 1, 2 * j]] for j in range(4)] for i in range(4)],
        dtype=object,
    )
    assert ar.ez(gamma4) == gamma4z
    assert np.array_equal(ar.gram(gamma4, gram4), gram4)
    assert np.array_equal(ar.power(gamma4, 2), ar.identity(4))
    assert np.array_equal(apply(gamma4, eta), -eta)

    # An explicit word in local triflections rules out an extra arithmetic
    # normalizer factor. The projectively equivalent -gamma is supported
    # on L3 and is the identity on its complete orthogonal complement.
    generators = []
    for root in axes.transpose(1, 0, 2):
        row = ar.mul(ar.bar(root[:, None, :]), gram3).sum(axis=0)
        refl = ar.identity(3) + ar.mul(
            ar.mul(root[:, None, :], row[None, :, :]), np.array([-1, 1], dtype=object)
        ) / sp.Integer(3)
        assert all(sp.Rational(x).q == 1 for x in refl.flat)
        generators.append(refl)
    identity = ar.identity(3)
    queue = deque([(identity, ())])
    seen = {matrix_key(identity)}
    target = matrix_key(-gamma3)
    local_word = None
    while queue:
        element, word = queue.popleft()
        if matrix_key(element) == target:
            local_word = word
            break
        for number, generator in enumerate(generators, 1):
            new = ar.mm(element, generator)
            key = matrix_key(new)
            if key not in seen:
                seen.add(key)
                queue.append((new, word + (number,)))
    assert local_word is not None
    product = identity
    for number in local_word:
        product = ar.mm(product, generators[number - 1])
    assert np.array_equal(product, -gamma3)

    ambient_gram = np.zeros((14, 14, 2), dtype=object)
    for offset in (0, 4, 8):
        ambient_gram[offset : offset + 4, offset : offset + 4] = gram4
    ambient_gram[12, 13] = ar.TH
    ambient_gram[13, 12] = -ar.TH
    gamma = -ar.identity(14)
    gamma[:4, :4] = gamma4
    nu = np.concatenate([nu3, np.zeros((11, 2), dtype=object)])
    i, j, k = [ar.identity(14)[:, index] for index in (0, 2, 4)]
    negative_point = ar.vec(14, {12: ar.ONE, 13: ar.OM})
    assert np.array_equal(ar.gram(gamma, ambient_gram), ambient_gram)
    assert np.array_equal(ar.power(gamma, 2), ar.identity(14))
    assert np.array_equal(apply(gamma, nu), nu)
    assert np.array_equal(apply(gamma, i), -j)
    assert np.array_equal(apply(gamma, j), -i)
    assert np.array_equal(apply(gamma, k), -k)
    assert np.array_equal(apply(gamma, negative_point), -negative_point)
    assert np.array_equal(hp(negative_point, negative_point, ambient_gram), [-3, 0])
    # Projectively, k and the base point have the same multiplier: the
    # induced action on the k-normal affine coordinate is exactly one.
    assert np.array_equal(apply(-gamma, k), k)
    assert np.array_equal(apply(-gamma, negative_point), negative_point)

    result = {
        "verified": True,
        "scope": "Integral arithmetic fold arrow; normalized groupoid transition is proved separately.",
        "L3_fixed_normal": ar.arr(nu3),
        "L3_ordinary_axes": ["r1", "r3"],
        "strict_3L1_index": 3,
        "gamma_on_L3": ar.arr(gamma3),
        "gamma_discriminant_action": "-1",
        "orthogonal_root_eta": ar.arr(eta),
        "integral_extension_on_L4": ar.arr(gamma4),
        "ambient_complement_action": "-I",
        "ambient_gamma": ar.arr(gamma),
        "fixes_nu_vector": True,
        "swaps_i_j_with_minus_phase": True,
        "fixes_external_k_line": True,
        "projective_k_normal_coordinate_action": 1,
        "projective_local_triflection_word_for_minus_gamma": list(local_word),
        "word_convention": "Left-to-right matrix product; R_r(x)=x+(omega-1)r h(r,x)/3.",
        "local_word_length": len(local_word),
        "local_completed_group_membership": "W(L3)=S4; preserving nu restricts to <nu,t>",
        "matrix_check_does_not_select_a_based_completed_word": True,
    }
    (HERE / "fold_arrows.json").write_text(json.dumps(result, indent=2) + "\n")
    print(
        "PASS: integral strict-L3 fold, fixed nu, local reflection word, unchanged external normal coordinate."
    )
    print("Local word for -gamma:", list(local_word))


if __name__ == "__main__":
    main()
