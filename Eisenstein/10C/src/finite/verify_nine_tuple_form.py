#!/usr/bin/env python3
"""Verify the exact A2/Prym tensor and exterior-square Hermitian forms."""

from pathlib import Path
import json
import numpy as np
import e6_finite_model as m
from search_y333 import P, M, Z, mid, minus, plus, H6, exterior2

ROOT = Path(__file__).parent


def main():
    assert not np.any(m.H[np.ix_(P, P)]) and not np.any(m.H[np.ix_(M, M)])
    assert np.array_equal(m.mm(m.H[np.ix_(P, M)], minus), H6)
    assert np.array_equal(m.mm(m.BAR[minus].T, m.H[np.ix_(M, P)]), H6)
    assert np.array_equal(m.H[np.ix_(mid, mid)], exterior2(m.inverse(H6).T))
    assert not np.any(m.H[np.ix_(list(P) + list(M), Z)])
    y = np.load(ROOT / "search_y333.npz")["coxeter_tuples"][0]
    C, D = y[8] ^ m.I, y[9] ^ m.I
    assert np.array_equal(m.mm(m.mm(C, D), C), C)
    assert np.array_equal(m.mm(m.mm(D, C), D), D)
    T = m.mm(y[8], y[9])
    idempotent = m.I ^ T ^ m.power(T, 2)
    assert np.array_equal(m.mm(idempotent, idempotent), idempotent)
    assert m.rank(idempotent) == 15 and np.array_equal(
        idempotent, np.diag([int(i in Z) for i in range(27)])
    )
    result = {
        "outer_twelve_form": "SL2 alternating form tensor Prym H6",
        "middle_fifteen_form": "determinant exterior-square pairing on W6 dual",
        "S3_trivial_idempotent": "I+cd+(cd)^2",
        "idempotent_rank": 15,
        "H6": H6.tolist(),
        "scope": "Verifies the exact finite normal form to which the separate geometric A2 lemma must identify the local system.",
    }
    (ROOT / "nine_tuple_form_certificate.json").write_text(json.dumps(result, indent=2) + "\n")
    print("A2 split12+15 and all tensor/exterior Hermitian blocks agree exactly.")


if __name__ == "__main__":
    main()
