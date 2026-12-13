"""Reconstruct F4 membership from root-group products, without search caches."""

import argparse
import json
from pathlib import Path
import numpy as np
from f4_module import EYE, PIVOTS, long, ns, power
from f4_root_tuples import symplectic_levi, neg, modular_inverse, span_coordinates
from f4_four_root_orbits import class_matrices, key, lower_transport
from recognize_f4_candidate import root_conjugator, Weyl_roots, natural_form, express_levisix


def main():
    p = argparse.ArgumentParser()
    p.add_argument("data", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    saved = json.loads((args.data / "recognized_F4_candidate.json").read_text())
    A, B, C, Z, D, H = [np.asarray(saved["matrices"][str(i)], dtype=np.int64) for i in range(3, 9)]
    theta, lam, levi, basis, cent = symplectic_levi()
    assert np.array_equal(D, long(theta))
    assert any(np.array_equal(C, long(neg(theta), i)) for i in (1, 2))
    choices = []
    for index in (12, 15):
        w = np.asarray([index // 3**j % 3 for j in range(14)])
        n = (np.einsum("i,ijk->jk", w, np.stack(basis)) + 2 * cent) % 3
        u = (EYE + n + 2 * n @ n) % 3
        choices.append(u @ C @ modular_inverse(u) % 3)
    assert any(np.array_equal(A, a) for a in choices)
    lb = long(lam[1])
    lb2 = power(lb, 2)
    roots, _ = class_matrices([lb, lb2], levi, [power(m, 2) for m in levi])
    assert len(roots) == 728 and key(B) in {key(r) for r in roots}
    grading = {i: ns["pairing"](r, theta) for r, i in ns["ROOT_INDEX"].items()}
    top = np.asarray([i for i, x in enumerate(PIVOTS) if grading.get(x) == 1])
    assert len(top) == 6
    q = natural_form([m[np.ix_(top, top)] for m in levi])
    pairs = [(m[np.ix_(top, top)], m) for m in roots]
    carrier, carrier_inverse = lower_transport(A, D, theta)
    Zn = carrier_inverse @ Z @ carrier % 3
    Zsix = Zn[np.ix_(top, top)]
    assert np.array_equal(Zsix.T @ q @ Zsix % 3, q)
    Zword = express_levisix(Zsix, pairs, q)
    assert np.array_equal(Zword, Zn)
    ref, g = root_conjugator(B, lambda m: np.array_equal(m, lb) or np.array_equal(m, lb2), levi)
    _, w = root_conjugator(ref, lambda m: np.array_equal(m, D), Weyl_roots())
    conjugator = w @ g % 3
    assert np.array_equal(conjugator, np.asarray(saved["conjugator"]))
    Hn = conjugator @ H @ modular_inverse(conjugator) % 3
    assert np.array_equal(Hn @ D % 3, D @ Hn % 3)
    Hsix = Hn[np.ix_(top, top)]
    assert np.array_equal(Hsix.T @ q @ Hsix % 3, q)
    L = express_levisix(Hsix, pairs, q)
    n = Hn @ modular_inverse(L) % 3 - EYE
    logarithm = (n + n @ n) % 3
    coords = span_coordinates(basis + [cent])(logarithm)
    assert np.array_equal((EYE + logarithm + 2 * logarithm @ logarithm) @ L % 3, Hn)
    assert np.array_equal(L, np.asarray(saved["Levi"]))
    assert coords.tolist() == saved["Heisenberg"]
    report = {
        "all_six_matrices_in_F4": True,
        "Levi_long_root_elements": len(roots),
        "H_Heisenberg_coordinates": coords.tolist(),
        "method": "Exact reconstruction from folded E6 Chevalley root groups and Sp6 column reduction.",
    }
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
