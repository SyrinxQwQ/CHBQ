#!/usr/bin/env python3
"""Bind the finite parent's actual node image to its six-dimensional quotient.

This finite check complements the functorial one-node Fano argument in the
accompanying proof. It does not assume Q9 generates the geometric source.
"""

from pathlib import Path
import json, time
import numpy as np
import q222_unitary_six_model as q

HERE = Path(__file__).resolve().parent


def rref(a):
    a = np.array(a, dtype=np.uint8, copy=True)
    pivots = []
    r = 0
    for c in range(a.shape[1]):
        k = next((k for k in range(r, len(a)) if a[k, c]), None)
        if k is None:
            continue
        a[[r, k]] = a[[k, r]]
        a[r] = q.MUL[q.BAR[a[r, c]], a[r]]
        for k in range(len(a)):
            if k != r and a[k, c]:
                a[k] ^= q.MUL[a[k, c], a[r]]
        pivots.append(c)
        r += 1
        if r == len(a):
            break
    return a, pivots


def nullspace(a):
    a, p = rref(a)
    free = [j for j in range(a.shape[1]) if j not in p]
    n = np.zeros((a.shape[1], len(free)), dtype=np.uint8)
    for j, c in enumerate(free):
        n[c, j] = 1
        for i, k in enumerate(p):
            n[k, j] = a[i, c]
    assert not np.any(q.mm(np.array(a, dtype=np.uint8), n))
    return n


def inverse(a):
    n = len(a)
    b, p = rref(np.column_stack([a, np.eye(n, dtype=np.uint8)]))
    assert p[:n] == list(range(n)) and np.array_equal(b[:, :n], np.eye(n, dtype=np.uint8))
    return b[:, n:]


def intertwiner(old, new):
    units = np.eye(36, dtype=np.uint8).reshape(36, 6, 6)
    equations = np.vstack(
        [
            np.stack([(q.mm(a, x) ^ q.mm(x, b)).reshape(-1) for x in units], axis=1)
            for a, b in zip(old, new)
        ]
    )
    ns = nullspace(equations)
    return ns


def main():
    started = time.time()
    inp = json.loads((HERE / "parent_prym_six_input.json").read_text())
    old = np.array(inp["old14_matrices27"], dtype=np.uint8)
    ident = np.eye(27, dtype=np.uint8)
    assert all(np.array_equal(q.mm(a, a), ident) for a in old)
    delta = old[inp["distinguished_fourth_normal_index"]]
    N = delta ^ ident
    assert not np.any(q.mm(N, N)) and q.rank(N) == 6
    _, cols = rref(N)
    basis = N[:, cols]
    assert basis.shape == (27, 6)
    _, rows = rref(basis.T)
    left = inverse(basis[rows, :])
    actual = []
    for i in inp["common_Q9_old14_indices"]:
        g = old[i]
        assert np.array_equal(q.mm(g, delta), q.mm(delta, g))
        a = q.mm(left, q.mm(g, basis)[rows, :])
        assert np.array_equal(q.mm(g, basis), q.mm(basis, a))
        assert q.rank(a ^ q.I) == 1
        actual.append(a)
    phases = []
    selected = None
    for phase in (1, 2, 3):
        m = q.build(phase)
        std = [np.array(m["matrices"][x], dtype=np.uint8) for x in q.LABELS]
        ns = intertwiner(actual, std)
        item = {"phase": phase, "intertwiner_dimension_over_F4": ns.shape[1]}
        if ns.shape[1]:
            assert ns.shape[1] == 1
            x = ns[:, 0].reshape(6, 6)
            assert q.rank(x) == 6
            assert all(np.array_equal(q.mm(a, x), q.mm(x, b)) for a, b in zip(actual, std))
            item["intertwiner"] = x.tolist()
            selected = (phase, x, std)
        phases.append(item)
    assert selected is not None and selected[0] in (2, 3)
    assert sum(item["intertwiner_dimension_over_F4"] for item in phases) == 1
    phase, x, std = selected
    assert intertwiner(actual, actual).shape == (36, 1)
    assert intertwiner(actual, [q.BAR[a] for a in actual]).shape == (36, 0)
    words = q.words()

    def ev(w):
        v = q.I.copy()
        for s in w:
            v = q.mm(v, actual[q.LABELS.index(s)])
        return v

    central_words = {}
    for s in ["z1", "z2", "z3", "ma", "me", "mc"]:
        assert np.array_equal(ev(words[s]), q.I)
        central_words[s] = "identity_6"
    # The two-core generators in the finite proof are conjugates of this
    # single kernel word. Checking it scalar here checks their projective
    # images as well, without enumerating the 2^24-element two-core.
    kinp = json.loads((HERE / "q222_kernel_word.json").read_text())
    nk = ev(kinp["kernel_word"])
    scalars = [s for s in (1, 2, 3) if np.array_equal(nk, q.MUL[s, q.I])]
    assert len(scalars) == 1
    order = json.loads((HERE / "q222_unitary_six_model.json").read_text())[
        "phase_2_projective_group"
    ]
    assert order["exact_permutation_group_order"] == 9196830720
    out = {
        "verified": True,
        "scope": "Exact finite dictionary for the functorial rank-six image of the native A fourth-node monodromy. The global geometric interpretation is the separate one-node Fano lemma; no Q9 geometric generation is asserted.",
        "field": "F4, omega=2",
        "labels": q.LABELS,
        "fourth_node_old14_label": "d1",
        "fourth_node_physical_root": "L8",
        "N_squared_zero": True,
        "N_rank": 6,
        "image_basis_columns": cols,
        "image_basis_27_by_6": basis.tolist(),
        "coordinate_pivot_rows": rows,
        "restricted_Q9_matrices": {s: a.tolist() for s, a in zip(q.LABELS, actual)},
        "model_comparisons": phases,
        "matching_phase": phase,
        "linear_commutant_dimension_over_F4": 1,
        "Frobenius_semilinear_commutant_dimension_over_F4": 0,
        "all_six_formal_center_words": central_words,
        "two_core_seed_projective_value": "identity",
        "two_core_seed_linear_scalar": scalars[0],
        "projective_image_PSU6_2_order": order["exact_permutation_group_order"],
        "finite_kernel_conclusion": "Using the already certified finite F order 2^24*|PSU6(2)| and its two-core basis, this projective action has kernel exactly O2(F).",
        "seconds": time.time() - started,
    }
    (HERE / "parent_prym_six.json").write_text(json.dumps(out, indent=2) + "\n")
    print("PASS im(d1-I) rank6; all nine literal old parent matrices preserve it.")
    print(
        "PASS unique invertible intertwiner with unitary phase",
        phase,
        "; opposite Frobenius phase has no intertwiner.",
    )
    print("PASS all six center words and actual two-core orbit seed are projectively trivial.")
    print("seconds", out["seconds"])


if __name__ == "__main__":
    main()
