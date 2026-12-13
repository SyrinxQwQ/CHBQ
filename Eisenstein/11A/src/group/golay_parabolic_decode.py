#!/usr/bin/env python3
"""Exact finite parabolic decoding of an ACTUAL Golay return value.

This does not assert that the local loops generate the common geometric source.
It identifies selected old-source values under the already fixed Q222 dictionary.
"""

from pathlib import Path
from itertools import product
import json, sys, time
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import q222_unitary_six_model as q

MUL = q.MUL
BAR = q.BAR


def mm(a, b):
    a0, a1 = a & 1, a >> 1
    b0, b1 = b & 1, b >> 1
    c0 = a0 @ b0
    c1 = a1 @ b1
    cs = (a0 ^ a1) @ (b0 ^ b1)
    return ((c0 ^ c1) & 1) | (((cs ^ c0) & 1) << 1)


def rref(a):
    a = a.copy()
    piv = []
    for j in range(a.shape[1]):
        nz = np.flatnonzero(a[len(piv) :, j])
        if not len(nz):
            continue
        k = len(piv) + int(nz[0])
        a[[k, len(piv)]] = a[[len(piv), k]]
        a[len(piv)] = MUL[BAR[a[len(piv), j]], a[len(piv)]]
        co = a[:, j].copy()
        co[len(piv)] = 0
        a ^= MUL[co[:, None], a[len(piv)]]
        piv.append(j)
        if len(piv) == len(a):
            break
    return a, piv


def kernel(a):
    red, piv = rref(a)
    free = [j for j in range(a.shape[1]) if j not in piv]
    v = np.zeros((a.shape[1], len(free)), dtype=np.uint8)
    v[free, np.arange(len(free))] = 1
    for i, j in enumerate(piv):
        v[j] = red[i, free]
    assert not mm(a, v).any()
    return v


def inverse(a):
    n = len(a)
    r, p = rref(np.column_stack([a, np.eye(n, dtype=np.uint8)]))
    assert p[:n] == list(range(n))
    return r[:, n:]


def word(w, gens):
    ans = np.eye(len(next(iter(gens.values()))), dtype=np.uint8)
    for x in w:
        ans = mm(ans, gens[x])
    return ans


def bits(a):
    flat = a.reshape(-1)
    return int.from_bytes(
        np.packbits(np.r_[flat & 1, flat >> 1], bitorder="little").tobytes(), "little"
    )


def binary_solve(cols, goal):
    piv = {}
    for j, col in enumerate(cols):
        v = bits(col)
        mask = 1 << j
        while v:
            k = v.bit_length() - 1
            if k not in piv:
                piv[k] = (v, mask)
                break
            z, m = piv[k]
            v ^= z
            mask ^= m
        assert v, ("dependent basis", j)
    v = bits(goal)
    mask = 0
    while v:
        k = v.bit_length() - 1
        if k not in piv:
            raise ValueError("Goal not in binary span")
        z, m = piv[k]
        v ^= z
        mask ^= m
    return mask


def main():
    start = time.time()
    src = np.load(HERE / "golay_source_values.npz")
    old = list(src["old14_matrices27"])
    oldtags = ["a", "b1", "c1", "d1", "b2", "c2", "d2", "b3", "c3", "d3", "s", "e12", "e13", "e23"]
    dic = ["a", "b2", "c2", "e23", "c3", "b3", "s", "e12", "d3"]
    gens = {x: old[oldtags.index(y)] for x, y in zip(q.LABELS, dic)}
    d = old[3]
    eye = np.eye(27, dtype=np.uint8)
    nil = d ^ eye
    _, cp = rref(nil)
    image = nil[:, cp]
    K = kernel(nil)
    assert image.shape == (27, 6) and K.shape == (27, 21)
    _, rp = rref(image.T)
    pick = rp[:6]
    left = inverse(image[pick])

    def induce(g):
        im = mm(g, image)
        ans = mm(left, im[pick])
        assert np.array_equal(mm(image, ans), im)
        return ans

    six = {x: induce(g) for x, g in gens.items()}
    # Intertwine with the fixed six-dimensional quotient, allowing its F4 conjugate.
    chosen = None
    for phase in (2, 3):
        sixstd = {x: np.array(v, dtype=np.uint8) for x, v in q.build(phase)["matrices"].items()}
        rows = []
        for x in q.LABELS:
            # vec column-major: six[x] T = T sixstd[x].
            rows.append(
                np.kron(np.eye(6, dtype=np.uint8), six[x])
                ^ np.kron(sixstd[x].T, np.eye(6, dtype=np.uint8))
            )
        ker = kernel(np.vstack(rows))
        if ker.shape[1] == 1:
            T = ker[:, 0].reshape((6, 6), order="F")
            if len(rref(T)[1]) == 6:
                chosen = (phase, sixstd, T)
                break
    assert chosen is not None, "No calibrated six-dimensional intertwiner"
    phase, sixstd, T = chosen
    Ti = inverse(T)
    for x in q.LABELS:
        assert np.array_equal(mm(mm(Ti, six[x]), T), sixstd[x])
    W = src["matrices27"][0]
    assert np.array_equal(mm(W, d), mm(d, W))
    target = mm(mm(Ti, induce(W)), T)
    from sympy.combinatorics import Permutation, PermutationGroup

    points = []
    for raw in product(range(4), repeat=6):
        if not any(raw) or next(x for x in raw if x) != 1:
            continue
        v = np.array(raw, dtype=np.uint8)
        if q.inner(v, v) == 0:
            points.append(v)
    points = np.array(points, dtype=np.uint8).T
    lookup = {tuple(v): i for i, v in enumerate(points.T)}

    def permutation(m):
        out = mm(m, points)
        first = np.argmax(out != 0, axis=0)
        sc = BAR[out[first, np.arange(out.shape[1])]]
        out = MUL[sc[None, :], out]
        return Permutation([lookup[tuple(v)] for v in out.T])

    pg = [permutation(sixstd[x]) for x in q.LABELS]
    gp = PermutationGroup(pg)
    order = int(gp.order())
    assert order == 9196830720
    pt = permutation(target)
    assert gp.contains(pt)
    print(
        "PSU quotient recognized; base length",
        len(gp.base),
        "seconds",
        time.time() - start,
        flush=True,
    )
    # Keep the strong-generator factorisation as a DAG; do not expand large SLPs.
    factors = gp.generator_product(pt, original=True)
    p_lookup = {g: i for i, g in enumerate(pg)}
    # SymPy composes its permutation factors in the opposite order to matrices.
    labels = [q.LABELS[p_lookup[g]] for g in factors]
    Wq = word(labels, gens)
    if permutation(mm(mm(Ti, induce(Wq)), T)) != pt:
        labels = labels[::-1]
        Wq = word(labels, gens)
    assert permutation(mm(mm(Ti, induce(Wq)), T)) == pt
    print("Quotient word length", len(labels), flush=True)
    residual = mm(W, inverse(Wq))
    s = induce(residual)[0, 0]
    assert np.array_equal(induce(residual), MUL[s, np.eye(6, dtype=np.uint8)])
    residual = MUL[BAR[s], residual]
    assert np.array_equal(induce(residual), np.eye(6, dtype=np.uint8))
    v20 = json.loads((HERE / "q222_bimm_v20_intertwiner.json").read_text())
    core = word(v20["kernel_word"], gens)
    basis = []
    basiswords = []
    for path in v20["basis_conjugator_words"]:
        h = word(path, gens)
        v = mm(mm(inverse(h), core), h)
        basis.append(v)
        basiswords.append(path[::-1] + v20["kernel_word"] + path)
    deltas = [mm(v ^ eye, K) for v in basis]
    mask = binary_solve(deltas, mm(residual ^ eye, K))
    kernword = []
    for j, b in enumerate(basiswords):
        if mask >> j & 1:
            kernword += b
    kn = word(kernword, gens)
    central = mm(residual, inverse(kn))
    assert all(np.array_equal(mm(central, g), mm(g, central)) for g in gens.values())
    is_d = next((i for i, z in enumerate([eye, d]) if np.array_equal(central, z)), None)
    assert is_d is not None, "Unexpected projective parabolic center"
    result = {
        "scope": "Actual selected parentA source return decoded in fixed finite Q222 dictionary; no full source generation claim.",
        "parent": "native A, raw mark 63811",
        "phase": phase,
        "image_basis": image.tolist(),
        "six_intertwiner": T.tolist(),
        "return_quotient6": target.tolist(),
        "quotient_order": order,
        "quotient_word": labels,
        "quotient_word_length": len(labels),
        "projective_scalar_removed": int(s),
        "V20_mask": mask,
        "V20_basis_indices": [i for i in range(20) if mask >> i & 1],
        "kernel_word": kernword,
        "projective_remaining_d1": is_d,
        "decoded_word": kernword + labels,
        "remaining_27_center": "d1" if is_d else "identity",
        "elapsed_seconds": time.time() - start,
        "verified": True,
    }
    (HERE / "golay_parabolic_decode.json").write_text(json.dumps(result, indent=2) + "\n")
    print(
        "PASS",
        {
            k: result[k]
            for k in [
                "phase",
                "quotient_word_length",
                "V20_mask",
                "projective_remaining_d1",
                "elapsed_seconds",
            ]
        },
        flush=True,
    )


if __name__ == "__main__":
    main()
