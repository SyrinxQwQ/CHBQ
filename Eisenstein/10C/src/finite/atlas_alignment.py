#!/usr/bin/env python3
"""Find ATLAS standard generators in Y333 and solve a 27-dim intertwiner."""

from pathlib import Path
import json, time
import numpy as np
import e6_finite_model as m

ROOT = Path(__file__).parent
TAGS = ["a", "b1", "c1", "d1", "b2", "c2", "d2", "b3", "c3", "d3"]


def kernel4(a):
    a = a.copy()
    piv = []
    for j in range(a.shape[1]):
        n = len(piv)
        nz = np.flatnonzero(a[n:, j])
        if not len(nz):
            continue
        k = n + int(nz[0])
        a[[k, n]] = a[[n, k]]
        a[n] = m.MUL[m.BAR[a[n, j]], a[n]]
        a[n + 1 :] ^= m.MUL[a[n + 1 :, j, None], a[n]]
        piv.append(j)
        if len(piv) == len(a):
            break
    free = [i for i in range(a.shape[1]) if i not in piv]
    ans = np.zeros((a.shape[1], len(free)), dtype=np.uint8)
    ans[free, np.arange(len(free))] = 1
    for k, j in reversed(list(enumerate(piv))):
        ans[j] = m.mm(a[k : k + 1, j + 1 :], ans[j + 1 :])[0]
    return ans


def word(indices, gens):
    out = m.I.copy()
    for i in indices:
        out = m.mm(out, gens[i])
    return out


def read27(n):
    return np.array(
        [
            [int(x) for x in s]
            for s in (ROOT.parent / f"3TE62G1-f4r27B0.m{n}").read_text().splitlines()[1:]
        ],
        dtype=np.uint8,
    )


def main():
    Y = np.load(ROOT / "search_y333.npz")["tuples"][0]
    aa, bb = read27(1), read27(2)
    assert m.exact_order(aa) == 2 and m.exact_order(bb) == 3
    assert m.exact_order(m.mm(aa, bb)) == 19
    A_word = [3, 6]
    A = word(A_word, Y)
    B0_word = [1, 2, 4, 5, 7, 8]
    B0 = word(B0_word, Y)
    assert 78 - m.rank(m.adjoint(B0) ^ np.eye(78, dtype=np.uint8)) == 24
    rng = np.random.default_rng(20261210)
    started = time.monotonic()
    found = None
    spider = [0, 1, 2, 0, 4, 5, 0, 7, 8]
    spider10 = word(spider * 10, Y)
    scalar = m.scalar(spider10)
    assert scalar == 3
    for attempt in range(20000):
        w = rng.integers(0, 10, size=160).tolist()
        g = word(w, Y)
        gi = word(list(reversed(w)), Y)
        B = m.mm(m.mm(g, B0), gi)
        ab = m.mm(A, B)
        s = m.scalar(m.power(ab, 19))
        if s not in [1, 2, 3]:
            continue
        # AB is forced to order19 by its unique central scalar correction.
        factor = int(m.BAR[s])
        B = m.MUL[factor, B]
        assert np.array_equal(m.power(m.mm(A, B), 19), m.I)
        q = word([0, 1, 0, 1, 0, 1, 1], [A, B])
        if (
            not np.array_equal(m.power(q, 33), m.I)
            or np.array_equal(m.power(q, 11), m.I)
            or np.array_equal(m.power(q, 3), m.I)
        ):
            continue
        print(
            "Standard pair candidate",
            attempt,
            "seconds",
            round(time.monotonic() - started, 3),
            flush=True,
        )
        raw = np.vstack(
            [np.kron(m.I, A.T) ^ np.kron(aa, m.I), np.kron(m.I, B.T) ^ np.kron(bb, m.I)]
        )
        for frob in [False, True]:
            equations = (
                raw
                if not frob
                else np.vstack(
                    [
                        np.kron(m.I, A.T) ^ np.kron(m.BAR[aa], m.I),
                        np.kron(m.I, B.T) ^ np.kron(m.BAR[bb], m.I),
                    ]
                )
            )
            ker = kernel4(equations)
            print("Intertwiner dimension; atlas Frobenius", frob, ker.shape[1], flush=True)
            if ker.shape[1] != 1:
                continue
            X = ker[:, 0].reshape(27, 27)
            assert m.rank(X) == 27
            leftA = m.BAR[aa] if frob else aa
            leftB = m.BAR[bb] if frob else bb
            assert np.array_equal(m.mm(X, A), m.mm(leftA, X))
            assert np.array_equal(m.mm(X, B), m.mm(leftB, X))
            if frob:
                # BAR(X Y X^-1) now uses the literal downloaded ATLAS basis.
                image = np.array([m.BAR[m.mm(m.mm(X, y), m.inverse(X))] for y in Y])
            else:
                image = np.array([m.mm(m.mm(X, y), m.inverse(X)) for y in Y])
            centre_exponent = next(k for k in range(3) if m.scalar(m.power(spider10, k)) == factor)
            bw = w + B0_word + list(reversed(w)) + spider * (10 * centre_exponent)
            assert np.array_equal(word(bw, Y), B)
            assert np.array_equal(word(A_word, image), aa)
            assert np.array_equal(word(bw, image), bb)
            found = {
                "attempt": attempt,
                "A_word": [TAGS[i] for i in A_word],
                "A_word_indices": A_word,
                "B_word": [TAGS[i] for i in bw],
                "B_word_indices": bw,
                "B_conjugator_word": [TAGS[i] for i in w],
                "B_scalar_correction": factor,
                "atlas_Frobenius": frob,
                "intertwiner": X.tolist(),
                "seconds": time.monotonic() - started,
            }
            break
        if found is not None:
            break
    assert found is not None
    np.savez_compressed(ROOT / "y333_in_atlas27.npz", generators=image, A=aa, B=bb)
    (ROOT / "atlas_alignment.json").write_text(json.dumps(found, indent=2) + "\n")
    print("Saved exact Y333 matrices in literal ATLAS 27-dimensional basis.", flush=True)
    print("A word length", len(A_word), "B word length", len(found["B_word"]), flush=True)
    print("Total seconds", round(time.monotonic() - started, 3), flush=True)


if __name__ == "__main__":
    main()
