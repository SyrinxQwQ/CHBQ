"""Constructively factor the survivor in the long-root centralizer of B."""

import argparse
from collections import deque
import json
from pathlib import Path

import numpy as np

from f4_four_root_orbits import class_matrices, key
from f4_hsquare_intertwiner import kernel, use_native_kernel, word_value
from f4_module import EYE, PIVOTS, long, ns, power, short
from f4_root_tuples import commute, modular_inverse, neg, span_coordinates, symplectic_levi
from verify_chart_candidate import reduced_matrices


def root_conjugator(seed, goal, gens):
    lookup = {key(seed)}
    queue = [(seed, EYE)]
    invs = [modular_inverse(g) for g in gens]
    for a, m in queue:
        if goal(a):
            return a, m
        for g, gi in zip(gens, invs):
            b = g @ a @ gi % 3
            k = key(b)
            if k not in lookup:
                lookup.add(k)
                queue.append((b, g @ m % 3))
    raise ArithmeticError("root not conjugate in given generators")


def Weyl_roots():
    weyl = []
    for roots, factory in ((ns["fixed"], long), (ns["paired"], short)):
        for r in sorted(roots):
            x = factory(r)
            for t in (1, 2):
                y = factory(neg(r), t)
                w = x @ y @ x % 3
                if np.array_equal(w @ x @ modular_inverse(w) % 3, y):
                    weyl.append(w)
                    break
    return weyl


def symplectic_frame(form):
    basis = np.eye(6, dtype=np.int64)
    result = []
    for _ in range(3):
        a = basis[:, 0]
        b = next(v for v in basis.T if a @ form @ v % 3)
        b = b * (a @ form @ b % 3) % 3
        result.extend((a, b))
        constraints = np.stack((a @ form @ basis, b @ form @ basis)) % 3
        basis = basis @ kernel(constraints) % 3
    return result


def natural_form(matrices):
    six = np.eye(6, dtype=np.int64)
    eq = [(np.kron(m.T, m.T) - np.eye(36, dtype=np.int64)) % 3 for m in matrices]
    (q,) = kernel(np.vstack(eq)).T.reshape(-1, 6, 6)
    assert np.all((q + q.T) % 3 == 0)
    return q


def express_levisix(matrix, rootpairs, q):
    carrier = EYE
    frame = symplectic_frame(q)
    for i, f in enumerate(frame):
        source = matrix @ f % 3
        if np.array_equal(source, f):
            continue
        allowable = [
            (u, m) for u, m in rootpairs if all(np.array_equal(u @ v % 3, v) for v in frame[:i])
        ]
        queue = [(source, np.eye(6, dtype=np.int64), EYE)]
        seen = {key(source)}
        for v, m, c in queue:
            if np.array_equal(v, f):
                matrix = m @ matrix % 3
                carrier = c @ carrier % 3
                break
            for u, uu in allowable:
                z = u @ v % 3
                name = key(z)
                if name not in seen:
                    seen.add(name)
                    queue.append((z, u @ m % 3, uu @ c % 3))
        else:
            raise ArithmeticError("symplectic column reduction")
    assert np.array_equal(matrix, np.eye(6, dtype=np.int64))
    return modular_inverse(carrier)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("data", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--native-kernel", type=Path)
    args = p.parse_args()
    if args.native_kernel:
        use_native_kernel(args.native_kernel)
    d = args.data
    square = np.load(d / "moving_Z16_orbits.npz")
    sol = np.load(d / "move_Z16_H.npz")
    (rec,) = sol["indices"]
    H = sol["H"][0].astype(np.int64)
    A, B, C, Z, D = np.load(d / "Z_orbits.npz")["tuples"][square["indices"][rec]].astype(np.int64)
    theta, lam, levi, basis, cent = symplectic_levi()
    lb = long(lam[1])
    lb2 = power(lb, 2)
    ref, g = root_conjugator(B, lambda m: np.array_equal(m, lb) or np.array_equal(m, lb2), levi)
    root = long(theta)
    _, w = root_conjugator(ref, lambda m: np.array_equal(m, root), Weyl_roots())
    conjugator = w @ g % 3
    Hn = conjugator @ H @ modular_inverse(conjugator) % 3
    assert commute(Hn, root) and np.array_equal(
        conjugator @ B @ modular_inverse(conjugator) % 3, root
    )
    grading = {i: ns["pairing"](r, theta) for r, i in ns["ROOT_INDEX"].items()}
    top = np.array([i for i, x in enumerate(PIVOTS) if grading.get(x) == 1])
    assert len(top) == 6
    rest = [i for i in range(26) if i not in top]
    assert not np.any(Hn[np.ix_(rest, top)])
    q = natural_form([m[np.ix_(top, top)] for m in levi])
    g = Hn[np.ix_(top, top)]
    assert np.array_equal(g.T @ q @ g % 3, q)
    roots, _ = class_matrices([lb, lb2], levi, [power(m, 2) for m in levi])
    L = express_levisix(g, [(m[np.ix_(top, top)], m) for m in roots], q)
    n = Hn @ modular_inverse(L) % 3 - EYE
    log = (n + n @ n) % 3
    coords = span_coordinates(basis + [cent])(log)
    assert np.array_equal((EYE + log + 2 * log @ log) @ L % 3, Hn)
    print("F4 membership certified by U_D:Sp6 factorization", coords.tolist(), flush=True)

    table = reduced_matrices(A, B, C, Z, D, H)
    rng = np.random.default_rng(20261208)
    order = 3**24 * (3**2 - 1) * (3**6 - 1) * (3**8 - 1) * (3**12 - 1)
    witnesses = {}
    alphabet = list(table)
    for _ in range(2000):
        w = [alphabet[i] for i in rng.integers(len(alphabet), size=28)]
        g = word_value(w, table)
        for prime in (41, 73):
            if prime not in witnesses and np.any(power(g, order // prime) - EYE):
                sample = power(g, order // prime)
                assert np.array_equal(power(sample, prime), EYE)
                witnesses[prime] = w
                print("Found prime-order witness", prime, w, flush=True)
        if len(witnesses) == 2:
            break
    args.output.write_text(
        json.dumps(
            {
                "square_index": int(rec),
                "Heisenberg": coords.tolist(),
                "Levi": L.tolist(),
                "conjugator": conjugator.tolist(),
                "prime_order_witnesses": witnesses,
                "matrices": {int(i): v.tolist() for i, v in table.items() if i > 0},
            }
        )
    )


if __name__ == "__main__":
    main()
