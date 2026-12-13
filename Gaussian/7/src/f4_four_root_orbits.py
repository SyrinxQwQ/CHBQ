"""Reduce the four-root tuples modulo conjugacy, and test the involution Z."""

import argparse
from collections import deque
import json
from pathlib import Path
import numpy as np

from f4_module import EYE, PIVOTS, long, ns, power, multiply
from f4_root_tuples import symplectic_levi, neg, commute, span_coordinates, modular_inverse


def key(m):
    return m.astype(np.uint8).tobytes()


def class_matrices(seeds, group_gens, group_invs):
    queue = []
    known = {}
    for a in seeds:
        if key(a) not in known:
            known[key(a)] = len(queue)
            queue.append(a)
    for a in queue:
        for g, h in zip(group_gens, group_invs):
            b = g @ a @ h % 3
            bkey = key(b)
            if bkey not in known:
                known[bkey] = len(queue)
                queue.append(b)
    return queue, known


def choose_B_representatives(w, group_on_w, group_on_b, b_indices):
    stages = [w]
    B = [np.arange(len(group_on_b[0]), dtype=np.uint16)]
    ids = {key(w): 0}
    partners = np.arange(len(group_on_b[0]))
    alive = set(b_indices)
    edges = 0
    for i, v in enumerate(stages):
        p = B[i]
        for g, b in zip(group_on_w, group_on_b):
            k = g @ v % 3
            m = b[p]
            ik = key(k)
            prior = ids.get(ik)
            if prior is None:
                ids[ik] = len(stages)
                stages.append(k)
                B.append(m)
            else:
                q = B[prior]
                rev = np.empty_like(q)
                rev[q] = np.arange(len(q), dtype=np.uint16)
                moved = rev[m]
                bad = np.flatnonzero(partners != partners[moved])
                if len(bad):
                    edges += 1
                    for j in bad:
                        a, b0 = partners[j], partners[moved[j]]
                        if a != b0:
                            partners[partners == max(a, b0)] = min(a, b0)
                    if len(set(partners[b_indices])) == 1:
                        return [min(b_indices)], len(stages), edges
    reps = {}
    for b in sorted(alive):
        reps.setdefault(partners[b], b)
    return list(reps.values()), len(stages), edges


def lower_transport(a, d, theta):
    """Unique element in U_-theta taking d to a, from one 6-column block."""
    grading = np.array(
        [
            0
            if p < 6
            else ns["pairing"](next(r for r, j in ns["ROOT_INDEX"].items() if j == p), theta)
            for p in PIVOTS
        ]
    )
    p = np.flatnonzero(grading == 1)
    mid = np.flatnonzero(grading == 0)
    m = np.flatnonzero(grading == -1)
    assert (len(p), len(mid), len(m)) == (6, 14, 6)
    top = (d - EYE)[np.ix_(p, m)] % 3
    image = (a - EYE)[:, m] @ modular_inverse(top) % 3
    negative1 = [(r, long, False) for r in sorted(ns["fixed"]) if ns["pairing"](r, theta) == -1]
    # short roots use twice their F4 vector in the Chevalley-fold notation
    from f4_module import short

    negative1.extend(
        (r, short, True) for r in sorted(ns["paired"]) if ns["pairing"](r, theta) == -2
    )
    basis = [2 * (f(r, 1) - f(r, 2)) % 3 for r, f, b in negative1]
    mid_coords = span_coordinates([x[np.ix_(mid, p)] for x in basis])
    coeff = mid_coords(image[mid] % 3)
    L = np.einsum("i,ijk->jk", coeff, np.stack(basis)) % 3
    quadratic = L @ L % 3
    base = (EYE + L + 2 * quadratic) % 3
    cent = (long(neg(theta)) - EYE) % 3
    answer = [v for j in range(3) if np.array_equal((v := (base + j * cent) % 3)[:, p], image)]
    (ret,) = answer
    ri = power(ret, 2)
    assert np.array_equal(ret @ d @ ri % 3, a)
    return ret, ri


def evaluate(words, subst):
    powers = {i: m for i, m in subst.items()}
    powers.update(
        {-i: power(m, (2 if i == 6 else 3)) if i == 6 else power(m, 2) for i, m in subst.items()}
    )
    # Z is involutory, so its inverse equals itself.
    powers[-6] = powers[6]
    for w in words:
        value = EYE
        for i in w:
            value = value @ powers[i] % 3
        if not np.array_equal(value, EYE):
            return False
    return True


def main():
    p = argparse.ArgumentParser()
    p.add_argument("presentation", type=Path)
    p.add_argument("output", type=Path)
    opt = p.parse_args()
    data = json.loads(opt.presentation.read_text())
    assert data["generators"] == [3, 4, 5, 6, 7, 8]
    relations = [w for w in data["relators"] if max(map(abs, w)) < 8]
    theta, lam, levi, basis, cent = symplectic_levi()
    invs = [power(g, 2) for g in levi]
    C = next(
        long(neg(theta), i)
        for i in (1, 2)
        if np.array_equal(
            (D := long(theta)) @ long(neg(theta), i) @ D % 3,
            long(neg(theta), i) @ D @ long(neg(theta), i) % 3,
        )
    )
    coords = span_coordinates(basis)
    action_w = [
        np.stack([coords(g @ x @ h % 3) for x in basis], axis=1) for g, h in zip(levi, invs)
    ]
    Bs, B_ids = class_matrices([long(lam[1]), long(lam[1], 2)], levi, invs)
    perm_b = [
        np.array([B_ids[key(g @ b @ h % 3)] for b in Bs], dtype=np.uint16)
        for g, h in zip(levi, invs)
    ]
    toral = []
    for t in lam[1:]:
        for a in (1, 2):
            w = multiply(long(t, 1), long(neg(t), a), long(t, 1))
            z = power(w, 2)
            if not np.array_equal(z, EYE) and np.array_equal(power(z, 2), EYE):
                toral.append(z)
                break
        else:
            raise ArithmeticError("construct toral involution")
    Zs, _ = class_matrices([EYE, toral[0], multiply(*toral[:2]), multiply(*toral)], levi, invs)
    print("All Levi involutions including identity", len(Zs), flush=True)
    assert len(Zs) == 14744
    output = []
    for index in (12, 15):
        w = np.array([index // 3**j % 3 for j in range(14)])
        n = (np.einsum("i,ijk->jk", w, np.stack(basis)) + 2 * cent) % 3
        A = multiply((EYE + n + 2 * n @ n) % 3, C, (EYE - n + 2 * n @ n) % 3)
        b_indices = np.array(
            [i for i, b in enumerate(Bs) if np.array_equal(A @ b @ A % 3, b @ A @ b % 3)]
        )
        assert len(b_indices) == 243
        reps, covered, cycles = choose_B_representatives(w, action_w, perm_b, b_indices)
        print(
            "B classes for index",
            index,
            reps,
            "states",
            covered,
            "needed cycles",
            cycles,
            flush=True,
        )
        carrier, ci = lower_transport(A, D, theta)
        assert commute(carrier, C)
        Z_candidates = [carrier @ z @ ci % 3 for z in Zs]
        D_inv = power(D, 2)
        for b_id in reps:
            B = Bs[b_id]
            kept = []
            for Z in Z_candidates:
                if not commute(D, Z @ D @ Z % 3):
                    continue
                if not commute(B, Z @ B @ Z % 3):
                    continue
                if evaluate(relations, {3: A, 4: B, 5: C, 6: Z, 7: D}):
                    kept.append(Z)
                    output.append((A, B, C, Z, D))
            print("Z solutions", index, b_id, len(kept), flush=True)
    np.savez_compressed(opt.output, tuples=np.array(output, dtype=np.uint8))


if __name__ == "__main__":
    main()
