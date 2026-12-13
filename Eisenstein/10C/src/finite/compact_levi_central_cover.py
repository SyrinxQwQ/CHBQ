#!/usr/bin/env python3
"""An exact small evaluator for the actual 4.PSU6(2) Levi Schur cover.

Two quadratic affine actions on F2^20 x F2 give the two independent
central characters.  Each action also has an explicit 212-dimensional
linearization, so their direct sum is a faithful 424-dimensional binary
representation.  No floating point arithmetic or geometric descent is used.
"""

from pathlib import Path
from itertools import combinations
from dataclasses import dataclass
import json, time
import numpy as np
import e6_finite_model as m
import binary_matrix_arithmetic as bm

ROOT = Path(__file__).parent
N = 20
PAIRS = list(combinations(range(N), 2))
DIM = 2 + N + len(PAIRS)


def polynomial_pullback(Q, l, c, R, u):
    """Return f(Rx+u), with Boolean squares x_i^2=x_i."""
    A = (R.T @ Q @ R) & 1
    q = np.triu(A ^ A.T, 1)
    v = np.diag(A) ^ ((R.T @ ((((Q ^ Q.T) @ u) & 1) ^ l)) & 1)
    z = int((u @ Q @ u + l @ u + c) & 1)
    return q, v, z


@dataclass
class Transform:
    R: np.ndarray
    u: np.ndarray
    Q: np.ndarray
    l: np.ndarray
    c: int

    @staticmethod
    def identity():
        return Transform(
            np.eye(N, dtype=np.uint8),
            np.zeros(N, dtype=np.uint8),
            np.zeros((N, N), dtype=np.uint8),
            np.zeros(N, dtype=np.uint8),
            0,
        )

    def compose(self, other):
        """self after other; convention agrees with matrix multiplication."""
        q, l, c = polynomial_pullback(self.Q, self.l, self.c, other.R, other.u)
        return Transform(
            (self.R @ other.R) & 1,
            ((self.R @ other.u) & 1) ^ self.u,
            q ^ other.Q,
            l ^ other.l,
            c ^ other.c,
        )

    def inverse(self):
        r = m.inverse(self.R)
        u = (r @ self.u) & 1
        q, l, c = polynomial_pullback(self.Q, self.l, self.c, r, u)
        return Transform(r, u, q, l, c)

    def apply(self, x, z):
        return ((self.R @ x) & 1) ^ self.u, int((z + x @ self.Q @ x + self.l @ x + self.c) & 1)

    def central(self):
        return (
            np.array_equal(self.R, np.eye(N, dtype=np.uint8))
            and not np.any(self.u)
            and not np.any(self.Q)
            and not np.any(self.l)
        )

    def linearize(self):
        out = np.zeros((DIM, DIM), dtype=np.uint8)
        out[0, 0] = 1
        out[1 : N + 1, 0] = self.u
        out[1 : N + 1, 1 : N + 1] = self.R
        for k, (i, j) in enumerate(PAIRS, N + 1):
            out[k, 0] = self.u[i] & self.u[j]
            out[k, 1 : N + 1] = (
                (self.u[i] * self.R[j]) ^ (self.u[j] * self.R[i]) ^ (self.R[i] * self.R[j])
            )
            for h, (a, b) in enumerate(PAIRS, N + 1):
                out[k, h] = (self.R[i, a] & self.R[j, b]) ^ (self.R[i, b] & self.R[j, a])
        out[-1, -1] = 1
        out[-1, 0] = self.c
        out[-1, 1 : N + 1] = self.l
        out[-1, N + 1 : -1] = [self.Q[i, j] for i, j in PAIRS]
        return out

    def data(self):
        return {
            "R": self.R.tolist(),
            "u": self.u.tolist(),
            "Q": self.Q.tolist(),
            "l": self.l.tolist(),
            "c": int(self.c),
        }


def evaluate(word, table):
    out = Transform.identity()
    for token in word:
        out = out.compose(table[token])
    return out


def feature(x, z):
    return np.array([1, *x, *[x[i] & x[j] for i, j in PAIRS], z], dtype=np.uint8)


def construct(data, hclass):
    rec = next(
        r for r in data["affine_complement_central_obstructions"] if r["H1_class"] == list(hclass)
    )
    split = data["extraspecial_action"]
    C = np.array(data["cocycle_matrix_C"], dtype=np.uint8)
    out = []
    for idx, t in enumerate(["a", "b"]):
        R = np.array(data[f"PSU6_standard_{t.upper()}20"], dtype=np.uint8)
        u = np.array(rec[f"translation_{t}"], dtype=np.uint8)
        Q = np.array(split[f"quadratic_correction_{t}"], dtype=np.uint8)
        l = np.array(split[f"linear_correction_{t}"], dtype=np.uint8) ^ ((R.T @ C.T @ u) & 1)
        c = rec["normalizing_central_shifts"][idx]
        # This verifies the actual automorphism of the extraspecial group.
        assert np.array_equal(((R.T @ C @ R) & 1) ^ C, Q ^ Q.T)
        out.append(Transform(R, u, Q, l, c))
    return out, rec


def main():
    started = time.monotonic()
    data = json.loads((ROOT.parent / "q10_prym20_certificate.json").read_text())
    relators = data["PSU6_complete_relator_words"]
    classes = [(0, 0), (1, 0), (0, 1), (1, 1)]
    pairs = {}
    outputs = []
    rng = np.random.default_rng(20261219)
    for hc in classes:
        (A, B), rec = construct(data, hc)
        tab = {1: A, 2: B, -1: A.inverse(), -2: B.inverse()}
        for t in [1, 2]:
            ident = tab[t].compose(tab[-t])
            assert ident.central() and ident.c == 0
        vals = []
        for w in relators:
            v = evaluate(w, tab)
            assert v.central()
            vals.append(int(v.c))
        assert vals == rec["normalized_relator_central_values"]
        pairs[hc] = (A, B)
        outputs.append({"H1_class": list(hc), "central_relator_values": vals})
        print("H1 class", hc, "normalized central relators", vals, flush=True)
    # These two classes are independently detected by the last two relators.
    chosen = [(1, 0), (1, 1)]
    small = []
    for hc in chosen:
        A, B = pairs[hc]
        la, lb = A.linearize(), B.linearize()
        for T, L in [(A, la), (B, lb), (A.compose(B), ((la @ lb) & 1))]:
            assert np.array_equal(T.linearize(), L)
            for _ in range(30):
                x = rng.integers(0, 2, N, dtype=np.uint8)
                z = int(rng.integers(0, 2))
                y, t = T.apply(x, z)
                assert np.array_equal((L @ feature(x, z)) & 1, feature(y, t))
        small.append((la, lb))
    AA = np.zeros((2 * DIM, 2 * DIM), dtype=np.uint8)
    BB = AA.copy()
    for i, (la, lb) in enumerate(small):
        AA[i * DIM : (i + 1) * DIM, i * DIM : (i + 1) * DIM] = la
        BB[i * DIM : (i + 1) * DIM, i * DIM : (i + 1) * DIM] = lb
    A = bm.pack(AA)
    B = bm.pack(BB)
    I = bm.eye(2 * DIM)
    mats = {1: A, 2: B, -1: bm.inv(A), -2: bm.inv(B)}
    central = []
    ranks = []
    for i, w in enumerate(relators):
        v = bm.word(w, mats)
        rank = bm.rank(v ^ I)
        ranks.append(rank)
        if i < 6:
            assert np.array_equal(v, I)
        else:
            assert np.array_equal(bm.power(v, 2), I) and rank == 1
            assert np.array_equal(bm.mm(v, A), bm.mm(A, v))
            assert np.array_equal(bm.mm(v, B), bm.mm(B, v))
            central.append(v)
    assert bm.rank(bm.mm(central[0], central[1]) ^ I) == 2
    print("Faithful 4.PSU6(2) matrices: dimension", 2 * DIM, "relator ranks", ranks, flush=True)
    # Identity of normalized presentations matches the current 1706 Levi.
    parent = ROOT / "nine_ball_subgroup_certificate.json"
    if parent.exists():
        large = json.loads(parent.read_text())
        assert large["Levi_normalized_central_relators"] == [[0, 0]] * 6 + [[0, 1], [1, 0]]
    result = {
        "dimension_per_quadratic_action": 21,
        "linear_dimension_per_action": DIM,
        "faithful_binary_dimension": 2 * DIM,
        "chosen_H1_classes": [list(x) for x in chosen],
        "PSU6_order": 9196830720,
        "group_order": 4 * 9196830720,
        "complete_PSU6_relators": relators,
        "all_class_relator_values": outputs,
        "linear_relator_ranks_minus_I": ranks,
        "central_matching": {
            "first_action_central_translation": "f213",
            "second_action_central_translation": "f123",
        },
        "generators": [
            {"H1_class": list(hc), "A": pairs[hc][0].data(), "B": pairs[hc][1].data()}
            for hc in chosen
        ],
        "proof": "The first six ATLAS relators present 4.PSU6(2). They hold exactly; the last two have independent central images. Hence this representation is faithful, and agrees with the normalized 1706 Levi under A->A, B->B.",
        "scope": "Finite algebra only. A mapping-class or geometric tube representation still requires all its actual relations.",
        "seconds": time.monotonic() - started,
        "sources": ["https://brauer.maths.qmul.ac.uk/Atlas/clas/U62/"],
    }
    (ROOT / "compact_levi_cover_certificate.json").write_text(json.dumps(result, indent=2) + "\n")
    np.savez_compressed(
        ROOT / "compact_levi_cover_matrices.npz",
        A=A,
        B=B,
        centres=np.array(central),
        dimension=np.array([2 * DIM]),
    )
    print(
        "Saved exact compact evaluator and matrices; seconds",
        round(time.monotonic() - started, 3),
        flush=True,
    )


if __name__ == "__main__":
    main()
