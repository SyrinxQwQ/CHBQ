#!/usr/bin/env python3
"""Exact compact normal forms for the twelve-root subgroup of 4.2E6(2).

A normal form is e(w,z) l, with w in F2^20, z in F2, and
l in the faithful compact 4.PSU6(2) model.  The mixed action has two
nontrivial H1 classes, so e(w,z) alone is not a normal subgroup.
"""

from pathlib import Path
from itertools import combinations
from collections import deque
from dataclasses import dataclass
import json, time, argparse
import numpy as np
import e6_finite_model as m
import binary_matrix_arithmetic as bm
from search_y333 import P, M, Z, embed_levi
from compact_levi_central_cover import Transform, construct, evaluate, polynomial_pullback

ROOT = Path(__file__).parent
TAGS = ["a", "b1", "c1", "d1", "b2", "c2", "d2", "b3", "c3", "d3", "s", "e12", "e13", "e23"]
LOCAL = [t for t in TAGS if t not in ["c3", "d3"]]
N = 20


def wi(w):
    return [-t for t in w[::-1]]


def wv(x):
    z = x[np.ix_(Z, M)].ravel()
    return np.r_[z & 1, z >> 1]


@dataclass
class RadicalAction:
    R: np.ndarray
    Q: np.ndarray
    l: np.ndarray
    beta: np.ndarray

    @staticmethod
    def identity():
        return RadicalAction(
            np.eye(N, dtype=np.uint8),
            np.zeros((N, N), dtype=np.uint8),
            np.zeros(N, dtype=np.uint8),
            np.zeros((2, N), dtype=np.uint8),
        )

    def compose(self, other):
        q, l, c = polynomial_pullback(self.Q, self.l, 0, other.R, np.zeros(N, dtype=np.uint8))
        assert c == 0
        return RadicalAction(
            (self.R @ other.R) & 1,
            q ^ other.Q,
            l ^ other.l,
            ((self.beta @ other.R) & 1) ^ other.beta,
        )

    def inverse(self):
        r = m.inverse(self.R)
        q, l, c = polynomial_pullback(self.Q, self.l, 0, r, np.zeros(N, dtype=np.uint8))
        assert c == 0
        return RadicalAction(r, q, l, (self.beta @ r) & 1)

    def apply(self, w, z):
        return ((self.R @ w) & 1, int((z + w @ self.Q @ w + self.l @ w) & 1), (self.beta @ w) & 1)

    def is_identity(self):
        return (
            np.array_equal(self.R, np.eye(N, dtype=np.uint8))
            and not np.any(self.Q)
            and not np.any(self.l)
            and not np.any(self.beta)
        )

    def data(self):
        return {
            "R": self.R.tolist(),
            "Q": self.Q.tolist(),
            "l": self.l.tolist(),
            "beta": self.beta.tolist(),
        }


@dataclass
class Levi:
    pair: tuple
    action: RadicalAction

    @staticmethod
    def identity():
        return Levi((Transform.identity(), Transform.identity()), RadicalAction.identity())

    def compose(self, other):
        return Levi(
            tuple(a.compose(b) for a, b in zip(self.pair, other.pair)),
            self.action.compose(other.action),
        )

    def inverse(self):
        return Levi(tuple(a.inverse() for a in self.pair), self.action.inverse())

    def central_shift(self, c):
        # Actual central coordinates are (f123,f213), the compact action
        # central characters are in the reversed order (f213,f123).
        pair = []
        for a, z in zip(self.pair, [c[1], c[0]]):
            pair.append(Transform(a.R, a.u, a.Q, a.l, a.c ^ int(z)))
        return Levi(tuple(pair), self.action)

    def central(self):
        if all(x.central() for x in self.pair):
            assert self.action.is_identity()
            return np.array([self.pair[1].c, self.pair[0].c], dtype=np.uint8)
        return None


@dataclass
class Element:
    w: np.ndarray
    z: int
    levi: Levi
    C: np.ndarray

    @staticmethod
    def identity(C):
        return Element(np.zeros(N, dtype=np.uint8), 0, Levi.identity(), C)

    def compose(self, other):
        v, t, c = self.levi.action.apply(other.w, other.z)
        return Element(
            self.w ^ v,
            int((self.z + t + self.w @ self.C @ v) & 1),
            self.levi.compose(other.levi).central_shift(c),
            self.C,
        )

    def central(self):
        c = self.levi.central()
        if np.any(self.w) or c is None:
            return None
        return [self.z, int(c[0]), int(c[1])]

    def is_identity(self):
        return self.central() == [0, 0, 0]


def levi_word(w, tab):
    v = Levi.identity()
    for t in w:
        v = v.compose(tab[t])
    return v


def element_word(w, tab, C):
    v = Element.identity(C)
    for t in w:
        v = v.compose(tab[t])
    return v


def load_compact_model():
    """Load the proved finite subgroup without reading/evaluating1706 matrices.

    Return (generator_dictionary,extraspecial_C).  All displayed root
    generators, including the additional normal d3, are involutions.
    """
    data = json.loads((ROOT / "compact_nine_ball_certificate.json").read_text())
    old = json.loads((ROOT.parent / "q10_prym20_certificate.json").read_text())
    pairs = [construct(old, hc)[0] for hc in [(1, 0), (1, 1)]]
    actions = []
    for key in ["Levi_A_action", "Levi_B_action"]:
        r = data[key]
        actions.append(
            RadicalAction(*[np.array(r[k], dtype=np.uint8) for k in ["R", "Q", "l", "beta"]])
        )
    L = [Levi((pairs[0][j], pairs[1][j]), actions[j]) for j in [0, 1]]
    ltab = {1: L[0], 2: L[1], -1: L[0].inverse(), -2: L[1].inverse()}
    C = np.array(data["extraspecial_cocycle_matrix"], dtype=np.uint8)
    tab = {}
    for r in data["root_normal_forms"]:
        ell = levi_word(r["pure_Levi_standard_word"], ltab).central_shift(
            r["central_shift_f123_f213"]
        )
        tab[r["label"]] = Element(np.array(r["radical_W"], dtype=np.uint8), r["radical_d3"], ell, C)
    tab["d3"] = Element(np.zeros(N, dtype=np.uint8), 1, Levi.identity(), C)
    return tab, C


def main():
    started = time.monotonic()
    cert = json.loads((ROOT / "nine_ball_subgroup_certificate.json").read_text())
    raw = np.load(ROOT / "nine_ball_subgroup_data.npz")
    xs = raw["radical_generators27"]
    bxs = raw["radical_generators1706"]
    An, Bn = raw["Levi_A1706"], raw["Levi_B1706"]
    Y = np.load(ROOT / "k4_fourteen_generators.npz")["tuples"][0]
    tab = dict(zip(TAGS, Y))
    bigdata = np.load(ROOT / "fourteen_in_4E6_1706.npz")
    big = dict(zip(TAGS, bigdata["generators"]))
    bi = bm.eye(1706)
    z1, z2 = bigdata["centres"][:2]
    centres = {(0, 0): bi, (1, 0): z1, (0, 1): z2, (1, 1): bm.mm(z1, z2)}
    centre_index = {v.tobytes(): list(k) for k, v in centres.items()}
    W = np.array([wv(x) for x in xs], dtype=np.uint8).T
    gram = np.array(cert["radical_commutator_form"], dtype=np.uint8)
    C = np.tril(gram, -1)

    def coords(y):
        ker = m.kernel2(np.column_stack([W, wv(y)]))
        ix = np.flatnonzero(ker[-1])
        assert len(ix)
        co = ker[:-1, int(ix[0])]
        v = m.I.copy()
        for i in np.flatnonzero(co):
            v = m.mm(v, xs[i])
        z = m.mm(m.inverse(v), y)
        assert np.array_equal(z, m.I) or np.array_equal(z, tab["d3"])
        return co, int(np.array_equal(z, tab["d3"]))

    def big_radical(co, z):
        v = bi.copy()
        for i in np.flatnonzero(co):
            v = bm.mm(v, bxs[i])
        if z:
            v = bm.mm(v, big["d3"])
        return v

    A6 = np.array(cert["Levi_A6"], dtype=np.uint8)
    B6 = np.array(cert["Levi_B6"], dtype=np.uint8)
    small = {1: A6, 2: B6, -1: m.inverse(A6), -2: m.inverse(B6)}
    large = {1: An, 2: Bn, -1: bm.inv(An), -2: bm.inv(Bn)}
    # A693-point conjugacy orbit gives short exact root words in A,B.
    orbit = {A6.tobytes(): (A6, [])}
    queue = deque([A6.tobytes()])
    while queue:
        key = queue.popleft()
        x, path = orbit[key]
        for i in [1, 2, -2]:
            y = m.mm(m.mm(small[i], x), small[-i])
            ky = y.tobytes()
            if ky not in orbit:
                orbit[ky] = (y, [i] + path)
                queue.append(ky)
    assert len(orbit) == 693
    print("693-root orbit complete; short standard-generator words recovered.", flush=True)
    action = []
    for H6, Hbig in [(A6, An), (B6, Bn)]:
        H = embed_levi(H6)
        Hi = m.inverse(H)
        Hbi = bm.inv(Hbig)
        R = np.zeros((N, N), dtype=np.uint8)
        phase = []
        beta = []
        for i, x in enumerate(xs):
            y = m.mm(m.mm(H, x), Hi)
            co, z = coords(y)
            R[:, i] = co
            phase.append(z)
            by = bm.mm(bm.mm(Hbig, bxs[i]), Hbi)
            base = big_radical(co, z)
            delta = bm.mm(bm.inv(base), by)
            assert delta.tobytes() in centre_index
            beta.append(centre_index[delta.tobytes()])
        defect = ((R.T @ C @ R) & 1) ^ C
        assert np.array_equal(defect, defect.T) and not np.any(np.diag(defect))
        action.append(
            RadicalAction(
                R,
                np.triu(defect, 1),
                np.array(phase, dtype=np.uint8),
                np.array(beta, dtype=np.uint8).T,
            )
        )
    old = json.loads((ROOT.parent / "q10_prym20_certificate.json").read_text())
    pairs = [construct(old, hc)[0] for hc in [(1, 0), (1, 1)]]
    L = [Levi((pairs[0][j], pairs[1][j]), action[j]) for j in [0, 1]]
    ltab = {1: L[0], 2: L[1], -1: L[0].inverse(), -2: L[1].inverse()}
    relators = cert["complete_PSU6_relators"]
    for i, w in enumerate(relators):
        v = levi_word(w, ltab)
        assert v.action.is_identity()
        assert np.array_equal(v.central(), ([0, 0] if i < 6 else ([0, 1] if i == 6 else [1, 0])))
    records = []
    etab = {}
    for t in LOCAL:
        U = tab[t][np.ix_(P, P)]
        path = orbit[U.tobytes()][1]
        w = path + [1] + wi(path)
        Hbig = bm.word(w, large)
        H = embed_levi(U)
        u = m.mm(tab[t], m.inverse(H))
        co, z = coords(u)
        pred = bm.mm(big_radical(co, z), Hbig)
        residual = bm.mm(bm.inv(pred), big[t])
        assert residual.tobytes() in centre_index
        c = centre_index[residual.tobytes()]
        el = Element(co, z, levi_word(w, ltab).central_shift(c), C)
        assert el.compose(el).is_identity()
        etab[t] = el
        records.append(
            {
                "label": t,
                "radical_W": co.tolist(),
                "radical_d3": z,
                "pure_Levi_standard_word": w,
                "central_shift_f123_f213": c,
            }
        )
    etab["d3"] = Element(np.zeros(N, dtype=np.uint8), 1, Levi.identity(), C)
    edges = {
        frozenset(x)
        for i in [1, 2, 3]
        for x in [("a", f"b{i}"), (f"b{i}", f"c{i}"), (f"c{i}", f"d{i}")]
    }
    edges.update(
        frozenset(x)
        for x in [
            ("a", "s"),
            ("c1", "e12"),
            ("c2", "e12"),
            ("c1", "e13"),
            ("c3", "e13"),
            ("c2", "e23"),
            ("c3", "e23"),
        ]
    )
    for a, b in combinations(LOCAL, 2):
        exponent = 3 if frozenset([a, b]) in edges else 2
        assert element_word([a, b] * exponent, etab, C).is_identity(), (a, b)
    for t in LOCAL:
        assert element_word([t, "d3", t, "d3"], etab, C).is_identity()
    fs = []
    for i, j, k, expect in [(1, 2, 3, [0, 1, 0]), (2, 1, 3, [0, 0, 1])]:
        w = ["a", f"b{i}", f"c{i}", f"d{i}", f"b{j}", f"c{j}", f"b{k}"] * 9
        v = element_word(w, etab, C)
        assert v.central() == expect
        fs.append(v.central())
    print("All12 involutions,66 Coxeter pairs,12 normal commutations: PASS", flush=True)
    print("Compact model f123,f213 central coordinates (d3,f123,f213):", fs, flush=True)
    # The beta classes are measured modulo a change of extraspecial section.
    equations = np.concatenate([(a.R ^ np.eye(N, dtype=np.uint8)).T for a in action])
    defects = np.concatenate([a.beta.T for a in action])
    rank = m.rank(equations)
    aug = m.rank(np.column_stack([equations, defects]))
    assert (rank, aug) == (20, 22)
    fixed_rank = m.rank(np.concatenate([a.R ^ np.eye(N, dtype=np.uint8) for a in action]))
    assert fixed_rank == 20
    print(
        "Mixed-action two-generator coboundary ranks",
        rank,
        aug,
        "=> two independent H1 classes.",
        flush=True,
    )
    result = {
        "local_labels": LOCAL,
        "standard_A_word": cert["standard_pair"]["A_word"],
        "standard_B_word": cert["standard_pair"]["B_word"],
        "normal_form": "e(w,z) l, w in F2^20, z in F2, l in4.PSU6(2)",
        "group_order": cert["cover_local_group_order"],
        "centre_order": 8,
        "extraspecial_cocycle_matrix": C.tolist(),
        "Levi_A_action": action[0].data(),
        "Levi_B_action": action[1].data(),
        "root_normal_forms": records,
        "root_orbit_size": len(orbit),
        "standard_root_word_lengths": [len(r["pure_Levi_standard_word"]) for r in records],
        "mixed_coboundary_rank": rank,
        "mixed_augmented_rank": aug,
        "W_coinvariant_dimension": N - rank,
        "W_fixed_dimension": N - fixed_rank,
        "perfect": True,
        "central_restriction_cocycle": "c_K((x,g),(y,h))=c_Levi(g,h)+beta(g)(y mod Z(E))",
        "f123_f213_values": fs,
        "seconds": time.monotonic() - started,
        "scope": "A faithful normal-form evaluator for the actual finite twelve-root subgroup. Geometric fundamental-group relations are not asserted.",
    }
    (ROOT / "compact_nine_ball_certificate.json").write_text(json.dumps(result, indent=2) + "\n")
    print(
        "Saved faithful compact full subgroup model; seconds",
        round(time.monotonic() - started, 3),
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--word", help="Space-separated root labels to evaluate from the saved compact model."
    )
    parser.add_argument("--repeat", type=int, default=1)
    args = parser.parse_args()
    if args.word is None:
        main()
    else:
        tab, C = load_compact_model()
        tokens = args.word.split()
        if any(t not in tab for t in tokens):
            parser.error("Unknown root label; allowed: " + ", ".join(tab))
        if args.repeat < 0:
            parser.error("--repeat must be nonnegative")
        out = element_word(tokens * args.repeat, tab, C)
        print(
            json.dumps(
                {
                    "word": tokens,
                    "repeat": args.repeat,
                    "identity": out.is_identity(),
                    "central_coordinates_d3_f123_f213": out.central(),
                    "radical_W": out.w.tolist(),
                    "radical_d3": out.z,
                },
                indent=2,
            )
        )
