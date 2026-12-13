#!/usr/bin/env python3
"""Determine the nine-ball root subgroup, its extraspecial kernel, and Schur restriction.

The six-dimensional quotient alone is not used as a group identification.
We construct the full20-dimensional radical, all its commutators, and a
complete eight-relator PSU6 presentation inside the actual pure Levi.
"""

from pathlib import Path
from itertools import combinations
import json, time
import numpy as np
import e6_finite_model as m
import binary_matrix_arithmetic as bm
from search_y333 import P, M, Z, embed_levi

ROOT = Path(__file__).parent
TAGS = ["a", "b1", "c1", "d1", "b2", "c2", "d2", "b3", "c3", "d3", "s", "e12", "e13", "e23"]
LEVI = ["a", "b1", "c1", "d1", "b2", "c2", "d2", "e12"]
LOCAL = [t for t in TAGS if t not in ["c3", "d3"]]


def word(w, tab):
    n = len(next(iter(tab.values())))
    v = np.eye(n, dtype=np.uint8)
    for t in w:
        v = m.mm(v, tab[t])
    return v


def wvector(x):
    q = x[np.ix_(Z, M)].ravel()
    return np.concatenate([q & 1, q >> 1])


def asint(v):
    return int.from_bytes(np.packbits(v, bitorder="little").tobytes(), "little")


class Span:
    def __init__(self):
        self.rows = {}

    def reduce(self, v):
        while v:
            p = v.bit_length() - 1
            if p not in self.rows:
                return v
            v ^= self.rows[p]
        return 0

    def add(self, v):
        v = self.reduce(v)
        if not v:
            return False
        self.rows[v.bit_length() - 1] = v
        return True


def scalar_word(tokens, A, B):
    tab = {1: A, 2: B, -1: m.inverse(A), -2: m.inverse(B)}
    return word(tokens, tab)


def standard_pair(tab, relators):
    A = tab["d1"]
    base = ["d1", "c1", "b1", "a", "b2", "c2"]
    B0 = word(base, tab)
    assert np.array_equal(m.power(B0, 7), np.eye(6, dtype=np.uint8))
    rng = np.random.default_rng(20261218)
    for attempt in range(30000):
        conjugator = [LEVI[int(i)] for i in rng.integers(0, 8, size=32)]
        h = word(conjugator, tab)
        B = m.mm(m.mm(h, B0), m.inverse(h))
        if m.scalar(m.power(m.mm(A, B), 11)) is None:
            continue
        C = m.mm(m.mm(A, B), B)
        if (
            m.scalar(m.power(C, 18)) is None
            or m.scalar(m.power(C, 9)) is not None
            or m.scalar(m.power(C, 6)) is not None
        ):
            continue
        if not all(m.scalar(scalar_word(r, A, B)) is not None for r in relators):
            continue
        return (
            A,
            B,
            {
                "A_word": ["d1"],
                "B_word": conjugator + base + conjugator[::-1],
                "attempt": attempt,
                "conjugator": conjugator,
            },
        )
    raise RuntimeError("No standard pair found")


def main():
    start = time.monotonic()
    Y = np.load(ROOT / "k4_fourteen_generators.npz")["tuples"][0]
    tab = dict(zip(TAGS, Y))
    D = tab["d3"]
    six = {t: g[np.ix_(P, P)] for t, g in tab.items() if t in LOCAL}
    for t in LEVI:
        assert np.array_equal(tab[t], embed_levi(six[t]))
        assert np.array_equal(m.mm(tab[t], tab["c3"]), m.mm(tab["c3"], tab[t]))
    relators = json.loads((ROOT.parent / "q10_prym20_certificate.json").read_text())[
        "PSU6_complete_relator_words"
    ]
    A6, B6, pair = standard_pair(six, relators)
    print(
        "Pure Levi PSU6 standard pair found at attempt",
        pair["attempt"],
        "B word length",
        len(pair["B_word"]),
        flush=True,
    )
    # The complete presentation and nontrivial A identify the projective
    # group as PSU6. A scalar omega witness proves the full natural SU6.
    scalar_witness = ["a", "b1", "c1", "e12", "c2", "b2"]
    sw = m.power(word(scalar_witness, six), 5)
    assert m.scalar(sw) in [2, 3]
    seed_word = ["d1", "e13"]
    seed = word(seed_word, tab)
    assert not np.any(seed[np.ix_(P, P)] ^ np.eye(6, dtype=np.uint8))
    assert np.array_equal(m.power(seed, 2), m.I) and np.any(wvector(seed))
    xs = []
    paths = []
    span = Span()

    def add(x, path):
        if span.add(asint(wvector(x))):
            xs.append(x)
            paths.append(path)
            return True
        return False

    add(seed, [])
    cursor = 0
    while cursor < len(xs):
        for t in LEVI:
            add(m.mm(m.mm(tab[t], xs[cursor]), tab[t]), [t] + paths[cursor])
        cursor += 1
    assert len(xs) == 20
    W = np.array([wvector(x) for x in xs], dtype=np.uint8).T
    assert len(m.pivots2(W)) == 20

    def radical_coordinates(u):
        aug = m.kernel2(np.column_stack([W, wvector(u)]))
        ix = np.flatnonzero(aug[-1])
        assert len(ix)
        co = aug[:-1, int(ix[0])]
        v = m.I.copy()
        for i in np.flatnonzero(co):
            v = m.mm(v, xs[i])
        z = m.mm(m.inverse(v), u)
        assert np.array_equal(z, m.I) or np.array_equal(z, D)
        return co, int(np.array_equal(z, D))

    gram = np.zeros((20, 20), dtype=np.uint8)
    first = None
    for i, j in combinations(range(20), 2):
        comm = m.mm(m.mm(m.mm(xs[i], xs[j]), xs[i]), xs[j])
        assert np.array_equal(comm, m.I) or np.array_equal(comm, D)
        gram[i, j] = gram[j, i] = int(np.array_equal(comm, D))
        if gram[i, j] and first is None:
            first = (i, j)
    assert m.rank(gram) == 20
    print(
        "Radical: twenty independent F2 directions; commutator form rank20; derived centre=d3.",
        flush=True,
    )
    # Exact membership of every local root's unipotent part in the generated E.
    memberships = []
    for t in LOCAL:
        u = m.mm(tab[t], m.inverse(embed_levi(six[t])))
        co, z = radical_coordinates(u)
        memberships.append({"tag": t, "W_coordinates": co.tolist(), "d3_exponent": z})
    # Each xi is an involution. Its square form has q(ei)=0, with polar Gram.
    # Count Arf using symplectic elimination of the exact Gram and q values.
    from analyze_cover_glue import arf_invariant

    arf = arf_invariant(gram, np.zeros(20, dtype=np.uint8))
    assert arf == 0
    print("All12 roots rebuilt as E times pure Levi; E=2_+^(1+20).", flush=True)
    cover = np.load(ROOT / "fourteen_in_4E6_1706.npz")
    big = dict(zip(TAGS, cover["generators"]))
    central = [bm.eye(1706), *cover["centres"]]
    # Coordinate z=f123^x f213^y.
    zref = {
        (0, 0): central[0],
        (1, 0): central[1],
        (0, 1): central[2],
        (1, 1): bm.mm(central[1], central[2]),
    }
    zi = {g.tobytes(): list(co) for co, g in zref.items()}
    Ab = bm.word(pair["A_word"], big)
    Bb = bm.word(pair["B_word"], big)

    def evaluate_relations(AA, BB):
        gens = {1: AA, 2: BB, -1: bm.inv(AA), -2: bm.inv(BB)}
        values = []
        for r in relators:
            value = bm.word(r, gens)
            assert value.tobytes() in zi, "Levi relator not in global centre"
            values.append(zi[value.tobytes()])
        return np.array(values, dtype=np.uint8)

    raw = evaluate_relations(Ab, Bb)
    beta = raw[1]
    alpha = raw[2] ^ beta
    An = bm.mm(zref[tuple(alpha)], Ab)
    Bn = bm.mm(zref[tuple(beta)], Bb)
    normalized = evaluate_relations(An, Bn)
    assert not np.any(normalized[1:3])
    schur_rank = m.rank(normalized)
    assert schur_rank == 2 and not np.any(normalized[:6])
    print("Pure Levi raw central relators:", raw.tolist(), flush=True)
    print("After uniquely normalizing B^7=(AB)^11=1:", normalized.tolist(), flush=True)
    print("Restriction Schur image dimension:", schur_rank, flush=True)

    # Explicit elements of R intersect [F,F], not just lift-sensitive relators.
    def wi(w):
        return [-t for t in w[::-1]]

    hopf_words = [
        relators[6] + wi(relators[2]) * 3 + relators[0] * 11,
        relators[7] + wi(relators[0]) * 14 + wi(relators[1]) * 3,
    ]
    hopf_values = []
    for w in hopf_words:
        sums = [sum((1 if t > 0 else -1) for t in w if abs(t) == j) for j in [1, 2]]
        assert sums == [0, 0]
        v = bm.word(w, {1: Ab, 2: Bb, -1: bm.inv(Ab), -2: bm.inv(Bb)})
        assert v.tobytes() in zi
        hopf_values.append(zi[v.tobytes()])
    assert m.rank(np.array(hopf_values, dtype=np.uint8)) == 2
    print("Zero-exponent Hopf cycles have central values:", hopf_values, flush=True)
    # Lift the twenty concrete E directions and compute their entire commutator map.
    bx = []
    for path in paths:
        h = bm.word(path, big)
        hi = bm.word(path[::-1], big)
        x = bm.mm(bm.mm(h, bm.word(seed_word, big)), hi)
        assert np.array_equal(bm.power(x, 2), central[0])
        bx.append(x)
    extended = {tuple([0] + list(co)): g for co, g in zref.items()}
    extended.update({tuple([1] + list(co)): bm.mm(big["d3"], g) for co, g in zref.items()})
    ei = {g.tobytes(): list(co) for co, g in extended.items()}
    comm_values = []
    for i, j in combinations(range(20), 2):
        comm = bm.mm(bm.mm(bm.mm(bx[i], bx[j]), bx[i]), bx[j])
        assert comm.tobytes() in ei
        comm_values.append({"pair": [i, j], "central_coordinates": ei[comm.tobytes()]})
    comm_span = np.array([r["central_coordinates"] for r in comm_values], dtype=np.uint8)
    comm_rank = m.rank(comm_span)
    nonzero = sorted({tuple(v) for v in comm_span if np.any(v)})
    print("Lifted radical commutator image rank", comm_rank, "nonzero vectors", nonzero, flush=True)
    assert comm_rank == 1 and nonzero == [(1, 0, 0)]
    # Check the mixed action instead of presuming a semidirect product.
    # A correction of each xi by f123^li f213^mi is linear on W.
    # Find whether one corrected extraspecial subgroup is Levi invariant.
    equations = []
    defects = []
    action_records = []
    for t in LEVI:
        Rt = np.zeros((20, 20), dtype=np.uint8)
        phase = []
        err = []
        for i, x in enumerate(xs):
            y = m.mm(m.mm(tab[t], x), tab[t])
            co, z = radical_coordinates(y)
            Rt[:, i] = co
            phase.append(z)
            by = bm.mm(bm.mm(big[t], bx[i]), big[t])
            bv = central[0].copy()
            for j in np.flatnonzero(co):
                bv = bm.mm(bv, bx[j])
            if z:
                bv = bm.mm(bv, big["d3"])
            defect = bm.mm(bm.inv(bv), by)
            assert defect.tobytes() in zi
            dz = zi[defect.tobytes()]
            err.append(dz)
            row = co.copy()
            row[i] ^= 1
            equations.append(row)
            defects.append(dz)
        action_records.append(
            {
                "tag": t,
                "matrix_on_W": Rt.tolist(),
                "section_central_correction": phase,
                "global_central_defects": err,
            }
        )
    equations = np.array(equations, dtype=np.uint8)
    defects = np.array(defects, dtype=np.uint8)
    mixed_class_rank = m.rank(np.column_stack([equations, defects])) - m.rank(equations)
    assert mixed_class_rank == 2
    correction = []
    mixed_split = True
    for j in range(2):
        ker = m.kernel2(np.column_stack([equations, defects[:, j]]))
        ix = np.flatnonzero(ker[-1])
        if not len(ix):
            mixed_split = False
            correction.append(None)
        else:
            v = ker[:-1, int(ix[0])]
            assert not np.any(((equations @ v) & 1) ^ defects[:, j])
            correction.append(v.tolist())
    print(
        "Invariant extraspecial complement exists:",
        mixed_split,
        "mixed-action equation rank",
        m.rank(equations),
        "independent H1 classes",
        mixed_class_rank,
        flush=True,
    )
    result = {
        "local_labels": LOCAL,
        "pure_Levi_labels": LEVI,
        "standard_pair": pair,
        "Levi_A6": A6.tolist(),
        "Levi_B6": B6.tolist(),
        "complete_PSU6_relators": relators,
        "Levi_natural_order": 27590492160,
        "Levi_projective_order": 9196830720,
        "scalar3_witness": {"word": scalar_witness, "power": 5, "value": m.scalar(sw)},
        "radical_dimension_mod_centre": 20,
        "radical_order": 2**21,
        "radical_Arf": arf,
        "radical_seed_word": seed_word,
        "radical_conjugators": paths,
        "radical_commutator_form": gram.tolist(),
        "d3_commutator_witness": list(first),
        "root_radical_memberships": memberships,
        "projective_local_group_order": 2**21 * 9196830720,
        "natural27_local_group_order": 3 * 2**21 * 9196830720,
        "cover_local_group_order": 4 * 2**21 * 9196830720,
        "Levi_raw_central_relators": raw.tolist(),
        "Levi_normalizing_shifts": {"A": alpha.tolist(), "B": beta.tolist()},
        "Levi_normalized_central_relators": normalized.tolist(),
        "Levi_Schur_image_dimension": schur_rank,
        "Hopf_cycle_words": hopf_words,
        "Hopf_cycle_central_values": hopf_values,
        "lifted_radical_commutators": comm_values,
        "lifted_radical_commutator_image_rank": comm_rank,
        "lifted_radical_nonzero_commutators": [list(v) for v in nonzero],
        "Levi_action_on_radical": action_records,
        "invariant_extraspecial_complement": mixed_split,
        "invariant_complement_central_correction": correction,
        "mixed_action_equation_rank": m.rank(equations),
        "mixed_action_independent_H1_classes": mixed_class_rank,
        "sources": ["https://brauer.maths.qmul.ac.uk/Atlas/clas/U62/"],
        "seconds": time.monotonic() - start,
        "scope": "Actual finite subgroup generated by the twelve local roots. No claim that its central cover is a quotient of the geometric nine-ball tube group.",
    }
    (ROOT / "nine_ball_subgroup_certificate.json").write_text(
        json.dumps(result, indent=2, default=lambda x: int(x)) + "\n"
    )
    np.savez_compressed(
        ROOT / "nine_ball_subgroup_data.npz",
        radical_generators27=np.array(xs),
        radical_generators1706=np.array(bx),
        Levi_A1706=An,
        Levi_B1706=Bn,
    )
    print(
        "Saved actual local subgroup certificate; seconds",
        round(time.monotonic() - start, 3),
        flush=True,
    )


if __name__ == "__main__":
    main()
