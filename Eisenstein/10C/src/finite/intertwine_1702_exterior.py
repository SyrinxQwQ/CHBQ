#!/usr/bin/env python3
"""Exact ATLAS1702 <-> Lambda^3(27) subquotient, including glue lifts.

All maps and forms are certified over F4.  The 2274-dimensional highest
submodule is retained upstairs; its 572-dimensional radical need never
be quotiented during subsequent cocycle evaluation.
"""

from pathlib import Path
from itertools import combinations
import json, time
import numpy as np
import e6_finite_model as m
import binary_matrix_arithmetic as b

ROOT = Path(__file__).resolve().parent
start = time.monotonic()


def rowints(a):
    return [
        int.from_bytes(x.tobytes(), "little") for x in np.packbits(a, axis=1, bitorder="little")
    ]


def bits_dense(values, n):
    w = (n + 7) // 8
    raw = np.array([np.frombuffer(int(v).to_bytes(w, "little"), dtype=np.uint8) for v in values])
    return np.unpackbits(raw, axis=1, bitorder="little")[:, :n]


def p4(a):
    return b.pack(a & 1), b.pack(a >> 1)


def u4(a):
    return b.unpack(a[0]) | (b.unpack(a[1]) << 1)


def mm4(a, c):
    x = b.mm(a[0], c[0])
    y = b.mm(a[1], c[1])
    z = b.mm(a[0] ^ a[1], c[0] ^ c[1])
    return x ^ y, z ^ x


def sum4(a, c):
    return a[0] ^ c[0], a[1] ^ c[1]


def word4(word, g):
    out = (b.eye(len(g[0][0])), np.zeros_like(g[0][0]))
    for i in word:
        out = mm4(out, g[i])
    return out


def kernel1_4(a):
    """Highest-pivot elimination on two binary coefficient planes."""
    n = len(a)
    rows = list(zip(rowints(a & 1), rowints(a >> 1)))
    piv = {}
    for x, y in rows:
        while x | y:
            p = (x | y).bit_length() - 1
            c = ((x >> p) & 1) | (((y >> p) & 1) << 1)
            if p not in piv:
                if c == 2:
                    x, y = x ^ y, x
                elif c == 3:
                    x, y = y, x ^ y
                assert ((x >> p) & 1) == 1 and ((y >> p) & 1) == 0
                piv[p] = (x, y)
                break
            aa, bb = piv[p]
            if c == 1:
                x ^= aa
                y ^= bb
            elif c == 2:
                x ^= bb
                y ^= aa ^ bb
            else:
                x ^= aa ^ bb
                y ^= aa
    free = [i for i in range(n) if i not in piv]
    assert len(free) == 1, (n, len(piv))
    x, y = 1 << free[0], 0
    for p, (aa, bb) in sorted(piv.items()):
        c0 = ((aa & x).bit_count() ^ (bb & y).bit_count()) & 1
        c1 = ((aa & y).bit_count() ^ (bb & x).bit_count() ^ (bb & y).bit_count()) & 1
        if c0:
            x |= 1 << p
        if c1:
            y |= 1 << p
    out = bits_dense([x], n)[0] | (bits_dense([y], n)[0] << 1)
    assert not np.any(m.mm(a, out[:, None]))
    return out, len(piv)


def apply2(rows, v):
    ans = 0
    for i, r in enumerate(rows):
        if (r & v).bit_count() & 1:
            ans |= 1 << i
    return ans


def apply4(rows, v):
    x, y = v
    a = bv = 0
    for i, (r, s) in enumerate(rows):
        t = (s & y).bit_count()
        if ((r & x).bit_count() ^ t) & 1:
            a |= 1 << i
        if ((r & y).bit_count() ^ (s & x).bit_count() ^ t) & 1:
            bv |= 1 << i
    return a, bv


def exterior3(g, triples):
    jj = np.array(triples, dtype=int)
    out = np.empty((len(jj), len(jj)), dtype=np.uint8)
    for k, (a, c, d) in enumerate(triples):
        aa, cc, dd = g[a, jj], g[c, jj], g[d, jj]
        row = np.zeros(len(jj), dtype=np.uint8)
        for i, j, l in ((0, 1, 2), (0, 2, 1), (1, 0, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0)):
            row ^= m.MUL[m.MUL[aa[:, i], cc[:, j]], dd[:, l]]
        out[k] = row
    return out


def main():
    data = np.load(ROOT / "exterior_1702_data.npz")
    full = np.unpackbits(data["highest_submodule_basis"], axis=1, bitorder="little")[:, :2925]
    assert full.shape == (2274, 2925)
    supports = [np.flatnonzero(v) for v in full]
    triples = list(combinations(range(27), 3))
    ti = {t: i for i, t in enumerate(triples)}
    hp = np.argmax(m.H, axis=1)
    perm = np.array([ti[tuple(sorted(hp[list(t)]))] for t in triples])
    assert np.array_equal(perm[perm], np.arange(2925))
    gram = np.array(
        [np.bitwise_xor.reduce(full[:, perm[s]], axis=1) for s in supports], dtype=np.uint8
    )
    assert np.array_equal(gram, gram.T)
    piv = {}
    selected = []
    for i, v in enumerate(rowints(gram)):
        while v:
            p = v.bit_length() - 1
            if p in piv:
                v ^= piv[p]
            else:
                piv[p] = v
                selected.append(i)
                break
    assert len(selected) == 1702
    Jq = gram[np.ix_(selected, selected)]
    Jqp = b.pack(Jq)
    Jqi = b.inv(Jqp)
    C = full[selected]
    cs = [supports[i] for i in selected]
    assert b.rank(Jqp) == 1702
    print("Hermitian highest module2274 / radical572; quotient basis1702.", flush=True)
    source = np.load(ROOT / "exterior_1702_source27.npz")
    small = [source["A"], source["B"]]
    alignment = json.load(open(ROOT / "atlas_alignment.json"))
    X27 = np.array(alignment["intertwiner"], dtype=np.uint8)
    Xi27 = m.inverse(X27)
    literal = np.load(ROOT / "y333_in_atlas27.npz")
    for name, g in zip("AB", small):
        expected = m.mm(
            m.mm(Xi27, m.BAR[literal[name]] if alignment["atlas_Frobenius"] else literal[name]), X27
        )
        assert np.array_equal(g, expected)
    atlas = np.load(ROOT / "cover_glue_data.npz")
    ag = [atlas["A"], atlas["B"]]
    ext = []
    qgens = []
    members = []
    order = sorted(range(2274), key=lambda i: int(supports[i][-1]), reverse=True)
    for name, g in zip("AB", small):
        assert m.preserves_H(g)
        E = exterior3(g, triples)
        ext.append(E)
        EF = np.column_stack([np.bitwise_xor.reduce(E[:, s], axis=1) for s in supports])
        EC = EF[:, selected]
        rem = EF.copy()
        for i in order:
            s = supports[i]
            coef = rem[s[-1]].copy()
            rem[s] ^= coef
        assert not np.any(rem), (name, "highest module invariance")
        pairing = np.array([np.bitwise_xor.reduce(EC[perm[s]], axis=0) for s in cs])
        Q = u4((b.mm(Jqi, b.pack(pairing & 1)), b.mm(Jqi, b.pack(pairing >> 1))))
        # All matrices in this quotient-coordinate basis act on column vectors.
        Qp = p4(Q)
        form = mm4(mm4(p4(m.BAR[Q].T), (Jqp, np.zeros_like(Jqp))), Qp)
        assert np.array_equal(u4(form), Jq), (name, "Hermitian quotient invariance")
        qgens.append(Q)
        members.append(True)
        print(
            "Built exterior and quotient action",
            name,
            "seconds",
            time.monotonic() - start,
            flush=True,
        )
    np.savez_compressed(
        ROOT / "exterior_1702_quotient_data.npz",
        A27=small[0],
        B27=small[1],
        A2925=ext[0],
        B2925=ext[1],
        A1702=qgens[0],
        B1702=qgens[1],
        quotient_basis_rows=C,
        selected_highest_basis_indices=selected,
        H3_permutation=perm,
        J_quotient=Jq,
    )
    fp = json.load(open(ROOT / "cover_glue_certificate.json"))["alternating_form"][
        "fingerprint_words"
    ]
    ap = [b.pack(x) for x in ag]
    qp = [p4(x) for x in qgens]
    ao = np.zeros_like(ap[0])
    qo = (np.zeros_like(qp[0][0]), np.zeros_like(qp[0][0]))
    for word in fp:
        ao ^= b.word(word, dict(enumerate(ap)))
        qo = sum4(qo, word4(word, qp))
    va, ra = kernel1_4(b.unpack(ao))
    vq, rq = kernel1_4(u4(qo))
    assert not np.any(va >> 1)
    print("Same fingerprint has one-dimensional kernels in both models.", flush=True)
    ar = [rowints(x) for x in ag]
    qr = [list(zip(rowints(x & 1), rowints(x >> 1))) for x in qgens]
    vb = []
    wb = []
    bp = {}
    relations = 0

    def add(v, w):
        nonlocal relations
        while v:
            p = v.bit_length() - 1
            if p in bp:
                i = bp[p]
                v ^= vb[i]
                w = (w[0] ^ wb[i][0], w[1] ^ wb[i][1])
            else:
                bp[p] = len(vb)
                vb.append(v)
                wb.append(w)
                return
        assert w == (0, 0), "The simultaneous cyclic-basis relation failed"
        relations += 1

    add(rowints(va[None, :])[0], (rowints((vq & 1)[None, :])[0], rowints((vq >> 1)[None, :])[0]))
    cursor = 0
    while cursor < len(vb):
        for a, q in zip(ar, qr):
            add(apply2(a, vb[cursor]), apply4(q, wb[cursor]))
        cursor += 1
        if cursor % 200 == 0:
            print("Synchronous orbit", cursor, "basis", len(vb), "relations", relations, flush=True)
    assert len(vb) == 1702
    XA = b.pack(bits_dense(vb, 1702).T)
    XAi = b.inv(XA)
    WY0 = b.pack(bits_dense([x for x, y in wb], 1702).T)
    WY1 = b.pack(bits_dense([y for x, y in wb], 1702).T)
    Xp = (b.mm(WY0, XAi), b.mm(WY1, XAi))
    X = u4(Xp)
    for a, q in zip(ap, qp):
        lhs = mm4(q, Xp)
        rhs = (b.mm(Xp[0], a), b.mm(Xp[1], a))
        assert all(np.array_equal(u, v) for u, v in zip(lhs, rhs))
    pull = mm4(mm4(p4(m.BAR[X].T), (Jqp, np.zeros_like(Jqp))), Xp)
    assert np.array_equal(u4(pull), atlas["J"]), (
        "Hermitian form normalization is not the literal Atlas J"
    )
    print("Full intertwiner and exact Hermitian J normalization PASS.", flush=True)
    liftmap = np.zeros((2925, 1702), dtype=np.uint8)
    for i, s in enumerate(cs):
        liftmap[s] ^= X[i]

    def lift(v):
        return m.mm(liftmap, v[:, None])[:, 0]

    Ji = b.unpack(b.inv(b.pack(atlas["J"])))
    glue = []
    glue_atlas = []
    for tag, G in zip("AB", ag):
        U = atlas["U_" + tag]
        V = atlas["V_" + tag]
        Z = (G @ ((Ji @ V[0]) & 1)) & 1
        seeds = np.column_stack([U[:, 0], U[:, 1], Z])
        glue_atlas.append(seeds)
        glue.append(m.mm(liftmap, seeds))
        assert np.all((seeds & 1) == seeds)
    # Save the actual twelve geometric recovery generators in the same basis.
    seedfile = ROOT.parent / "chart/seed12_matching/recovered_seed12_central_matrices.npz"
    sd = np.load(seedfile)
    seed_lifts = []
    seed_vectors = []
    seed_X = []
    for packed in sd["generators"]:
        G = b.unpack(packed)
        M = G[2:-2, 2:-2]
        U = G[2:-2, :2]
        V = G[-2:, 2:-2]
        Z = (M @ ((Ji @ V[0]) & 1)) & 1
        seeds = np.column_stack([U[:, 0], U[:, 1], Z])
        seed_vectors.append(seeds)
        seed_lifts.append(m.mm(liftmap, seeds))
        seed_X.append(G[-2:, :2])
    supplied = json.load(
        open(ROOT.parent / "chart/seed12_matching/recover12_independent_audit.json")
    )["records"]
    fourteen = np.load(ROOT / "k4_fourteen_generators.npz")["tuples"][0]
    assert np.array_equal(fourteen[:10], np.load(ROOT / "search_y333.npz")["tuples"][0])
    tags = "a b1 c1 d1 b2 c2 d2 b3 c3 d3 s e12 e13 e23".split()
    table = dict(zip(tags, fourteen))
    seed27 = []
    for label, record in zip(sd["labels"], supplied):
        assert record["HL_label"] == int(label)
        g = m.I.copy()
        for letter in record["K14_word"]:
            g = m.mm(g, table[letter])
        seed27.append(g)
    center_corners = np.array([b.unpack(g)[-2, :2] for g in sd["centres"]])
    assert center_corners.tolist() == [[0, 0], [0, 1], [1, 0], [1, 1]]
    cob = lift(atlas["relation_coboundary_vector"])
    # Exact pairing comparisons for all six A/B seeds and all36 twelve-node seeds.
    all_atlas = np.column_stack(glue_atlas + seed_vectors)
    all_lifts = np.column_stack(glue + seed_lifts)
    geom = m.mm(m.BAR[all_lifts].T, all_lifts[perm])
    goal = (all_atlas.T @ atlas["J"] @ all_atlas) & 1
    assert np.array_equal(geom, goal)
    np.savez_compressed(
        ROOT / "exterior_1702_intertwiner.npz",
        quotient_intertwiner=X,
        quotient_basis_rows=C,
        lift_map=liftmap,
        H3_permutation=perm,
        atlas_J=atlas["J"],
        A27=small[0],
        B27=small[1],
        AB_glue_lifts=np.array(glue),
        AB_glue_atlas=np.array(glue_atlas),
        seed12_glue_lifts=np.array(seed_lifts),
        seed12_glue_atlas=np.array(seed_vectors),
        seed12_X_corners=np.array(seed_X),
        seed12_generators27=np.array(seed27),
        seed12_labels=sd["labels"],
        central_corner_rows=center_corners,
        relation_coboundary_lift=cob,
    )
    report = {
        "verified": True,
        "source27_basis": "The minuscule weight basis in e6_finite_model.py; source A,B are X27^-1 BAR(ATLAS A,B) X27 using the certified Frobenius alignment.",
        "triples_order": "itertools.combinations(range(27),3), lexicographic",
        "highest_dimension": 2274,
        "radical_dimension": 572,
        "quotient_dimension": 1702,
        "fingerprint_words": fp,
        "fingerprint_kernel_dimensions": [1, 1],
        "synchronous_basis_dimension": len(vb),
        "synchronous_dependence_checks": relations,
        "full2274_submodule_invariant_under_A_and_B": True,
        "full_A_and_B_intertwining": True,
        "literal_Hermitian_form_equals_Atlas_J": True,
        "all42_glue_vector_pairings_exact": True,
        "AB_glue_order": ["U1", "U2", "Z=M J^-1 V1^t"],
        "seed12_glue_order": ["U1", "U2", "Z=M J^-1 V1^t"],
        "seed12_labels": sd["labels"].tolist(),
        "seed12_generators27": "Actual recovery words in k4_fourteen_generators.npz tuple0, in the same minuscule basis as A27/B27. No further conjugation or Frobenius is required.",
        "central_corner_rows": center_corners.tolist(),
        "seconds": time.monotonic() - start,
        "scope": "An exact module/lift certificate for accelerating finite Schur-cover word evaluation. It asserts no new geometric descent by itself.",
    }
    (ROOT / "exterior_1702_intertwiner.json").write_text(json.dumps(report, indent=2) + "\n")
    print(
        "SAVED all6 A/B and36 seed glue lifts, literal pairings PASS; seconds",
        report["seconds"],
        flush=True,
    )


if __name__ == "__main__":
    main()
