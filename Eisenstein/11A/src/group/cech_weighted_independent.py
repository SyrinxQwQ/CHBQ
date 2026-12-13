#!/usr/bin/env python3
"""Independent direction audit of the new weighted tangent rewrites.

Reconstructs raw coset-representative transports from the definition events,
checks every used weighted edge against the full native Prym local system,
and reevaluates the compact SLP with independent bit-plane F4 arithmetic.
The full legality of all TC events is the separate unweighted replay.
"""

from pathlib import Path
import json, struct, time
import numpy as np
from cech_commutant27 import kernel
from parent_prym_six import rref

HERE = Path(__file__).resolve().parent
GEO = HERE.parent / "geometry"
SEEDS = [5, 19, 24, *range(10, 19)]
QUERIES = [
    [5, 21, -5],
    [10, 24, -10],
    [24, 29, -24],
    [27, 3, -27],
    [27, 28, -27],
    [28, 5, -28],
    [29, 10, -29],
    [29, 28, -29],
]
MUL = np.array([[0, 0, 0, 0], [0, 1, 2, 3], [0, 2, 3, 1], [0, 3, 1, 2]], dtype=np.uint8)
BAR = np.array([0, 1, 3, 2], dtype=np.uint8)


def mm(a, b):
    a0, a1 = a & 1, a >> 1
    b0, b1 = b & 1, b >> 1
    c0 = a0 @ b0
    c1 = a1 @ b1
    cs = (a0 ^ a1) @ (b0 ^ b1)
    return ((c0 ^ c1) & 1) | (((cs ^ c0) & 1) << 1)


def inv(a):
    n = len(a)
    T = np.column_stack([a.copy(), np.eye(n, dtype=np.uint8)])
    for j in range(n):
        k = j + int(np.flatnonzero(T[j:, j])[0])
        T[[j, k]] = T[[k, j]]
        T[j] = MUL[BAR[T[j, j]], T[j]]
        c = T[:, j].copy()
        c[j] = 0
        T ^= MUL[c[:, None], T[j]]
    assert np.array_equal(T[:, :n], np.eye(n, dtype=np.uint8))
    return T[:, n:]


def scalar_ratio(a, b):
    hit = [s for s in [1, 2, 3] if np.array_equal(a, MUL[s, b])]
    assert len(hit) == 1
    return hit[0]


def main():
    started = time.time()
    source = GEO / "kondo_groupoid_generation_frame110.bin"
    prefix = GEO / "kondo_weighted12"
    raw = source.read_bytes()
    n, m, nrel = struct.unpack_from("<III", raw)
    assert (n, m) == (59040, 34)
    pos = np.frombuffer(raw, dtype="<i4", offset=12, count=n * m).reshape(m, n)
    neg = np.argsort(pos, axis=1).astype(np.int32)
    actions = np.concatenate([pos, neg])
    off = 12 + 4 * n * m
    relations = []
    for j in range(nrel):
        length = struct.unpack_from("<I", raw, off)[0]
        off += 4
        word = np.frombuffer(raw, dtype="<i4", count=length, offset=off).tolist()
        off += 4 * length
        relations.append(word)
    assert off == len(raw)
    edge_raw = Path(str(prefix) + ".weighted_edges").read_bytes()
    assert struct.unpack_from("<iii", edge_raw) == (n, 2 * m, 12)
    assert np.frombuffer(edge_raw, dtype="<i4", offset=12, count=12).tolist() == SEEDS
    edges = np.frombuffer(edge_raw, dtype="<i4", offset=60).reshape(n, 2 * m)
    reps_raw = np.fromfile(str(prefix) + ".representatives", dtype="<i4")
    assert len(reps_raw) == n + 3 and reps_raw[0] == n
    root, base_weight = map(int, reps_raw[1:3])
    reps = reps_raw[3:]
    assert (root, base_weight) == (0, 0)
    assert edges[0, SEEDS].tolist() == list(range(1, 13))
    assert edges[0, np.array(SEEDS) + m].tolist() == list(range(-1, -13, -1))
    slp_raw = Path(str(prefix) + ".slp").read_bytes()
    magic, leaves, count = struct.unpack_from("<QQQ", slp_raw)
    assert magic == 0x515750534C503032 and leaves == 12
    dtype = np.dtype([("a", "<i4"), ("b", "<i4"), ("length", "<u8"), ("parity", "<i4")])
    slp = np.frombuffer(slp_raw, dtype=dtype, offset=24)
    assert len(slp) == count

    # Independent decoding of the actual inherited HL values.
    records = np.load(HERE / "twelve_actual_hl_values.npz")["records"]
    bits = np.arange(27, dtype=np.uint32)
    source27 = []
    for value in records:
        p = value["matrix"]
        source27.append(
            (((p[:27, None] >> bits) & 1) | (((p[27:, None] >> bits) & 1) << 1)).astype(np.uint8)
        )
    I27 = np.eye(27, dtype=np.uint8)
    origin = source27[0]
    assert all(np.array_equal(mm(g, g), I27) for g in source27)
    N = origin ^ I27
    _, columns = rref(N)
    B = N[:, columns]
    assert B.shape == (27, 6)
    _, rows = rref(B.T)
    left = inv(B[rows])

    def restrict(g):
        A = mm(left, mm(g, B)[rows])
        assert np.array_equal(mm(g, B), mm(B, A))
        return A

    finite6 = np.array([restrict(g) for g in source27[1:]])
    native = np.load(GEO / "prym6_full_source.npz")
    aid = native["relative_to_absolute_groupoid"]
    A = native["matrices6_F4"]
    base = int(aid[0])
    base6 = A[SEEDS, base]
    units = np.eye(36, dtype=np.uint8).reshape(36, 6, 6)
    eq = np.vstack(
        [
            np.stack([(mm(g, U) ^ mm(U, h)).reshape(-1) for U in units], axis=1)
            for g, h in zip(finite6, base6)
        ]
    )
    ns = kernel(eq)
    assert ns.shape == (36, 1)
    X = ns[:, 0].reshape(6, 6)
    Xi = inv(X)
    assert all(np.array_equal(mm(g, X), mm(X, h)) for g, h in zip(finite6, base6))
    inverse_cache = {}

    def arrow(state, g):
        if g < m:
            return A[g, aid[state]]
        j = g - m
        previous = int(neg[j, state])
        key = (j, int(aid[previous]))
        if key not in inverse_cache:
            inverse_cache[key] = inv(A[key])
        return inverse_cache[key]

    # The representative attached at a definition is literally w_new=w_c g.
    # Reconstruct these paths independently of every weighted DSU operation.
    tc = Path(str(source) + ".tc_certificate").read_bytes()
    assert struct.unpack_from("<iii", tc) == (n, m, nrel)
    offset = 12
    marks = [0]
    transport = [np.eye(6, dtype=np.uint8)]
    depths = [0]
    records_seen = 0
    applications = 0
    definitions = 0
    while offset < len(tc):
        kind = struct.unpack_from("<i", tc, offset)[0]
        offset += 4
        records_seen += 1
        if kind == 0:
            c, g, d = struct.unpack_from("<iii", tc, offset)
            offset += 12
            assert d == len(marks) and 0 <= c < d
            state = marks[c]
            marks.append(int(actions[g, state]))
            transport.append(mm(arrow(state, g), transport[c]))
            depths.append(depths[c] + 1)
            definitions += 1
        elif kind in [1, 3]:
            c, length = struct.unpack_from("<ii", tc, offset)
            offset += 8
            assert 0 <= c < len(marks) and 0 < length < 10000
            offset += 4 * length + (4 if kind == 3 else 0)
            applications += 1
        elif kind == 2:
            raw_cosets, live = struct.unpack_from("<ii", tc, offset)
            offset += 8
            assert raw_cosets == len(marks) and live == n
            break
        else:
            raise AssertionError(kind)
    assert offset == len(tc)
    assert all(marks[int(reps[s])] == s for s in range(n))

    expressions = []
    edge_queries = []
    for word in QUERIES:
        state = 0
        terms = [base_weight]
        for letter in word:
            g = letter - 1 if letter > 0 else m - letter - 1
            terms.append(int(edges[state, g]))
            edge_queries.append((state, g, int(edges[state, g])))
            state = int(actions[g, state])
        assert state == 0
        expressions.append(terms + [-base_weight])
    needed = {abs(x) for terms in expressions for x in terms if x}
    pending = list(needed)
    while pending:
        z = pending.pop()
        if z <= 12:
            continue
        for child in [int(slp[z]["a"]), int(slp[z]["b"])]:
            assert abs(child) < z
            if child and abs(child) not in needed:
                needed.add(abs(child))
                pending.append(abs(child))
    values = {0: I27}
    for i, g in enumerate(source27[1:], 1):
        values[i] = values[-i] = g
    for z in sorted(needed):
        if z <= 12:
            continue
        values[z] = mm(values[int(slp[z]["a"])], values[int(slp[z]["b"])])
        values[-z] = inv(values[z])

    # If w_c g=H w_d, column transport gives A_g P_c=P_d A_H.
    # The right-product seed matrix is A_H^-1, hence the displayed inverse
    # formula.  This explicitly checks left/right placement of edge weights.
    edge_results = []
    for state, g, weight in edge_queries:
        target = int(actions[g, state])
        Pc = transport[int(reps[state])]
        Pd = transport[int(reps[target])]
        expected = mm(mm(mm(mm(X, inv(Pc)), inv(arrow(state, g))), Pd), Xi)
        got = restrict(values[weight])
        scale = scalar_ratio(got, expected)
        edge_results.append(
            {
                "source_state": state,
                "signed_one_based_node": g + 1 if g < m else -(g - m + 1),
                "target_state": target,
                "weight_SLP": weight,
                "Prym_edge_ratio": scale,
                "source_raw_representative": int(reps[state]),
                "target_raw_representative": int(reps[target]),
            }
        )
    saved = np.load(HERE / "cech_extra_tangents.npz")["matrices27"]
    query_results = []
    for i, (word, terms) in enumerate(zip(QUERIES, expressions)):
        out = I27.copy()
        for z in terms:
            out = mm(out, values[z])
        assert np.array_equal(out, saved[i]) and np.array_equal(mm(out, out), I27)
        state = 0
        hol = np.eye(6, dtype=np.uint8)
        for letter in word:
            g = letter - 1 if letter > 0 else m - letter - 1
            hol = mm(arrow(state, g), hol)
            state = int(actions[g, state])
        assert state == 0
        scale = scalar_ratio(restrict(out), mm(mm(X, hol), Xi))
        assert scale == 1
        # Reversing the complete seed word gives its inverse because all
        # seed leaves are involutions.  These target values are involutions.
        assert np.array_equal(inv(out), out)
        query_results.append(
            {
                "word": word,
                "exact_27_replay_equal": True,
                "complete_relative_return": True,
                "chronological_native_Prym_ratio": scale,
                "target_involution": True,
            }
        )
    tab = {j: source27[i + 1] for i, j in enumerate(SEEDS)}
    cell_indices = []
    for j, word in enumerate(relations):
        if not all(abs(g) - 1 in tab for g in word):
            continue
        out = I27.copy()
        for g in word:
            out = mm(out, tab[abs(g) - 1])
        assert np.array_equal(out, I27)
        cell_indices.append(j)
    assert len(cell_indices) == 67
    result = {
        "verified": True,
        "scope": "Independent weighted direction and used-edge audit. Full legality of all TC deductions is the separate unweighted independent replay; the algebraic invariant proof covers every weighted operation.",
        "right_weight_invariant": "w_c g=H(c,g) w_d; parent weight w_c=P_c w_parent",
        "column_transport_formula": "A_g P_c=P_d A_H; right-product finite seed value of H equals A_H^{-1}",
        "base_raw_representative": root,
        "base_weight_SLP": base_weight,
        "twelve_positive_seed_edges_are_literal_leaves": True,
        "twelve_negative_seed_edges_are_inverse_leaves": True,
        "certificate_records_scanned": records_seen,
        "definitions": definitions,
        "applications": applications,
        "raw_coset_representatives": len(marks),
        "maximum_raw_definition_depth": max(depths),
        "all_final_representative_marks_verified": True,
        "actual_Prym_intertwiner": X.tolist(),
        "all_24_used_weighted_edges_verified_against_independent_transport": edge_results,
        "queries": query_results,
        "actual_twelve_seed_relator_indices": cell_indices,
        "actual_twelve_seed_relators_all_exact_identity27": True,
        "SLP_nodes_needed": len(needed),
        "reversal_safeguard": "Uniform reversal of a complete seed word is inversion, since every seed matrix is an involution; each of the eight target matrices is also an involution. This is supplementary and does not replace the edge-weight invariant proof.",
        "seconds": time.time() - started,
    }
    (HERE / "cech_weighted_independent.json").write_text(json.dumps(result, indent=2) + "\n")
    print("PASS all24 used weighted edges against independently reconstructed source transports.")
    print("PASS eight27-values, eight complete relative loops, exact natural Prym comparisons.")
    print("PASS all67 actual twelve-seed cells; seed edge and inverse conventions checked.")
    print("seconds", result["seconds"])


if __name__ == "__main__":
    main()
