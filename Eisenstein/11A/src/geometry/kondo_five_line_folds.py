#!/usr/bin/env python3
"""Exact full-relative classification of ordinary five-line fold candidates.

Every input pair consists of two distinct, commuting actual B12 half
twists and two integrally orthogonal native norm-three roots.  For each
full relative marking for which their sum/difference becomes special,
we compute the *physical four-normal* discriminant class, retaining the
nine radical lifts.  Weight one gives a literal norm-three ambient glue
root and an L3 chart with one marked normal.  Weight four is not folded.

Eight integral identifications of the twelve pencil roots with the
canonical twelve roots remain in the input.  We retain eight separate
answers; choosing the actual parent frame is a separate geometric gate.
No equality of finite matrices is used to infer a geometric relation.
"""

from pathlib import Path
from itertools import product
import argparse, json, struct, sys, time
import numpy as np
import sympy as sp

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "lattice"))
import lattice_exact as ar
from baby_4l1_q222_lattice import old_model, efromz
import kondo_artin_compare as artin


def inverse_mod3(a):
    a = np.asarray(a, dtype=np.int64) % 3
    n = len(a)
    b = np.concatenate([a.copy(), np.eye(n, dtype=np.int64)], axis=1)
    for j in range(n):
        p = next(i for i in range(j, n) if b[i, j])
        b[[j, p]] = b[[p, j]]
        b[j] = b[j] * int(b[j, j]) % 3
        for i in range(n):
            if i != j and b[i, j]:
                b[i] = (b[i] - b[i, j] * b[j]) % 3
    assert np.array_equal(b[:, :n], np.eye(n, dtype=np.int64))
    return b[:, n:]


def row_pivots_mod3(a):
    b = np.asarray(a, dtype=np.int64).T.copy() % 3
    piv = []
    k = 0
    for j in range(b.shape[1]):
        hits = np.flatnonzero(b[k:, j])
        if not len(hits):
            continue
        p = k + int(hits[0])
        b[[k, p]] = b[[p, k]]
        b[k] = b[k] * int(b[k, j]) % 3
        for i in range(len(b)):
            if i != k and b[i, j]:
                b[i] = (b[i] - b[i, j] * b[k]) % 3
        piv.append(j)
        k += 1
        if k == len(b):
            break
    assert k == len(b)
    return piv


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--skip-artin-replay",
        action="store_true",
        help="Only for development; the published certificate replays every pair",
    )
    args = ap.parse_args()
    start = time.monotonic()
    files = [
        "kondo_grid_interface.json",
        "kondo_relative_actions.json",
        "kondo_relative_actions.npz",
        "kondo_valid_relations.json",
    ]
    grid = json.loads((HERE / files[0]).read_text())
    native = json.loads((HERE / files[1]).read_text())
    src = np.load(HERE / files[2])
    valid = json.loads((HERE / files[3]).read_text())
    assert grid["verified"] and native["verified"] and valid["verified"]
    G = np.array(native["native_Gram"], dtype=object)
    roots = np.array(grid["all_34_native_vanishing_root_columns"], dtype=object)
    gram = ar.gram(roots, G)
    J = src["relative_form"].astype(np.int64)
    delta = np.asarray(roots[:, :, 0] + roots[:, :, 1], dtype=np.int64).T % 3
    delta_dual = delta @ J % 3
    roots20 = np.asarray(roots, dtype=np.int64).transpose(0, 2, 1).reshape(20, 34) % 3
    pairs = [(i, j) for i, j in valid["commuting_pairs_zero_based"] if not gram[i, j].any()]
    assert len(pairs) == 292
    assert all(
        not np.array_equal(delta_dual[i], s * delta_dual[j] % 3) for i, j in pairs for s in (1, 2)
    )
    assert all(list(gram[i, i]) == [3, 0] for i in range(34))

    # Disjointness of actual branch arcs is proved by exact faithful
    # Artin commutation, together with the disjoint endpoint pairs.
    autos = [artin.artin(w) for w in valid["source_braid_words"]]
    ends = [set(artin.pair(artin.perm(a))) for a in autos]
    for i, j in pairs:
        assert not ends[i] & ends[j]
        if not args.skip_artin_replay:
            assert artin.compose(autos[i], autos[j]) == artin.compose(autos[j], autos[i])

    vectors = src["vectors"].astype(np.int64)
    perms = src["permutations"]
    n = len(vectors)
    assert n == 59040
    base = np.array([0, 2, 0, 0, 1, 0, 2, 2, 1, 0], dtype=np.int64)
    base_old = int(np.flatnonzero(np.all(vectors == base, axis=1))[0])
    swap = np.arange(n, dtype=np.int32)
    swap[0], swap[base_old] = swap[base_old], swap[0]
    powers = 3 ** np.arange(10, dtype=np.int64)
    lookup = np.full(3**10, -1, dtype=np.int32)
    lookup[vectors @ powers] = np.arange(n, dtype=np.int32)
    rad = src["radical_basis"].astype(np.int64)
    radical = np.array(
        [(i * rad[0] + j * rad[1]) % 3 for i in range(3) for j in range(3)], dtype=np.int64
    )

    candidates = []
    for pair_id, (i, j) in enumerate(pairs):
        seen = set()
        for sign in (1, -1):
            r = (delta[i] + sign * delta[j]) % 3
            for scale in (1, 2):
                for z in radical:
                    u = (scale * r + z) % 3
                    old = int(lookup[int(u @ powers)])
                    assert old >= 0 and old not in seen
                    seen.add(old)
                    assert perms[i, old] == old and perms[j, old] == old
                    assert not np.array_equal(u @ J % 3, delta_dual[i])
                    assert not np.array_equal(u @ J % 3, 2 * delta_dual[i] % 3)
                    assert not np.array_equal(u @ J % 3, delta_dual[j])
                    assert not np.array_equal(u @ J % 3, 2 * delta_dual[j] % 3)
                    candidates.append((pair_id, old, sign))
        assert len(seen) == 36
    assert len(candidates) == 10512

    # Exact native20 actions modulo 3 = theta^2, rather than only modtheta.
    R = np.array(
        [
            np.asarray(ar.ez(np.array(r["native_integral_matrix"], dtype=object)), dtype=np.int64)
            % 3
            for r in native["node_actions"]
        ],
        dtype=np.int16,
    )
    RI = R @ R % 3
    eye = np.eye(20, dtype=np.int16)
    assert np.all((R @ RI % 3) == eye)

    # Rooted actual noose tree.  This is merely a chosen arithmetic frame
    # transport, not a new equality of the associated based source paths.
    parent = np.full(n, -1, dtype=np.int32)
    edge = np.full(n, -1, dtype=np.int16)
    parent[base_old] = base_old
    queue = [base_old]
    for x in queue:
        for g, y0 in enumerate(perms[:, x]):
            y = int(y0)
            if parent[y] < 0:
                parent[y] = x
                edge[y] = g
                queue.append(y)
    assert len(queue) == n
    needed = {old for _, old, _ in candidates}
    for x in list(needed):
        while x != base_old:
            x = int(parent[x])
            needed.add(x)
    invs = {base_old: eye}
    for x in queue[1:]:
        if x in needed:
            invs[x] = invs[int(parent[x])] @ RI[int(edge[x])] % 3
    assert len(invs) == len(needed)

    # The four normal columns are actual ambient lattice vectors.
    ag, _, _, _, normals, P, PG = old_model()
    M = np.asarray(normals[:, :, 0] + normals[:, :, 1], dtype=np.int64) % 3
    rows = row_pivots_mod3(M)
    Mleft = inverse_mod3(M[rows])
    markings = grid["all_unit_compatible_markings"]
    assert len(markings) == 8
    functional = []
    embeddings = []
    for mark in markings:
        L = sp.Matrix(mark["native_to_fixed_P_rational_Z_matrix"])
        S = ar.mm(P, efromz(L))
        Z = ar.mul(S, ar.TH)
        assert all(sp.Rational(x).q == 1 for x in Z.flat)
        zreal = np.asarray(ar.ez(Z), dtype=np.int64) % 3
        # theta=2(omega-1) in E/3. For a divisible pair a+b*omega,
        # division by theta followed by modtheta is 2*b.
        F = 2 * zreal[1::2] % 3
        uf = np.repeat(base @ J % 3, 2)
        div = (zreal[::2] + zreal[1::2]) % 3
        assert all(
            not v.any() or np.array_equal(v, uf) or np.array_equal(v, 2 * uf % 3) for v in div
        )
        functional.append(F)
        embeddings.append((L, S))

    # A full four-dimensional discriminant basis proves that subsequent
    # frame changes are computed on the whole group, not on a few roots.
    db = np.zeros((10, 4, 2), dtype=object)
    db[0, 0] = ar.ONE
    db[1, 1] = ar.ONE
    for off, col in ((2, 2), (5, 3)):
        db[off, col] = ar.ONE
        db[off + 1, col] = -ar.TH
        db[off + 2, col] = -2 * ar.ONE
    Tz = embeddings[0][0].inv() * ar.ez(db)
    assert all(x.q == 1 for x in Tz)
    T = np.asarray(Tz[:, ::2], dtype=np.int64) % 3
    dc = []
    for F in functional:
        ambient = F @ T % 3
        c = -Mleft @ ambient[rows] % 3
        assert not ((M @ c + ambient) % 3).any()
        assert len(inverse_mod3(c)) == 4
        dc.append(c)
    first_inv = inverse_mod3(dc[0])
    change = np.array([c @ first_inv % 3 for c in dc], dtype=np.int16)
    assert all(np.array_equal(A.T @ A % 3, np.eye(4, dtype=np.int64)) for A in change)

    allclasses = []
    allweights = []
    folds = [[] for _ in range(8)]
    per_pair = np.zeros((8, len(pairs)), dtype=np.int16)
    for pair_id, old, sign in candidates:
        i, j = pairs[pair_id]
        t = (roots20[:, i] + sign * roots20[:, j]) % 3
        atbase = invs[old] @ t % 3
        # Every candidate class is computed in all eight literal ambient
        # embeddings. This also independently checks the frame-change maps.
        cs = []
        for F in functional:
            ambient = F @ atbase % 3
            c = -Mleft @ ambient[rows] % 3
            assert not ((M @ c + ambient) % 3).any()
            assert np.count_nonzero(c) in (1, 4)
            cs.append(c)
        cs = np.array(cs, dtype=np.int16)
        assert np.array_equal(cs, (change @ cs[0, :, None])[:, :, 0] % 3)
        ws = np.count_nonzero(cs, axis=1)
        allclasses.append(cs[0])
        allweights.append(ws)
        for k in range(8):
            if ws[k] == 1:
                folds[k].append([int(swap[old]), i, j])
                per_pair[k, pair_id] += 1

    allclasses = np.array(allclasses, dtype=np.uint8)
    allweights = np.array(allweights, dtype=np.uint8)
    parent_A_axis_counts = {}
    for k in (1, 6):
        coeff = allclasses.astype(np.int64) @ change[k].T % 3
        selected = allweights[:, k] == 1
        counts = np.bincount(np.argmax(coeff[selected] != 0, axis=1), minlength=4)
        # A fold on origin=d1 would make r +/- s native-radical.
        assert counts.tolist() == [1168, 0, 1168, 1168]
        parent_A_axis_counts["".join(map(str, markings[k]["exclusive_neighbour_bits"]))] = (
            counts.tolist()
        )
    # The nine relative lifts split: a line-only or Prym6 test would merge
    # the allowed and rejected cases and cannot license these relations.
    reports = []
    for k, mark in enumerate(markings):
        bits = "".join(map(str, mark["exclusive_neighbour_bits"]))
        triples = np.array(sorted(folds[k]), dtype="<i4")
        fn = HERE / f"kondo_five_line_folds_{bits}.bin"
        with fn.open("wb") as f:
            f.write(struct.pack("<I", len(triples)))
            f.write(triples.tobytes())
        reports.append(
            {
                "bits": bits,
                "fold_count": len(triples),
                "nonfold_weight4_count": len(candidates) - len(triples),
                "per_pair_fold_counts": sorted(set(map(int, per_pair[k]))),
                "file": fn.name,
                "base_state_folds": [list(map(int, x)) for x in triples if x[0] == 0],
            }
        )
    discrepancies = [
        [int(np.count_nonzero(allweights[:, i] != allweights[:, j])) for j in range(8)]
        for i in range(8)
    ]
    np.savez_compressed(
        HERE / "kondo_five_line_folds.npz",
        pairs=np.array(pairs, dtype=np.int16),
        candidate_pair_state_sign=np.array(
            [(p, int(swap[s]), e) for p, s, e in candidates], dtype=np.int32
        ),
        physical_coefficients_bits000=allclasses,
        weights_by_frame=allweights,
        discriminant_frame_changes=change,
        schreier_parent_original_order=parent,
        schreier_edge_original_order=edge,
        groupoid_swap=swap,
    )
    out = {
        "verified": True,
        "actual_parent_frame_selected": False,
        "scope": "Exact geometric-candidate classification for each of eight separately retained integral period markings. A weight-one row gives an actual L3+3L1 five-line chart after that physical marking is selected. It is not licensed for the intended parents until that frame and the stated common-tail Hurwitz comparison have been bound. Weight-four rows are explicitly rejected.",
        "source_pair_count": len(pairs),
        "faithful_Artin_pairs_replayed": not args.skip_artin_replay,
        "all_pairs_have_disjoint_branch_endpoints": True,
        "all_pairs_have_exact_integral_Gram_3I2": True,
        "candidate_count": len(candidates),
        "candidates_per_pair": 36,
        "transport_states_in_ancestor_closure": len(needed),
        "rooted_actual_base_vector": base.tolist(),
        "base_original_state": base_old,
        "full_relative_lifts_retained": True,
        "normal_labels": ["f1", "d1", "nu2", "nu3"],
        "normal_matrix_mod_theta": M.tolist(),
        "physical_discriminant_frame_changes": change.tolist(),
        "parent_A_fold_axis_counts_f1_d1_nu2_nu3": parent_A_axis_counts,
        "markings": reports,
        "pairwise_mask_symmetric_difference_counts": discrepancies,
        "binary_format": "uint32 row_count, followed by little-endian int32 triples (base-swapped groupoid state, node_i_zero_based, node_j_zero_based). The requested comparison relation is n_i n_j^-1 at that state.",
        "seconds": round(time.monotonic() - start, 4),
    }
    (HERE / "kondo_five_line_folds.json").write_text(json.dumps(out, indent=2) + "\n")
    print("PASS 292 exact disjoint-arc orthogonal pairs; 10512 full-relative candidates.")
    for r in reports:
        print(
            "frame",
            r["bits"],
            "fold",
            r["fold_count"],
            "weight4",
            r["nonfold_weight4_count"],
            "counts per pair",
            r["per_pair_fold_counts"],
        )
    print("Frame symmetric differences:", discrepancies)
    print("Actual intended parent frame remains a separate gate; seconds", out["seconds"])


if __name__ == "__main__":
    main()
