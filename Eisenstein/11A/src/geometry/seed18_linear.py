#!/usr/bin/env python3
"""Exact 18-variable cocycle rigidity on the twelve ACTUAL pencil seeds.

Hypotheses: the nine grid values have simultaneously been gauged to zero;
the three point values are parabolic.  Only certified source relations are
used.  Generation of the completed source is a separate required theorem.
"""

from pathlib import Path
import json, struct, time
import numpy as np
import prym6_source as P

HERE = Path(__file__).resolve().parent


def main():
    start = time.time()
    identity = np.eye(20, dtype=np.uint8)
    matrices = np.load(HERE / "prym6_source.npz")["base_matrices20"]
    points = [5, 19, 24]
    grid = list(range(10, 19))
    seeds = points + grid
    params = {}
    images = {}
    image_columns = {}
    for k, g in enumerate(points):
        z = matrices[g] ^ identity
        _, piv = P.ff.rref(z)
        image = z[:, piv]
        assert image.shape == (20, 6)
        b = np.zeros((20, 18), dtype=np.uint8)
        b[:, 6 * k : 6 * k + 6] = image
        params[g] = b
        images[g] = image
        image_columns[g] = piv
    for g in grid:
        params[g] = np.zeros((20, 18), dtype=np.uint8)
    source = HERE / "kondo_central_character_groupoid.bin"
    with source.open("rb") as f:
        n, m, nr = struct.unpack("<3i", f.read(12))
        f.seek(4 * n * m, 1)
        relations = []
        for j in range(nr):
            length = struct.unpack("<i", f.read(4))[0]
            word = np.frombuffer(f.read(4 * length), dtype="<i4").tolist()
            if all(abs(a) - 1 in seeds for a in word):
                relations.append((j, word))

    def evaluate(word):
        a = identity.copy()
        b = np.zeros((20, 18), dtype=np.uint8)
        for letter in word:
            j = abs(letter) - 1
            g = matrices[j]
            c = params[j]
            if letter < 0:
                c = P.mm(g, c)
            b = P.mm(g, b) ^ c
            a = P.mm(g, a)
        assert np.array_equal(a, identity)
        return b

    all_rows = []
    witness = []
    kept = []
    rank = 0
    for j, word in relations:
        rows = evaluate(word)
        all_rows.append(rows)
        new_rank = P.rank(np.vstack(kept + [rows]))
        if new_rank > rank:
            witness.append(
                {
                    "relation_index": j,
                    "signed_one_based_node_word": word,
                    "new_rank": new_rank,
                    "coefficient_rows_F4": rows.tolist(),
                }
            )
            kept.append(rows)
            rank = new_rank
    constraints = np.vstack(all_rows)
    reduced, piv = P.ff.rref(constraints)
    assert rank == len(piv) == 14
    gridfixed = P.ff.kernel(np.vstack([matrices[g] ^ identity for g in grid]))
    assert gridfixed.shape == (20, 4)
    cob = np.vstack(
        [
            P.mm(P.ff.left_inverse(images[g]), P.mm(matrices[g] ^ identity, gridfixed))
            for g in points
        ]
    )
    assert cob.shape == (18, 4) and P.rank(cob) == 4
    assert not P.mm(constraints, cob).any()
    # This equality also checks the individual point coefficient conventions.
    for k, g in enumerate(points):
        assert np.array_equal(
            P.mm(images[g], cob[6 * k : 6 * k + 6]), P.mm(matrices[g] ^ identity, gridfixed)
        )
    assert P.ff.kernel(np.vstack([matrices[g] ^ identity for g in seeds])).shape == (20, 0)
    result = {
        "verified": True,
        "source_relations": len(relations),
        "parameter_dimension": 18,
        "rank": 14,
        "remaining_dimension": 4,
        "grid_fixed_dimension": 4,
        "all_twelve_fixed_dimension": 0,
        "kernel_equals_grid_fixed_coboundaries": True,
        "point_seeds": points,
        "grid_seeds": grid,
        "point_image_basis_columns": image_columns,
        "rank_witness_relations": witness,
        "reduced_constraint_rows_F4": reduced[:14].tolist(),
        "grid_fixed_basis_F4": gridfixed.tolist(),
        "coboundary_parameter_matrix_F4": cob.tolist(),
        "scope": "Conditional on one common nine-grid transporter and the three ordinary free-meridian classes. These actual source relations force the seed cocycle to be a coboundary. To conclude this on the full source one must separately prove twelve-seed generation of the completed comparison groupoid.",
        "seconds": time.time() - start,
    }
    (HERE / "seed18_linear.json").write_text(json.dumps(result, indent=2) + "\n")
    np.savez_compressed(
        HERE / "seed18_linear.npz",
        kernel=P.ff.kernel(constraints),
        grid_fixed=gridfixed,
        coboundary_parameters=cob,
        reduced_constraints=reduced[:14],
        seed_matrices=np.array([matrices[g] for g in seeds]),
        seed_cocycle_coefficients=np.array([params[g] for g in seeds]),
    )
    print(
        "PASS63 actual source relations: rank14 on18 parameters; kernel is exactly the4 grid-fixed coboundaries."
    )


if __name__ == "__main__":
    main()
