#!/usr/bin/env python3
"""Replay actual extra tangent meridians using twelve certified source seeds.

The weighted coset replay proves the rewrite modulo the physical T4 band.
Consequently the matrices here represent the actual tangent values up to T4.
This is sufficient for centralizers already required to commute with T4.
No simultaneous conjugacy with the old canonical fourteen is assumed.
"""

import os
from pathlib import Path
import json
import struct
import subprocess
import sys
import time
import numpy as np

HERE = Path(__file__).resolve().parent
GEO = HERE.parent / "geometry"
sys.path.insert(0, str(HERE))
import golay_parabolic_decode as field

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
SEED_NODES = [5, 19, 24, 10, 11, 12, 13, 14, 15, 16, 17, 18]


def main():
    started = time.time()
    source = GEO / "kondo_groupoid_generation_frame110.bin"
    prefix = GEO / "kondo_weighted12"
    cpp = GEO / "kondo_weighted.cpp"
    exe = cpp.with_suffix("")
    # Replay every deduction afresh; no previously produced weighted table
    # is accepted as an unexplained source-to-finite-group dictionary.
    if not exe.exists() or exe.stat().st_mtime < cpp.stat().st_mtime:
        subprocess.run(
            [os.environ.get("CXX", "g++"), "-O3", "-std=c++17", str(cpp), "-o", str(exe)],
            check=True,
        )
    subprocess.run([str(exe), str(source), str(prefix)], check=True)

    raw = source.read_bytes()
    n, m, nrel = struct.unpack("<III", raw[:12])
    assert n == 59040 and m == 34
    positive = np.frombuffer(raw, offset=12, dtype="<i4", count=n * m).reshape(m, n)
    inverse = np.empty_like(positive)
    for j in range(m):
        inverse[j, positive[j]] = np.arange(n)
    actions = np.concatenate([positive, inverse])

    raw = Path(str(prefix) + ".weighted_edges").read_bytes()
    en, em, ec = struct.unpack("<iii", raw[:12])
    assert (en, em, ec) == (n, 2 * m, 12)
    seeds = np.frombuffer(raw, offset=12, count=ec, dtype="<i4")
    assert seeds.tolist() == SEED_NODES
    edges = np.frombuffer(raw, offset=12 + 4 * ec, dtype="<i4").reshape(n, 2 * m)
    representative_header = np.fromfile(str(prefix) + ".representatives", dtype="<i4", count=3)
    base_weight = int(representative_header[2])

    raw = Path(str(prefix) + ".slp").read_bytes()
    magic, leaves, count = struct.unpack("<QQQ", raw[:24])
    assert magic == 0x515750534C503032 and leaves == 12
    dtype = np.dtype([("a", "<i4"), ("b", "<i4"), ("length", "<u8"), ("parity", "<i4")])
    slp = np.frombuffer(raw[24:], dtype=dtype)
    assert len(slp) == count
    roots = []
    for word in QUERIES:
        state = 0
        expression = [base_weight]
        for letter in word:
            generator = letter - 1 if letter > 0 else m - letter - 1
            expression.append(int(edges[state, generator]))
            state = int(actions[generator, state])
        assert state == 0, ("The supposed based tangent path does not close", word)
        expression.append(-base_weight)
        roots.append(expression)

    needed = {abs(x) for expression in roots for x in expression if x}
    pending = list(needed)
    while pending:
        node = pending.pop()
        for child in [int(slp[node]["a"]), int(slp[node]["b"])]:
            if child and abs(child) not in needed:
                needed.add(abs(child))
                pending.append(abs(child))
    for node in needed:
        if node > 12:
            assert abs(int(slp[node]["a"])) < node
            assert abs(int(slp[node]["b"])) < node

    source_values = np.load(HERE / "twelve_actual_hl_values.npz")["records"]
    bit_positions = np.arange(27, dtype=np.uint32)

    def matrix(value):
        packed = value["matrix"]
        return (
            ((packed[:27, None] >> bit_positions) & 1)
            | (((packed[27:, None] >> bit_positions) & 1) << 1)
        ).astype(np.uint8)

    matrices = [matrix(value) for value in source_values]
    origin = matrices[0]
    generators = matrices[1:]
    eye = np.eye(27, dtype=np.uint8)
    values = {0: eye}
    for i, generator in enumerate(generators, 1):
        assert np.array_equal(field.mm(generator, generator), eye)
        values[i] = values[-i] = generator
    for node in sorted(needed):
        if node <= 12:
            continue
        a, b = int(slp[node]["a"]), int(slp[node]["b"])
        values[node] = field.mm(values[a], values[b])
        values[-node] = field.mm(values[-b], values[-a])

    output = []
    result_rows = []
    for word, expression in zip(QUERIES, roots):
        value = eye
        for node in expression:
            value = field.mm(value, values[node])
        output.append(value)
        square = field.mm(value, value)
        assert np.array_equal(square, eye)
        origin_commutes = np.array_equal(field.mm(value, origin), field.mm(origin, value))
        l7 = generators[SEED_NODES.index(17)]
        l12 = generators[SEED_NODES.index(13)]
        l7_commutes = np.array_equal(field.mm(value, l7), field.mm(l7, value))
        l12_commutes = np.array_equal(field.mm(value, l12), field.mm(l12, value))
        assert origin_commutes and l7_commutes
        result_rows.append(
            {
                "signed_one_based_word": word,
                "seed_SLP_factors": expression,
                "matrix_square_is_one": True,
                "commutes_origin": bool(origin_commutes),
                "commutes_node17_L7": bool(l7_commutes),
                "commutes_node13_L12": bool(l12_commutes),
            }
        )
    assert not result_rows[0]["commutes_node13_L12"]
    np.savez_compressed(
        HERE / "cech_extra_tangents.npz",
        matrices27=np.array(output),
        source_matrices27=np.array(matrices),
        queries=np.array(QUERIES),
    )

    result = {
        "verified": True,
        "scope": "Actual source rewrites and matrices modulo physical T4; geometry of tangent placement is independently certified.",
        "marked_source_objects": n,
        "source_arrows": m,
        "input_relations": nrel,
        "seed_node_indices_zero_based": SEED_NODES,
        "weighted_SLP_nodes": count,
        "used_SLP_nodes": len(needed),
        "queries": result_rows,
        "checks_are_in_one_actual_pencil_dictionary": True,
        "elapsed_seconds": time.time() - started,
    }
    (HERE / "cech_extra_tangents.json").write_text(json.dumps(result, indent=2) + "\n")
    compact = {
        "leaves": SEED_NODES,
        "nodes": [
            [node, int(slp[node]["a"]), int(slp[node]["b"])] for node in sorted(needed) if node > 12
        ],
        "expressions": roots,
    }
    (HERE / "cech_extra_tangents_slp.json").write_text(
        json.dumps(compact, separators=(",", ":")) + "\n"
    )
    print("PASS: eight based tangent values replayed; first breaks the extra L12 centralizer.")


if __name__ == "__main__":
    main()
