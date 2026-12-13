#!/usr/bin/env python3
"""Independent exact binding audit for the finite central source verifier.

This verifies typed source paths symbolically over F3, not by assuming their
central values. It also binds all local power kinds to the original TC input.
It does not replace the complete finite 4.G source-cell evaluation.
"""

from pathlib import Path
import json
import struct
import time

import numpy as np

D = Path(__file__).resolve().parent
Q = D.parents[1]
C = Q / "chart"
started = time.monotonic()
N = 177144


def read_i32(f, count):
    z = np.frombuffer(f.read(4 * count), dtype="<i4")
    assert len(z) == count
    return z


def inverse_word(w):
    return [-x for x in reversed(w)]


def free_reduce(w):
    out = []
    for x in w:
        if out and out[-1] == -x:
            out.pop()
        else:
            out.append(int(x))
    return out


def inverse_f3(a):
    z = np.concatenate((a.copy(), np.eye(11, dtype=np.int64)), axis=1)
    for j in range(11):
        k = j + int(np.flatnonzero(z[j:, j])[0])
        z[[j, k]] = z[[k, j]]
        z[j] = z[j] * z[j, j] % 3
        for k in range(11):
            if k != j:
                z[k] = (z[k] - z[k, j] * z[j]) % 3
    assert np.array_equal(z[:, :11], np.eye(11, dtype=np.int64))
    return z[:, 11:]


source = C / "marked_kernel/relative_full_base27050_special.bin"
with source.open("rb") as f:
    assert struct.unpack("<3I", f.read(12)) == (N, 16, 248)
    action = read_i32(f, N * 16).reshape(16, N)
    original_words = []
    for _ in range(248):
        (length,) = struct.unpack("<I", f.read(4))
        original_words.append(read_i32(f, length).tolist())
    assert not f.read()

with (C / "weighted_replay/full_relation_comparison_grammar.bin").open("rb") as f:
    assert struct.unpack("<3I", f.read(12)) == (16, 721, 248)
    nodes = read_i32(f, 1442).reshape(721, 2)
    old_comparisons = read_i32(f, 496).reshape(248, 2)
    assert not f.read()

with (D / "full_tensor_grammar.bin").open("rb") as f:
    magic, n, m, nr, request_count, prefix_count, dim, ncode, reserved = struct.unpack(
        "<8s8I", f.read(40)
    )
    assert (magic, n, m, nr, dim, ncode, reserved) == (b"Q10TGRA1", N, 16, 248, 11, 3**11, 0)
    requests = read_i32(f, 4 * request_count).reshape(request_count, 4)
    comparisons = read_i32(f, 496).reshape(248, 2)
    local = read_i32(f, 48).reshape(16, 3)
    prefixes = (
        np.frombuffer(f.read(prefix_count * 121), dtype="u1")
        .reshape(prefix_count, 11, 11)
        .astype(np.int64)
    )
    states = np.frombuffer(f.read(N * 11), dtype="u1").reshape(N, 11).astype(np.int64)
    lookup = read_i32(f, ncode)
    assert not f.read()

raw = np.load(C / "relative11_model.npz")
expected_states = raw["states"].copy()
expected_states[[0, 27050]] = expected_states[[27050, 0]]
assert np.array_equal(states, expected_states)
generators = raw["generators"].astype(np.int64)
generators = np.array([(a @ a) % 3 for a in generators])
identity = np.eye(11, dtype=np.int64)
zeta = np.array([0, 0, 0, 0, 0, 1, 2, 0, 0, 2, 1], dtype=np.int64)
for g, table in zip(generators, action):
    assert np.array_equal((states @ g.T) % 3, states[table])
    assert np.array_equal(g @ zeta % 3, zeta)
assert np.array_equal(lookup[states @ (3 ** np.arange(11))], np.arange(N))
assert np.count_nonzero(lookup < 0) == 3

words = [[]] + [[i] for i in range(1, 17)]
matrices = [identity] + list(generators)
inverses = [identity] + [inverse_f3(a) for a in generators]


def word(t):
    return words[t] if t >= 0 else inverse_word(words[-t])


def matrix(t):
    return matrices[t] if t >= 0 else inverses[-t]


for i, (a, b) in enumerate(nodes[17:], 17):
    a, b = int(a), int(b)
    assert abs(a) < i and abs(b) < i
    words.append(free_reduce(word(a) + word(b)))
    matrices.append(matrix(b) @ matrix(a) % 3)
    inverses.append(inverse_f3(matrices[-1]))
for g in range(1, 17):
    for power in (2, 3):
        words.append([g] * power)
        matrices.append(np.linalg.matrix_power(matrices[g], power) % 3)
        inverses.append(inverse_f3(matrices[-1]))


def typed_word(t):
    if not t:
        return []
    orig = int(requests[abs(t), 0])
    return word(orig if t > 0 else -orig)


def endpoints(t):
    if not t:
        return identity, identity
    orig, pref, _, _ = requests[abs(t)]
    start = prefixes[pref]
    finish = matrices[orig] @ start % 3
    return (start, finish) if t > 0 else (finish, start)


for i, (orig, pref, a, b) in enumerate(requests[1:], 1):
    orig, a, b = int(orig), int(a), int(b)
    assert abs(a) < i and abs(b) < i
    if orig <= 16:
        assert a == b == 0
        continue
    start_a, finish_a = endpoints(a)
    start_b, finish_b = endpoints(b)
    assert np.array_equal(start_a, prefixes[pref])
    assert np.array_equal(finish_a, start_b)
    assert np.array_equal(finish_b, matrices[orig] @ prefixes[pref] % 3)
    assert free_reduce(typed_word(a) + typed_word(b)) == words[orig]

for kind, ((a, b), (old_a, old_b)) in enumerate(zip(comparisons, old_comparisons)):
    assert free_reduce(typed_word(a) + inverse_word(typed_word(b))) == free_reduce(
        original_words[kind]
    )
    assert typed_word(a) == word(int(old_a)) and typed_word(b) == word(int(old_b))
    start_a, finish_a = endpoints(a)
    start_b, finish_b = endpoints(b)
    assert np.array_equal(start_a, identity) and np.array_equal(start_b, identity)
    assert np.array_equal(finish_a, finish_b)
for g, row in enumerate(local, 1):
    for power, t in enumerate(row, 1):
        assert typed_word(t) == [g] * power
        assert np.array_equal(endpoints(t)[0], identity)

special = np.fromfile(str(source) + ".special", dtype="u1").reshape(16, N)
assert np.all(special <= 1)
expected_powers = np.where(special, 1, np.where(action == np.arange(N), 2, 3))
lp = np.load(Q / "roots/normal_center_local_power_full.npz")
assert np.array_equal(expected_powers, lp["valid_power"])
assert np.all(np.count_nonzero(special, axis=1) == 6)
assert np.all(lp["normal_bits"][expected_powers != 1] == 0)
assert np.all(lp["normal_bits"][expected_powers == 1] != 0)

with (D / "full_geometric_cochain.bin").open("rb") as f:
    assert struct.unpack("<4Q", f.read(32)) == (0x5147454F434F4348, 296, N, 2)
    cells = np.frombuffer(f.read(), dtype="u1").reshape(296, N)
assert np.all(cells[:248] < 4)
pair_table = np.load(Q / "roots/normal_center_pair_full_refined.npz")["normal_bits"]
assert np.array_equal(cells[:120], (pair_table & 3) ^ ((pair_table >> 2) * 3))
triangle_table = np.load(Q / "roots/normal_geometry_all_triangles.npz")["central_codes"]
assert np.array_equal(cells[120:230], triangle_table)
full_table = np.load(Q / "relations/normal_geometry_all18_cocycle_tables.npy").copy()
full_table[:, [0, 27050]] = full_table[:, [27050, 0]]
assert np.array_equal(cells[230:248], full_table)
normal_a = (lp["normal_bits"] & 3) ^ ((lp["normal_bits"] >> 2) * 3)
for g in range(16):
    for power in (1, 2, 3):
        actual = cells[248 + 3 * g + power - 1]
        valid = expected_powers[g] == power
        assert np.all(actual[~valid] == 255)
        assert np.array_equal(actual[valid], normal_a[g, valid])
assert np.count_nonzero(cells != 255) == 264 * N

with (C / "weighted_replay/complete.representatives").open("rb") as f:
    representatives_header = struct.unpack("<3i", f.read(12))
geometry_replay = json.loads((D / "full_geometric_replay.json").read_text())
assert representatives_header[0] == N
assert representatives_header[2] == geometry_replay["base_conjugator_word"] == -42793
with (D / "full_geometric_replay.edge_corrections.bin").open("rb") as f:
    assert struct.unpack("<4Q", f.read(32)) == (
        0x5147454F45444745,
        N,
        32,
        geometry_replay["base_conjugator_defect"],
    )
    edge_corrections = np.frombuffer(f.read(), dtype="u1")
assert len(edge_corrections) == 32 * N and np.all(edge_corrections < 4)
assert [int(np.count_nonzero(edge_corrections == c)) for c in range(4)] == geometry_replay[
    "edge_histogram"
]
finite_gate = json.loads((D / "exterior_full_slp.json").read_text())
assert finite_gate["complete"] and finite_gate["all_event_central_values_match"]
assert not finite_gate["mismatches"]
assert finite_gate["event_histogram"] == geometry_replay["event_histogram"]

out = {
    "verified": True,
    "symbolic_typed_requests": request_count - 1,
    "symbolic_product_endpoint_and_word_checks": int(np.count_nonzero(requests[:, 0] > 16)),
    "original_signed_source_relators": 248,
    "local_power_paths": 48,
    "full_mark_action_instances": 16 * N,
    "all16_actions_fix_radical_zeta": True,
    "all_local_power_kinds_match_original_input": True,
    "power_counts": {str(p): int(np.count_nonzero(expected_powers == p)) for p in (1, 2, 3)},
    "special_cells_per_HL_generator": 6,
    "all_special_cells_have_their_geometric_A_defect": True,
    "ordinary_and_moving_power_defects_are_zero": True,
    "all_source_geometric_table_entries_rebound": 248 * N,
    "only_full18_table_required_old_to_TC_state_swap": True,
    "base_conjugator_word": -42793,
    "complete_finite_SLP_gate_already_passed": True,
    "seconds": time.monotonic() - started,
    "scope": "Complete symbolic binding of signed typed paths and applicable local kinds. The full finite source-cell verification is a separate calculation; no central equality is inferred from these binding checks.",
}
(D / "final_tensor_logic_audit.json").write_text(json.dumps(out, indent=2) + "\n")
print(json.dumps(out, indent=2))
