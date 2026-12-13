#!/usr/bin/env python3
"""Specialize the704-node comparison grammar to one source mark.

Every subpath records its actual relative source via an exact11x11 F3
matrix. This avoids accidentally evaluating a right factor at the original
mark. Negative paths are inverted at their inverse destination. All signed
source words and all16 mark action tables are checked in full.
"""

from pathlib import Path
import json, struct
import numpy as np

D = Path(__file__).resolve().parent
Q = D.parents[1]
C = Q / "chart"
N = 177144
path = C / "weighted_replay/full_relation_comparison_grammar.bin"
with path.open("rb") as f:
    m, nn, nr = struct.unpack("<3I", f.read(12))
    nodes = np.frombuffer(f.read(8 * nn), dtype="<i4").reshape(-1, 2)
    comps = np.frombuffer(f.read(8 * nr), dtype="<i4").reshape(-1, 2)
    assert not f.read()
assert (m, nn, nr) == (16, 721, 248)
with (C / "marked_kernel/relative_full_base27050_special.bin").open("rb") as f:
    n, mm, rr = struct.unpack("<3I", f.read(12))
    assert (n, mm, rr) == (N, m, nr)
    actions = np.frombuffer(f.read(4 * n * m), dtype="<i4").reshape(m, n)
    originals = []
    for _ in range(nr):
        k = struct.unpack("<I", f.read(4))[0]
        originals.append(np.frombuffer(f.read(4 * k), dtype="<i4").tolist())
raw = np.load(C / "relative11_model.npz")
states = raw["states"].astype(np.int16)
states[[0, 27050]] = states[[27050, 0]]
gens = raw["generators"].astype(np.int16)
gens = np.array([(g @ g) % 3 for g in gens], dtype=np.int16)
assert all(np.array_equal((states @ g.T) % 3, states[actions[i]]) for i, g in enumerate(gens))
I = np.eye(11, dtype=np.int16)


def inverse(a):
    z = np.column_stack([a.copy(), I])
    k = 11
    for j in range(k):
        ix = np.flatnonzero(z[j:, j])
        assert len(ix)
        q = j + int(ix[0])
        z[[j, q]] = z[[q, j]]
        z[j] = z[j] * int(z[j, j]) % 3
        for i in range(k):
            if i != j:
                z[i] = (z[i] - z[i, j] * z[j]) % 3
    assert np.array_equal(z[:, :11], I)
    return z[:, 11:]


def free(v):
    out = []
    for t in v:
        if out and out[-1] == -t:
            out.pop()
        else:
            out.append(int(t))
    return out


def wi(w):
    return [-t for t in w[::-1]]


mat = [I] + list(gens)
imat = [I] + [inverse(g) for g in gens]
words = [[]] + [[i] for i in range(1, 17)]


def pm(i):
    return imat[-i] if i < 0 else mat[i]


def pw(i):
    return wi(words[-i]) if i < 0 else words[i]


for i in range(17, nn):
    a, b = map(int, nodes[i])
    assert abs(a) < i and abs(b) < i
    mat.append(pm(b) @ pm(a) % 3)
    imat.append(inverse(mat[-1]))
    words.append(free(pw(a) + pw(b)))
for i, (a, b) in enumerate(comps):
    assert free(pw(int(a)) + wi(pw(int(b)))) == free(originals[i])
    assert np.array_equal(pm(int(a)), pm(int(b)))
# Add g^2 and g^3 so all applicable local powers use this same typed DAG.
local = []
for g in range(1, 17):
    square = len(mat)
    mat.append(mat[g] @ mat[g] % 3)
    imat.append(inverse(mat[-1]))
    words.append([g, g])
    nodes = np.vstack([nodes, [g, g]])
    cube = len(mat)
    mat.append(mat[g] @ mat[square] % 3)
    imat.append(inverse(mat[-1]))
    words.append([g, g, g])
    nodes = np.vstack([nodes, [square, g]])
    local.append([g, square, cube])
prefixes = [I]
prefix_index = {I.astype("u1").tobytes(): 0}


def prefix_id(a):
    k = a.astype("u1").tobytes()
    if k not in prefix_index:
        prefix_index[k] = len(prefixes)
        prefixes.append(a)
    return prefix_index[k]


requests = [(0, 0, 0, 0)]
memo = {}
comparison_requests = []


def signed(t, pref):
    if not t:
        return 0
    if t < 0:
        return -request(-t, imat[-t] @ pref % 3)
    return request(t, pref)


def request(i, pref):
    pi = prefix_id(pref)
    key = (i, pi)
    if key in memo:
        return memo[key]
    if i <= 16:
        a = b = 0
    else:
        aa, bb = map(int, nodes[i])
        a = signed(aa, pref)
        b = signed(bb, pm(aa) @ pref % 3)
    idx = len(requests)
    requests.append((i, pi, a, b))
    memo[key] = idx
    return idx


for a, b in comps:
    comparison_requests.append([signed(int(a), I), signed(int(b), I)])
local_requests = [[signed(t, I) for t in row] for row in local]
uses = np.zeros(len(requests), dtype=np.int32)
for i, p, a, b in requests:
    if i > 16:
        uses[abs(a)] += 1
        uses[abs(b)] += 1
checks = [[] for _ in requests]
for kind, (a, b) in enumerate(comparison_requests):
    uses[abs(a)] += 1
    uses[abs(b)] += 1
    checks[max(abs(a), abs(b))].append([kind, a, b])
for g, row in enumerate(local_requests):
    for k, a in enumerate(row, 1):
        uses[abs(a)] += 1
        checks[abs(a)].append([248 + 3 * g + k - 1, a, 0])
active = 0
peak = 0
tmp = uses.copy()
for ix, rec in enumerate(requests):
    if ix:
        active += 1
        peak = max(peak, active)
    i, p, a, b = rec
    for t in [a, b] if i > 16 else []:
        if t and (tmp.__setitem__(abs(t), tmp[abs(t)] - 1) or tmp[abs(t)] == 0):
            active -= 1
    for k, a, b in checks[ix]:
        for t in (a, b):
            if t and (tmp.__setitem__(abs(t), tmp[abs(t)] - 1) or tmp[abs(t)] == 0):
                active -= 1
assert active == 0
codes = (states * (3 ** np.arange(11, dtype=np.int64))).sum(axis=1)
lookup = np.full(3**11, -1, dtype=np.int32)
lookup[codes] = np.arange(N)
assert np.count_nonzero(lookup < 0) == 3
binary = D / "full_tensor_grammar.bin"
with binary.open("wb") as f:
    f.write(
        struct.pack("<8s8I", b"Q10TGRA1", N, 16, 248, len(requests), len(prefixes), 11, 3**11, 0)
    )
    f.write(np.array(requests, dtype="<i4").tobytes())
    f.write(np.array(comparison_requests, dtype="<i4").tobytes())
    f.write(np.array(local_requests, dtype="<i4").tobytes())
    f.write(np.array(prefixes, dtype="u1").tobytes())
    f.write(states.astype("u1").tobytes())
    f.write(lookup.astype("<i4").tobytes())
info = {
    "verified": True,
    "source_original_signed_words_checked": 248,
    "all16_mark_actions_checked": True,
    "mark_order": "TC renumbering0/27050",
    "original_internal_nodes": 704,
    "source_mark_specialized_requests": len(requests) - 1,
    "leaf_requests": sum(1 for x in requests if 0 < x[0] <= 16),
    "tensor_products_per_source_mark": sum(x[0] > 16 for x in requests),
    "relative_prefix_matrices": len(prefixes),
    "peak_live_value_buffers_per_mark": peak,
    "all_source_and_local_requests": 248 + 48,
    "only16_local_checks_applicable_per_mark": True,
    "binary_bytes": binary.stat().st_size,
    "scope": "Exact dependency and source-state specialization only; no finite central equality is asserted.",
}
(D / "full_tensor_grammar.json").write_text(json.dumps(info, indent=2) + "\n")
print(json.dumps(info, indent=2))
