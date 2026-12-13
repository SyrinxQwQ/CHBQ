#!/usr/bin/env python3
"""Independent exact 27-dimensional check of the unique preview Fi22 fit.

All word relations are checked projectively, with their scalar recorded.
This is a model/candidate-word certificate, not an abstract upper bound.
"""

from pathlib import Path
from collections import deque, Counter
import json, sys, time
import numpy as np

D = Path(__file__).resolve().parent
BASE = D.parents[1]
sys.path.insert(0, str(BASE / "ten_c/finite"))
import e6_finite_model as m

tags = ["a", "b1", "c1", "d1", "b2", "c2", "d2", "b3", "c3"]
raw = np.load(BASE / "ten_c/finite/k4_fourteen_generators.npz")["tuples"][0]
orbit = np.load(D / "fi22_tuple_fit_orbit.npz")["orbit"]
pg = np.load(D / "fi22_tuple_permutations.npz")["permutations"]
rp = np.load(D / "fi22_all_root_permutations.npy")
ids = (
    np.array(json.loads((D / "fi22_tuple_rho_v2_inputs.json").read_text())["records"][0]["ids"]) - 1
)
xs = {i + 1: orbit[j] for i, j in enumerate(ids)}
rho = m.mm(orbit[1721], orbit[3105])
xs[11] = rho
rhoinv = m.inverse(rho)
assert np.array_equal(m.power(rho, 3), m.I)
start = time.monotonic()


def word(w, t):
    ans = m.I.copy()
    for i in w:
        ans = m.mm(ans, t[abs(i)] if i > 0 else m.inverse(t[abs(i)]))
    return ans


def red(w):
    out = []
    for j in w:
        if out and out[-1] == j:
            out.pop()
        else:
            out.append(j)
    return out


prespath = D / "preview_seventh_keep.json"
pres = json.loads(prespath.read_text())
scalars = [m.scalar(word(w, xs)) for w in pres["relators"]]
assert all(s in [1, 2, 3] for s in scalars)
print(
    "PASS all",
    len(scalars),
    "original relations, scalar counts",
    dict(Counter(scalars)),
    flush=True,
)

near = {
    1: xs[8],
    2: xs[6],
    3: word([-11, 9, 11], xs),
    4: xs[1],
    5: xs[7],
    6: word([7, -11, 10, 11, 7], xs),
    7: xs[2],
    8: xs[4],
    9: word([3, 4, 3], xs),
    10: xs[5],
    11: rho,
}
assert all(np.array_equal(near[i + 1], raw[i]) for i in range(8))
assert np.array_equal(near[9], orbit[69])
nearpath = D / "preview_y332_keep.json"
nearrels = json.loads(nearpath.read_text())["relators"]
nearscalars = [m.scalar(word(w, near)) for w in nearrels]
assert all(s in [1, 2, 3] for s in nearscalars)
u = [8, 1, 5, 2, 1, 8]
um = word(u, near)
assert np.array_equal(m.mm(um, um), m.I)
assert np.array_equal(m.mm(m.mm(um, near[9]), um), raw[8])
print(
    "PASS near-Y coordinates and six-letter rebase, all", len(nearrels), "new relations", flush=True
)
spider_word = [1, 2, 3, 1, 5, 6, 1, 8, 9]
spider = word(spider_word, dict(enumerate(raw[:9], 1)))
assert m.scalar(m.power(spider, 10)) == 3
assert np.array_equal(m.power(spider, 30), m.I)
print(
    "STRICT OBSTRUCTION: standard spider^10=omega^2 I, while every source relation is I", flush=True
)

# Independently identify the GAP rho permutation with this 27-matrix.
lookup = {g.tobytes(): i for i, g in enumerate(orbit)}
p = np.array(json.loads((D / "fi22_tuple_rho_v2_solutions.json").read_text())["answers"][0][1]) - 1
for i, g in enumerate(orbit):
    assert lookup[m.mm(m.mm(rhoinv, g), rho).tobytes()] == p[i]
print("PASS all3510 rho conjugations against the independent permutation search", flush=True)


def rootwords(gens, seed_ids):
    parent = {int(i): (None, j + 1) for j, i in enumerate(seed_ids)}
    q = deque(parent)
    while q:
        i = q.popleft()
        for j, g in enumerate(gens):
            k = int(g[i])
            if k not in parent:
                parent[k] = (i, j + 1)
                q.append(k)
    assert len(parent) == 3510

    def at(i):
        h = []
        while parent[i][0] is not None:
            i, j = parent[i]
            h.append(j)
        return h + [parent[i][1]] + h[::-1]

    return at


stdids = [lookup[g.tobytes()] for g in raw[:9]]
stdword = rootwords(pg, stdids)
oldword = rootwords(rp[ids], ids)
standard = {j + 1: g for j, g in enumerate(raw[:9])}
standard_words = {str(j + 1): stdword(int(i)) for j, i in enumerate(ids)}
for k, w in standard_words.items():
    assert np.array_equal(word(w, standard), xs[int(k)])

rootpairs = [[1721, 3105], [3105, 3141], [3141, 1721]]
stdcandidates = [red(stdword(a) + stdword(b)) for a, b in rootpairs]
oldcandidates = [red(oldword(a) + oldword(b)) for a, b in rootpairs]
hstd = json.loads((D / "fi22_rho_short_conjugator.json").read_text())["conjugator_word"]
hold = json.loads((D / "fi22_rho_short_original_ten.json").read_text())["conjugator_word"]
stdcandidates.append(red(hstd + [1, 2] + hstd[::-1]))
oldcandidates.append(red(hold + [8, 6] + hold[::-1]))
for w in stdcandidates:
    assert np.array_equal(word(w, standard), rho)
for w in oldcandidates:
    assert np.array_equal(word(w, xs), rho)
sw = min(stdcandidates, key=lambda w: (len(w), w))
ow = min(oldcandidates, key=lambda w: (len(w), w))
out = {
    "verified": True,
    "scope": "Exact finite projective representation of the preview presentation and candidate rewriting words. No geometric upper bound is inferred.",
    "fixed_standard_labels": tags,
    "old_root_indices_zero_based": ids.tolist(),
    "rho_root_pair_zero_based": [1721, 3105],
    "rho_has_exact_27_order3": True,
    "standard_spider_word": spider_word,
    "standard_spider_power10_scalar": 3,
    "standard_spider_power30_identity": True,
    "spider_power10_not_a_consequence_of_current_relators": True,
    "all_original_relators_projective_identity": True,
    "original_relator_scalars": scalars,
    "all_nearY_relators_projective_identity": True,
    "nearY_relator_scalars": nearscalars,
    "rho_conjugations_independently_checked": 3510,
    "rebase_word_in_nearY_first8": u,
    "rebase_word_labels": [tags[i - 1] for i in u],
    "old_ten_words_in_standard9": standard_words,
    "rho_standard9_word": sw,
    "rho_standard9_labels": [tags[j - 1] for j in sw],
    "rho_old10_word": ow,
    "rho_standard9_length": len(sw),
    "rho_old10_length": len(ow),
    "seconds": time.monotonic() - start,
}
(D / "fi22_full_fit_certificate.json").write_text(json.dumps(out, indent=2) + "\n")
np.savez_compressed(
    D / "fi22_full_fit_matrices.npz",
    old11=np.array([xs[i] for i in range(1, 12)]),
    near11=np.array([near[i] for i in range(1, 12)]),
    standard9=raw[:9],
)
print("rho standard9 length", len(sw), "old10 length", len(ow), flush=True)
print("rho old10 word", ow, flush=True)
print("old x5 standard9 word", standard_words["5"], flush=True)
print("seconds", out["seconds"], flush=True)
