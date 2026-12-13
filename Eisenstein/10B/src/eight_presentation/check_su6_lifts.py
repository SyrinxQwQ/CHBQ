#!/usr/bin/env python3
"""Exact F4 rank-one lifts of the D24 diagnostic PSU6(2) fit.

This diagnoses genuine central-cover obstructions to a proposed upper
bound. It does not establish geometric validity of preview relations.
"""

from pathlib import Path
import json, time, itertools
import numpy as np

P = Path(__file__).resolve().parent
t0 = time.monotonic()
data = json.loads((P / "preview_all249_short.json").read_text())
n = data["generators"]
rels = [list(map(abs, w)) for w in data["relators"]]
pairs = {}
for w in rels:
    if len(w) in (4, 6) and len(set(w)) == 2 and all(w[i] == w[i % 2] for i in range(len(w))):
        pairs[tuple(sorted(set(w)))] = len(w) // 2
axes = [1, 2, 3, 6, 7, 10]
H = np.array(
    [[0 if i == j or pairs.get(tuple(sorted((i, j)))) == 2 else 1 for j in axes] for i in axes],
    dtype=np.uint8,
)
assert all(tuple(sorted((i, j))) in pairs for i in axes for j in axes if i != j)
M = np.array([[0, 0, 0, 0], [0, 1, 2, 3], [0, 2, 3, 1], [0, 3, 1, 2]], dtype=np.uint8)
bar = np.array([0, 1, 3, 2], dtype=np.uint8)
I = np.eye(6, dtype=np.uint8)


def mm(A, B):
    return np.bitwise_xor.reduce(M[A[:, :, None], B[None, :, :]], axis=1)


def norm(v):
    return int(np.bitwise_xor.reduce(M[np.bitwise_xor.reduce(M[v[:, None], H], axis=0), bar[v]]))


vecs = []
for tup in itertools.product(range(4), repeat=6):
    if next((z for z in tup if z), 0) != 1:
        continue
    v = np.array(tup, dtype=np.uint8)
    if norm(v) == 0:
        vecs.append(v)
V = np.array(vecs, dtype=np.uint8)
assert len(V) == 693
where = {tuple(v): i for i, v in enumerate(V)}
hv = np.bitwise_xor.reduce(M[H[None, :, :], bar[V][:, None, :]], axis=2)
T = np.array([I ^ M[v[:, None], h[None, :]] for v, h in zip(V, hv)], dtype=np.uint8)
assert all(np.array_equal(mm(t, t), I) for t in T)
herm = np.bitwise_xor.reduce(M[hv[:, None, :], V[None, :, :]], axis=2)
commute = herm == 0
assignment = {g: where[tuple(I[i])] for i, g in enumerate(axes)}


def ev(w, ass):
    a = I
    for k in w:
        a = mm(a, T[ass[k]])
    return a


def scalar(a):
    z = int(a[0, 0])
    return z if z and np.array_equal(a, M[I, z]) else 0


supports = [set(w) for w in rels]
solutions = []
visited = 0


def rec(ass):
    global visited
    visited += 1
    for w, sup in zip(rels, supports):
        if sup.issubset(ass) and not scalar(ev(w, ass)):
            return
    if len(ass) == n:
        solutions.append(dict(ass))
        print(
            "SOLUTION",
            len(solutions),
            "VISITED",
            visited,
            "SECONDS",
            time.monotonic() - t0,
            flush=True,
        )
        return
    opts = []
    for j in range(1, n + 1):
        if j in ass:
            continue
        mask = np.ones(693, dtype=bool)
        for i, r in ass.items():
            m = pairs.get(tuple(sorted((i, j))))
            if m == 2:
                mask &= commute[r]
            elif m == 3:
                mask &= ~commute[r]
        candidates = np.flatnonzero(mask).tolist()
        opts.append((len(candidates), j, candidates))
    _, j, candidates = min(opts)
    for r in candidates:
        ass[j] = r
        rec(ass)
        del ass[j]


rec(assignment)
assert solutions
projective = json.loads((P / "projective_keep12.json").read_text())
out = {
    "verified_finite_lift": True,
    "diagnostic_only": True,
    "F4_convention": "0,1,alpha,alpha+1; alpha^2=alpha+1",
    "E6_axes": axes,
    "Hermitian_Gram": H.tolist(),
    "visited": visited,
    "solutions": [],
}
for sol in solutions:
    sc = [scalar(ev(w, sol)) for w in rels]
    proj = [scalar(ev(list(map(abs, w)), sol)) for w in projective["relators"]]
    out["solutions"].append(
        {
            "vectors": {str(g): V[i].tolist() for g, i in sol.items()},
            "affine_relator_scalar_counts": {str(k): sc.count(k) for k in sorted(set(sc))},
            "projective_relator_scalar_counts": {str(k): proj.count(k) for k in sorted(set(proj))},
            "nontrivial_affine_scalar_relators": [i for i, z in enumerate(sc) if z != 1],
            "nontrivial_projective_scalar_relators": [i for i, z in enumerate(proj) if z != 1],
        }
    )
out["seconds"] = time.monotonic() - t0
(P / "su6_lift_check.json").write_text(json.dumps(out, indent=2) + "\n")
sol = solutions[0]
cent = json.loads((P / "preview_all249_C1_centralizer.json").read_text())["centralizer_words"]
scalars = []
for w in cent:
    a = ev(w, sol)
    v = V[sol[1]]
    av = np.bitwise_xor.reduce(M[a, v[None, :]], axis=1)
    cs = [k for k in (1, 2, 3) if np.array_equal(av, M[k, v])]
    assert len(cs) == 1
    scalars.append(cs[0])
out["centralizer_normal_vector_scalars"] = scalars
(P / "su6_lift_check.json").write_text(json.dumps(out, indent=2) + "\n")


def gap_matrix(a):
    vals = ["Zero(GF(4))", "One(GF(4))", "Z(4)", "Z(4)^2"]
    return "[" + ",".join("[" + ",".join(vals[int(x)] for x in row) + "]" for row in a) + "]"


gap = "tt:=[" + ",".join(gap_matrix(T[sol[i]]) for i in range(1, n + 1)) + "];;\n"
gap += "GG:=Group(tt);; cw:=" + json.dumps(cent) + ";;\n"
gap += "CC:=Group(List(cw,w->Product(w,i->tt[i])));;\n"
gap += (
    'Print("SU_IMAGE_ORDER=",Size(GG),"\\n");\nPrint("RIBBON_CENTRALIZER_ORDER=",Size(CC),"\\n");\n'
)
gap += 'Print("RIBBON_CENTRALIZER_INDEX=",Index(GG,CC),"\\n");\nPrint("CENTER3_INCLUDED=",Z(4)*IdentityMat(6,GF(4)) in CC,"\\n");\nQUIT;\n'
(P / "su6_lift_orders.g").write_text(gap)
print(json.dumps(out), flush=True)
