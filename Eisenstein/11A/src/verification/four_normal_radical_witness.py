"""Proposition 23. The radical and the exterior cube of the unitary module."""

from itertools import combinations, permutations
import numpy as np
from unitary import (
    read,
    parent,
    space,
    restrict,
    rank,
    eye,
    mm,
    inverse,
    product,
    scalar,
    pivot,
    mul,
    inv,
)

X, gens = parent()
U = read("group/parent_prym_six.json")
Q = read("group/q222_kernel_word.json")
assert len(Q["kernel_word"]) == 35
E = space(gens, "d1")
short = mm(gens["b1"], gens["s"])
L = {k: list(gens.values())[i] for k, i in zip(U["labels"], X["common_Q9_old14_indices"])}
long = product(L, Q["kernel_word"])
for elt in (short, long):
    assert scalar(restrict(elt, E)) == 1 and rank(elt ^ eye(27)) == rank(elt ^ gens["d1"]) == 10
    print("radical", scalar(restrict(elt, E)), rank(elt ^ eye(27)), rank(elt ^ gens["d1"]))
J = gens["d1"]
N = J ^ eye(27)
W = E
K = [k for k, g in gens.items() if k != "d1" and np.array_equal(mm(g, J), mm(J, g))]
assert len(K) == 12
piv, h = pivot(N)
free = [i for i in range(27) if i not in piv]
B = eye(27)[:, free].copy()
B[piv, :] = h[: len(piv), free]
assert not np.any(mm(N, B))
A = [gens[k] for k in K]
C = [restrict(g, W) for g in A]
D = [restrict(g, B) for g in A]


def exterior(g):
    T = np.array(list(combinations(range(6), 3)))
    out = np.zeros((20, 20), np.uint8)
    for p in permutations(range(3)):
        a = np.ones_like(out)
        for i, j in enumerate(p):
            a = mul[a, g[T[:, i, None], T[None, :, j]]]
        out ^= a
    return out


L = [exterior(g) for g in C]


# F4 rank of the algebra generated on the exterior cube
def closure(seed, action):
    first = seed.flatten()
    i = np.flatnonzero(first)[0]
    echelon = {i: mul[inv[first[i]], first]}
    cols = [seed]
    for z in cols:
        for g in action(z):
            v = g.flatten().copy()
            for i, w in echelon.items():
                if v[i]:
                    v ^= mul[v[i], w]
            inds = np.flatnonzero(v)
            if len(inds):
                i = inds[0]
                echelon[i] = mul[inv[v[i]], v]
                cols.append(g)
    return cols


alg = closure(eye(20), lambda z: (mm(g, z) for g in L))
print("Exterior action spans", len(alg), flush=True)
assert len(alg) == 400
seed = mm(short ^ eye(27), B)
assert rank(seed) > 0 and not np.any(mm(seed, W[free]))
assert not np.any(mm(N, seed))
basis = closure(seed, lambda z: (mm(g, mm(z, t)) for g, t in zip(A, D)))
assert len(basis) == 20
Ex = np.column_stack([v.flatten() for v in basis])
idx = pivot(Ex.T)[0]
pr = inverse(Ex[idx])
T = []
for g, t in zip(A, D):
    after = np.column_stack([mm(g, mm(z, t)).flatten() for z in basis])
    u = mm(pr, after[idx])
    assert np.array_equal(mm(Ex, u), after)
    assert np.all(u <= 1)
    T.append(u)
# Find an intertwiner without row reducing a 4800 x 400 system.
source = [eye(20)[:, 0:1]]
target = [eye(20)]
for v, q in zip(source, target):
    for a, b in zip(T, L):
        x = mm(a, v)
        if rank(np.hstack(source + [x])) > len(source):
            source.append(x)
            target.append(mm(b, q))
assert len(source) == 20
tr = inverse(np.hstack(source))
eq = []
for a, b in zip(T, L):
    z = mm(tr, mm(a, np.hstack(source)))
    for j in range(20):
        eq.append(
            mm(b, target[j])
            ^ np.bitwise_xor.reduce(mul[z[:, j, None, None], np.stack(target)], axis=0)
        )
piv, h = pivot(np.vstack(eq))
assert len(piv) == 19
(j,) = set(range(20)) - set(piv)
v = eye(20)[:, j : j + 1].copy()
v[piv, :] = h[: len(piv), j : j + 1]
R0 = mm(np.hstack([mm(q, v) for q in target]), tr)
assert rank(R0) == 20
assert all(np.array_equal(mm(R0, a), mm(b, R0)) for a, b in zip(T, L))
print("20 independent radical images, all 12 actions over F2, exterior cube verified.")
