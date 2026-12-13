"""Row operations and restrictions over F4 in the basis (1, omega)."""

from pathlib import Path
import json
import numpy as np


def read(name):
    return json.loads(Path(name).read_bytes())


mul = np.array([[0, 0, 0, 0], [0, 1, 2, 3], [0, 2, 3, 1], [0, 3, 1, 2]], dtype=np.uint8)
inv = np.array([0, 1, 3, 2])


def mm(a, b):
    return np.bitwise_xor.reduce(mul[a[:, :, None], b[None, :, :]], axis=1)


def pivot(a):
    a = a.copy()
    p = []
    for col in range(a.shape[1]):
        r = len(p)
        good = np.flatnonzero(a[r:, col])
        if len(good):
            j = r + good[0]
            a[[r, j]] = a[[j, r]]
            v = mul[a[r], inv[a[r, col]]]
            a ^= mul[a[:, col, None], v[None, :]]
            a[r] = v
            p.append(col)
    return p, a


def inverse(a):
    return pivot(np.column_stack((a, eye(len(a)))))[1][:, len(a) :]


def rank(a):
    return len(pivot(a)[0])


def eye(n):
    return np.eye(n, dtype=np.uint8)


def restrict(a, E):
    idx = pivot(E.T)[0]
    val = mm(inverse(E[idx]), mm(a, E)[idx])
    assert np.array_equal(mm(E, val), mm(a, E))
    return val


def space(gens, name):
    N = gens[name] ^ eye(27)
    E = N[:, pivot(N)[0]]
    assert E.shape == (27, 6) and not np.any(mm(N, N))
    return E


def product(tab, word):
    z = eye(len(tab[word[0]]))
    for k in word:
        z = mm(z, tab[k])
    return z


def scalar(x):
    v = x[0, 0]
    assert v and np.array_equal(x, v * eye(len(x)))
    return int(v)


def parent():
    data = read("group/parent_prym_six_input.json")
    gens = dict(
        zip(data["old14_labels"], np.array(data["old14_matrices27"], dtype=np.uint8), strict=True)
    )
    return data, gens
