"""At a known square T, solve the relations with two odd H blocks linearly."""

import argparse
from collections import Counter
import ctypes
from itertools import combinations, groupby, product
import json
from pathlib import Path

import numpy as np

from f4_module import BASIS, EYE, long, ns, power, rank, short
from f4_trivial_z import evaluate

NATIVE_KERNEL = None


def use_native_kernel(path):
    global NATIVE_KERNEL
    NATIVE_KERNEL = ctypes.CDLL(str(path.resolve())).ternary_nullspace
    u8 = np.ctypeslib.ndpointer(dtype=np.uint8, flags="C_CONTIGUOUS")
    NATIVE_KERNEL.argtypes = (u8, ctypes.c_int, ctypes.c_int, u8)
    NATIVE_KERNEL.restype = ctypes.c_int


def gf3_product(a, b):
    # Rank 676 bounds every integer sum below 2**24, so binary32 BLAS
    # accumulates these products exactly before reduction.
    if min(a.shape + b.shape) > 16 and a.shape[1] <= 676:
        exact = a.astype(np.float32) @ b.astype(np.float32)
        return exact.astype(np.int64) % 3
    return a @ b % 3


def matrix_rank(a):
    if NATIVE_KERNEL is None:
        return rank(a)
    m = np.ascontiguousarray(a % 3, dtype=np.uint8)
    null = np.zeros((m.shape[1], m.shape[1]), dtype=np.uint8)
    return m.shape[1] - NATIVE_KERNEL(m, m.shape[0], m.shape[1], null)


def invariant_form():
    q = np.zeros((78, 78), dtype=np.int64)
    q[:6, :6] = ns["FORM"]
    for root, i in ns["ROOT_INDEX"].items():
        q[i, ns["ROOT_INDEX"][tuple(-a for a in root)]] = -1
    form = BASIS.T @ q @ BASIS % 3
    centre = kernel(form)
    assert centre.shape == (26, 1)
    for roots, factory in ((ns["fixed"], long), (ns["paired"], short)):
        for root in roots:
            g = factory(root, 1)
            assert np.array_equal(g.T @ form @ g % 3, form) and np.array_equal(
                g @ centre % 3, centre
            )
    return form, centre[:, 0]


def odd_blocks(relators, how_many):
    for w in relators:
        j = next((i for i, x in enumerate(w) if abs(x) != 8), None)
        if j is None:
            continue
        w = w[j:] + w[:j]
        word = []
        for h, block in groupby(w, key=lambda x: abs(x) == 8):
            if h:
                n = sum(1 if x > 0 else -1 for x in block) % 6
                word.extend([8] * (n // 2) + [9] * (n % 2))
            else:
                word.extend(block)
        if word.count(9) == how_many:
            i = word.index(9)
            word = word[i:] + word[:i]
            parts = []
            for x in word:
                if x == 9:
                    parts.append([])
                else:
                    parts[-1].append(x)
            yield parts


def invert_word(word):
    return tuple(-x for x in reversed(word))


def word_value(word, table):
    result = EYE
    for t in word:
        result = result @ table[t] % 3
    return result


def kernel(mat):
    if NATIVE_KERNEL is not None:
        a = np.ascontiguousarray(mat % 3, dtype=np.uint8)
        buffer = np.zeros((a.shape[1], a.shape[1]), dtype=np.uint8)
        n = NATIVE_KERNEL(a, a.shape[0], a.shape[1], buffer)
        result = buffer[:n].T.astype(np.int64)
        assert not np.any(gf3_product(a, result))
        return result
    a = mat.copy() % 3
    pivots = []
    for j in range(a.shape[1]):
        n = len(pivots)
        rows = np.flatnonzero(a[n:, j])
        if len(rows) == 0:
            continue
        i = n + rows[0]
        a[[i, n]] = a[[n, i]]
        a[n] = a[n] * a[n, j] % 3
        a[n + 1 :] = (a[n + 1 :] - a[n + 1 :, j, None] * a[n]) % 3
        pivots.append(j)
    free = [i for i in range(a.shape[1]) if i not in pivots]
    res = np.zeros((a.shape[1], len(free)), dtype=np.int64)
    res[free, np.arange(len(free))] = 1
    for i, p in reversed(list(enumerate(pivots))):
        res[p] = -a[i, p + 1 :] @ res[p + 1 :] % 3
    assert not np.any(mat @ res % 3)
    return res


def same_ranks(U, V):
    changed = [not np.array_equal(u, v) for u, v in zip(U, V)]
    for yes, u, v in zip(changed, U, V):
        if yes and (
            np.trace(u) % 3 != np.trace(v) % 3
            or any(
                matrix_rank(power(u, i) - EYE) != matrix_rank(power(v, i) - EYE)
                for i in (1, 2, 3, 4)
            )
        ):
            return False
    for (a, A, x), (b, B, y) in combinations(zip(U, V, changed), 2):
        if not (x or y):
            continue
        ab = a @ b
        AB = A @ B
        if (
            np.trace(ab) % 3 != np.trace(AB) % 3
            or matrix_rank(ab - EYE) != matrix_rank(AB - EYE)
            or matrix_rank(a + b) != matrix_rank(A + B)
        ):
            return False
    return True


def axis_quick_check(U, V, axis_source, axis_target):
    for x, y in zip(axis_source, axis_target):
        for a, b in zip(U, V):
            ax = a @ x
            by = b @ y
            if np.trace(ax) % 3 != np.trace(by) % 3 or matrix_rank(ax - EYE) != matrix_rank(
                by - EYE
            ):
                return False
    return True


def intertwiner(U, V, initial=None):
    basis = None if initial is None else initial.reshape(-1, 676).T
    seen = set()
    for a, b in zip(U, V):
        if np.array_equal(a, EYE) and np.array_equal(b, EYE):
            continue
        marker = (a.tobytes(), b.tobytes())
        if marker in seen:
            continue
        seen.add(marker)
        if basis is None:
            matrix = (np.kron(EYE, a.T) - np.kron(b, EYE)) % 3
        else:
            vectors = basis.T.reshape(-1, 26, 26)
            matrix = ((vectors @ a - b @ vectors) % 3).reshape(-1, 676).T
        new = kernel(matrix)
        basis = new if basis is None else gf3_product(basis, new)
        if basis.shape[1] == 0:
            break
        vectors = basis.T.reshape(-1, 26, 26)
        if (
            rank(vectors.reshape(-1, 26)) < 26
            or rank(vectors.transpose(0, 2, 1).reshape(-1, 26)) < 26
        ):
            return np.empty((0, 26, 26), dtype=np.int64)
    return basis.T.reshape(-1, 26, 26)


def squares_basis(left, right, upper):
    a, b = upper
    left = left.astype(np.float32)
    right = right.astype(np.float32)
    products = left[a] @ right[b]
    cross = a != b
    products[cross] += left[b[cross]] @ right[a[cross]]
    return products.reshape(-1, 676).T.astype(np.int64)


def eval_quadratic_matrix_space(space, basis, upper):
    """Enumerate the rank-one symmetric points of a small homogenized slice."""
    good = np.flatnonzero(space[-1])
    if not len(good):
        return
    i = good[0]
    base = space[:, i] * space[-1, i] % 3
    kernel_columns = [j for j in range(space.shape[1]) if j != i]
    free = (space[:, kernel_columns] - base[:, None] * space[-1, kernel_columns]) % 3
    a, b = upper
    for co in product(range(3), repeat=free.shape[1]):
        observed = (base + free @ co) % 3
        quadratics = observed[: len(a)]
        linear = observed[len(a) : -1]
        if len(linear):
            if np.array_equal(linear[a] * linear[b] % 3, quadratics):
                yield np.einsum("i,ijk->jk", linear, basis) % 3
            continue
        diag = quadratics[a == b]
        if 2 in diag or 1 not in diag:
            continue
        # The symmetric rank-one factor is determined up to simultaneous sign.
        p = np.flatnonzero(diag == 1)[0]
        x = np.zeros(len(basis), dtype=np.int64)
        x[b[a == p]] = quadratics[a == p]
        x[a[b == p]] = quadratics[b == p]
        if np.array_equal(x[a] * x[b] % 3, quadratics):
            matrix = np.einsum("i,ijk->jk", x, basis) % 3
            yield matrix
            yield 2 * matrix % 3


def through_quadratics(basis, T, table, four_parts, max_dimension, form, centre):
    n = len(basis)
    upper = np.triu_indices(n)
    monomials = len(upper[0])
    m = squares_basis(basis, basis, upper)
    space = kernel(np.column_stack((m, np.zeros((676, n), dtype=np.int64), -T.ravel())))
    ti = table[-8]
    z = table[6]

    def add_constraint(eq):
        nonlocal space
        space = gf3_product(space, kernel(gf3_product(eq, space)))

    # H fixes the one-dimensional radical of the invariant form.
    add_constraint(
        np.column_stack((np.zeros((26, monomials), dtype=np.int64), (basis @ centre).T, -centre))
    )
    # For S=H^3, SZS=ZSZ in J.  This yields H T Z H T=Z H T Z.
    s_left = squares_basis(basis @ T @ z % 3, basis @ T % 3, upper)
    s_right = (z @ basis @ T @ z % 3).reshape(n, 676).T
    add_constraint(np.column_stack((s_left, -s_right, np.zeros(676, dtype=np.int64))))
    # Every F4 element preserves the quadratic form from folded E6.
    b_left = squares_basis(basis.transpose(0, 2, 1) @ form % 3, basis, upper)
    add_constraint(np.column_stack((b_left, np.zeros((676, n), dtype=np.int64), -form.ravel())))
    for piece in four_parts:
        if not np.any(space[-1]):
            return [], 0
        if space.shape[1] <= max_dimension + 1:
            return eval_quadratic_matrix_space(space, basis, upper), space.shape[1]
        u, v, w, x = (word_value(r, table) for r in piece)
        wi = word_value(invert_word(piece[2]), table)
        xi = word_value(invert_word(piece[3]), table)
        first = squares_basis(basis @ u % 3, basis @ v % 3, upper)
        second = squares_basis(((xi @ ti) % 3) @ basis @ wi @ ti % 3, basis, upper)
        eq = np.column_stack(((first - second) % 3, np.zeros((676, n + 1), dtype=np.int64)))
        add_constraint(eq)
    if not np.any(space[-1]):
        return [], 0
    if space.shape[1] <= max_dimension + 1:
        return eval_quadratic_matrix_space(space, basis, upper), space.shape[1]
    return None, space.shape[1]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("orbits", type=Path)
    p.add_argument("squares", type=Path)
    p.add_argument("presentation", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--max-dimension", type=int, default=8)
    p.add_argument("--native-kernel", type=Path)
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--end", type=int)
    p.add_argument("--quadratic", action="store_true")
    p.add_argument("--max-linear-for-quadratic", type=int, default=40)
    p.add_argument("--triple-node", type=Path)
    p.add_argument("--skip-z-one", action="store_true")
    p.add_argument("--axes", type=Path)
    p.add_argument("--indices-from", type=Path, nargs="+")
    opt = p.parse_args()
    if opt.native_kernel:
        use_native_kernel(opt.native_kernel)
    form, centre = invariant_form()
    orbits = np.load(opt.orbits)
    squares = np.load(opt.squares)
    axes = {}
    axes_incomplete = set()
    if opt.axes:
        afile = np.load(opt.axes)
        for i, x in zip(afile["squares"], afile["X"].astype(np.int64)):
            axes.setdefault(i, []).append(x)
        axes_incomplete = set(afile["unresolved"].tolist())
    rels = json.loads(opt.presentation.read_text())["relators"]
    pairs = [(tuple(u), invert_word(v) + (-8,)) for u, v in odd_blocks(rels, 2)]
    quad = list(odd_blocks(rels, 4))
    triple = json.loads(opt.triple_node.read_text())["words"] if opt.triple_node else None
    print("Transport pairs", len(pairs) + 2, flush=True)
    data = orbits["tuples"].astype(np.int64)
    outcomes = Counter()
    solutions = []
    unresolved = []
    square_indices = squares["indices"]
    matrix_squares = squares["T"]
    end = len(square_indices) if opt.end is None else min(opt.end, len(square_indices))
    indices = range(opt.start, end)
    if opt.indices_from:
        selected = {int(i) for path in opt.indices_from for i in np.load(path)["unresolved"]}
        indices = sorted(i for i in selected if opt.start <= i < end)
    for count, i in enumerate(indices):
        if count % 200 == 0:
            print("Progress", i, dict(outcomes), flush=True)
        j, T = square_indices[i], matrix_squares[i].astype(np.int64)
        table = {j: m for j, m in zip((3, 4, 5, 6, 7, 8), (*data[j], T))}
        if opt.skip_z_one and np.array_equal(table[6], EYE):
            outcomes["Z=1"] += 1
            continue
        table.update({-j: m if j == 6 else power(m, 2) for j, m in table.copy().items()})
        if opt.axes and i not in axes:
            if i in axes_incomplete:
                unresolved.append(i)
            else:
                outcomes["axis obstruction"] += 1
            continue
        U = [T, table[4]] + [word_value(u, table) for u, v in pairs]
        V = [T, table[4]] + [word_value(v, table) for u, v in pairs]
        if not same_ranks(U, V):
            outcomes["rank obstruction"] += 1
            continue
        axis_transport = []
        if opt.axes:
            from f4_node_axes import log

            ut = log(T)
            vt = log(table[6] @ T @ table[6] % 3)
            for x in axes[i]:
                a, b = (ut - x) % 3, (vt - x) % 3
                source, target = [EYE + x, EYE + b], [EYE + a, EYE + b]
                if axis_quick_check(U, V, source, target):
                    axis_transport.append((source, target))
            if not axis_transport:
                outcomes["axis rank obstruction"] += 1
                continue
        initial = intertwiner(U, V)
        if not len(initial):
            outcomes["first linear obstruction"] += 1
            continue
        setups = [intertwiner(u, v, initial) for u, v in axis_transport] if opt.axes else [initial]
        num = 0
        checked = set()
        for basis in setups:
            if len(basis):
                pivot = np.flatnonzero(centre)[0]
                images = (basis @ centre).T % 3
                good = kernel((images - centre[:, None] * (centre[pivot] * images[pivot])) % 3)
                basis = gf3_product(basis.reshape(-1, 676).T, good).T.reshape(-1, 26, 26)
            outcomes[f"linear dimension {len(basis)}"] += 1
            if len(basis) <= opt.max_dimension:
                candidates = (
                    np.einsum("i,ijk->jk", z, basis) % 3
                    for z in product(range(3), repeat=len(basis))
                    if any(z)
                )
            elif opt.quadratic and len(basis) <= opt.max_linear_for_quadratic:
                candidates, dim = through_quadratics(
                    basis, T, table, quad, opt.max_dimension, form, centre
                )
                outcomes[f"quadratic dimension {dim}"] += 1
                if candidates is None:
                    unresolved.append(i)
                    continue
            else:
                unresolved.append(i)
                continue
            for H in candidates:
                if not np.array_equal(H @ H % 3, T):
                    continue
                if not np.array_equal(H @ centre % 3, centre) or not np.array_equal(
                    H.T @ form @ H % 3, form
                ):
                    continue
                key = H.astype(np.uint8).tobytes()
                if key in checked:
                    continue
                checked.add(key)
                table[8] = H
                table[-8] = H @ power(T, 2) % 3
                l = word_value((-8, 6, -8, 6, 8, 6), table)
                ln = (l - EYE) % 3
                if rank(ln) != 6 or np.any(ln @ ln % 3):
                    continue
                if triple:
                    values = [word_value(w, table) for w in triple]
                    if any(rank((a @ b - EYE) % 3) != 10 for a, b in combinations(values, 2)):
                        continue
                if all(evaluate(w, table) for w in rels):
                    num += 1
                    solutions.append((i, H))
            table[8], table[-8] = T, power(T, 2)
        if num:
            print("Matrix solutions", i, "Z orbit", j, "count", num, flush=True)
    print(
        "Outcomes",
        dict(outcomes),
        "unresolved",
        len(unresolved),
        "solutions",
        len(solutions),
        flush=True,
    )
    np.savez_compressed(
        opt.output,
        indices=np.array([i for i, h in solutions]),
        H=np.array([h for i, h in solutions], dtype=np.uint8),
        unresolved=np.array(sorted(set(unresolved))),
    )


if __name__ == "__main__":
    main()
