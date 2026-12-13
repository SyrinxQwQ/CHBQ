"""Whole Mat27(F4) linear slices; no E6/Lie/cubic membership assumption."""

from itertools import product
import numpy as np
import e6_finite_model as m
from atlas_alignment import kernel4
from search_y333 import P


def combine(co, basis):
    ix = np.flatnonzero(co)
    return (
        np.bitwise_xor.reduce(basis[ix], axis=0) if len(ix) else np.zeros((27, 27), dtype=np.uint8)
    )


def commuting_basis(generators):
    """An F4 basis for the entire commutant; initial binary steps are faster."""
    space = np.eye(729, dtype=np.uint8)
    for g in sorted(generators, key=lambda x: int(np.any(x > 1))):
        mats = space.T.reshape(-1, 27, 27)
        eq = m.mm(mats, g) ^ m.mm(g, mats)
        flat = eq.reshape(len(mats), 729).T
        binary = not np.any(flat > 1)
        ker = m.kernel2(flat) if binary else kernel4(flat)
        space = m.mm(space, ker)
    return space.T.reshape(-1, 27, 27)


def selfadjoint_basis(basis):
    coefficients = np.concatenate([basis, m.MUL[2, basis]])
    errors = m.mm(m.BAR[coefficients].transpose(0, 2, 1), m.H) ^ m.mm(m.H, coefficients)
    ker = m.kernel2(m.binary_equations(errors))
    return np.array([combine(co, coefficients) for co in ker.T], dtype=np.uint8)


def affine_solutions(eq, target):
    """Return a particular solution and a basis of homogeneous directions."""
    aug = m.kernel2(np.column_stack([eq, target]))
    nz = np.flatnonzero(aug[-1])
    if not len(nz):
        return None
    j = int(nz[0])
    base = aug[:-1, j]
    other = [i for i in range(aug.shape[1]) if i != j]
    directions = aug[:-1, other] ^ np.outer(base, aug[-1, other])
    assert np.array_equal((eq @ base) & 1, target)
    assert not np.any((eq @ directions) & 1)
    return base, directions


def full_root_solve(tab, adj, opposites, prym=None, max_dimension=22):
    """All rank-six unitary involutions with the stated Coxeter adjacencies.

    For every adjacent C we use a known commuting opposite D. Under the
    already required N^2=0, [N,D]=0 and braid(N+I,C+I), CDC=C,DCD=D imply
    CNC=C. These necessary linear constraints do not discard any solution.
    A prescribed Prym block constrains the action on im(d3-I).
    """
    cb = commuting_basis([g for t, g in tab.items() if t not in adj])
    rb = selfadjoint_basis(cb)
    equations = []
    targets = []
    for t, d in opposites.items():
        assert t in adj and d not in adj
        C = tab[t] ^ m.I
        D = tab[d] ^ m.I
        assert np.array_equal(m.mm(m.mm(C, D), C), C)
        assert np.array_equal(m.mm(m.mm(D, C), D), D)
        sand = m.mm(m.mm(C, rb), C)
        equations.append(m.binary_equations(sand))
        targets.append(np.concatenate([C.ravel() & 1, C.ravel() >> 1]))
    if prym is not None:
        block = rb[:, P][:, :, P]
        target = prym ^ np.eye(6, dtype=np.uint8)
        equations.append(m.binary_equations(block))
        targets.append(np.concatenate([target.ravel() & 1, target.ravel() >> 1]))
    aff = affine_solutions(np.vstack(equations), np.concatenate(targets))
    stats = {
        "commutant_F4_dimension": len(cb),
        "selfadjoint_F2_dimension": len(rb),
        "affine_F2_dimension": None,
        "enumerated": 0,
        "square_zero": 0,
        "rank6": 0,
        "braid": 0,
    }
    if aff is None:
        return [], stats
    base, co = aff
    B = combine(base, rb)
    directions = np.array([combine(v, rb) for v in co.T], dtype=np.uint8)
    stats["affine_F2_dimension"] = len(directions)
    if len(directions) > max_dimension:
        raise RuntimeError(("slice too large", stats))
    answers = []
    for bits in product([0, 1], repeat=len(directions)):
        stats["enumerated"] += 1
        N = B ^ combine(np.array(bits), directions)
        if np.any(m.mm(N, N)):
            continue
        stats["square_zero"] += 1
        if m.rank(N) != 6:
            continue
        stats["rank6"] += 1
        g = m.I ^ N
        if not all(np.array_equal(m.power(m.mm(g, tab[t]), 3), m.I) for t in adj):
            continue
        stats["braid"] += 1
        assert m.preserves_H(g)
        assert all(np.array_equal(m.mm(g, h), m.mm(h, g)) for t, h in tab.items() if t not in adj)
        if prym is not None:
            assert np.array_equal(g[np.ix_(P, P)], prym)
        answers.append(g)
    return answers, stats
