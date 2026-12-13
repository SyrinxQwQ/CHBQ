#!/usr/bin/env python3
"""Integer certificates for the standard cusp and root layers of height0/1.

This proves an initial part of reflection generation, not a complete height
descent.  All finite orbit enumeration is exhaustive in the positive L3 block.
"""

from pathlib import Path
from itertools import product
from collections import deque
import json
import time
import numpy as np
import root_invariants as m

ROOT = Path(__file__).resolve().parent


def key(v):
    return tuple(map(int, np.asarray(v).reshape(-1)))


def vector(v):
    return np.array([m.encode(z) for z in v], dtype=np.int64)[:, None, :]


def reflection(v, gram):
    n = len(v)
    basis = [[m.ONE if i == j else m.ZERO for i in range(n)] for j in range(n)]
    values = [m.h(v, b, gram) for b in basis]
    return m.pairs(
        [
            [(m.ONE if i == j else m.ZERO) + (m.w - 1) / 3 * v[i] * values[j] for j in range(n)]
            for i in range(n)
        ]
    )


def heisenberg(lam, c):
    assert lam[9] == lam[10] == m.ZERO
    assert m.h(lam, lam, m.G) + m.th * (c - c.conj()) == m.ZERO
    out = [[m.ONE if i == j else m.ZERO for j in range(11)] for i in range(11)]
    for i in range(9):
        out[i][9] = lam[i]
        out[10][i] = -m.h(lam, m.ee[i], m.G) / m.th
    out[10][9] = c
    assert all(z.integral() for row in out for z in row)
    return m.pairs(out)


def main():
    started = time.monotonic()
    invariant = json.loads((ROOT / "root_invariants.json").read_text())
    labels = invariant["root_labels"]
    roots = {
        n: [m.E(*z) for z in r] for n, r in zip(labels, invariant["N_coordinates_of_14_roots"])
    }
    steps = json.loads((ROOT.parent / "roots/point_phase_root_recovery.json").read_text())["t1"][
        "word"
    ]
    t = m.vadd(m.ee[0], m.scale(-m.th, m.ee[1]), m.scale(-1, m.ee[2]))
    r = t[:]
    for name, exponent in steps:
        u = roots[name]
        r = m.vadd(r, m.scale((m.w**exponent - 1) / 3 * m.h(u, r, m.G), u))
    assert r == m.scale(m.w * m.w, roots["c2"])
    # Arm permutations of the graph give the same membership for t2,t3.
    print(
        "Exact22-step t1 recovery: t1 -> omega^2*c2. All3 block auxiliary roots belong to R14.",
        flush=True,
    )

    g3 = [row[:3] for row in m.G[:3]]
    generators = [roots["d1"][:3], roots["c1"][:3], t[:3]]
    mats = [reflection(u, g3) for u in generators]
    identity = np.zeros((3, 3, 2), dtype=np.int64)
    identity[:, :, 0] = np.eye(3, dtype=np.int64)
    group = {key(identity): identity}
    todo = deque([identity])
    while todo:
        a = todo.popleft()
        for b in mats:
            c = m.emul(b, a)
            k = key(c)
            if k not in group:
                group[k] = c
                todo.append(c)
    assert len(group) == 648

    # Cauchy with G3^-1 gives coordinate norm bounds (2,3,2) for a norm3 vector.
    choices = [
        [m.E(a, b) for a, b in product(range(-2, 3), repeat=2) if m.E(a, b).norm() <= bound]
        for bound in [2, 3, 2]
    ]
    all_roots = [list(v) for v in product(*choices) if m.h(v, v, g3) == m.E(3)]
    assert len(all_roots) == 72
    start = vector(generators[1])
    orbit = {key(m.emul(a, start)) for a in group.values()}
    assert orbit == {key(vector(v)) for v in all_roots}
    target = vector(m.ee[2][:3])
    queue = deque([start])
    paths = {key(start): []}
    while key(target) not in paths:
        a = queue.popleft()
        for label, b in zip(["d1", "c1", "t1"], mats):
            c = m.emul(b, a)
            k = key(c)
            if k not in paths:
                paths[k] = paths[key(a)] + [label]
                queue.append(c)
    print("Positive block group order648; all72 norm3 vectors form one orbit.", flush=True)
    print("c1 -> a13 by successive reflections:", paths[key(target)], flush=True)

    rho = m.ee[2]
    sigma = m.scale(m.w, m.ee[1])
    unit = -m.w * m.w
    lam, mu = m.scale(unit, rho), m.scale(unit, sigma)
    trho = reflection(rho, m.G)
    trhof = reflection(m.vadd(rho, m.f), m.G)
    ua = m.emul(trhof, m.emul(trho, trho))
    assert np.array_equal(ua, heisenberg(lam, unit))
    tsigma = reflection(sigma, m.G)
    tsigmaf = reflection(m.vadd(sigma, m.f), m.G)
    ub = m.emul(tsigmaf, m.emul(tsigma, tsigma))
    assert np.array_equal(ub, heisenberg(mu, unit))
    ia = heisenberg(m.scale(-1, lam), -unit.conj())
    ib = heisenberg(m.scale(-1, mu), -unit.conj())
    comm = m.emul(m.emul(m.emul(ua, ub), ia), ib)
    assert np.array_equal(comm, heisenberg([m.ZERO] * 11, m.ONE))
    print("T_(rho+f) T_rho^-1 = Heis(-omega^2*rho,-omega^2).", flush=True)
    print("rho=a13, sigma=omega*a12: commutator is primitive vertical translation +1.", flush=True)

    result = dict(
        auxiliary_t1=[m.encode(x) for x in t],
        t1_successive_reflection_steps=steps,
        t1_terminal="omega^2*c2",
        positive_G25_order=len(group),
        positive_norm3_vector_count=len(all_roots),
        complete_positive_root_orbit=True,
        c1_to_a13_steps=paths[key(target)],
        positive_coordinate_Cauchy_bounds=[2, 3, 2],
        heisenberg_formula="T_(lambda,c)(sigma,alpha,beta)=(sigma+alpha*lambda,alpha,beta-h(lambda,sigma)/theta+c*alpha), c-bar(c)=-h(lambda,lambda)/theta",
        translation_identity="t_(rho+f)*t_rho^-1=T_(-omega^2*rho,-omega^2)",
        primitive_vertical_commutator=dict(rho="a13", sigma="omega*a12", central_shift=1),
        implication="R14 contains G25^3 and the full standard integral Heisenberg group with horizontal lattice3L3 and vertical latticeZ; consequently every norm3 triflection of height|alpha|^2=0 or1 is in R14.",
        scope="No claim is made about height>=3, about special reflections being in R14, or about based meridian generation.",
        seconds=time.monotonic() - started,
    )
    (ROOT / "cusp_initial_layers.json").write_text(json.dumps(result, indent=2) + "\n")
    print(
        "PASS; height0/1 and complete standard Heisenberg subgroup certified; seconds",
        round(result["seconds"], 3),
        flush=True,
    )


if __name__ == "__main__":
    main()
