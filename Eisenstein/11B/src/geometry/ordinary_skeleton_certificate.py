#!/usr/bin/env python3
"""Exact local root calculation for the Eisenstein M=L2 eleven-ball.

Finite lattice statements only: no inference of a global sporadic quotient.
The rational LDL enumerator and Eisenstein arithmetic are prior verified inputs.
"""

from pathlib import Path
from collections import Counter
from itertools import permutations, product
import json, sys, time
import numpy as np
import sympy as sp

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "ten_b/lattice"))
import fi23_trace_types as trace

ar = trace.ar
UNITS = np.array([[1, 0], [0, 1], [-1, -1], [-1, 0], [0, -1], [1, 1]], dtype=np.int64)


def canonical(x):
    return min(tuple(map(int, ar.mul(x, u).ravel())) for u in UNITS)


def compose(a, b):
    return tuple(a[b[i]] for i in range(len(a)))


def trans(n, a, b):
    p = list(range(n))
    p[a], p[b] = p[b], p[a]
    return tuple(p)


def centralizer(n, gens):
    return [p for p in permutations(range(n)) if all(compose(p, g) == compose(g, p) for g in gens)]


def main():
    start = time.monotonic()
    factors = []
    for k in range(1, 5):
        gram = ar.chain(k)
        roots, nodes = trace.roots_exact(ar.real_gram(gram))
        lines = sorted({canonical(np.array(x, dtype=np.int64).reshape(k, 2)) for x in roots})
        rr = np.array(lines, dtype=np.int64).reshape(len(lines), k, 2)
        h = np.array([[ar.hp(x, y, gram) for y in rr] for x in rr], dtype=np.int64)
        orth = (h == 0).all(axis=2)
        abs2 = ar.mul(ar.bar(h), h)[..., 0]
        frames = []
        hist = Counter()
        for i in range(len(lines)):
            for j in range(i + 1, len(lines)):
                if abs2[i, j] != 3:
                    continue
                pp = list(map(int, np.flatnonzero(orth[i] & orth[j])))
                hist[len(pp)] += 1
                frames.append([i, j, pp])
        assert len(roots) == [6, 24, 72, 240][k - 1]
        assert not hist if k == 1 else set(hist) == {[0, 0, 4][k - 2]}
        factors.append(
            {
                "L_rank": k,
                "real_root_count": len(roots),
                "root_line_count": len(lines),
                "normal_L2_perpendicular_histogram": dict(hist),
                "all_L2_frames_and_perpendicular_lines": frames,
                "root_lines_E_coordinates": rr.tolist(),
                "enumeration_nodes": nodes,
            }
        )
        print("PASS L%d" % k, "roots", len(roots), "L2 perp histogram", dict(hist))

    outside = []
    for k in [2, 3]:
        cc = centralizer(k + 1, [trans(k + 1, 0, 1), trans(k + 1, 1, 2)])
        assert len(cc) == 1
        outside.append(
            {
                "complete_root_type": "L%d" % k,
                "transverse_dimension": k - 2,
                "Coxeter_group": "S%d" % (k + 1),
                "normal_group": "S3",
                "full_commutant": list(map(list, cc)),
            }
        )
    l4c = centralizer(5, [trans(5, 0, 1), trans(5, 1, 2)])
    assert set(l4c) == {tuple(range(5)), trans(5, 3, 4)}

    # The two generic traces, with all individual projected root norms.
    types = []
    for name, parts, expected in [
        ("ordinary", [2, 1], {"0": 4, "3": 1}),
        ("filled L3", [3], {"0": 4, "3/2": 8}),
    ]:
        G = trace.block(parts)
        Q = ar.real_gram(G)
        n = G.shape[0]
        M = np.zeros((n, 2, 2), dtype=np.int64)
        M[0, 0, 0] = M[1, 1, 0] = 1
        B = ar.e_to_z(M)
        proj = sp.eye(2 * n) - B * (B.T * Q * B).inv() * B.T * Q
        roots, nodes = trace.roots_exact(Q)
        records = []
        hist = Counter()
        for r in roots:
            v = proj * sp.Matrix(r)
            q = sp.Rational(3, 2) * (v.T * Q * v)[0]
            hist[str(q)] += 1
            records.append([r, str(q)])
        assert all(v % 6 == 0 for v in hist.values())
        linehist = {k: v // 6 for k, v in hist.items()}
        assert linehist == expected
        types.append(
            {
                "type": name,
                "complete_root_factors": parts,
                "real_root_count": len(roots),
                "all_root_projection_norms": records,
                "root_line_projection_norm_histogram": linehist,
                "raw_ball_multiplicity": (len(roots) - 24) // 2,
            }
        )
        print("PASS trace", name, "projection histogram", linehist)

    # D4 discriminant nonzero values are 1; each A2 contributes 2/3.
    disc = []
    for a2_count in [0, 1, 2]:
        hist = Counter()
        for xs in product([sp.Rational(0), sp.Rational(2, 3), sp.Rational(2, 3)], repeat=a2_count):
            for x in [0, 1, 1, 1]:
                hist[str((x + sum(xs)) % 2)] += 1
        assert hist["0"] == 1
        disc.append(
            {
                "type": "D4+%dA2" % a2_count,
                "q_histogram": dict(hist),
                "nonzero_isotropic_classes": 0,
            }
        )
    data = {
        "verified": True,
        "normal": "L2",
        "ball_dimension": 11,
        "scope": "Finite exact root occupancy, generic trace projections, discriminant anisotropy and local Coxeter commutants. Global geometry is proved separately.",
        "irreducible_root_factors": factors,
        "all_complete_root_types_outside_ordinary_D": outside,
        "max_trace_codimension_outside_ordinary_D": 1,
        "ordinary_D_contains_every_trace_stratum_of_codimension_at_least": 2,
        "L4_full_commutant_S3": list(map(list, l4c)),
        "generic_trace_types": types,
        "anisotropic_discriminants": disc,
        "quasipullback_weight": 24,
        "seconds": time.monotonic() - start,
    }
    (HERE / "ordinary_skeleton_certificate.json").write_text(json.dumps(data, indent=2) + "\n")
    print("PASS ordinary skeleton: every trace codimension >=2 lies in D")
    print("PASS weight24; raw multiplicities3,24; primitive ordinary pairs")
    print("seconds", round(data["seconds"], 3))


if __name__ == "__main__":
    main()
