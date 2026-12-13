#!/usr/bin/env python3
"""Complete trace certificate for the one new e1/e2 commutation triangle.

All input coordinates are rational in Q(sqrt(3),omega), omega^2+omega+1=0.
The two complex triangles share the fixed negative-phase basepoint
tau9-(1+sqrt(3))*theta*(f1+f2)/600.  Both ordinary norm-three
mirrors and every possible norm-3/2 projected trace are exhausted.
The norm-3/2 traces are tested through their doubled norm-six vectors.

Dependencies: Python 3, NumPy, SymPy and a C++17 compiler.
The generated C++ enumeration has a rational, conservative roundoff bound;
its output is checked with exact integer norms and exact convex-hull tests.
"""

import os
from pathlib import Path
import itertools, json, math, subprocess, time
import numpy as np
import sympy as sp
from sympy.matrices.normalforms import smith_normal_decomp

HERE = Path(__file__).resolve().parent


def mul(a, b):
    return np.stack(
        [
            a[..., 0] * b[..., 0] - a[..., 1] * b[..., 1],
            a[..., 0] * b[..., 1] + a[..., 1] * b[..., 0] - a[..., 1] * b[..., 1],
        ],
        axis=-1,
    )


def bar(a):
    return np.stack([a[..., 0] - a[..., 1], -a[..., 1]], axis=-1)


def hp(a, b, G):
    return mul(mul(bar(a[:, None, :]), G).sum(axis=0), b).sum(axis=0)


def ez(A):
    out = sp.zeros(2 * A.shape[0], 2 * A.shape[1])
    for i in range(A.shape[0]):
        for j in range(A.shape[1]):
            a, b = A[i, j]
            out[2 * i : 2 * i + 2, 2 * j : 2 * j + 2] = sp.Matrix([[a, -b], [b, a - b]])
    return out


def realgram(G):
    n = len(G)
    Q = sp.zeros(2 * n)
    for i in range(n):
        for j in range(n):
            a, b = map(int, G[i, j])
            Q[2 * i : 2 * i + 2, 2 * j : 2 * j + 2] = (
                sp.Matrix([[2 * a - b, -a - b], [-a + 2 * b, 2 * a - b]]) / 3
            )
    assert Q == Q.T and all(a.q == 1 for a in Q)
    return Q


def rational(a):
    return np.vectorize(sp.Rational, otypes=[object])(np.array(a, dtype=object))


def clear(v):
    den = math.lcm(*(int(sp.Rational(x).q) for x in v.flat))
    return np.array([int(den * x) for x in v.flat], dtype=object).reshape(v.shape)


def sign(v):
    a, b = map(int, v)
    if not b:
        return (a > 0) - (a < 0)
    if not a:
        return (b > 0) - (b < 0)
    if a * b > 0:
        return (a > 0) - (a < 0)
    q = a * a - 3 * b * b
    return ((a > 0) - (a < 0)) * ((q > 0) - (q < 0))


def smul(v, w):
    return (v[0] * w[0] + 3 * v[1] * w[1], v[0] * w[1] + v[1] * w[0])


def sub(v, w):
    return (v[0] - w[0], v[1] - w[1])


def cross(v, w):
    return sub(smul(v[0], w[1]), smul(v[1], w[0]))


def dot(v, w):
    a, b = smul(v[0], w[0]), smul(v[1], w[1])
    return (a[0] + b[0], a[1] + b[1])


def plane(z):
    a, b, c, d = map(int, z.flat)
    return ((2 * a - b, 2 * c - d), (3 * d, b))


def contains_zero(V):
    if any(all(x == 0 for y in v for x in y) for v in V):
        return True
    nums = [cross(V[1], V[2]), cross(V[2], V[0]), cross(V[0], V[1])]
    den = tuple(sum(v[i] for v in nums) for i in range(2))
    sd = sign(den)
    if sd:
        return all(sign(v) in [0, sd] for v in nums)
    return any(
        sign(cross(V[i], V[j])) == 0 and sign(dot(V[i], V[j])) <= 0
        for i, j in itertools.combinations(range(3), 2)
    )


def qhp(v, w, G):
    return np.stack(
        [
            hp(v[:, 0], w[:, 0], G) + 3 * hp(v[:, 1], w[:, 1], G),
            hp(v[:, 0], w[:, 1], G) + hp(v[:, 1], w[:, 0], G),
        ]
    )


def qmul(x, y):
    return np.stack([mul(x[0], y[0]) + 3 * mul(x[1], y[1]), mul(x[0], y[1]) + mul(x[1], y[0])])


def encmat(a):
    return [[str(z) for z in row] for row in a.tolist()]


def scalar_tests(vals):
    zz = [plane(v) for v in vals]
    cr = [cross(zz[1], zz[2]), cross(zz[2], zz[0]), cross(zz[0], zz[1])]
    return (
        [x for z in zz for x in z]
        + cr
        + [tuple(sum(v[i] for v in cr) for i in range(2))]
        + [dot(zz[i], zz[j]) for i, j in itertools.combinations(range(3), 2)]
    )


def polynomial_coefficients(vzero, vone, vminus):
    co = [
        np.array(vzero, dtype=object),
        (np.array(vone, dtype=object) - np.array(vminus, dtype=object)) / sp.Integer(2),
        (np.array(vone, dtype=object) + np.array(vminus, dtype=object)) / sp.Integer(2)
        - np.array(vzero, dtype=object),
    ]
    den = math.lcm(*(int(sp.Rational(x).q) for v in co for x in v))
    co = [tuple(int(x * den) for x in v) for v in co]
    if not any(any(v) for v in co):
        return None
    gg = math.gcd(*(abs(x) for v in co for x in v))
    return tuple(tuple(x // gg for x in v) for v in co)


def uniform_sign_margin(co, delta):
    first = next(i for i, v in enumerate(co) if any(v))
    sg = sign(co[first])
    margin = np.array(co[first], dtype=object) * sg
    for j in range(first + 1, 3):
        margin -= np.array(co[j], dtype=object) * sign(co[j]) * delta ** (j - first)
    den = math.lcm(*(int(sp.Rational(x).q) for x in margin))
    return sign([int(x * den) for x in margin])


CPP = r"""#include <cmath>
#include <fstream>
#include <iostream>
#include <limits>
using namespace std;
static_assert(numeric_limits<long double>::digits>=53);
const int N=24;
long double U[N][N],D[N];long long B[N][N];int M[N],x[N],targetnorm;
unsigned long long nodes=0,shorts=0,roots=0;ofstream out;
void rec(int i,long double budget){
 ++nodes;
 if(i<0){++shorts;long long norm=0;
  for(int j=0;j<N;j++)for(int k=0;k<N;k++)norm+=(long long)x[j]*B[j][k]*x[k];
  if(norm==targetnorm){++roots;for(int j=0;j<N;j++)out<<x[j]<<' ';out<<'\n';}return;}
 long double off=0;for(int j=i+1;j<N;j++)off+=U[i][j]*x[j];
 long double rad=sqrtl(max((long double)0,budget/D[i]));
 int lo=max(-M[i],(int)floorl(-off-rad)-1),hi=min(M[i],(int)ceill(-off+rad)+1);
 for(int z=lo;z<=hi;z++){long double loss=D[i]*(z+off)*(z+off);if(loss<=budget){x[i]=z;rec(i-1,budget-loss);}}
}
int main(int argc,char**argv){ifstream in(argv[1]);out.open(argv[2]);
 for(int i=0;i<N;i++)in>>M[i];for(int i=0;i<N;i++)in>>D[i];
 for(int i=0;i<N;i++)for(int j=0;j<N;j++)in>>U[i][j];
 for(int i=0;i<N;i++)for(int j=0;j<N;j++)in>>B[i][j];
 targetnorm=stoi(argv[3]);rec(N-1,stold(argv[4]));cout<<nodes<<' '<<shorts<<' '<<roots<<endl;}
"""


def main():
    started = time.monotonic()
    source = HERE / "cross_pair_input.json"
    data = json.loads(source.read_text())
    G = np.array(data["N_Gram"], dtype=object)
    R = np.array(data["root_columns"], dtype=object)
    roots = {s: R[:, i] for i, s in enumerate(data["root_labels"])}
    tau = rational(data["tau11_unperturbed"])
    eps = rational(data["eps"])
    b = rational(data["basepoint"])
    theta = np.array([1, 2], dtype=object)
    assert np.array_equal(eps, np.stack([-theta / sp.Integer(600)] * 2))
    for k in range(2):
        assert np.array_equal(b[:, k], tau[:, k] + mul(roots["f1"] + roots["f2"], eps[k]))
    for s in ["f1", "f2"]:
        assert all(not hp(roots[s], tau[:, k], G).any() for k in range(2))
    swap = [4, 5, 6, 7, 0, 1, 2, 3, 8, 9, 10, 11]
    assert np.array_equal(tau[swap], tau) and np.array_equal(b[swap], b)
    assert not hp(roots["e1"], roots["e2"], G).any()

    def project_vertices(base):
        vv = []
        for tags in [[], ["e1"], ["e2"], ["e1", "e2"]]:
            v = base.copy()
            for s in tags:
                for k in range(2):
                    v[:, k] -= mul(roots[s], hp(roots[s], base[:, k], G) / sp.Integer(3))
            vv.append(v)
        return vv

    vr = project_vertices(b)
    v0 = project_vertices(tau)
    vertices = [clear(v) for v in vr]
    assert all(np.array_equal(clear(rational(v)), w) for v, w in zip(data["vertices"], vertices))
    c = np.array(data["center"], dtype=object)
    nc = -hp(c, c, G)[0]
    assert hp(c, c, G)[1] == 0 and nc > 0
    margins = []
    allvertices = vertices + [clear(v) for v in v0]
    for v in allvertices:
        vv = qhp(v, v, G)
        cv = np.array([hp(c, v[:, k], G) for k in range(2)], dtype=object)
        margin = 21 * (-nc) * vv - 20 * qmul(cv, bar(cv))
        assert not margin[:, 1].any() and sign(margin[:, 0]) > 0
        margins.append(list(map(int, margin[:, 0])))
    for v, w in itertools.combinations(allvertices, 2):
        hh = qhp(v, w, G)
        assert not hh[:, 1].any() and sign(hh[:, 0]) < 0
    # Hyperbolic balls are convex for these common-phase real triangles.
    # The exact endpoint margins imply every triangle for 0<=s<=1 is in
    # sinh^2 radius <1/20, with b(s)=tau+s*(b-tau). This provides a single
    # candidate list for arbitrarily small simultaneous normal thickening.
    B0 = realgram(G)
    assert B0.det() == 4
    eb = [np.eye(24, dtype=object)[:, i].reshape(12, 2) for i in range(24)]
    K = mul(G, -theta) / sp.Integer(3)
    assert all(sp.Rational(a).q == 1 for a in K.flat)
    KZ = ez(K)
    sd, su, sv = smith_normal_decomp(KZ, domain=sp.ZZ)
    assert sd == su * KZ * sv and abs(sv.det()) == 1
    long_basis = sv * sp.diag(*[2 // math.gcd(abs(int(sd[i, i])), 2) for i in range(24)])
    assert all(int(a) % 2 == 0 for a in KZ * long_basis)
    units = [
        np.array(z, dtype=object) for z in [[1, 0], [0, 1], [-1, -1], [-1, 0], [0, -1], [1, 1]]
    ]
    canonical = lambda v: min(tuple(map(int, mul(v, u).flat)) for u in units)
    (HERE / "cross_pair_enum.cpp").write_text(CPP)
    subprocess.run(
        [
            os.environ.get("CXX", "g++"),
            "-O3",
            "-std=c++17",
            str(HERE / "cross_pair_enum.cpp"),
            "-o",
            str(HERE / "cross_pair_enum"),
        ],
        check=True,
    )
    results = []
    for tag, search_basis, target, bound in [
        ("ordinary", sp.eye(24), 2, sp.Rational(11, 5)),
        ("long", long_basis, 4, sp.Rational(22, 5)),
    ]:
        B = search_basis.T * B0 * search_basis
        A = sp.Matrix([[hp(c, v, G)[i] for v in eb] for i in range(2)]) * search_basis
        F = B + sp.Rational(4, 3 * nc) * (
            A.T * sp.Matrix([[1, sp.Rational(-1, 2)], [sp.Rational(-1, 2), 1]]) * A
        )
        assert F.det() == 4 * search_basis.det() ** 2
        ch = np.linalg.cholesky(np.array(F, dtype=float))
        rounded = sp.Matrix(np.rint(1000000 * ch).astype(np.int64).tolist())
        _, U = rounded.lll_transform(delta=sp.Rational(3, 4))
        assert abs(U.det()) == 1
        FR = U * F * U.T
        BR = U * B * U.T
        L, DD = FR.LDLdecomposition(hermitian=False)
        upper = L.T
        assert upper.T * DD * upper == FR and all(DD[i, i] > 0 for i in range(24))
        inv = FR.inv()
        M = []
        for i in range(24):
            val = bound * inv[i, i]
            m = math.isqrt(int(sp.floor(val)))
            M.append(m + int(bool(m * m < val)))
        integer_norm_bound = sum(abs(BR[i, j]) * M[i] * M[j] for i in range(24) for j in range(24))
        assert integer_norm_bound < 2**62
        decU = [[format(float(upper[i, j]), ".17g") for j in range(24)] for i in range(24)]
        decD = [format(float(DD[i, i]), ".17g") for i in range(24)]
        error = sp.Rational(0)
        gamma = sp.Rational(1, 10**12)
        for i in range(24):
            level = sum(abs(upper[i, j]) * M[j] for j in range(i, 24))
            delta = sum(
                abs(upper[i, j] - sp.Rational(decU[i][j])) * M[j] for j in range(i, 24)
            ) + gamma * (level + 1)
            de = abs(DD[i, i] - sp.Rational(decD[i]))
            error += (
                de * (level + delta) ** 2
                + DD[i, i] * (2 * level * delta + delta**2)
                + gamma * (DD[i, i] * (level + delta) ** 2 + 1)
            )
        assert error < sp.Rational(1, 10**6)
        path = HERE / f"cross_pair_{tag}_ellipsoid.txt"
        vpath = HERE / f"cross_pair_{tag}_vectors.txt"
        path.write_text(
            " ".join(map(str, M))
            + "\n"
            + " ".join(decD)
            + "\n"
            + "\n".join(" ".join(row) for row in decU)
            + "\n"
            + "\n".join(" ".join(map(str, row)) for row in BR.tolist())
            + "\n"
        )
        stat = subprocess.check_output(
            [
                str(HERE / "cross_pair_enum"),
                str(path),
                str(vpath),
                str(target),
                format(float(bound) + 1e-6, ".6f"),
            ],
            text=True,
        ).strip()
        rr = set()
        transform = search_basis * U.T
        for line in vpath.read_text().splitlines():
            z = sp.Matrix(list(map(int, line.split())))
            v = transform * z
            r = np.array(list(v), dtype=object).reshape(12, 2)
            assert np.array_equal(hp(r, r, G), [3 * target // 2, 0])
            rr.add(canonical(r))
        nn, ss, nr = map(int, stat.split())
        assert len(rr) * 6 == nr
        candidates = [np.array(v, dtype=object).reshape(12, 2) for v in sorted(rr)]
        tests = []
        polynomials = set()
        for middle in [1, 2]:
            verts = [vertices[i] for i in [0, middle, 3]]
            vals = [
                [np.array([hp(r, v[:, k], G) for k in range(2)], dtype=object) for v in verts]
                for r in candidates
            ]
            support = [i for i, z in enumerate(vals) if not z[-1].any()]
            hits = [i for i, z in enumerate(vals) if contains_zero([plane(zz) for zz in z])]
            bad = sorted(set(hits) - set(support))
            assert not bad, (tag, middle, bad)
            assert {canonical(candidates[i]) for i in support} == (
                {canonical(roots["e1"]), canonical(roots["e2"])} if tag == "ordinary" else set()
            )
            tests.append(
                {
                    "triangle_vertex_indices": [0, middle, 3],
                    "support_indices": support,
                    "hit_indices": hits,
                    "bad_indices": bad,
                }
            )
            vz = [v0[i] for i in [0, middle, 3]]
            vo = [vr[i] for i in [0, middle, 3]]
            den = math.lcm(*(int(sp.Rational(x).q) for v in vz + vo for x in v.flat))
            vz = [
                np.array([int(x * den) for x in v.flat], dtype=object).reshape(12, 2, 2) for v in vz
            ]
            vo = [
                np.array([int(x * den) for x in v.flat], dtype=object).reshape(12, 2, 2) for v in vo
            ]
            vm = [2 * x - y for x, y in zip(vz, vo)]
            for r in candidates:
                ev = []
                for V in [vz, vo, vm]:
                    ev.append(
                        scalar_tests(
                            [
                                np.array([hp(r, v[:, k], G) for k in range(2)], dtype=object)
                                for v in V
                            ]
                        )
                    )
                for cc in zip(*ev):
                    poly = polynomial_coefficients(*cc)
                    if poly is not None:
                        polynomials.add(poly)
        delta = sp.Rational(1)
        while not all(uniform_sign_margin(co, delta) > 0 for co in polynomials):
            delta /= 10
        uniform_tests = []
        for middle in [1, 2]:
            V = [clear(v0[i] + delta * (vr[i] - v0[i])) for i in [0, middle, 3]]
            vals = [
                [np.array([hp(r, v[:, k], G) for k in range(2)], dtype=object) for v in V]
                for r in candidates
            ]
            support = [i for i, z in enumerate(vals) if not z[-1].any()]
            hits = [i for i, z in enumerate(vals) if contains_zero([plane(zz) for zz in z])]
            bad = sorted(set(hits) - set(support))
            assert not bad, (tag, middle, "uniform", bad)
            uniform_tests.append(
                {
                    "triangle_vertex_indices": [0, middle, 3],
                    "support_indices": support,
                    "hit_indices": hits,
                    "bad_indices": bad,
                }
            )
        results.append(
            {
                "type": tag,
                "candidate_mirrors": len(rr),
                "enumeration_nodes": nn,
                "short_vectors": ss,
                "real_roots": nr,
                "root_Hermitian_norm": 3 * target // 2,
                "ellipsoid_bound": str(bound),
                "search_basis": search_basis.tolist(),
                "search_lattice_index": int(abs(search_basis.det())),
                "unimodular_reduction": U.tolist(),
                "LDL_upper": encmat(upper),
                "LDL_diagonal": [str(DD[i, i]) for i in range(24)],
                "coordinate_bounds": M,
                "roundoff_bound": str(error),
                "integer_norm_accumulation_bound": int(integer_norm_bound),
                "root_columns": [r.tolist() for r in candidates],
                "triangles": tests,
                "uniform_parameter_interval": {
                    "description": "b(s)=tau9-s*(1+sqrt(3))*theta*(f1+f2)/600",
                    "lower": 0,
                    "strict_lower": True,
                    "upper": str(delta),
                },
                "constant_sign_polynomial_count": len(polynomials),
                "constant_sign_polynomials": [[list(c) for c in co] for co in sorted(polynomials)],
                "uniform_triangles": uniform_tests,
            }
        )
        print(
            "PASS",
            tag,
            "mirrors",
            len(rr),
            "nodes",
            nn,
            "triangles",
            tests,
            "uniform s<=",
            delta,
            "polynomials",
            len(polynomials),
            flush=True,
        )
    out = {
        "verified": True,
        "scope": "Full ambient trace exclusion for the two e1/e2 based triangles at the specified basepoint; no global generation or cover nontriviality claimed.",
        "basepoint": "tau9 -(1+sqrt(3))*theta*(f1+f2)/600",
        "arm_swap_fixes_basepoint": True,
        "covering_ball_sinh_squared_bound": "1/20",
        "exact_vertex_margin_polynomials": margins,
        "center": c.tolist(),
        "triangles": [[0, 1, 3], [0, 2, 3]],
        "results": results,
        "seconds": time.monotonic() - started,
    }
    (HERE / "cross_pair_certificate.json").write_text(
        json.dumps(out, indent=2, default=lambda x: int(x)) + "\n"
    )
    print("PASS complete new commuting relation [e1,e2]=1; seconds", round(out["seconds"], 3))


if __name__ == "__main__":
    main()
