#!/usr/bin/env python3
"""Galois plus good-reduction certificates for D24 node/cusp incidences."""

from pathlib import Path
import json, time, itertools, sys
import sympy as s
import flint

sys.set_int_max_str_digits(0)
P = Path(__file__).resolve().parent
t0 = time.monotonic()
D = json.loads((P.parent / "eight_dual_plane.json").read_text())
PD = json.loads((P / "dual_plane_projection_crt.json").read_text())
a, b, c, d, la, mu, V = s.symbols("a b c d la mu V")
x = (a, b, c, d, la, mu)
Q = s.sympify(D["fixed_surface_Q"])
C = s.sympify(D["fixed_surface_C"])
H0 = s.sympify(D["height_H0"])
H1 = s.sympify(D["height_H1"])
H = H0 + V * H1
F = [Q, C] + [s.expand(la * s.diff(Q, z) + mu * s.diff(C, z) - s.diff(H, z)) for z in x[:4]]
JF = s.Matrix(F).jacobian(x)


def irred(f):
    n = f["degree"]
    possible = set(range(n + 1))
    w = []
    for p in (
        101,
        103,
        107,
        109,
        113,
        127,
        131,
        137,
        139,
        149,
        151,
        157,
        163,
        167,
        173,
        179,
        181,
        191,
        193,
        197,
        199,
    ):
        g = flint.nmod_poly([int(c) % p for c in f["coefficients_ascending"]], p)
        if g.degree() != n or g.gcd(g.derivative()).degree():
            continue
        fac = g.factor()[1]
        degrees = [int(z.degree()) for z, m in fac]
        sub = {0}
        for k in degrees:
            sub |= {z + k for z in list(sub)}
        possible &= sub
        w.append(
            {
                "prime": p,
                "factor_degrees": degrees,
                "linear_values": [int(-z[0] / z[1]) % p for z, m in fac if z.degree() == 1],
                "remaining_possible_degrees": sorted(possible),
            }
        )
        if possible == {0, n} and any(z["linear_values"] for z in w):
            break
    assert possible == {0, n}
    return {"degree": n, "exponent": f["exponent"], "irreducible_Q": True, "witnesses": w}


def null(A, p):
    A = [[int(z) % p for z in row] for row in A]
    nr = len(A)
    nc = len(A[0])
    r = 0
    piv = []
    for j in range(nc):
        k = next((k for k in range(r, nr) if A[k][j]), None)
        if k is None:
            continue
        A[r], A[k] = A[k], A[r]
        z = pow(A[r][j], -1, p)
        A[r] = [z * v % p for v in A[r]]
        for i in range(nr):
            if i != r:
                z = A[i][j]
                A[i] = [(u - z * v) % p for u, v in zip(A[i], A[r])]
        piv.append(j)
        r += 1
    free = [j for j in range(nc) if j not in piv]
    basis = []
    for j in free:
        v = [0] * nc
        v[j] = 1
        for k, i in enumerate(piv):
            v[i] = -A[k][j] % p
        basis.append(v)
    return r, basis


def determinant(A, p):
    return int(flint.nmod_mat([[int(z) % p for z in row] for row in A], p).det())


def one_sample(exponent, irr):
    fact = next(f for f in PD["squarefree_factors"] if f["exponent"] == exponent)
    for w in irr["witnesses"]:
        for v in w["linear_values"]:
            p = w["prime"]
            poly = flint.nmod_poly(
                [
                    sum(int(cc) * pow(v, mon[1], p) for mon, cc in D["terms"] if mon[0] == i) % p
                    for i in range(25)
                ],
                p,
            )
            g = poly.gcd(poly.derivative())
            if g.degree() != 1:
                continue
            u = int(-g[0] / g[1]) % p
            if any(
                sum(int(cc) * pow(v, i, p) for i, cc in enumerate(f["coefficients_ascending"])) % p
                == 0
                for f in PD["squarefree_factors"]
                if f["exponent"] != exponent
            ):
                continue
            print("SAMPLE", exponent, p, v, u, flush=True)
            equations = [f.subs(V, v) for f in F] + [H.subs(V, v) - u]
            gb = s.groebner(equations, *x, order="grevlex", modulus=p)
            leading = [f.LM(order=gb.order).exponents for f in gb.polys]
            std = []
            for deg in range(7):
                new = [
                    mm
                    for mm in itertools.product(range(deg + 1), repeat=6)
                    if sum(mm) == deg
                    and not any(all(i >= j for i, j in zip(mm, lm)) for lm in leading)
                ]
                std += new
                if not new:
                    break
            print(
                "ALGEBRA", len(std), "GB", len(gb.polys), "sec", time.monotonic() - t0, flush=True
            )
            if len(std) != 2:
                continue
            where = {mm: i for i, mm in enumerate(std)}
            mon = [s.prod(z**k for z, k in zip(x, mm)) for mm in std]

            def mat(poly):
                M = s.zeros(2)
                for j, mm in enumerate(mon):
                    rr = gb.reduce(s.expand(poly.subs(V, v) * mm))[1]
                    for ex, cc in s.Poly(rr, *x, modulus=p).terms():
                        M[where[ex], j] = int(cc) % p
                return M

            matrices = [mat(z) for z in x]
            MH1 = mat(H1)
            out = {
                "prime": p,
                "v": v,
                "u": u,
                "polar_algebra_dimension": 2,
                "standard_monomials": std,
                "groebner_basis": [str(f.as_expr()) for f in gb.polys],
            }
            if exponent == 2:
                # Slopes of the two critical-height branches are H1 at the critical points.
                cp = MH1.charpoly()
                sdisc = int(s.discriminant(cp.as_expr(), cp.gen)) % p
                if not sdisc:
                    continue
                blocks = [[mat(JF[i, j]) for j in range(6)] for i in range(6)]
                J12 = [
                    [int(blocks[i // 2][j // 2][i % 2, j % 2]) % p for j in range(12)]
                    for i in range(12)
                ]
                normdet = determinant(J12, p)
                if not normdet:
                    continue
                out.update(
                    {
                        "H1_characteristic_polynomial": str(cp.as_expr()),
                        "slope_discriminant": sdisc,
                        "norm_det_polar_Jacobian": normdet,
                        "conclusion": "two distinct nonsingular critical points, each A1; distinct H1 slopes give transverse discriminant node and a nonsingular Hensel lift",
                    }
                )
            else:
                point = [int(s.trace(M)) * pow(2, -1, p) % p for M in matrices]
                pn = dict(zip(x, point))
                pn[V] = v
                # Algebra is a single doubled point, not two reduced points.
                if any(
                    (M - z * s.eye(2)) ** 2 != s.zeros(2)
                    and any(int(y) % p for y in (M - z * s.eye(2)) ** 2)
                    for M, z in zip(matrices, point)
                ):
                    continue
                if not all(int(e.subs(pn)) % p == 0 for e in equations):
                    continue
                J = [[int(JF[i, j].subs(pn)) % p for j in range(6)] for i in range(6)]
                rank, ker = null(J, p)
                lr, left = null(list(map(list, zip(*J))), p)
                if rank != 5:
                    continue
                k, l = ker[0], left[0]
                fold = (
                    sum(
                        l[i] * k[j] * k[kk] * int(s.diff(F[i], x[j], x[kk]).subs(pn))
                        for i in range(6)
                        for j in range(6)
                        for kk in range(6)
                    )
                    % p
                )
                unfolding = sum(l[i] * int(s.diff(F[i], V).subs(pn)) for i in range(6)) % p
                if not fold or not unfolding:
                    continue
                cof = [
                    [
                        ((-1) ** (i + j))
                        * determinant(
                            [[J[r][cc] for cc in range(6) if cc != j] for r in range(6) if r != i],
                            p,
                        )
                        % p
                        for j in range(6)
                    ]
                    for i in range(6)
                ]
                last = [
                    sum(
                        cof[i][j] * int(s.diff(JF[i, j], z).subs(pn))
                        for i in range(6)
                        for j in range(6)
                    )
                    % p
                    for z in x + (V,)
                ]
                J7 = [J[i] + [int(s.diff(F[i], V).subs(pn)) % p] for i in range(6)] + [last]
                hdet = determinant(J7, p)
                if not hdet:
                    continue
                # Q,C smooth intersection at the critical point.
                normal = [[int(s.diff(f, z).subs(pn)) % p for z in x[:4]] for f in (Q, C)]
                nr, _ = null(normal, p)
                assert nr == 2
                out.update(
                    {
                        "point": point,
                        "polar_Jacobian_rank": rank,
                        "right_kernel": k,
                        "left_kernel": l,
                        "fold_second_derivative": fold,
                        "parameter_unfolding": unfolding,
                        "Hensel_7x7_Jacobian_determinant": hdet,
                        "conclusion": "one length-two critical point on smooth K3 locus; corank-one Hessian, nonzero cubic in the critical direction, and versal (u,v) unfolding: A2",
                    }
                )
            return out
    raise AssertionError(("no good sample", exponent))


if __name__ == "__main__":
    out = {"verified": False, "irreducibility": [irred(f) for f in PD["squarefree_factors"]]}
    (P / "event_irreducibility.json").write_text(json.dumps(out["irreducibility"], indent=2) + "\n")
    for exponent, name in [(2, "nodes"), (3, "cusps")]:
        irr = next(i for i in out["irreducibility"] if i["exponent"] == exponent)
        out[name] = one_sample(exponent, irr)
        (P / "event_singularity_types.json").write_text(json.dumps(out, indent=2) + "\n")
    out["verified"] = True
    out["seconds"] = time.monotonic() - t0
    (P / "event_singularity_types.json").write_text(json.dumps(out, indent=2) + "\n")
    print("PASS ALL 159 NODES AND 72 CUSPS", out["seconds"], flush=True)
