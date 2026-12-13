#!/usr/bin/env python3
"""Actual common nine-node access by shrinking the rational perturbation.

Uniform complex Krawczyk tubes follow all34 critical points of the
(3,3) pencil and all18 transverse base points for |epsilon|<=10^-6.
At epsilon=0 the critical points are the9 PQ-grid nodes,16 ordinary
critical-product nodes, and9 RS-grid nodes in the reciprocal chart.
This gives a common based deformation of the nine near-zero nooses
into an arbitrarily small simultaneous Segre smoothing chart.
"""

from pathlib import Path
import itertools, json, sys, time
import sympy as sp
import hl_critical_certificate as C
from flint import acb, arb, acb_mat, acb_poly

HERE = Path(__file__).resolve().parent
started = time.time()
x, y, t, e = sp.symbols("x y t epsilon")
P = x**3 - 3 * x + 1
R = x**3 + x * x + 1
Q = y**3 - 3 * y - 1
S = y**3 + 2 * y * y + 2 * y + 3
A = sp.rem(sp.rem(R * S * (x + 10 * y), P, x), Q, y).expand()
B = sp.rem(sp.rem(P * Q * (x + 10 * y), R, x), S, y).expand()
E = arb("1/1000000")


def norm(M):
    return max(
        sum((abs(M[i, j]) for j in range(M.ncols())), arb(0)).upper() for i in range(M.nrows())
    )


def compile_expr(f, variables):
    return [(p, acb(int(v.p)) / int(v.q)) for p, v in sp.Poly(f, *variables).terms()]


def evaluate(terms, values):
    total = acb(0)
    for powers, c in terms:
        v = c
        for z, n in zip(values, powers):
            if n:
                v *= z**n
        total += v
    return total


def compose(terms, polys):
    total = acb_poly([0])
    for powers, c in terms:
        v = acb_poly([c])
        for z, n in zip(polys, powers):
            if n:
                v *= z**n
        total += v
    return total


def roots(f, z):
    p = sp.Poly(f, z)
    rr = acb_poly([int(v) for v in p.all_coeffs()[::-1]]).roots(tol=2.0**-175, maxprec=2048)
    assert len(rr) == p.degree()
    return sorted(rr, key=lambda v: (float(v.real.mid()), float(v.imag.mid())))


class TubeSystem:
    def __init__(self, eqs, variables):
        self.variables = list(variables)
        self.n = len(variables)
        allvars = self.variables + [e]
        self.f = [compile_expr(f, allvars) for f in eqs]
        self.J = [[compile_expr(sp.diff(f, z), allvars) for z in variables] for f in eqs]
        self.de = [compile_expr(sp.diff(f, e), allvars) for f in eqs]
        self.H = [
            [[compile_expr(sp.diff(f, z, w), allvars) for z in variables] for f in eqs]
            for w in variables
        ]

    def matrix(self, rows, values):
        return acb_mat([[evaluate(f, values) for f in row] for row in rows])

    def tube(self, Z, name):
        n = self.n
        I = acb_mat([[int(i == j) for j in range(n)] for i in range(n)])
        J0 = self.matrix(self.J, Z + [acb(0)])
        V = J0.inv()
        U = V * acb_mat([[-evaluate(f, Z + [acb(0)])] for f in self.de])
        # Z is an exactly specified algebraic solution at epsilon=0.
        # U=-J(Z,0)^(-1) F_e(Z,0) is its exact derivative.  Both equalities
        # are the implicit-function equations, so coefficients0 and1 of
        # F(Z+epsilon U,epsilon) vanish identically before interval bounds.
        polys = [acb_poly([Z[k], E * U[k, 0]]) for k in range(n)] + [acb_poly([0, E])]
        ff = [compose(f, polys) for f in self.f]
        maxdeg = max(f.degree() for f in ff)
        move = arb(0)
        ag = []
        for k in range(2, maxdeg + 1):
            ag.append(V * acb_mat([[f[k]] for f in ff]))
        move = max(sum((abs(v[k, 0]) for v in ag), arb(0)).upper() for k in range(n))
        jj = [[compose(f, polys) for f in row] for row in self.J]
        kline = arb(0)
        for k in range(max(f.degree() for row in jj for f in row) + 1):
            W = V * acb_mat([[f[k] for f in row] for row in jj])
            kline += norm(I - W if k == 0 else W)
        assert kline < arb("3/4"), (name, "linear", kline)
        radius = (2 * move / (1 - kline) + arb(2) ** -160).upper()
        shifts = [(E * abs(U[k, 0])).upper() for k in range(n)]
        Zbox = [
            acb(
                arb(Z[k].real.mid(), shifts[k] + radius + abs(Z[k].real - Z[k].real.mid())),
                arb(Z[k].imag.mid(), shifts[k] + radius + abs(Z[k].imag - Z[k].imag.mid())),
            )
            for k in range(n)
        ]
        Ebox = acb(arb(0, E), arb(0, E))
        lip = sum((norm(V * self.matrix(H, Zbox + [Ebox])) for H in self.H), arb(0))
        kappa = kline + radius * lip
        assert move + kappa * radius < radius, (name, "inclusion", move, kappa, radius)
        return {
            "name": name,
            "center": Z,
            "derivative": [U[k, 0] for k in range(n)],
            "radius": radius,
            "kline": kline,
            "kappa": kappa,
            "normalized_inclusion_gap": (radius - move - kappa * radius) / radius,
            "coordinate_shift_bounds": shifts,
            "quadratic_remainder_bound": radius / E**2,
        }


def export(rec):
    return {k: ([str(x) for x in v] if isinstance(v, list) else str(v)) for k, v in rec.items()}


rxP = roots(P, x)
ryQ = roots(Q, y)
rxR = roots(R, x)
ryS = roots(S, y)
assert all(v.imag.contains(0) for v in rxP + ryQ)
assert sp.gcd(P, R) == sp.gcd(Q, S) == 1
F = P * Q + t * R * S + e * (A + t * B)
G = R * S + t * P * Q + e * (B + t * A)
finite = TubeSystem([F, sp.diff(F, x), sp.diff(F, y)], [x, y, t])
infinite = TubeSystem([G, sp.diff(G, x), sp.diff(G, y)], [x, y, t])
base = TubeSystem([P * Q + e * A, R * S + e * B], [x, y])

near = []
far = []
inverse = []
basepoints = []
for i, a in enumerate(rxP):
    for j, b in enumerate(ryQ):
        rec = finite.tube([a, b, acb(0)], f"PQ_grid_{i}_{j}")
        rec["grid_pair"] = [i, j]
        near.append(rec)
for i, a in enumerate(rxR):
    for j, b in enumerate(ryS):
        rec = infinite.tube([a, b, acb(0)], f"RS_grid_{i}_{j}")
        rec["grid_pair"] = [i, j]
        inverse.append(rec)

criticalP = roots(sp.diff(P, x) * R - P * sp.diff(R, x), x)
criticalQ = roots(sp.diff(Q, y) * S - Q * sp.diff(S, y), y)
for i, a in enumerate(criticalP):
    for j, b in enumerate(criticalQ):
        pa = evaluate(compile_expr(P, [x]), [a])
        ra = evaluate(compile_expr(R, [x]), [a])
        qb = evaluate(compile_expr(Q, [y]), [b])
        sb = evaluate(compile_expr(S, [y]), [b])
        assert abs(ra) > 0 and abs(sb) > 0
        v = -pa * qb / (ra * sb)
        far.append(finite.tube([a, b, v], f"critical_product_{i}_{j}"))
for i, a in enumerate(rxP):
    for j, b in enumerate(ryS):
        basepoints.append(base.tube([a, b], f"base_PS_{i}_{j}"))
for i, a in enumerate(rxR):
    for j, b in enumerate(ryQ):
        basepoints.append(base.tube([a, b], f"base_RQ_{i}_{j}"))
assert len(near) == 9 and len(far) == 16 and len(inverse) == 9 and len(basepoints) == 18

# The base points remain distinct and transverse.  They account for all
# 18 intersections of two(3,3) curves, including the projective boundary.
basegaps = []
for a, b in itertools.combinations(basepoints, 2):
    gap = max(
        (
            abs(a["center"][k] - b["center"][k])
            - a["coordinate_shift_bounds"][k]
            - b["coordinate_shift_bounds"][k]
            - a["radius"]
            - b["radius"]
        ).lower()
        for k in range(2)
    )
    assert gap > 0
    basegaps.append(gap)

# At epsilon!=0 the near-grid values are distinct: their remainder has
# a double zero at0, so Schwarz gives |err(eps)|<=radius |eps/E|^2.
neargaps = []
inversegaps = []
for data, gaps in [(near, neargaps), (inverse, inversegaps)]:
    for a, b in itertools.combinations(data, 2):
        gap = (
            abs(a["derivative"][2] - b["derivative"][2]) - (a["radius"] + b["radius"]) / E
        ).lower()
        assert gap > 0
        gaps.append(gap)
    for a in data:
        assert abs(a["derivative"][2]) - a["radius"] / E > 0

nearbound = max((a["coordinate_shift_bounds"][2] + a["radius"]).upper() for a in near)
inversebound = max((a["coordinate_shift_bounds"][2] + a["radius"]).upper() for a in inverse)
assert nearbound < 32 * E and inversebound < arb("1/1000")
fardistance = min(
    (abs(a["center"][2]) - a["coordinate_shift_bounds"][2] - a["radius"]).lower() for a in far
)
farupper = max(
    (abs(a["center"][2]) + a["coordinate_shift_bounds"][2] + a["radius"]).upper() for a in far
)
assert fardistance > 32 * E and farupper < 1 / inversebound
fargaps = []
for a, b in itertools.combinations(far, 2):
    gap = (
        abs(a["center"][2] - b["center"][2])
        - a["coordinate_shift_bounds"][2]
        - b["coordinate_shift_bounds"][2]
        - a["radius"]
        - b["radius"]
    ).lower()
    assert gap > 0
    fargaps.append(gap)

# Match the nine previously certified actual pencil nodes by their exact
# isolating parameter discs, not by a root Gram matrix.
disc = json.loads((HERE / "kondo_pencil_exact_discriminant.json").read_text())
punctures = acb_poly([int(v) for v in disc["factors"][0]["coefficients"][::-1]]).roots(
    tol=2.0**-165, maxprec=2048
)
index_data = json.loads((HERE / "hl_grid_internal_inputs.json").read_text())["inputs"]
from hl_node_transport import undyadic

mapping = []
for a in near:
    predicted = a["center"][2] + E * a["derivative"][2]
    hits = [p for p in punctures if abs(p - predicted) < a["radius"]]
    assert len(hits) == 1, (a["name"], predicted, a["radius"], len(hits))
    p = hits[0]
    indices = [
        d["node_index"] for d in index_data if abs(p - undyadic(d["center"])) < arb(2) ** -40
    ]
    assert len(indices) == 1
    mapping.append(
        {
            "grid_pair": a["grid_pair"],
            "pencil_node_index": indices[0],
            "slope": str(a["derivative"][2]),
            "parameter_root": str(p),
        }
    )

# Replace the old radial tails by a common stem ending at32i epsilon.
# The triangular homotopies are genuinely node-free in the fixed pencil.
common = acb(0, 32 * E)
oldbase = acb(0, 1)
tail_cert = []
for rec in index_data:
    inner = undyadic(rec["inner"])
    tri = [oldbase, common, inner]
    orientation = ((common - oldbase).conjugate() * (inner - oldbase)).imag
    assert orientation > 0 or orientation < 0
    witnesses = []
    for p in punctures:
        crosses = [((v - u).conjugate() * (p - u)).imag for u, v in zip(tri, tri[1:] + tri[:1])]
        candidates = (
            [k for k, z in enumerate(crosses) if z < 0]
            if orientation > 0
            else [k for k, z in enumerate(crosses) if z > 0]
        )
        assert candidates, (rec["node_index"], p, crosses)
        witnesses.append(candidates[0])
    tail_cert.append(
        {
            "pencil_node_index": rec["node_index"],
            "triangle_vertices": [
                C.dyadic(tri[0]),
                {"real_rational": [0, 1], "imaginary_rational": [32, 1000000]},
                C.dyadic(tri[2]),
            ],
            "all_34_exterior_witnesses": witnesses,
        }
    )

out = {
    "verified": True,
    "scope": "Actual common based deformation of all nine grid nooses into the simultaneous Segre node chart. "
    "The canonical physical ambient frame is a separate binding input.",
    "epsilon_radius": "1/1000000",
    "common_base_parameter": "32*i*epsilon",
    "actual_family": str(F),
    "reciprocal_family": str(G),
    "PQ_grid_critical_tubes": [export(a) for a in near],
    "finite_critical_product_tubes": [export(a) for a in far],
    "RS_grid_reciprocal_tubes": [export(a) for a in inverse],
    "transverse_basepoint_tubes": [export(a) for a in basepoints],
    "near_grid_parameter_absolute_upper": str(nearbound),
    "finite_critical_parameter_absolute_lower": str(fardistance),
    "finite_critical_parameter_absolute_upper": str(farupper),
    "infinite_grid_reciprocal_parameter_absolute_upper": str(inversebound),
    "minimum_near_grid_scaled_separation": str(min(neargaps)),
    "minimum_reciprocal_grid_scaled_separation": str(min(inversegaps)),
    "minimum_finite_parameter_separation": str(min(fargaps)),
    "minimum_basepoint_spatial_separation": str(min(basegaps)),
    "actual_grid_labels": mapping,
    "fixed_epsilon_tail_homotopies": tail_cert,
    "completeness_reason": "18 transverse affine base points exhaust the Bezout intersection. "
    "Bertini gives a smooth general member. The(3,3) discriminant degree is34; "
    "the34 mutually distinct ordinary-node branches at epsilon!=0 exhaust its intersection.",
    "local_chart_reason": "For positive real epsilon the nine near-zero critical values are real and ordered. "
    "They stay in |t|<32epsilon and every other critical value stays outside that disk. "
    "The common base32i epsilon and its upper tails shrink continuously to the Segre grid. "
    "For sufficiently small epsilon they lie in the ordinary simultaneous versal chart, "
    "so their nine meridians are the ordered local axes under one common base transport.",
    "seconds": time.time() - started,
}
(HERE / "kondo_segre_node_deformation.json").write_text(json.dumps(out, indent=2) + "\n")
print("PASS34 critical and18 basepoint tubes; actual common Segre9-tuple")
print("Near bound", nearbound, "far lower", fardistance, "scaled spacing", min(neargaps))
print("seconds", out["seconds"])
