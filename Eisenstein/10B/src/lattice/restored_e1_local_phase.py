#!/usr/bin/env python3
"""Finite local check of a common f1,e1,d1 meridian marking near the B1 wall."""

from transport_arithmetic import *
from fi23_trace_types import roots_exact

lat = json.loads((HERE / "fi23_lattice_exact.json").read_text())
NG = np.array(lat["N_Gram"], dtype=object)
rc = np.array(lat["Y532_root_columns"], dtype=object)
rn = {t: rc[:, i] for i, t in enumerate(lat["Y532_labels"])}
TN = np.concatenate(
    [np.zeros((1, 2, 2), dtype=object), tau[[0, 1, 2, 3, 4, 5, 7, 8, 9, 10]]], axis=0
)
R = np.stack([rn["f1"], -rn["e1"], rn["d1"]], axis=1)
GG = ar.mm(ar.mm(ar.bar(R).transpose(1, 0, 2), NG), R)
assert np.array_equal(GG, ar.chain(3))
gzi = ar.e_to_z(GG).inv()
x0 = np.zeros((3, 2, 2), dtype=object)
for k in range(2):
    hs = np.array([ar.hp(R[:, i], TN[:, k], NG) for i in range(3)], dtype=object)
    x0[:, k] = np.array(list(gzi * sp.Matrix(list(hs.flat))), dtype=object).reshape(3, 2)
y0 = np.array([ar.hp(BE[0], tau[:, k], G) / sp.Integer(6) for k in range(2)], dtype=object)
yieldroots, nodes = roots_exact(ar.real_gram(GG))
units = [np.array(u, dtype=object) for u in [(1, 0), (0, 1), (-1, -1), (-1, 0), (0, -1), (1, 1)]]


def canon(v):
    return min(tuple(map(int, ar.mul(v, u).flat)) for u in units)


roots = np.array(
    [
        np.array(v, dtype=object).reshape(3, 2)
        for v in sorted({canon(np.array(x, dtype=object).reshape(3, 2)) for x in yieldroots})
    ],
    dtype=object,
)
assert len(roots) == 12
basis = [np.eye(6, dtype=object)[:, 2 * i].reshape(3, 2) for i in range(3)]


def proj(v, rr):
    VV = np.stack(rr, axis=1)
    gg = ar.mm(ar.mm(ar.bar(VV).transpose(1, 0, 2), GG), VV)
    gi = ar.e_to_z(gg).inv()
    q = v.copy()
    for k in range(2):
        hs = np.array([ar.hp(r, v[:, k], GG) for r in rr], dtype=object)
        co = np.array(list(gi * sp.Matrix(list(hs.flat))), dtype=object).reshape(len(rr), 2)
        q[:, k] -= ar.mul(VV, co[None, :, :]).sum(axis=1)
    return q


records = []
for epsilon_sign in [-1, 1]:
    x = x0.copy()
    x[0] += epsilon_sign * y0 / sp.Integer(100)
    bad = []
    rows = []
    for i, j in itertools.combinations(range(3), 2):
        qq = proj(x, [basis[i], basis[j]])
        for k in [i, j]:
            verts = [clear(v) for v in [x, proj(x, [basis[k]]), qq]]
            vals = [
                np.array([[ar.hp(r, v[:, t], GG) for t in range(2)] for r in roots], dtype=object)
                for v in verts
            ]
            support = [ii for ii, z in enumerate(vals[-1]) if not z.any()]
            hits = [ii for ii in range(12) if contains_zero([plane(v[ii]) for v in vals])]
            failures = sorted(set(hits) - set(support))
            if failures:
                bad.append([i, j, k, failures])
            rows.append(
                {"pair": [i, j], "side": k, "support": support, "hits": hits, "bad": failures}
            )
    records.append({"epsilon_sign": epsilon_sign, "bad": bad, "triangles": rows})
    print("epsilon sign", epsilon_sign, "bad", bad)
out = {
    "local_basis": ["f1", "-e1", "d1"],
    "local_Gram": GG.tolist(),
    "epsilon_reference": "epsilon = sign * h(B1,tau9)/600",
    "records": records,
    "root_lines": roots.astype(int).tolist(),
    "base_coordinates_without_epsilon": [[[str(a) for a in t] for t in row] for row in x0],
    "normal_phase_reference": [[str(a) for a in row] for row in y0],
}
(HERE / "restored_e1_local_phase.json").write_text(json.dumps(out, indent=2) + "\n")

# Prove the negative phase works throughout a punctured interval, so it
# can be made arbitrarily small after the compact all-trace transports.
x1 = x0.copy()
x1[0] -= y0
polynomials = {}


def add_poly(v0, v1, vm):
    co = [
        np.array(v0, dtype=object),
        (np.array(v1, dtype=object) - np.array(vm, dtype=object)) / sp.Integer(2),
        (np.array(v1, dtype=object) + np.array(vm, dtype=object)) / sp.Integer(2)
        - np.array(v0, dtype=object),
    ]
    dd = math.lcm(*(int(sp.Rational(a).q) for c in co for a in c))
    co = [tuple(int(a * dd) for a in c) for c in co]
    if not any(any(c) for c in co):
        return
    # Positive integer rescaling does not affect a sign or zero test.
    g = math.gcd(*(abs(a) for c in co for a in c))
    co = tuple(tuple(a // g for a in c) for c in co)
    polynomials[co] = co


def scalar_tests(vals):
    zz = [plane(v) for v in vals]
    out = [component for z in zz for component in z]
    cr = [cross(zz[1], zz[2]), cross(zz[2], zz[0]), cross(zz[0], zz[1])]
    out += cr + [tuple(sum(v[i] for v in cr) for i in range(2))]
    out += [dot(zz[i], zz[j]) for i, j in itertools.combinations(range(3), 2)]
    return out


for i, j in itertools.combinations(range(3), 2):
    for k in [i, j]:
        vzero = [x0, proj(x0, [basis[k]]), proj(x0, [basis[i], basis[j]])]
        vone = [x1, proj(x1, [basis[k]]), proj(x1, [basis[i], basis[j]])]
        dd = math.lcm(*(int(sp.Rational(a).q) for v in vzero + vone for a in v.flat))
        vzero = [
            np.array([int(a * dd) for a in v.flat], dtype=object).reshape(3, 2, 2) for v in vzero
        ]
        vone = [
            np.array([int(a * dd) for a in v.flat], dtype=object).reshape(3, 2, 2) for v in vone
        ]
        vminus = [2 * a - b for a, b in zip(vzero, vone)]
        for r in roots:
            evals = []
            for vertices in [vzero, vone, vminus]:
                vals = [
                    np.array([ar.hp(r, v[:, t], GG) for t in range(2)], dtype=object)
                    for v in vertices
                ]
                evals.append(scalar_tests(vals))
            for pp in zip(*evals):
                add_poly(*pp)


def lower_sign_margin(co, delta):
    first = next(i for i, c in enumerate(co) if any(c))
    s = esign(co[first])
    margin = np.array(co[first], dtype=object) * s
    for j in range(first + 1, 3):
        margin -= np.array(co[j], dtype=object) * esign(co[j]) * delta ** (j - first)
    den = math.lcm(*(int(sp.Rational(a).q) for a in margin))
    return esign([int(a * den) for a in margin])


delta = sp.Rational(1, 100)
while not all(lower_sign_margin(co, delta) > 0 for co in polynomials.values()):
    delta /= 10
assert delta == sp.Rational(1, 100)
out["uniform_negative_phase_interval"] = {
    "lower": 0,
    "upper": str(delta),
    "strict_lower": True,
    "reference": "epsilon = -t * h(B1,tau9)/6",
    "nonzero_real_polynomials_with_constant_sign": len(polynomials),
    "certificate": "For every polynomial c_k t^k + ... used by the convex-hull test, |c_k| > sum_{j>k}|c_j| delta^(j-k) in Q(sqrt(3)).",
    "polynomial_coefficients": [[list(c) for c in co] for co in sorted(polynomials)],
}
(HERE / "restored_e1_local_phase.json").write_text(json.dumps(out, indent=2) + "\n")
print("PASS uniform negative phase 0 < t <=", delta, "constant-sign polynomials", len(polynomials))
