#!/usr/bin/env python3
"""Certified two-root local discs and exact polar seeds for braid transport.

The subsequent C++ transporter uses only dyadic centres and radii.  For
each branch value this script proves, by a uniform bivariate Rouche bound,
that the prescribed u-disc contains exactly two roots for the entire
prescribed v-disc.  That v-disc contains exactly one discriminant value.
"""

from pathlib import Path
import json, math, sys, time
import flint

sys.set_int_max_str_digits(0)
P = Path(__file__).resolve().parent
start = time.monotonic()
flint.ctx.prec = 640
D = json.loads((P / "determinantal_dual_plane.json").read_text())
C = json.loads((P / "determinantal_dual_plane_projection_crt.json").read_text())
R = json.loads((P / "determinantal_polar30_vminus_half.json").read_text())
terms = {tuple(m): int(c) for m, c in D["terms"]}
lc = terms[(30, 0)]
polys = [
    flint.acb_poly([flint.fmpq(terms.get((i, j), 0), lc) for j in range(31 - i)]) for i in range(31)
]


def coeff(v):
    return [p(v) for p in polys]


def shift_poly(p, c):
    return p(flint.acb_poly([c, 1]))


def dyadic_below(x, extra=0):
    return math.ldexp(1.0, math.floor(math.log2(x)) - extra)


def ball_mid(z):
    return complex(float(z.real), float(z.imag))


def ac(z):
    return flint.acb(float(z.real), float(z.imag))


# Exact base polar algebra, all thirty points.
up = flint.fmpq_poly([flint.fmpq(c) for c in reversed(R["u_polynomial_coefficients_descending"])])
u0 = flint.acb_poly(up).roots(tol=flint.arb("1e-100"), maxprec=4096)
xpolys = [
    flint.acb_poly([flint.fmpq(c) for c in a])
    for a in R["x_coordinates_as_u_polynomials_ascending"]
]
seeds = [[p(u) for p in xpolys] for u in u0]
print("Thirty polar seeds isolated", flush=True)
# Re-isolate projection values at higher precision for derivative-root tests.
branches = []
cache = P / "determinantal_projection_roots_640.json"
if cache.exists():
    for z in json.loads(cache.read_text()):
        branches.append((flint.acb(flint.arb(z["real"]), flint.arb(z["imag"])), z["exponent"]))
else:
    for source in C["squarefree_factors"]:
        p = flint.fmpz_poly([int(c) for c in source["coefficients_ascending"]])
        for z, m in p.complex_roots():
            assert m == 1
            branches.append((z, source["exponent"]))
        print("Projection roots", source["degree"], "seconds", time.monotonic() - start, flush=True)
    cache.write_text(
        json.dumps(
            [{"real": str(z.real), "imag": str(z.imag), "exponent": e} for z, e in branches],
            indent=2,
        )
        + "\n"
    )
branches.sort(key=lambda z: (float(z[0].real), float(z[0].imag), z[1]))
assert all(
    not branches[i][0].overlaps(branches[j][0]) for i in range(len(branches)) for j in range(i)
)
centres = [ball_mid(z) for z, e in branches]
records = []
for index, (vbox, exponent) in enumerate(branches):
    vc = centres[index]
    V = ac(vc)
    nearest = min(abs(vc - w) for j, w in enumerate(centres) if j != index)
    rho = dyadic_below(nearest, 6)
    assert (vbox - V).abs_upper() < rho / 1000
    for j, (w, e) in enumerate(branches):
        if j != index:
            assert (w - V).abs_lower() > 4 * rho
    f = flint.acb_poly(coeff(vbox))
    crit = f.derivative().roots(tol=flint.arb("1e-90"), maxprec=4096)
    candidates = [z for z in crit if f(z).contains(0)]
    assert len(candidates) == 1, (index, len(candidates))
    critical = candidates[0]
    uc = ball_mid(critical)
    U = ac(uc)
    nearest_u = min(float((z - U).abs_lower()) for z in crit if not z.overlaps(critical))
    Rmax = dyadic_below(nearest_u, 4)
    # Bivariate Taylor coefficients f(U+X,V+Y), represented by rows in Y.
    shifted_v = [shift_poly(p, V) for p in polys]
    tay = []
    for j in range(31):
        row = flint.acb_poly([p[j] for p in shifted_v])
        tay.append(shift_poly(row, U))
    a20 = tay[0][2].abs_lower()
    assert a20 > 0
    success = False
    for shrink in range(32):
        for shrinkR in range(16):
            uradius = Rmax * 2.0 ** (-shrinkR)
            remainder = flint.arb(0)
            for j, row in enumerate(tay):
                for i in range(len(row)):
                    if (i, j) == (2, 0):
                        continue
                    remainder += row[i].abs_upper() * flint.arb(uradius) ** i * flint.arb(rho) ** j
            dominant = a20 * flint.arb(uradius) ** 2
            if dominant > remainder:
                success = True
                break
        if success:
            break
        rho /= 4
    assert success, index
    rec = {
        "id": index,
        "exponent": exponent,
        "v_real_hex": vc.real.hex(),
        "v_imag_hex": vc.imag.hex(),
        "v_radius_hex": rho.hex(),
        "u_real_hex": uc.real.hex(),
        "u_imag_hex": uc.imag.hex(),
        "u_radius_hex": uradius.hex(),
        "rouche_ratio_upper": float((remainder / dominant).upper()),
        "v_root_enclosure": [str(vbox.real), str(vbox.imag)],
        "u_critical_enclosure": [str(critical.real), str(critical.imag)],
    }
    records.append(rec)
    if index % 20 == 0:
        print("Local Rouche discs", index, "seconds", time.monotonic() - start, flush=True)
with (P / "determinantal_braid_input.txt").open("w") as out:
    out.write("30 387 -0.5 0\n")
    for point in seeds:
        out.write(" ".join(str(float(z.real)) + " " + str(float(z.imag)) for z in point) + "\n")
    for r in records:
        out.write(
            " ".join(
                str(r[k])
                for k in [
                    "id",
                    "exponent",
                    "v_real_hex",
                    "v_imag_hex",
                    "v_radius_hex",
                    "u_real_hex",
                    "u_imag_hex",
                    "u_radius_hex",
                ]
            )
            + "\n"
        )
(P / "determinantal_braid_local_discs.json").write_text(
    json.dumps(
        {
            "verified": True,
            "arb_precision_bits": 640,
            "seed_count": 30,
            "local_discs": records,
            "seconds": time.monotonic() - start,
            "scope": "Local two-root and branch discs; open-path transport is certified separately.",
        },
        indent=2,
    )
    + "\n"
)
print("PASS all 387 local discs", time.monotonic() - start, flush=True)
