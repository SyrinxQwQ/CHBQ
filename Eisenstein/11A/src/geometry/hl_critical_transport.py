#!/usr/bin/env python3
"""Construct the cubic family for actual HL critical-value transport.

The --probe mode is discovery only.  It follows all sixteen critical
points from the fixed separated Fermat morsification.  No source word
or certified homotopy is inferred from this numerical mode.
"""

from pathlib import Path
import argparse, itertools, json, time
import numpy as np
import sympy as sp

HERE = Path(__file__).resolve().parent
z = sp.symbols("z00 z01 z10 z11")
x, y, t, s = sp.symbols("x y t s")
P = x**3 - 3 * x + 1
R = x**3 + x**2 + 1
Q = y**3 - 3 * y - 1
S = y**3 + 2 * y**2 + 2 * y + 3
A = sp.rem(sp.rem(R * S * (x + 10 * y), P, x), Q, y).expand()
B = sp.rem(sp.rem(P * Q * (x + 10 * y), R, x), S, y).expand()
F = P * Q + A / sp.Integer(10**6) + t * (R * S + B / sp.Integer(10**6))
c = 0
for (a, b), coeff in sp.Poly(F, x, y).terms():
    m = min(a, b)
    c += coeff * z[3] ** m * z[2] ** (a - m) * z[1] ** (b - m) * z[0] ** (3 - max(a, b))
q = z[0] * z[3] - z[1] * z[2]
d = [sp.Rational(1, 2) ** j for j in (7, 11, 15, 19)]
fhl = sum(w**3 - 3 * di**2 * w for w, di in zip(z, d))
ft = q + c
assert sp.expand(c.subs(dict(zip(z, [1, y, x, x * y]))) - F) == 0
connect = sp.expand((1 - s) * fhl + s * ft.subs(t, sp.I))


def model(expr, parameter):
    grad = [sp.diff(expr, w) for w in z]
    hess = [[sp.diff(v, w) for w in z] for v in grad]
    dg = [sp.diff(v, parameter) for v in grad]
    fun = sp.lambdify((*z, parameter), [expr, grad, hess, dg], "numpy", cse=True)
    return {
        "expr": expr,
        "parameter": parameter,
        "grad": grad,
        "hess": hess,
        "dsgrad": dg,
        "numeric": fun,
    }


CONNECTION = model(connect, s)
FAMILY = model(ft, t)


def numeric_data(M, Z, T):
    value, g, h, dg = M["numeric"](*Z, T)
    return (
        complex(value),
        np.array(g, dtype=complex),
        np.array(h, dtype=complex),
        np.array(dg, dtype=complex),
    )


def newton(M, Z, T, maxiter=30):
    Z = np.array(Z, dtype=complex)
    for _ in range(maxiter):
        v, g, H, dg = numeric_data(M, Z, T)
        try:
            dz = np.linalg.solve(H, g)
        except np.linalg.LinAlgError:
            return None
        Z -= dz
        if np.max(np.abs(dz)) < 1e-13 * (1 + np.max(np.abs(Z))):
            return Z
    return None


def probe():
    started = time.time()
    roots = np.array(
        [
            [(-1 if bit == 0 else 1) * float(di) for bit, di in zip(bits, d)]
            for bits in itertools.product(range(2), repeat=4)
        ],
        dtype=complex,
    )
    point = 0.0
    step = 2.0**-40
    accepted = []
    attempts = 0
    while point < 1:
        step = min(step, 1 - point)
        end = point + step
        new = []
        valid = True
        attempts += 1
        sep = min(np.max(np.abs(roots[i] - roots[j])) for i in range(16) for j in range(i))
        for Z in roots:
            _, g, H, dg = numeric_data(CONNECTION, Z, point)
            try:
                guess = Z - step * np.linalg.solve(H, dg)
            except np.linalg.LinAlgError:
                valid = False
                break
            zz = newton(CONNECTION, guess, end)
            if zz is None or np.max(np.abs(zz - Z)) > sep / 3:
                valid = False
                break
            new.append(zz)
        if valid:
            new = np.array(new)
            mind = min(np.max(np.abs(new[i] - new[j])) for i in range(16) for j in range(i))
            valid = mind > sep / 4
        if not valid:
            step /= 2
            assert step > 1e-30, (point, sep)
            continue
        roots = new
        point = end
        values = [numeric_data(CONNECTION, Z, point)[0] for Z in roots]
        accepted.append(
            {
                "s": point,
                "step": step,
                "minimum_root_Linf_separation": float(mind),
                "maximum_root_abs": float(np.abs(roots).max()),
            }
        )
        step *= 1.4
        if len(accepted) % 100 == 0:
            print("PROBE", len(accepted), point, step, flush=True)
        assert len(accepted) < 100000
    out = {
        "scope": "DISCOVERY ONLY: uncertified numerical predictor/Newton transport; "
        "no actual source-word conclusion is inferred.",
        "Fermat_d_values": [str(a) for a in d],
        "bit_order": "lexicographic; bit0 is the negative critical coordinate",
        "target_affine_cubic": str(ft.subs(t, sp.I)),
        "connection": "(1-s)*f_HL+s*f_i, real s from 0 to 1",
        "steps": accepted,
        "attempts": attempts,
        "target_critical_points": [[[v.real, v.imag] for v in row] for row in roots],
        "target_critical_values": [[v.real, v.imag] for v in values],
        "seconds": time.time() - started,
    }
    (HERE / "hl_critical_transport_probe.json").write_text(json.dumps(out, indent=2) + "\n")
    print("PROBE finished", len(accepted), "steps", out["seconds"], "seconds", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--probe", action="store_true")
    args = ap.parse_args()
    if args.probe:
        probe()
    else:
        print("Shared explicit model; use --probe for numerical discovery only.")
