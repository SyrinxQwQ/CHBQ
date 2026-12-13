"""Add the loop across the Weierstrass-pole divisor to the nine-hole chart."""

import argparse
import json
from pathlib import Path

import numpy as np
import sympy as sp

from braid_monodromy import (
    artin_action,
    best_matching,
    evaluate_permutation,
    free_reduce,
    inverse,
    read_crossings,
    step_along,
)
from certify_braids import Polynomial, ZERO, add, bound, low, point
from f1_filling import coefficients
from marked_presentation import abelian_data, eliminate, marked, save


def based_artin(word, slot, strands):
    images = artin_action(strands, word)
    mid = len(images[slot]) // 2
    stem = images[slot][:mid]
    assert images[slot] == stem + [slot + 1] + inverse(stem)

    def omit(seq):
        return [
            (abs(i) - (abs(i) > slot + 1)) * (1 if i > 0 else -1) for i in seq if abs(i) != slot + 1
        ]

    return [
        free_reduce(inverse(omit(stem)) + omit(r) + omit(stem))
        for i, r in enumerate(images)
        if i != slot
    ]


def filling(degree_f=False):
    axis = complex(np.exp(0.326j))
    w0 = (-15 + 300j) / axis
    a_square, d0, f0 = coefficients()
    u = 0.357 + 0.596j

    def critical(cf):
        cf = np.trim_zeros(cf, "f")
        return np.polyval(cf, np.roots(np.polyder(cf)))

    def holes(v):
        if degree_f:
            f = f0.copy()
            f[1] += 3 * (v - 1)
            return np.r_[-critical(a_square - f), critical(f), w0]
        a = np.array([v, 1, 2 + 2 * u, u])
        return np.r_[-critical(np.polymul(a, a) - f0), critical(f0), w0]

    # Use the exact dyadic w0 of this base path to certify contractibility.
    v, t = sp.symbols("v t")
    q = (357 + 596 * sp.I) / 1000
    a0 = t**3 + t**2 + (2 + 2 * q) * t + q
    d0 = t**6 - t**5 - t - 1 + q * (t**4 + 2 * t**3 + t**2 + 3 * t)
    f = a0 * a0 - d0
    if degree_f:
        f = sp.expand(f + 3 * (v - 1) * t**5)
        d = sp.expand(a0 * a0 - f)
    else:
        d = sp.expand((v * t**3 + t**2 + (2 + 2 * q) * t + q) ** 2 - f)
    wexact = sp.Rational(w0.real) + sp.I * sp.Rational(w0.imag)
    raw = sp.Poly(sp.discriminant(sp.Poly(d + wexact, t), t), v)
    if degree_f:
        raw *= sp.Poly(sp.discriminant(sp.Poly(f - wexact, t), t), v)
    nonvanishing = sp.Poly(raw / v ** min(i[0] for i, c in raw.terms()), v)
    denom, integral = nonvanishing.clear_denoms(convert=False)
    from math import lcm

    den = lcm(*(int(z.q) for c in integral.all_coeffs() for z in c.as_real_imag()))
    coeff = Polynomial(den * integral.as_expr(), t, v).centre_Taylor(ZERO, ZERO)[0]
    eps = 0.125
    while bound([coeff], 0, point(eps)[0], skip=((0, 0),)) >= low(coeff[0]):
        eps /= 2
    print("Certified Weierstrass disk radius", eps, flush=True)

    v0 = holes(1)
    order = np.argsort((v0 * axis).real)
    start = v0[order]
    slot = np.flatnonzero(order == 9).item()
    d_indices = np.flatnonzero(order < 5)
    f_indices = np.flatnonzero((order >= 5) & (order < 9))

    def match(old, new):
        values = old.copy()
        values[d_indices] = best_matching(old[d_indices], new[:5])
        if degree_f:
            values[f_indices] = best_matching(old[f_indices], new[5:9])
        return values

    ring = [1j * eps * np.exp(2j * np.pi * j / 90) for j in range(91)]
    ring[-1] = ring[0]
    path = [1 + 0j, 1 + 0.85j, 0.22 + 0.65j, *ring, 0.22 + 0.65j, 1 + 0.85j, 1 + 0j]
    tracking = step_along(start, path, holes, match=match, tolerance=0.12)
    braid = read_crossings(tracking, axis)
    assert np.allclose(tracking[-1][3], start, atol=1e-7, rtol=1e-12)
    rel = [free_reduce(r + [-i]) for i, r in enumerate(based_artin(braid, slot, 10), 1)]
    print("Weierstrass disk braid", len(braid), "relators", list(map(len, rel)), flush=True)
    return (
        braid,
        slot,
        rel,
        [[p.real, p.imag] for p in path],
        [[1.0, 0.0]] + [[row[1].real, row[1].imag] for row in tracking],
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("data", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--presentation", type=Path)
    p.add_argument("--degree-f", action="store_true")
    args = p.parse_args()
    data = json.loads(args.data.read_text())
    braid, slot, rel, path, mesh = filling(args.degree_f)
    assert all(evaluate_permutation(r, data["six"]) == list(range(6)) for r in rel)
    args.output.write_text(
        json.dumps({"braid": braid, "slot": slot, "relators": rel, "path": path, "mesh": mesh})
    )
    if args.presentation:
        data["relators"] = [r for r in data["relators"] if len(r) <= 180] + rel
        gens, rels, names = marked(data)
        log = []
        gens, rels = eliminate(gens, rels, log=log)
        print(
            "Weierstrass filled presentation",
            sorted(gens),
            len(rels),
            abelian_data(gens, rels)[0],
            flush=True,
        )
        save(args.presentation, gens, rels, names, log)


if __name__ == "__main__":
    main()
