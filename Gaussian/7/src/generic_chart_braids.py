"""Compute the generic base-line projection, including a moving f5 coefficient."""

import argparse
import json
from pathlib import Path

import numpy as np
import sympy as sp

from braid_monodromy import artin_action, best_matching, read_crossings, step_along
from f4_filling_extension import network
from f4_hsquare_intertwiner import word_value
from f4_module import EYE
from marked_presentation import change_matching, matching_pairs, schreier
from verify_chart_candidate import reduced_matrices


def polys():
    t, u, w = sp.symbols("t u w")
    u0 = (357 + 596 * sp.I) / 1000
    a0 = t**3 + t**2 + (2 + 2 * u0) * t + u0
    d0 = t**6 - t**5 - t - 1 + u0 * (t**4 + 2 * t**3 + t**2 + 3 * t)
    a = a0 + u * (t**2 + 2 * t + 3)
    d = d0 + u * (t**5 + 4 * t**4 + 2 * t**3 + 5 * t**2 + t)
    return t, u, w, d, sp.expand(a * a - d)


def polynomial_data(t, u, w, d, f, cache):
    if cache and cache.exists():
        return json.loads(cache.read_text())
    domain = sp.QQ_I.poly_ring(u, w)
    Pd = sp.Poly(sp.Poly(d + w, t, domain=domain).discriminant(), w, domain=sp.QQ_I.poly_ring(u))
    Pf = sp.Poly(sp.Poly(f - w, t, domain=domain).discriminant(), w, domain=sp.QQ_I.poly_ring(u))
    print("Vertical discriminants", Pd.degree(), Pf.degree(), flush=True)
    exprs = [("d", Pd.discriminant()), ("f", Pf.discriminant()), ("mixed", Pd.resultant(Pf))]
    found = []
    for name, expr in exprs:
        p = sp.Poly(expr, u, domain=sp.QQ_I)
        deg = p.degree()
        if name == "mixed":
            a = (
                t**3
                + t**2
                + (2 + 2 * (357 + 596 * sp.I) / 1000) * t
                + (357 + 596 * sp.I) / 1000
                + u * (t**2 + 2 * t + 3)
            )
            tangent = sp.Poly(sp.resultant(a, sp.diff(d, t), t), u, domain=sp.QQ_I)
            assert tangent.degree() == 7
            quotient = p.exquo(tangent**2)
            pieces = [(quotient, 1), (tangent, 2)]
        else:
            pieces = p.sqf_list()[1]
        print(
            "Projection discriminant", name, deg, [(a.degree(), m) for a, m in pieces], flush=True
        )
        for piece, exp in pieces:
            found.append(
                {
                    "kind": name,
                    "power": exp,
                    "degree": piece.degree(),
                    "coefficients": [str(c) for c in piece.monic().all_coeffs()],
                }
            )
    for prime in (1009, 1013, 1021, 1033, 1049, 1061):
        imag = next(x for x in range(prime) if x * x % prime == prime - 1)
        reduced = []
        tries = True
        for part in found:
            coeff = []
            for c in part["coefficients"]:
                z = sp.sympify(c)
                real, im = z.as_real_imag()
                if int(real.q) % prime == 0 or int(im.q) % prime == 0:
                    tries = False
                    break
                coeff.append(
                    (
                        int(real.p) * pow(int(real.q), -1, prime)
                        + imag * int(im.p) * pow(int(im.q), -1, prime)
                    )
                    % prime
                )
            if not tries:
                break
            reduced.append(sp.Poly.from_list(coeff, u, modulus=prime))
        if (
            tries
            and all(p.degree() == a["degree"] and p.eval(-3) for p, a in zip(reduced, found))
            and all(
                sp.gcd(p, p.diff()).degree() == 0
                and all(sp.gcd(p, q).degree() == 0 for q in reduced[:i])
                for i, p in enumerate(reduced)
            )
        ):
            print(
                "Square free, mutually coprime, and disjoint from u=-3 mod",
                prime,
                "with i=",
                imag,
                flush=True,
            )
            break
    else:
        raise ArithmeticError("Projection square-free certificate not found")
    if cache:
        cache.write_text(json.dumps(found))
    return found


def root_approximations(R, u):
    points = []
    for part in R:
        poly = sp.Poly.from_list([sp.sympify(c) for c in part["coefficients"]], u, domain=sp.QQ_I)
        try:
            roots = [complex(x) for x in poly.nroots(n=25, maxsteps=550)]
        except (ValueError, ArithmeticError) as e:
            raise ArithmeticError("generic projection roots", part["kind"], part["degree"]) from e
        points.extend((x, part["kind"], part["power"]) for x in roots)
    return sorted(points, key=lambda part: part[0].real)


def action_group(data):
    pa = json.loads((data / "braids.json").read_text())
    ma = json.loads((data / "marked.json").read_text())
    candidate = json.loads((data / "recognized_F4_candidate.json").read_text())
    table = reduced_matrices(*(np.array(candidate["matrices"][str(i)]) for i in range(3, 9)))
    for g, r, sub in reversed(ma["substitutions"]):
        table[g] = word_value(sub, table)
        table[-g] = word_value([-x for x in reversed(sub)], table)
    lab = sorted(matching_pairs(tuple(range(6))))
    acts = [[lab.index(change_matching(m, q)) for m in lab] for q in pa["six"]]
    _, _, names = schreier(acts, [])
    _, ev = network(table, acts, names)
    generators = {}
    for j in range(1, 10):
        for x in (j, -j):
            results = [ev(i, [x]) for i in range(15)]
            generators[x] = (np.array([i for i, m in results]), np.stack([m for i, m in results]))
    return generators


def multiply(a, b):
    p, m = a
    q, n = b
    return q[p], m @ n[p] % 3


def evaluate(word, gens):
    value = (np.arange(15), np.repeat(EYE[None, :, :], 15, axis=0))
    for x in word:
        value = multiply(value, gens[x])
    return value


def errors(braid, gens):
    pairs = [(gens[i], gens[-i]) for i in range(1, 10)]
    for g in braid:
        j = abs(g) - 1
        a, ai = pairs[j]
        b, bi = pairs[j + 1]
        if g > 0:
            pairs[j : j + 2] = [
                (multiply(multiply(a, b), ai), multiply(multiply(a, bi), ai)),
                (a, ai),
            ]
        else:
            pairs[j : j + 2] = [
                (b, bi),
                (multiply(multiply(bi, a), b), multiply(multiply(bi, ai), b)),
            ]
    return [
        i
        for i, (actual, _) in enumerate(pairs, 1)
        if any(not np.array_equal(a, b) for a, b in zip(actual, gens[i]))
    ]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("data", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--projection-cache", type=Path)
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--end", type=int, default=132)
    args = p.parse_args()
    t, u, w, d, f = polys()
    events = polynomial_data(t, u, w, d, f, args.projection_cache)
    points = root_approximations(events, u)
    print("Distinct finite events away from coefficient zero", len(points), flush=True)
    dfun = sp.lambdify(u, sp.Poly(d, t).all_coeffs(), "numpy")
    ffun = sp.lambdify(u, sp.Poly(f, t).all_coeffs(), "numpy")
    axis = complex(np.exp(0.326j))

    def critical(z, coefficients):
        p = coefficients(z)
        return np.polyval(p, np.roots(np.polyder(p)))

    def holes(z):
        return np.concatenate((-critical(z, dfun), critical(z, ffun)))

    v0 = holes(0)
    ix = np.argsort((v0 * axis).real)
    d_ix = np.flatnonzero(ix < 5)
    f_ix = np.flatnonzero(ix >= 5)

    def match(old, new):
        result = old.copy()
        result[d_ix] = best_matching(old[d_ix], new[:5])
        result[f_ix] = best_matching(old[f_ix], new[5:])
        return result

    gens = action_group(args.data)
    out = []
    for j in range(args.start, min(args.end, len(points))):
        centre, category, m = points[j]
        radius = 0.09 * min(
            abs(centre),
            abs(centre + 3),
            *(abs(centre - x) for i, (x, _, _) in enumerate(points) if i != j),
        )
        stem = -centre / abs(centre) * radius
        circ = [centre + stem * np.exp(2j * np.pi * s / 40) for s in range(41)]
        circ[-1] = circ[0]
        way = [0j, 0.08 * circ[0], *circ, 0j]
        segments = step_along(v0[ix], way, holes, match=match, tolerance=0.19)
        braid = read_crossings(segments, axis)
        bad = errors(braid, gens)
        out.append(
            {
                "index": j,
                "kind": category,
                "power": m,
                "braid": braid,
                "bad": bad,
                "centre": [centre.real, centre.imag],
                "radius": radius,
                "path": [[a.real, a.imag] for a in way],
                "mesh": [[0, 0]] + [[x[1].real, x[1].imag] for x in segments],
            }
        )
        args.output.write_text(json.dumps(out))
        if bad or j % 10 == 0:
            print("Projection event", j, category, m, "failures", bad, flush=True)
    print(
        "Generic chart events checked",
        len(out),
        "failed",
        sum(bool(x["bad"]) for x in out),
        flush=True,
    )


if __name__ == "__main__":
    main()
