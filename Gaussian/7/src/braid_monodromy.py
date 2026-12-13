"""Compute and compare numerical braid monodromy of the Gaussian seven-ball chart.

The projection is to u in the explicit two-dimensional section with polynomials
a(t) and d(t) defined below. Braid numbers refer to projection along (1+i/3).
"""

from collections import Counter
from pathlib import Path
import argparse
from itertools import combinations
import json

import numpy as np
from scipy.optimize import linear_sum_assignment
import sympy as sp


def inverse(word):
    return [-x for x in reversed(word)]


def free_reduce(word):
    reduced = []
    for x in word:
        if reduced and reduced[-1] == -x:
            reduced.pop()
        else:
            reduced.append(int(x))
    return reduced


def artin_action(n, word):
    images = [[i] for i in range(1, n + 1)]
    for g in word:
        j = abs(g) - 1
        x, y = images[j : j + 2]
        images[j : j + 2] = (
            (free_reduce(x + y + inverse(x)), x) if g > 0 else (y, free_reduce(inverse(y) + x + y))
        )
    return images


def evaluate_permutation(word, generators):
    permutation = list(range(len(generators[0])))
    for x in word:
        action = generators[x - 1] if x > 0 else np.argsort(generators[-x - 1])
        permutation = [int(action[p]) for p in permutation]
    return permutation


def best_matching(old, new):
    _, indices = linear_sum_assignment(abs(old[:, None] - new[None, :]))
    return new[indices]


def step_along(start, path, root_function, match=best_matching, tolerance=0.19):
    """Linear strands between well separated numerical samples."""
    segments = []
    position = path[0]
    roots = start.copy()
    for target in path[1:]:
        length = abs(target - position)
        size = length
        while abs(target - position) > 1e-12:
            delta = target - position
            next_position = position + delta * min(1, size / abs(delta))
            end = match(roots, root_function(next_position))
            midpoint = match(roots, root_function((position + next_position) / 2))
            separation = abs(roots[:, None] - roots[None, :])
            np.fill_diagonal(separation, np.inf)
            moves = [v - roots for v in (end, midpoint)]
            sufficient = all(
                np.all(abs(move[:, None] - move[None, :]) < tolerance * separation)
                for move in moves
            )
            if match is best_matching:
                sufficient = sufficient and all(
                    np.all(abs(move) < tolerance * separation.min(axis=1)) for move in moves
                )
            if sufficient:
                segments.append((position, next_position, roots, end))
                roots = end
                position = next_position
                size = min(length, 1.55 * size)
            else:
                size /= 2
                if size < 1e-12:
                    raise ArithmeticError((position, target, float(separation.min())))
    return segments


def read_crossings(segments, axis):
    out = []
    for _, _, old, new in segments:
        start, end = old * axis, new * axis
        order = np.argsort(start.real).tolist()
        end_order = np.argsort(end.real).tolist()
        if order == end_order:
            continue
        events = []
        for i, j in combinations(order, 2):
            z, v = start[i] - start[j], end[i] - end[j]
            if z.real * v.real < 0:
                s = -z.real / (v.real - z.real)
                sign = 1 if (z + s * (v - z)).imag > 0 else -1
                events.append((s, i, j, sign))
        for _, i, j, sign in sorted(events):
            k = order.index(i)
            assert order[k + 1] == j, (order, events)
            out.append(sign * (k + 1))
            order[k : k + 2] = j, i
        assert order == end_order
    return free_reduce(out)


def setup_polynomials(plane):
    t, u, w = sp.symbols("t u w")
    a = t**3 + t**2 + (2 + 2 * u) * t + u
    d = t**6 - t**5 - t - 1 + w + u * (t**4 + 2 * t**3 + t**2 + 3 * t)
    if plane == "fixed-d":
        a = t**3 + t**2 + 2 * t + u
        d = t**6 - t**5 - t - 1 + w
    f = sp.expand(a * a - d)
    delta_d = sp.discriminant(d, t)
    delta_f = sp.discriminant(f, t)
    projections = [
        ("f", sp.discriminant(delta_f, w)),
        ("d", sp.discriminant(delta_d, w)),
        ("mixed", sp.resultant(delta_d, delta_f, w)),
    ]
    exceptions = []
    factors = []
    for kind, projection in projections:
        for expression, exponent in sp.factor_list(projection, u)[1]:
            factor = sp.Poly(expression, u)
            assert sp.gcd(factor, factor.diff()).degree() == 0
            assert all(sp.gcd(factor, prior).degree() == 0 for prior in factors)
            factors.append(factor)
            exceptions.extend(
                (complex(x), kind, exponent) for x in factor.nroots(n=22, maxsteps=500)
            )
    exceptions.sort(key=lambda event: event[0].real)
    return t, u, w, d, f, delta_d, delta_f, exceptions, factors


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--plane", choices=["moving", "fixed-d"], default="moving")
    parser.add_argument(
        "--root-method", choices=["critical-values", "discriminant"], default="critical-values"
    )
    parser.add_argument("--tolerance", type=float, default=0.19)
    parser.add_argument("--output", type=Path, default=Path("braids.json"))
    parser.add_argument("--save-paths", type=Path)
    args = parser.parse_args()
    t, u, w, d, f, delta_d, delta_f, all_events, factors = setup_polynomials(args.plane)
    print(
        "Exact exceptional events",
        len(all_events),
        Counter((kind, exponent) for _, kind, exponent in all_events),
        flush=True,
    )
    d_coefficients = sp.lambdify(u, sp.Poly(d.subs(w, 0), t).all_coeffs(), "numpy")
    f_coefficients = sp.lambdify(u, sp.Poly(f.subs(w, 0), t).all_coeffs(), "numpy")
    d_discriminant = sp.lambdify(u, sp.Poly(delta_d, w).all_coeffs(), "numpy")
    f_discriminant = sp.lambdify(u, sp.Poly(delta_f, w).all_coeffs(), "numpy")

    def critical_values(coefficients):
        return np.polyval(coefficients, np.roots(np.polyder(coefficients)))

    def holes(z):
        if args.root_method == "discriminant":
            return np.concatenate((np.roots(d_discriminant(z)), np.roots(f_discriminant(z))))
        return np.concatenate(
            (-critical_values(d_coefficients(z)), critical_values(f_coefficients(z)))
        )

    # Same base point and angular direction as the first investigation.
    axis = complex(np.exp(0.326j))
    base = 0.357 + 0.596j
    initial = holes(base)
    indices = np.argsort((initial * axis).real)
    start = initial[indices]
    kinds = ["d" if i < 5 else "f" for i in indices]
    d_indices = np.flatnonzero(np.array(kinds) == "d")
    f_indices = np.flatnonzero(np.array(kinds) == "f")

    def match_holes(old, new):
        matched = old.copy()
        matched[d_indices] = best_matching(old[d_indices], new[:5])
        matched[f_indices] = best_matching(old[f_indices], new[5:])
        return matched

    def complex_pair(value):
        return [float(value.real), float(value.imag)]

    braid_words, relations, all_paths = [], [], []
    for event_number, (point, kind, exponent) in enumerate(all_events, 1):
        nearest = min(abs(point - other) for other, _, _ in all_events if point != other)
        radius = min(0.11 * nearest, 0.13 * abs(point - base))
        rim = (base - point) / abs(base - point) * radius
        circle = [point + rim * np.exp(2j * np.pi * s / 40) for s in range(41)]
        circle[-1] = circle[0]
        path = [base, 0.92 * base + 0.08 * circle[0], *circle, base]
        tracking = step_along(start, path, holes, match=match_holes, tolerance=args.tolerance)
        braid = read_crossings(tracking, axis)
        braid_words.append(braid)
        for k, image in enumerate(artin_action(9, braid), 1):
            relation = free_reduce(image + [-k])
            if relation:
                relations.append(relation)
        if args.save_paths:
            all_paths.append(
                {
                    "event": complex_pair(point),
                    "kind": kind,
                    "exponent": exponent,
                    "path": [complex_pair(z) for z in path],
                    "mesh": [complex_pair(base)] + [complex_pair(entry[1]) for entry in tracking],
                }
            )
        if event_number % 20 == 0:
            print("Completed", event_number, "events", flush=True)

    # Mark the half twists of the six d-roots by five actual lifts.
    z_base = -15 + 300j
    initial_d = d_coefficients(base)

    def d_roots(z):
        coeffs = initial_d.copy()
        coeffs[-1] += z
        return np.roots(coeffs)

    start_d = d_roots(z_base / axis)
    six = []
    for i, puncture in enumerate(start):
        if kinds[i] == "f":
            six.append(list(range(6)))
            continue
        v = puncture * axis
        r = 0.08 * min(abs(puncture - q) for q in start if q != puncture)
        high = v.real + 300j
        path = [
            z_base,
            high,
            *[v + 1j * r * np.exp(2j * np.pi * s / 50) for s in range(51)],
            high,
            z_base,
        ]
        final = step_along(start_d, [z / axis for z in path], d_roots)[-1][3]
        permutation = np.argmin(abs(final[:, None] - start_d[None, :]), axis=1).tolist()
        assert sum(i != j for i, j in enumerate(permutation)) == 2
        six.append(permutation)
    assert all(evaluate_permutation(r, six) == list(range(6)) for r in relations)
    print("Punctures", kinds, "six-point monodromy", six, flush=True)
    print(
        "Braid words",
        len(braid_words),
        "relations",
        len(relations),
        "longest relation",
        max(map(len, relations)),
        flush=True,
    )
    args.output.write_text(
        json.dumps(
            {
                "types": kinds,
                "six": six,
                "braids": braid_words,
                "relators": relations,
                "events": [[p.real, p.imag, name, exponent] for p, name, exponent in all_events],
            }
        )
    )
    if args.save_paths:
        args.save_paths.write_text(json.dumps(all_paths))


if __name__ == "__main__":
    main()
