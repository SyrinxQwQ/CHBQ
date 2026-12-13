"""Verify braid words, isolated exceptional roots and the degree-drop loop."""

import argparse
from collections import Counter
import json
from math import ceil, isqrt, lcm
from pathlib import Path

import numpy as np
import sympy as sp

import certify_braids as interval
from braid_monodromy import artin_action
from certify_braids import (
    Polynomial,
    ZERO,
    add,
    bound,
    braid,
    high,
    low,
    neg,
    point,
    rouche,
    scale,
)
from generic_chart_braids import action_group, errors, evaluate, polys
from triple_node_transport import transported_meridians


def integral_unit(exprs, t, s):
    return lcm(
        *(int(a.q) for p in exprs for c in sp.Poly(p, t, s).coeffs() for a in c.as_real_imag())
    )


def event_centre(item):
    path = item["path"]
    return (complex(*path[2]) + complex(*path[22])) / 2


def check_meridians(items, roots, degree_path):
    """Check that the actual polygonal paths form a radial system of meridians."""
    unit = 1 << 128

    def xy(z):
        x, y = int(z.real * unit), int(z.imag * unit)
        assert complex(x / unit, y / unit) == z
        return x, y

    assert len(items) == len(roots) == 132
    centres = [xy(event_centre(row)) for row in items] + [(-3 * unit, 0)]
    # Double the recorded radii to cover rounding when exporting the integer bounds.
    radii = [ceil(2 * unit * r["radius"]) for r in roots] + [0]
    assert min(radii[:-1]) > 0
    for i, (x, y) in enumerate(centres):
        if i == len(items):
            mesh, entry = degree_path, degree_path[1]
        else:
            row = items[i]
            assert row["index"] == i
            assert all(row[k] == roots[i][k] for k in ("kind", "power"))
            mesh, entry = row["mesh"], row["path"][2]
        assert mesh[0] == mesh[-1] == [0, 0]
        a, b = [j for j, z in enumerate(mesh) if z == entry]
        points = [xy(complex(*z)) for z in mesh]
        length = isqrt(x * x + y * y)
        width = length >> 32
        # Both stems straighten in a thin strip ending before the isolated root.
        for u, v in points[:a + 1] + points[b:]:
            assert 0 <= u * x + v * y < (length - radii[i]) * length
            assert abs(u * y - v * x) <= width * length
        loop = [(u - x, v - y) for u, v in points[a:b + 1]]
        outer = max(isqrt(u * u + v * v) + 1 for u, v in loop)
        assert outer < length
        for j, (u, v) in enumerate(centres):
            if i == j:
                continue
            assert (x - u)**2 + (y - v)**2 > (outer + radii[j])**2
            if u * x + v * y > 0:
                assert abs(u * y - v * x) > (width + radii[j]) * (length + 1)
        # Each chord turns by less than a quarter turn and misses the root disk.
        assert min(u * u + v * v for u, v in loop) > 2 * radii[i]**2
        turns = 0
        for (u, v), (s, t) in zip(loop, loop[1:]):
            assert u * t > v * s and u * s + v * t > 0
            turns += v <= 0 < t
        assert turns == 1


def root_isolation(file, events, u):
    assert Counter((k, m) for _, k, m in events) == {
        (p["kind"], p["power"]): p["degree"] for p in file
    }
    interval.BITS = 256
    interval.S = 1 << interval.BITS
    interval.ONE = (interval.S, 0, 0)
    fake = sp.Dummy("s")
    polynomials = {}
    for part in file:
        p = sp.Poly.from_list([sp.sympify(v) for v in part["coefficients"]], u).as_expr()
        polynomials[part["kind"], part["power"]] = Polynomial(
            integral_unit([p], u, fake) * p, u, fake
        )
    centres = [r[0] for r in events] + [-3 + 0j]
    certificates = []
    for j, (centre, klass, power) in enumerate(events):
        p = polynomials[klass, power]
        z = point(centre)
        r = rouche(p.centre_Taylor(z, ZERO), 0)
        assert r is not None, (j, klass, centre)
        # Also isolate from all other stems to make the meridians a basis.
        # The actual loop can be shrunk keeping this certified root inside.
        x, y, _ = z
        for k, c in enumerate(centres):
            if j == k:
                continue
            w = point(c)
            assert low(add(z, neg(w))) > 16 * r
            if x * w[0] + y * w[1] > 0:
                assert abs(x * w[1] - y * w[0]) > 4 * r * high(w)
        certificates.append({"radius": r / interval.S, "kind": klass, "power": power})
    return certificates


def degree_drop(t, s, d, f, output, data):
    axis = complex(np.exp(0.326j))
    w0 = (-15 + 300j) / axis
    w = sp.Rational(w0.real) + sp.I * sp.Rational(w0.imag)
    u = sp.Dummy("u")
    # Binary discriminants evaluated at the chosen finite section w0.
    qs = [
        sp.expand(sp.Poly(g, t, domain=sp.QQ_I.poly_ring(s)).discriminant().subs(s, u - 3))
        for g in (d + w, f - w)
    ]
    radius = 0.015625
    paths = json.loads((data / "generic_chart_braids.json").read_text())
    distance = min(abs(complex(*event["path"][2]) + 3) for event in paths)
    assert distance > 0
    while radius >= distance / 8:
        radius /= 2
    for expr in qs:
        n = integral_unit([expr], t, u)
        cs = Polynomial(n * expr, t, u).centre_Taylor(ZERO, ZERO)[0]
        assert bound([cs], 0, point(radius)[0], skip=((0, 0),)) < low(cs[0])

    unit = integral_unit([d, f], t, s)
    pd, pf = Polynomial(unit * d, t, s), Polynomial(unit * f, t, s)
    baseline = 0j
    centre = -3 + 0j
    circ = [centre + radius * np.exp(2j * np.pi * k / 80) for k in range(81)]
    circ[-1] = circ[0]
    path = [baseline, *circ, baseline]
    roots = json.loads((data / "cert_generic_roots.json").read_text())
    check_meridians(paths, roots, [[v.real, v.imag] for v in path])
    word, counts = braid(path, [(pd, -1), (pf, 1)], axis, [(scale(point(w0), unit), ZERO)])
    dvals = -np.polyval(pd.first_u(0), pd.roots_at(0)) / unit
    fvals = np.polyval(pf.first_u(0), pf.roots_at(0)) / unit
    slot = np.argsort((np.r_[dvals, fvals, w0] * axis).real).tolist().index(9)
    images = transported_meridians(artin_action(10, word), slot, slot)
    generators = action_group(data)
    bad = []
    for k, w in enumerate(images, 1):
        if any(not np.array_equal(a, b) for a, b in zip(evaluate(w, generators), generators[k])):
            bad.append(k)
    assert not bad, bad
    print("Degree-drop certified", counts, "relation failures", bad, flush=True)
    output.write_text(
        json.dumps(
            {
                "word": word,
                "counts": counts,
                "bad": bad,
                "based": images,
                "path": [[v.real, v.imag] for v in path],
            }
        )
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("data", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--end", type=int, default=132)
    p.add_argument("--roots", action="store_true")
    p.add_argument("--degree-drop", action="store_true")
    args = p.parse_args()
    t, s, w, d, f = polys()
    if args.degree_drop:
        degree_drop(t, s, d, f, args.output, args.data)
        return
    items = json.loads((args.data / "generic_chart_braids.json").read_text())
    assert len(items) == 132 and 0 <= args.start < args.end <= len(items)
    if args.roots:
        file = json.loads((args.data / "generic_projection.json").read_text())
        events = [(event_centre(item), item["kind"], item["power"]) for item in items]
        cert = root_isolation(file, events, s)
        degree = json.loads((args.data / "generic_degree_drop_radial.json").read_text())
        check_meridians(items, cert, degree["path"])
        print("All", len(cert), "exceptional roots isolated", flush=True)
        args.output.write_text(json.dumps(cert))
        return
    unit = integral_unit([d, f], t, s)
    pd, pf = Polynomial(unit * d, t, s), Polynomial(unit * f, t, s)
    axis = complex(np.exp(0.326j))
    generators = action_group(args.data)
    out = []
    for step in items[args.start : args.end]:
        assert step["index"] == args.start + len(out)
        word, counts = braid([complex(*z) for z in step["mesh"]], [(pd, -1), (pf, 1)], axis)
        assert word == step["braid"], step["index"]
        failures = errors(word, generators)
        assert not failures and not step["bad"], (step["index"], failures, step["bad"])
        print(
            "Certified generic event",
            step["index"],
            counts,
            "failed relations",
            failures,
            flush=True,
        )
        out.append({"index": step["index"], "counts": counts, "braid": word, "failures": failures})
        args.output.write_text(json.dumps(out))


if __name__ == "__main__":
    main()
