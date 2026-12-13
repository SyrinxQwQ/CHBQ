"""Verify braid words, isolated exceptional roots and the degree-drop loop."""

import argparse
import json
from math import lcm
from pathlib import Path

import numpy as np
import sympy as sp

import certify_braids as interval
from braid_monodromy import artin_action
from certify_braids import (
    Polynomial,
    S,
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


def root_isolation(file, events, u):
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
    if (data / "generic_chart_braids.json").exists():
        paths = json.loads((data / "generic_chart_braids.json").read_text())
        distance = min(abs(complex(*event["path"][2]) + 3) for event in paths if event["path"])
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
    if args.roots:
        file = json.loads((args.data / "generic_projection.json").read_text())
        events = []
        for item in items:
            p = complex(*item["path"][2])
            q = complex(*item["path"][22])
            events.append(((p + q) / 2, item["kind"], item["power"]))
        cert = root_isolation(file, events, s)
        print("All", len(cert), "exceptional roots isolated", flush=True)
        args.output.write_text(json.dumps(cert))
        return
    unit = integral_unit([d, f], t, s)
    pd, pf = Polynomial(unit * d, t, s), Polynomial(unit * f, t, s)
    axis = complex(np.exp(0.326j))
    generators = action_group(args.data)
    out = []
    for step in items[args.start : args.end]:
        word, counts = braid([complex(*z) for z in step["mesh"]], [(pd, -1), (pf, 1)], axis)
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
