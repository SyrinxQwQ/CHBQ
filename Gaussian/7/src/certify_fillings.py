"""Replay the interval braid proof for the two additional filling paths."""

import argparse
import json
from pathlib import Path

import numpy as np
import sympy as sp

from certify_braids import Polynomial, ZERO, braid, point, scale
from weierstrass_filling import based_artin


def main():
    p = argparse.ArgumentParser()
    p.add_argument("kind", choices=["weierstrass", "f1", "degree-f"])
    p.add_argument("input", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    data = json.loads(args.input.read_text())
    t, s = sp.symbols("t s")
    u = (357 + 596 * sp.I) / 1000
    unit = 10**6
    axis = complex(np.exp(0.326j))
    w0 = scale(point((-15 + 300j) / axis), unit)
    a0 = t**3 + t**2 + (2 + 2 * u) * t + u
    d0 = t**6 - t**5 - t - 1 + u * (t**4 + 2 * t**3 + t**2 + 3 * t)
    f0 = sp.expand(a0 * a0 - d0)
    if args.kind == "f1":
        d = sp.expand(a0 * a0 - s * f0)
        f = s * f0
        strand = (ZERO, w0)
    elif args.kind == "degree-f":
        f = f0 + 3 * (s - 1) * t**5
        d = sp.expand(a0 * a0 - f)
        strand = (w0, ZERO)
    else:
        a = a0 + (s - 1) * t**3
        d = sp.expand(a * a - f0)
        f = f0
        strand = (w0, ZERO)
    polynomials = [(Polynomial(unit * d, t, s), -1), (Polynomial(unit * f, t, s), 1)]
    word, counts = braid([complex(*z) for z in data["mesh"]], polynomials, axis, [strand])
    images = based_artin(word, data["slot"], 10)
    expected = based_artin(data["braid"], data["slot"], 10)
    assert images == expected, (
        args.kind,
        counts,
        len(word),
        [len(r) for r in images],
        [len(r) for r in expected],
    )
    print(
        args.kind,
        "certified",
        counts,
        "based Artin word lengths",
        list(map(len, images)),
        flush=True,
    )
    args.output.write_text(json.dumps({"word": word, "counts": counts, "images": images}))


if __name__ == "__main__":
    main()
