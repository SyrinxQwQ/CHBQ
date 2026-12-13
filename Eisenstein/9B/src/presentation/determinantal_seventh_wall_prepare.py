#!/usr/bin/env python3
from pathlib import Path
import json, flint

P = Path(__file__).resolve().parent
flint.ctx.prec = 256
q = json.loads((P / "determinantal_mu3_radialization_certified.json").read_text())
mu = json.loads((P / "determinantal_mu3_star_certified.json").read_text())
w = json.loads((P / "determinantal_seventh_wall_preview.json").read_text())
perm = mu["exact_C3_root_permutation_zero_based"]
seen = set()
orbs = []
for i in range(30):
    if i in seen:
        continue
    o = [i, perm[i], perm[perm[i]]]
    orbs.append(o)
    seen.update(o)
seeds = []
for o in orbs:
    row = q["radial_x"][o[0]]
    rr = flint.arb(q["root_radius"][o[0]]) * 2
    xx = [
        flint.acb(flint.arb(re), flint.arb(im)) + flint.acb(flint.arb(0, rr), flint.arb(0, rr))
        for re, im in row
    ]
    S = sum(xx)
    yy = [z / S for z in xx[:4]] + [1 / S]
    floats = [complex(float(z.real), float(z.imag)) for z in yy]
    assert max(abs(z - flint.acb(f.real, f.imag)).upper() for z, f in zip(yy, floats)) < flint.arb(
        "1e-10"
    )
    seeds.append(floats)
# The common uniqueness balls used by C++ have radius 1e-7. The standard
# initial real ordering is insensitive to every displacement in those balls.
omega = flint.acb(-flint.arb(1) / 2, flint.arb(3).sqrt() / 2)
rot = flint.acb(1, flint.arb(5) / 4)
starts = [None] * 31
for k, o in enumerate(orbs):
    for phase, j in enumerate(o):
        starts[j] = omega**phase * flint.acb(seeds[k][4].real, seeds[k][4].imag)
starts[30] = flint.acb(0)
o = sorted(range(31), key=lambda j: (rot * starts[j]).real.lower())
gap = min(
    (rot * starts[o[i + 1]]).real.lower() - (rot * starts[o[i]]).real.upper() for i in range(30)
)
assert gap > flint.arb("1e-6")
with (P / "determinantal_seventh_wall_input.txt").open("w") as out:
    out.write("10 30 10\n")
    for seed in seeds:
        out.write(" ".join(a for z in seed for a in [z.real.hex(), z.imag.hex()]) + "\n")
    for j in range(30):
        k = next(k for k, o in enumerate(orbs) if j in o)
        phase = orbs[k].index(j)
        out.write(f"{k} {phase}\n")
    for ww in w["wall_records"]:
        out.write(
            str(ww["wall"]) + " " + " ".join(map(str, ww["target_cubic_coefficients"])) + "\n"
        )
        for re, im in ww["Q_path_goals"]:
            out.write(float(re).hex() + " " + float(im).hex() + "\n")
print("PASS mapped seeds in common uniqueness balls; initial projected gap", gap, flush=True)
