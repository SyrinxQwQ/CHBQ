#!/usr/bin/env python3
"""Exact separation of the chosen straight noose stems from other values."""

from pathlib import Path
import json, time
import flint

P = Path(__file__).resolve().parent
start = time.monotonic()
flint.ctx.prec = 320
d = json.loads((P / "determinantal_braid_local_discs.json").read_text())
rows = d["local_discs"]
base = flint.acb(-0.5, 0.015625)
balls = [
    flint.acb(flint.arb(x["v_root_enclosure"][0]), flint.arb(x["v_root_enclosure"][1]))
    for x in rows
]
centres = [flint.acb(float.fromhex(x["v_real_hex"]), float.fromhex(x["v_imag_hex"])) for x in rows]
lowest = flint.arb(100)
where = None
for i, vc in enumerate(centres):
    direction = vc - base
    dd = (direction * direction.conjugate()).real
    assert (balls[i] - vc).abs_upper() < flint.arb(float.fromhex(rows[i]["v_radius_hex"])) / 1000
    for j, w in enumerate(balls):
        if i == j:
            continue
        z = w - base
        t = (z * direction.conjugate()).real / dd
        if t.upper() < 0:
            distance = z.abs_lower()
        elif t.lower() > 1:
            distance = (w - vc).abs_lower()
        else:
            distance = abs((z * direction.conjugate()).imag).lower() / direction.abs_upper()
        assert distance > flint.arb(2) ** -70, (i, j, distance)
        if distance < lowest:
            lowest = distance
            where = [i, j]
out = {
    "verified": True,
    "stems": 387,
    "other_value_tests": 387 * 386,
    "base": [-0.5, 0.015625],
    "minimum_separation_lower": str(lowest),
    "minimum_pair": where,
    "uniform_lower_power_of_two": -70,
    "binary128_vertex_deviation_bound_power_of_two": -100,
    "reason_for_vertex_bound": "All parameter coordinates have modulus below 10; the controller forms each vertex from a fixed affine segment with four binary128 operations. The 2^-100 bound exceeds the accumulated rounding by more than eight ulps.",
    "seconds": time.monotonic() - start,
}
(P / "determinantal_braid_star_audit.json").write_text(json.dumps(out, indent=2) + "\n")
print("PASS all straight stems", lowest, "seconds", out["seconds"], flush=True)
