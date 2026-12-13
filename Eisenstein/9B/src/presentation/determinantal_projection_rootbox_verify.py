#!/usr/bin/env python3
"""Independent exact-polynomial Rouché verification of every branch centre.
Does not trust the cached Arb root boxes. Each exact binary64 v-centre has
one root of its exact integer squarefree discriminant factor in radius 2^-48.
All 387 such discs are pairwise disjoint and inside the recorded local disc.
"""

from pathlib import Path
import flint, json, sys, time

sys.set_int_max_str_digits(0)
P = Path(__file__).resolve().parent
t = time.monotonic()
flint.ctx.prec = 4096
q = json.loads((P / "determinantal_dual_plane_projection_crt.json").read_text())
r = json.loads((P / "determinantal_braid_local_discs.json").read_text())
F = {
    a["exponent"]: flint.acb_poly([int(c) for c in a["coefficients_ascending"]])
    for a in q["squarefree_factors"]
}
rad = flint.arb(2) ** -48
centres = []
ratios = []
for rec in r["local_discs"]:
    v = flint.acb(float.fromhex(rec["v_real_hex"]), float.fromhex(rec["v_imag_hex"]))
    f = F[rec["exponent"]]
    coeff = f(flint.acb_poly([v, 1]))
    dom = abs(coeff[1]).lower() * rad
    rem = abs(coeff[0]).upper()
    power = rad * rad
    for i in range(2, len(coeff)):
        rem += abs(coeff[i]).upper() * power
        power *= rad
    assert rem < dom, (rec["id"], rem / dom)
    assert rad < flint.arb(float.fromhex(rec["v_radius_hex"])) / 1000
    centres.append(v)
    ratios.append(float((rem / dom).upper()))
    if rec["id"] % 50 == 0:
        print("Rouche exact projection", rec["id"], "seconds", time.monotonic() - t, flush=True)
assert all(abs(centres[i] - centres[j]).lower() > 2 * rad for i in range(387) for j in range(i))
assert len(centres) == sum(a["degree"] for a in q["squarefree_factors"])
out = {
    "verified": True,
    "all_387_centres_independently_certified": True,
    "precision_bits": 4096,
    "radius": "2^-48",
    "max_Rouche_ratio": max(ratios),
    "per_root_ratios": ratios,
    "all_discs_pairwise_disjoint": True,
    "all_inside_local_v_disc_divided_by_1000": True,
    "seconds": time.monotonic() - t,
    "scope": "No reliance on the projection_roots_640 cache.",
}
(P / "determinantal_projection_rootbox_verify.json").write_text(json.dumps(out, indent=2) + "\n")
print(
    "PASS all387 independent exact root discs", out["max_Rouche_ratio"], out["seconds"], flush=True
)
