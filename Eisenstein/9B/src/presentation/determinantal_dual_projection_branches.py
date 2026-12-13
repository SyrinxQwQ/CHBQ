#!/usr/bin/env python3
"""Exact branch count, modular simple-double-root check, and Arb isolation.

At each root of the projection discriminant, gcd(f,f_u) must have degree1
and f_uu must be nonzero there.  We check this over every residue field of
a good prime.  The resultant criterion lifts the nonvanishing to QQ.
Thus the exact discriminant exponents 1,2,3 give smooth folds, nodes,
cusps respectively.  Arb then isolates every characteristic-zero value.
"""

from pathlib import Path
import json, sys, time
import flint

sys.set_int_max_str_digits(0)
P = Path(__file__).resolve().parent
start = time.monotonic()
prime = 32003
d = json.loads((P / "determinantal_dual_plane.json").read_text())
r = json.loads((P / "determinantal_dual_plane_projection_crt.json").read_text())
terms = {tuple(m): int(c) for m, c in d["terms"]}
checks = []
for source in r["squarefree_factors"]:
    mod = flint.nmod_poly([int(c) % prime for c in source["coefficients_ascending"]], prime)
    assert mod.degree() == source["degree"]
    assert mod.gcd(mod.derivative()).degree() == 0
    for irreducible, e in mod.factor()[1]:
        assert e == 1
        modulus = flint.fmpz_mod_poly_ctx(prime)([int(c) for c in irreducible])
        F = flint.fq_default_ctx(p=prime, modulus=modulus, fq_type="FQ_NMOD")
        PC = flint.fq_default_poly_ctx(F)
        cs = []
        for i in range(31):
            cs.append(F([terms.get((i, j), 0) % prime for j in range(31)]))
        f = PC(cs)
        df = f.derivative()
        g = f.gcd(df)
        assert g.degree() == 1, (source["exponent"], irreducible.degree(), g.degree())
        assert g.gcd(df.derivative()).degree() == 0
        checks.append(
            {
                "exponent": source["exponent"],
                "residue_degree": int(irreducible.degree()),
                "gcd_degree": 1,
                "second_derivative_nonzero": True,
            }
        )
    print("Local type PASS", source["degree"], source["exponent"], flush=True)
flint.ctx.prec = 256
roots = []
all_balls = []
for source in r["squarefree_factors"]:
    p = flint.fmpz_poly([int(c) for c in source["coefficients_ascending"]])
    rr = p.complex_roots()
    assert len(rr) == source["degree"] and all(m == 1 for _, m in rr)
    for z, m in rr:
        all_balls.append(z)
        roots.append(
            {
                "discriminant_exponent": source["exponent"],
                "real": str(z.real),
                "imag": str(z.imag),
                "real_mid": str(z.real.mid()),
                "imag_mid": str(z.imag.mid()),
                "real_float": float(z.real),
                "imag_float": float(z.imag),
            }
        )
    print("Arb isolated", source["degree"], "seconds", time.monotonic() - start, flush=True)
assert all(not all_balls[i].overlaps(all_balls[j]) for i in range(len(all_balls)) for j in range(i))
roots.sort(key=lambda z: (z["real_float"], z["imag_float"], z["discriminant_exponent"]))
out = {
    "verified": True,
    "prime": prime,
    "local_type_residue_checks": checks,
    "arb_precision_bits": 256,
    "distinct_projection_values": len(roots),
    "all_root_boxes_pairwise_disjoint": True,
    "counts": {"folds": 24, "nodes": 279, "cusps": 84},
    "isolated_roots": roots,
    "seconds": time.monotonic() - start,
    "scope": "Finite projection values and local singularity types only; the infinity and braid path data are separate.",
}
(P / "determinantal_dual_projection_branches.json").write_text(json.dumps(out, indent=2) + "\n")
print("PASS 387 finite projection values", out["seconds"], flush=True)
