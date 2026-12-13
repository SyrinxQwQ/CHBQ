#!/usr/bin/env python3
"""Provably exact discriminant via finite fields and a determinant bound.

There are 59 rows in Sylvester(f,partial_u f).  The coefficient l1 norms
give an explicit integer upper bound for every determinant coefficient.
CRT continues beyond twice that bound; therefore reconstruction is exact,
not a heuristic stabilization.  An unused prime is also verified.
"""

from pathlib import Path
import json, math, sys, time
import sympy as sp
import flint

sys.set_int_max_str_digits(0)
P = Path(__file__).resolve().parent
start = time.monotonic()
d = json.loads((P / "determinantal_dual_plane.json").read_text())
terms = {tuple(m): int(c) for m, c in d["terms"]}
rowbound = max(sum(abs(c) for (i, j), c in terms.items() if i == k) for k in range(31))
bound = math.factorial(59) * rowbound**59 * 30**30
leading = terms[(30, 0)]
size = 871


def modular(p):
    ctx = flint.nmod_mpoly_ctx.get(("u", "v"), p, "lex")
    f = ctx.from_dict({m: c % p for m, c in terms.items()})
    dd = f.discriminant("u").to_dict()
    assert all(m[0] == 0 for m in dd)
    return [int(dd.get((0, i), 0)) for i in range(size)]


M = 1
a = [0] * size
primes = []
p = 2147483647
print("Bound bits", bound.bit_length(), "CRT start", flush=True)
while M <= 2 * bound:
    p = int(sp.prevprime(p))
    if leading % p == 0:
        continue
    b = modular(p)
    iv = pow(M, -1, p)
    a = [x + M * (((y - x) % p) * iv % p) for x, y in zip(a, b)]
    M *= p
    primes.append(p)
    if len(primes) % 20 == 0:
        print(
            "CRT",
            len(primes),
            "bits",
            M.bit_length(),
            "seconds",
            time.monotonic() - start,
            flush=True,
        )
signed = [x if x <= M // 2 else x - M for x in a]
assert max(map(abs, signed)) <= bound
while signed[-1] == 0:
    signed.pop()
check = int(sp.prevprime(p))
cb = modular(check)
assert all(x % check == y for x, y in zip(signed + [0] * (size - len(signed)), cb))
pol = flint.fmpz_poly(signed)
content = pol.content()
primitive = pol // content
print(
    "Exact discriminant degree",
    pol.degree(),
    "maxdigits",
    max(len(str(c)) for c in primitive),
    "squarefree start",
    flush=True,
)
content2, factors = primitive.factor_squarefree()
product = flint.fmpz_poly([int(content2)])
for f, e in factors:
    product *= f**e
assert product == primitive
out = {
    "verified": True,
    "method": "CRT with explicit Sylvester coefficient l1 bound",
    "sylvester_rows": 59,
    "row_coefficient_l1_bound": str(rowbound),
    "coefficient_bound_bits": bound.bit_length(),
    "crt_modulus_bits": M.bit_length(),
    "bound_formula": "59! * row_l1_bound^59 * 30^30",
    "crt_primes": primes,
    "independent_check_prime": check,
    "discriminant_degree": int(pol.degree()),
    "discriminant_content": str(content),
    "primitive_discriminant_coefficients_ascending": [str(c) for c in primitive],
    "squarefree_factors": [
        {
            "degree": int(f.degree()),
            "exponent": int(e),
            "coefficients_ascending": [str(c) for c in f],
        }
        for f, e in factors
    ],
    "seconds": time.monotonic() - start,
}
(P / "determinantal_dual_plane_projection_crt.json").write_text(json.dumps(out, indent=2) + "\n")
print(
    "PASS", [(int(f.degree()), int(e)) for f, e in factors], "seconds", out["seconds"], flush=True
)
