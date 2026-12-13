#!/usr/bin/env python3
"""Degree-generic certified CRT discriminant, adapted from the old D30 engine."""

from pathlib import Path
import argparse, json, math, sys, time
import sympy as sp
import flint

sys.set_int_max_str_digits(0)
P = Path(__file__).resolve().parent
ap = argparse.ArgumentParser()
ap.add_argument("plane")
ap.add_argument("--output", default=str(P / "dual_plane_projection_crt.json"))
a = ap.parse_args()
start = time.monotonic()
path = Path(a.plane)
data = json.loads(path.read_text())
terms = {tuple(m): int(c) for m, c in data["terms"]}
n = max(i for i, j in terms)
assert n >= 2 and max(i + j for i, j in terms) <= n
assert all(j == 0 for i, j in terms if i == n)
leading = terms[n, 0]
assert leading
rowbound = max(sum(abs(c) for (i, j), c in terms.items() if i == k) for k in range(n + 1))
rows = 2 * n - 1
bound = math.factorial(rows) * rowbound**rows * n**n
size = n * (n - 1) + 1


def modular(p):
    ctx = flint.nmod_mpoly_ctx.get(("u", "v"), p, "lex")
    f = ctx.from_dict({m: c % p for m, c in terms.items()})
    dd = f.discriminant("u").to_dict()
    assert all(m[0] == 0 and m[1] < size for m in dd)
    return [int(dd.get((0, i), 0)) for i in range(size)]


M = 1
co = [0] * size
primes = []
p = 2147483647
print("DEGREE", n, "BOUND_BITS", bound.bit_length(), "CRT_START", flush=True)
while M <= 2 * bound:
    p = int(sp.prevprime(p))
    if leading % p == 0:
        continue
    b = modular(p)
    iv = pow(M, -1, p)
    co = [x + M * (((y - x) % p) * iv % p) for x, y in zip(co, b)]
    M *= p
    primes.append(p)
    if len(primes) % 20 == 0:
        print(
            "CRT",
            len(primes),
            "BITS",
            M.bit_length(),
            "SECONDS",
            round(time.monotonic() - start, 3),
            flush=True,
        )
signed = [x if x <= M // 2 else x - M for x in co]
assert max(map(abs, signed)) <= bound
while signed and signed[-1] == 0:
    signed.pop()
assert signed
check = int(sp.prevprime(p))
while leading % check == 0:
    check = int(sp.prevprime(check))
cb = modular(check)
assert all(x % check == y for x, y in zip(signed + [0] * (size - len(signed)), cb))
pol = flint.fmpz_poly(signed)
content = pol.content()
primitive = pol // content
content2, factors = primitive.factor_squarefree()
test = flint.fmpz_poly([int(content2)])
for f, e in factors:
    test *= f**e
assert test == primitive
out = {
    "verified": True,
    "plane_source": str(path),
    "fiber_degree": n,
    "method": "CRT with exact Sylvester l1 determinant coefficient bound",
    "sylvester_rows": rows,
    "row_coefficient_l1_bound": str(rowbound),
    "coefficient_bound_bits": bound.bit_length(),
    "crt_modulus_bits": M.bit_length(),
    "bound_formula": f"{rows}! * row_l1_bound^{rows} * {n}^{n}",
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
Path(a.output).write_text(json.dumps(out, indent=2) + "\n")
print(
    "PASS_FACTORS",
    [(int(f.degree()), int(e)) for f, e in factors],
    "SECONDS",
    out["seconds"],
    flush=True,
)
