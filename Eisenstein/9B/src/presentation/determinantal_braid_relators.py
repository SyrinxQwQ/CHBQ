#!/usr/bin/env python3
"""Convert the explicitly fixed open-stem Artin convention to relators.

Basepoint lies below the punctures, with upward branch cuts.  A positive
letter means the left strand crosses below the right strand (a positive
counterclockwise half-twist).  Endpoint-to-source pullback is
  (a,b) -> (a^-1 b a,a),
and hence (aba,a) after meridians are involutions.  The inverse gives
  (a,b) -> (b,bab).
Apply these substitutions in chronological order.  Endpoint pair indices
are ONE-based.  The local relation of exponent e is (AB)^e=1.
"""

from pathlib import Path
import argparse, json, time

P = Path(__file__).resolve().parent
ap = argparse.ArgumentParser()
ap.add_argument("input")
ap.add_argument("output")
ap.add_argument("--partial", action="store_true")
a = ap.parse_args()
t = time.monotonic()
path = Path(a.input)
raw = path.read_text()
try:
    source = json.loads(raw)
    branches = source["branches"]
    verified = source["verified"]
    partial = False
except json.JSONDecodeError:
    assert a.partial
    tail = raw.split('"branches":[', 1)[1]
    branches = []
    dec = json.JSONDecoder()
    while True:
        tail = tail.lstrip(" \r\n,")
        if not tail.startswith("{"):
            break
        try:
            q, n = dec.raw_decode(tail)
        except json.JSONDecodeError:
            break
        branches.append(q)
        tail = tail[n:]
    verified = False
    partial = True


def red(*parts):
    stack = []
    for p in parts:
        for z in p:
            if stack and stack[-1] == z:
                stack.pop()
            else:
                stack.append(z)
    return tuple(stack)


data = []
relations = []
maxlen = 0
for q in branches:
    T = [(i + 1,) for i in range(30)]
    for letter in q["braid"]:
        i = abs(letter) - 1
        x, y = T[i], T[i + 1]
        if letter > 0:
            T[i], T[i + 1] = red(x, y, x), x
        else:
            T[i], T[i + 1] = y, red(y, x, y)
        assert T[i] == T[i][::-1] and T[i + 1] == T[i + 1][::-1]
    i, j = [z - 1 for z in q["adjacent_pair"]]
    A, B = T[i], T[j]
    relation = red(*([A, B] * q["exponent"]))
    maxlen = max(maxlen, len(relation))
    relations.append(list(relation))
    data.append(
        {
            "id": q["id"],
            "exponent": q["exponent"],
            "pair_words": [list(A), list(B)],
            "relator": list(relation),
        }
    )
# Abelianization over F2 is an independent permutation-level check.
pivots = {}
for r in relations:
    z = 0
    for x in r:
        z ^= 1 << (x - 1)
    while z:
        k = z.bit_length() - 1
        if k in pivots:
            z ^= pivots[k]
        else:
            pivots[k] = z
            break
out = {
    "verified_transport": verified,
    "partial": partial,
    "generators": 30,
    "meridians_are_involutions": True,
    "relators": relations,
    "branch_relations": data,
    "number_relators": len(relations),
    "max_reduced_relator_length": maxlen,
    "total_reduced_relator_length": sum(map(len, relations)),
    "F2_abelianization_dimension": 30 - len(pivots),
    "seconds": time.monotonic() - t,
    "convention": "Positive chronological pullback (a,b)->(aba,a); negative (a,b)->(b,bab); endpoint indices one-based.",
}
Path(a.output).write_text(json.dumps(out, indent=2) + "\n")
print(
    "Converted",
    len(relations),
    "max",
    maxlen,
    "total",
    out["total_reduced_relator_length"],
    "H1dim",
    out["F2_abelianization_dimension"],
    "verified",
    verified,
    flush=True,
)
