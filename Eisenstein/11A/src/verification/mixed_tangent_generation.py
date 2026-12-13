"""Proposition 23 and Lemma 24. The nine mixed tangent meridians."""

import numpy as np
from unitary import read, parent, space, restrict, rank, eye, mm, inverse, product, scalar

X, gens = parent()
x = read("ten_c/finite/nine_ball_subgroup_certificate.json")
Y = read("geometry/mixed_tangent_fan.json")
B = read("group/cech_mixed_bounds.json")
labels = Y["tangent_roots"]
assert labels == B["tangent_labels"]
assert [B["physical_root_lines"][X["old14_labels"].index(k)] for k in labels] == B[
    "tangent_root_lines"
]
assert {
    (t["root"], t["triangle"])
    for t in Y["triangles"]
    if not t["bad"] and not t["open_access_extra_crossings"]
} == {(k, i) for k in labels for i in (0, 1)}
E = space(gens, "d2")
res = {k: restrict(gens[k], E) for k in labels}
for k, g in res.items():
    assert rank(g ^ eye(6)) == 1 and np.array_equal(mm(g, g), eye(6))
for tab in (gens, res):
    g = {}
    for i, name in enumerate(["A_word", "B_word"], 1):
        g[i] = product(tab, [k.replace("2", "3") for k in x["standard_pair"][name]])
        g[-i] = inverse(g[i])
    assert rank(g[1] ^ eye(len(g[1]))) > 0
    values = [scalar(product(g, w)) for w in x["complete_PSU6_relators"]]
    assert values == [1, 1, 3, 1, 1, 1, 1, 2]
    print("standard pair", len(g[1]), values)
# Root involutions closed under conjugation by the actual nine arrows
orbit = [res["a"]]
seen = {orbit[0].tobytes()}
for y in orbit:
    for z in res.values():
        c = mm(z, mm(y, z))
        k = c.tobytes()
        if k not in seen:
            orbit.append(c)
            seen.add(k)
            assert len(seen) <= 693
print("involution orbit", len(orbit))
assert len(orbit) == 693
