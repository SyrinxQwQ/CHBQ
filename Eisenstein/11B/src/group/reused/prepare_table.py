"""Convert the genuine TC table, verify every relation independently."""

from pathlib import Path
import json, time
import numpy as np

P = Path(__file__).resolve().parent
t0 = time.time()
data = json.loads((P / "y442_table.json").read_text())
t = np.asarray(data["table"], dtype=np.int32) - 1
g = t[::2].copy()
n = g.shape[1]
identity = np.arange(n, dtype=np.int32)
assert t.shape == (22, 920808)
assert np.array_equal(t[::2], t[1::2])
for x in g:
    assert np.array_equal(np.sort(x), identity)
    assert np.array_equal(x[x], identity)
edges = {(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (0, 9), (9, 10)}


def word(w):
    p = identity.copy()
    for i in w:
        p = g[i][p]
    return p


for i in range(11):
    for j in range(i + 1, 11):
        assert np.array_equal(word([i, j] * (3 if (i, j) in edges else 2)), identity)
assert np.array_equal(word([0, 1, 2, 0, 5, 6, 0, 9, 10] * 10), identity)
for i in data["subgroup_indices"]:
    assert g[i - 1, 0] == 0
f213 = word([0, 5, 6, 7, 1, 2, 9] * 9)
f123 = word([0, 1, 2, 3, 5, 6, 9] * 9)
assert np.array_equal(f213[f213], identity)
assert not np.array_equal(f213, identity)
for i in data["subgroup_indices"]:
    assert np.array_equal(f213[g[i - 1]], g[i - 1][f213])
np.savez_compressed(P / "y442_generators.npz", generators=g, f213=f213, f123=f123)
g.tofile(P / "y442_generators_int32.bin")
with (P / "y442_model.g").open("w") as out:
    out.write("g:=List([\n")
    for i, x in enumerate(g):
        out.write("[" + ",".join(map(str, x + 1)) + "]" + (",\n" if i < 10 else "\n"))
    out.write("],PermList);;\n")
report = {
    "degree": n,
    "generator_count": 11,
    "relators": 67,
    "checked_relator_cells": 67 * n,
    "subgroup_indices": data["subgroup_indices"],
    "f213_nonidentity": True,
    "f213_centralizes_parent": True,
    "seconds": round(time.time() - t0, 3),
}
(P / "independent_table_check.json").write_text(json.dumps(report, indent=2) + "\n")
print(json.dumps(report, indent=2))
