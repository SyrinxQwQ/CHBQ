#!/usr/bin/env python3
"""Exact finite independence checks for the conditional geometric Cech lemma."""

from pathlib import Path
import argparse, json, sys, time, itertools
import numpy as np

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--mmgroup-path", type=Path)
args = parser.parse_args()
HERE = Path(__file__).resolve().parent
dep = args.mmgroup_path or HERE.parents[1] / "runtime_mmgroup"
if dep.exists():
    sys.path.insert(0, str(dep))
from mmgroup import MM
from mmgroup.bimm import BiMM


def loadg(d):
    return BiMM(
        MM("a", np.array(d["m1"]["atoms_uint32"], dtype=np.uint32)),
        MM("a", np.array(d["m2"]["atoms_uint32"], dtype=np.uint32)),
        d["swap"],
    )


def prod(xs):
    g = BiMM(1)
    for x in xs:
        g = g * x
    return g


def independence(vs):
    items = list(vs.items())
    for k, g in items:
        assert g.order() == 2
    for (s, g), (t, h) in itertools.combinations(items, 2):
        assert g * h == h * g
    masks = []
    for bits in range(1 << len(items)):
        val = prod(g for j, (_, g) in enumerate(items) if bits >> j & 1)
        ident = val == BiMM(1)
        assert ident == (bits == 0)
        masks.append({"mask": bits, "identity": ident, "swap": int(val.alpha)})
    return {"rank": len(items), "labels": list(vs), "all_commute": True, "subset_products": masks}


start = time.perf_counter()
m = json.loads((HERE / "mmgroup_baby_model.json").read_text())
gs = {s: loadg(d) for s, d in zip(m["original_generator_names"], m["original_generators"])}
fs = {}
for i, j, k in [(1, 2, 3), (2, 1, 3), (3, 1, 2)]:
    fs[i] = prod(gs[s] for s in ["a", f"b{i}", f"c{i}", f"d{i}", f"b{j}", f"c{j}", f"b{k}"]) ** 9
gs["f1"] = fs[1]
gs["z2"] = fs[2]
gs["z3"] = fs[3]
orth = independence({s: gs[s] for s in ["z2", "z3", "f1", "d1", "d2", "d3"]})
mixed = independence({s: gs[s] for s in ["z2", "z3", "d2", "f1"]})
j, k = gs["f1"], gs["e1"]
ll = j * k * j
assert ll != j and ll != k and ll.order() == 2
for u in [j, k, ll]:
    assert u * gs["d2"] == gs["d2"] * u
    for z in [gs["z2"], gs["z3"]]:
        assert z * u == u * z
for u, v in [(j, k), (k, ll), (ll, j)]:
    assert (u * v).order() == 3
out = {
    "all_passed": True,
    "elapsed_seconds": round(time.perf_counter() - start, 3),
    "orthogonal_Cech_flag": orth,
    "mixed_flag_independent_normals": mixed,
    "three_local_S3_reflections_are_distinct": True,
    "all_three_S3_pair_orders": 3,
    "scope": "Finite support for the conditional Cech lemma only. No actual pair intertwiners or geometric cover are inferred.",
}
(HERE / "mmgroup_cech_flags.json").write_text(json.dumps(out, indent=2) + "\n")
print(
    "PASS orthogonal Cech flag rank6, all64 subset products distinct; mixed C2^4 and actual S3 reflection triple."
)
print("seconds", out["elapsed_seconds"])
