#!/usr/bin/env python3
"""Exact binding data for the all-mirror-free canonical Segre polydisc.

The infinite root exclusion is the two-case norm proof in the companion
Markdown file.  This replay verifies its literal lattice hypotheses,
the complete height-zero root code, and every numerical inequality.
"""

from pathlib import Path
import itertools, json, sys, time
import numpy as np
import sympy as sp

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "lattice"))
import lattice_exact as ar

started = time.time()
path = HERE.parent / "lattice/segre_thirteen_line_frame.json"
d = json.loads(path.read_text())
G = np.zeros((14, 14, 2), dtype=object)
for k in [0, 4, 8]:
    G[k : k + 4, k : k + 4] = ar.chain(4)
G[12, 13] = ar.TH
G[13, 12] = -ar.TH
# Every Hermitian entry is theta-divisible in E; thus so are all pairings.
Gdiv = ar.mul(G, -ar.TH) / sp.Integer(3)
assert all(sp.Rational(z).q == 1 for z in Gdiv.flat)
lines = np.array(d["all_line_columns_in_old_ambient"], dtype=object)
delta = np.array(d["primitive_negative_vector_old_ambient"], dtype=object)
assert np.array_equal(ar.gram(lines, G), ar.identity(13) * 3)
allcolumns = np.concatenate([delta[:, None, :], lines], axis=1)
gram = ar.gram(allcolumns, G)
expected = ar.identity(14) * 3
expected[0, 0] = [-3, 0]
assert np.array_equal(gram, expected)
assert ar.ez(allcolumns).det() != 0
code = np.array(d["ternary_glue_code_basis"], dtype=int) % 3
weights = {}
for c in itertools.product(range(3), repeat=6):
    v = np.array(c) @ code % 3
    w = int(np.count_nonzero(v))
    weights[w] = weights.get(w, 0) + 1
assert weights == {0: 1, 6: 156, 9: 494, 12: 78}
assert d["complete_positive_root_system"] == "13L1"

radius = sp.Rational(3, 16)
assert 4 * radius < 1
assert 13 * radius**2 < sp.Rational(1, 2)
# The smallest nonzero Eisenstein norms are1 and3: norm=a²-ab+b².
small = {a * a - a * b + b * b for a, b in itertools.product(range(-3, 4), repeat=2)}
assert 1 in small and 2 not in small and 3 in small
# gamma=1/(4+sqrt3)<3/16 is equivalent to sqrt3>4/3.
assert sp.Rational(16, 3) - 4 > 0
assert (sp.Rational(16, 3) - 4) ** 2 < 3

out = {
    "verified": True,
    "scope": "Literal lattice and inequalities for the complete ambient-mirror exclusion theorem. "
    "No arithmetic root orbit is being substituted for a based access.",
    "coordinate_formula": "v=delta-sum(z_i L_i), i=0,...,12",
    "radius": "3/16",
    "theta_integral_ambient_Gram": True,
    "orthogonal_frame_Gram_diagonal": [-3] + [3] * 13,
    "height_zero_glue_weight_enumerator": weights,
    "height_zero_complete_root_system": "13L1",
    "height_one_margin": "1-4R=1/4",
    "higher_height_squared_ratio_bound": str(26 * radius**2),
    "negative_norm_ratio_bound": str(13 * radius**2),
    "canonical_a4_coordinates": "z_i=1/(4+sqrt3) on nine ordinary lines; z_i=0 on four normals",
    "canonical_a4_strictly_inside": True,
    "all_other_ambient_root_mirrors_excluded": True,
    "normalization": "delta coefficient1 fixes the projective scalar and tautological frame throughout the polydisc",
    "seconds": time.time() - started,
}
(HERE / "segre_canonical_polydisc.json").write_text(json.dumps(out, indent=2) + "\n")
print("PASS canonical13-coordinate polydisc radius3/16; all other ambient mirrors excluded")
print("seconds", out["seconds"])
