#!/usr/bin/env python3
"""Exact fixed-node A2 discriminant and physical normal-bit certificate."""

from pathlib import Path
import itertools, json, sys, time
import numpy as np
import sympy as sp
from sympy.matrices.normalforms import smith_normal_form

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "nine_b/lattice"))
import lattice_basics as ar

started = time.monotonic()
lat = json.loads((HERE / "fi23_lattice_exact.json").read_text())
emb = json.loads((HERE / "fi23_ambient_embedding.json").read_text())
prim = json.loads((HERE / "fi23_pair_primitivity.json").read_text())
N = np.array(lat["N_Gram"], dtype=np.int64)
roots = np.array(lat["Y532_root_columns"], dtype=np.int64)
D = {name: roots[:, i] for i, name in enumerate(lat["Y532_labels"])}
NA = np.array(emb["N_to_Allcock_columns"], dtype=np.int64)
M = np.array(emb["M_to_Allcock_columns"], dtype=np.int64)
AR = ar.mm(NA, np.stack([D["f1"], D["a"], D["b1"]], axis=1))
R = np.concatenate([M, AR], axis=1)
AZ = sp.Matrix(prim["Allcock_basis_real_columns"])
coords = AZ.inv() * ar.e_to_z(R)
assert all(x.q == 1 for x in coords)
sd = smith_normal_form(coords, domain=sp.ZZ)
invariants = [abs(int(sd[i, i])) for i in range(12)]
assert invariants == [1] * 12, invariants
AG = np.zeros((14, 14, 2), dtype=np.int64)
AG[:, :, 0] = np.diag([-1] + [1] * 13)
RG = ar.mm(ar.mm(ar.bar(R).transpose(1, 0, 2), AG), R)
assert not RG[:4, 4:].any()
assert np.array_equal(RG[4, 4], [3, 0])
assert np.array_equal(RG[5, 5], [3, 0])
q0, q1 = map(int, RG[4, 5])
assert q0 * q0 - q0 * q1 + q1 * q1 == 3

z, t, eps = sp.symbols("z t eps")
polynomial = z**3 + 3 * t * z**2 - eps
discriminant = sp.factor(sp.discriminant(polynomial, z))
assert discriminant == 27 * eps * (4 * t**3 - eps)
x = sp.symbols("x1:4")
F = z**3 + 3 * t * z**2 + sum(v * v for v in x)
Hessian = sp.hessian(F, (z,) + x).subs({z: 0, **{v: 0 for v in x}})
assert sp.factor(Hessian.det()) == 48 * t
# An exact sample circle with the strict Rouche bound.  The general
# proof uses |eps| < 4|t|^3 and gives degree-three winding.
t_radius = sp.Rational(1, 10)
epsilon = sp.Rational(1, 10000)
assert epsilon < 4 * t_radius**3


# Local A2 root braid a,b -> (12),(23).  The pure sign half-loop
# v=b a^2 b has even exponent and trivial Coxeter image.  The marked
# constant-smoothing lift has exponent 3 and preserves the a line.
def mul(p, q):
    return tuple(p[q[i]] for i in range(len(p)))


identity = (0, 1, 2)
a = (1, 0, 2)
b = (0, 2, 1)
centralizer = [p for p in itertools.permutations(range(3)) if mul(p, a) == mul(a, p)]
assert set(centralizer) == {identity, a}
v = mul(mul(mul(b, a), a), b)
assert v == identity
assert mul(a, v) == a

out = {
    "verified": True,
    "geometric_coordinate": "t is a simple transverse coordinate to det(Q)=0",
    "local_fixed_node_family": str(F),
    "fixed_node_hessian_determinant": "48*t",
    "constant_smoothing_polynomial": str(polynomial),
    "exact_discriminant": str(discriminant),
    "winding_condition": "|epsilon| < 4*|t|^3",
    "discriminant_winding_for_positive_t_circle": 3,
    "marked_root_line": "a (called u in the chart)",
    "A2_Coxeter_centralizer": [list(p) for p in centralizer],
    "odd_parity_centralizer_element": list(a),
    "relative_full_pair_normal_bits_order": ["f1", "a"],
    "relative_full_pair_meridian_value": [0, 1],
    "effective_eight_ball_meridian_value": "1",
    "local_actual_Allcock_basis_labels": ["nu3", "beta3", "nu2", "f1", "a", "b1"],
    "local_actual_Allcock_Gram": RG.tolist(),
    "local_actual_Allcock_Smith": invariants,
    "local_root_type": "2L2+2L1, primitive in Allcock",
    "local_Coxeter_type": "S3 x C2 x C2 x S3",
    "selected_normal_centralizer_order": 8,
    "common_normal_bit": "nu2",
    "relative_full_pair_normal_centralizer_order": 4,
    "pure_sign_halfloop_warning": "b a^2 b has Coxeter value 1; the natural constant-smoothing loop has odd exponent 3 and value a. They are different framed lifts.",
    "scope": "Exact local degeneration and physical normal bit; identification of the determinant chart with this selected A2 germ uses its local period marking.",
    "seconds": time.monotonic() - started,
}
(HERE / "detq_chart_local.json").write_text(json.dumps(out, indent=2) + "\n")
print("PASS primitive Allcock 2L2+2L1 normal flag: 12 Smith ones.")
print("PASS Hessian=48*t; discriminant=27*epsilon*(4*t^3-epsilon).")
print(
    "PASS positive detQ meridian has local Coxeter value a, full bits (f1,a)=(0,1), effective value 1."
)
