#!/usr/bin/env python3
"""Two actual Allcock isometries transfer the full eight-ball E7 fan."""

from pathlib import Path
import json, sys, time
import numpy as np
import sympy as sp
from sympy.matrices.normalforms import smith_normal_form

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "nine_b/lattice"))
import lattice_basics as ar

started = time.monotonic()
em = json.loads((HERE / "fi23_ambient_embedding.json").read_text())
la = json.loads((HERE / "fi23_lattice_exact.json").read_text())
pr = json.loads((HERE / "fi23_pair_primitivity.json").read_text())
di = json.loads((HERE / "fi23_discriminant_scalars.json").read_text())
fan = json.loads((HERE / "orthogonal8_E7_bridge.json").read_text())
assert (
    fan["verified"]
    and fan["full_scalar_bit_before_common_rigidification"]
    == "source nu1 maps exactly to target nu2 in M"
)
G = np.array(la["N_Gram"], dtype=np.int64)
I = np.zeros_like(G)
I[:, :, 0] = np.eye(11, dtype=np.int64)
roots = np.array(la["Y532_root_columns"], dtype=np.int64)
D = {name: roots[:, i] for i, name in enumerate(la["Y532_labels"])}


def trif(v):
    row = ar.mul(ar.bar(v[:, None, :]), G).sum(axis=0)
    num = ar.mul(ar.mul(v[:, None, :], row[None, :, :]), np.array([-1, 1], dtype=np.int64))
    assert not np.any(num % 3)
    return I + num // 3


T = {name: trif(v) for name, v in D.items()}
chain = ["a", "b1", "c1", "d1", "e1", "f1"]
delta_word = sum((chain[:k] for k in range(6, 0, -1)), [])
assert len(delta_word) == 21
Delta = I.copy()
for name in delta_word:
    Delta = ar.mm(Delta, T[name])
assert np.array_equal(ar.mm(ar.mm(ar.bar(Delta).transpose(1, 0, 2), G), Delta), G)
units = [np.array(v, dtype=np.int64) for v in [(1, 0), (0, 1), (-1, -1), (-1, 0), (0, -1), (1, 1)]]


def phase(v, w):
    matches = [u.tolist() for u in units if np.array_equal(v, ar.mul(w, u))]
    assert len(matches) == 1
    return matches[0]


delta_phases = []
for name, target in zip(chain, reversed(chain)):
    assert np.array_equal(ar.mm(Delta, T[name]), ar.mm(T[target], Delta))
    u = phase(ar.mm(Delta, D[name][:, None, :])[:, 0], D[target])
    delta_phases.append({"source": name, "target": target, "unit_phase": u})
M = np.array(em["M_to_Allcock_columns"], dtype=np.int64)
NA = np.array(em["N_to_Allcock_columns"], dtype=np.int64)
AZ = sp.Matrix(pr["Allcock_basis_real_columns"])
AZi = AZ.inv()
AQ = sp.Matrix(di["Allcock_even_unimodular_Gram"])
F = AZi * ar.e_to_z(np.concatenate([M, NA], axis=1))
DeltaA = F * sp.diag(sp.eye(6), ar.e_to_z(Delta)) * F.inv()
assert all(v.q == 1 for v in DeltaA)
assert DeltaA.T * AQ * DeltaA == AQ
assert DeltaA * (AZi * ar.e_to_z(M)) == AZi * ar.e_to_z(M)

pts = em["points"]
P = np.zeros((14, 14, 2), dtype=np.int64)
P[0, 0] = [1, 0]
for i, (x, y, z) in enumerate(pts, 1):
    v = [x, z, y]
    first = next(a for a in v if a)
    v = [a * first % 3 for a in v]
    P[1 + pts.index(v), i] = [1, 0]
Swap = AZi * ar.e_to_z(P) * AZ
assert all(v.q == 1 for v in Swap)
assert Swap**2 == sp.eye(28) and Swap.T * AQ * Swap == AQ
assert Swap * (AZi * ar.e_to_z(M[:, :2])) == AZi * ar.e_to_z(M[:, :2])
R0 = np.concatenate([M, ar.mm(NA, np.stack([D["f1"], D["a"]], axis=1))], axis=1)
RZ = AZi * ar.e_to_z(R0)
normal_names = ["nu3", "beta3", "nu2", "f1", "a"]


def phaseZ(v, w):
    hits = [u.tolist() for u in units if v == w * ar.e_to_z(u.reshape(1, 1, 2))]
    assert len(hits) == 1
    return hits[0]


normal_maps = []
for name, A, permutation in [
    ("swap_blocks_1_2", Swap, [0, 1, 3, 2, 4]),
    ("Delta_A6", DeltaA, [0, 1, 2, 4, 3]),
    ("Delta_after_swap", DeltaA * Swap, [0, 1, 4, 2, 3]),
]:
    phases = [
        phaseZ(A * RZ[:, 2 * i : 2 * i + 2], RZ[:, 2 * j : 2 * j + 2])
        for i, j in enumerate(permutation)
    ]
    assert phases[:2] == [[1, 0], [1, 0]]
    normal_maps.append(
        {
            "map": name,
            "normal_source_labels": normal_names,
            "normal_target_labels": [normal_names[i] for i in permutation],
            "root_vector_phases": phases,
        }
    )
assert normal_maps[0]["root_vector_phases"] == [[1, 0]] * 5
assert normal_maps[1]["root_vector_phases"][2] == [1, 0]

D["x6"] = ar.mul(D["a"], np.array([1, 1])) - ar.mul(D["b1"], np.array([0, 1])) + D["b2"]
D["x7"] = ar.mul(D["a"], np.array([1, 1])) - ar.mul(D["b1"], np.array([0, 1])) + D["b3"]
fanlabels = ["c1", "x6", "c2", "d2", "x7", "c3", "d1"]
fanroots = np.stack([D[n] for n in fanlabels], axis=1)
fanAZ = AZi * ar.e_to_z(ar.mm(NA, fanroots))
fans = []
for name, A, bit in [
    ("original", sp.eye(28), "nu2"),
    ("block_swap", Swap, "f1"),
    ("Delta_after_block_swap", DeltaA * Swap, "a"),
]:
    transformed = A * fanAZ
    assert transformed.T * AQ * RZ == sp.zeros(14, 10)
    coordinates = F.inv() * transformed
    assert coordinates[:6, :] == sp.zeros(6, 14)
    assert all(v.q == 1 for v in coordinates[6:, :])
    smiths = []
    for i in range(7):
        C = RZ.row_join(transformed[:, 2 * i : 2 * i + 2])
        sn = smith_normal_form(C, domain=sp.ZZ)
        values = [abs(int(sn[k, k])) for k in range(12)]
        assert values == [1] * 12
        smiths.append(values)
    fans.append(
        {
            "name": name,
            "full_E7_ninth_power_normal_bit": bit,
            "length": 63,
            "ordinary_root_labels_from_original_fan": fanlabels,
            "seven_root_real_coordinates_in_N": [
                list(map(int, coordinates[6:, :].row(i))) for i in range(22)
            ],
            "seven_actual_Allcock_primitive_Smith_lists": smiths,
        }
    )

out = {
    "verified": True,
    "full_normal_lattice": "R0=L2+3L1, before killing any of nu2,f1,a",
    "Delta_chain": chain,
    "Delta_positive_word": delta_word,
    "Delta_word_length": 21,
    "Delta_chain_root_phases": delta_phases,
    "Delta_N_matrix": Delta.tolist(),
    "Delta_actual_Allcock_integral_matrix": [list(map(int, DeltaA.row(i))) for i in range(28)],
    "block_swap_actual_Allcock_integral_matrix": [list(map(int, Swap.row(i))) for i in range(28)],
    "normal_axis_maps": normal_maps,
    "fan_transfers": fans,
    "fan_avoidance_transfer": "Both maps are actual integral Allcock unitary isometries, preserve the complete arrangement and normalize R0. Hence the existing compact fan, all boundary detours and the full normal frame transport isometrically; no new truncated root enumeration is substituted.",
    "root_phases_do_not_change_normal_involutions": "Multiplication by a constant complex unit preserves the orientation of a positive meridian and contributes no winding.",
    "abelianization_consequence": "If m is the common class of a primitive ordinary meridian, the three 63-letter fan identities give m=nu2=f1=a. Ordinary squares give 2m=0. After common nu2 rigidification, the full pair commutant is perfect, using the independently proved fiber generation and normal-gerbe exact sequence.",
    "scope": "The two maps normalize the full R0 commutant before common rigidification. The block swap does not preserve the chosen nu2 rigidification, so it is not asserted to act on that quotient before deriving the three full-group identities.",
    "seconds": time.monotonic() - started,
}
(HERE / "three_normal_E7_symmetry.json").write_text(json.dumps(out, indent=2) + "\n")
print("PASS actual Allcock block swap fixes L2 and a, exchanges nu2/f1 exactly.")
print("PASS actual 21-letter Delta_A6 reverses the root chain with phases:", delta_phases)
print("PASS all three full-normal fan identities and 21 primitive root flags; bits nu2,f1,a.")
print("seconds", round(out["seconds"], 3))
