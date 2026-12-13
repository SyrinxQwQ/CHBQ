#!/usr/bin/env python3
"""An explicit determinant-omega unitary automorphism of the 693 root class."""

from pathlib import Path
import json, itertools, time
import numpy as np

P = Path(__file__).resolve().parent
t0 = time.monotonic()
ident = json.loads((P / "unitary_fischer_identification.json").read_text())
model = json.loads((P / "u6_fischer_action.json").read_text())
H = np.array(ident["Hermitian_Gram"], dtype=np.uint8)
M = np.array([[0, 0, 0, 0], [0, 1, 2, 3], [0, 2, 3, 1], [0, 3, 1, 2]], dtype=np.uint8)
bar = np.array([0, 1, 3, 2], dtype=np.uint8)
I = np.eye(6, dtype=np.uint8)


def mm(A, B):
    return np.bitwise_xor.reduce(M[A[:, :, None], B[None, :, :]], axis=1)


def norm(v):
    return int(np.bitwise_xor.reduce(M[np.bitwise_xor.reduce(M[v[:, None], H], axis=0), bar[v]]))


v = np.array([1, 2, 0, 0, 0, 0], dtype=np.uint8)
assert norm(v) == 1
row = np.bitwise_xor.reduce(M[bar[v][:, None], H], axis=0)
A = I ^ M[3, M[v[:, None], row[None, :]]]
assert np.array_equal(mm(mm(bar[A].T, H), A), H) and np.array_equal(mm(mm(A, A), A), I)
assert np.array_equal(np.bitwise_xor.reduce(M[A, v[None, :]], axis=1), M[2, v])
B = A.copy()
det = 1
for k in range(6):
    p = next(i for i in range(k, 6) if B[i, k])
    B[[p, k]] = B[[k, p]]
    z = int(B[k, k])
    det = int(M[det, z])
    B[k] = M[bar[z], B[k]]
    for i in range(6):
        if i != k:
            B[i] ^= M[B[i, k], B[k]]
assert det == 2
V = np.array(
    [
        x
        for x in itertools.product(range(4), repeat=6)
        if next((z for z in x if z), 0) == 1 and norm(np.array(x, dtype=np.uint8)) == 0
    ],
    dtype=np.uint8,
)
assert len(V) == 693
where = {tuple(v): i for i, v in enumerate(V)}
AV = np.bitwise_xor.reduce(M[A[None, :, :], V[:, None, :]], axis=2)
first = np.argmax(AV != 0, axis=1)
lead = AV[np.arange(693), first]
AV = M[bar[lead][:, None], AV]
unitary_perm = np.array([where[tuple(v)] for v in AV], dtype=np.int32)
mapping = np.array(
    next(
        z["mapping_zero_based"]
        for z in ident["intertwiners"]
        if z["finite_fit"] == 0 and z["unitary_fit"] == 0
    ),
    dtype=np.int32,
)
sigma = np.argsort(mapping)[unitary_perm[mapping]]
assert np.array_equal(sigma[sigma[sigma]], np.arange(693)) and not np.array_equal(
    sigma, np.arange(693)
)
rp = np.array(model["root_permutations"], dtype=np.int32) - 1
for r in range(693):
    assert np.array_equal(sigma[rp[r]], rp[sigma[r]][sigma])
images = [int(sigma[i - 1]) + 1 for i in model["standard_root_indices"]]
out = {
    "verified_unitary_automorphism": True,
    "anisotropic_vector": v.tolist(),
    "unitary_matrix": A.tolist(),
    "determinant_F4": 2,
    "order": 3,
    "F4_convention": "2=omega, 3=omega^2, omega^2=omega+1",
    "standard8_root_images": images,
    "root_permutation_zero_based": sigma.tolist(),
    "verified_Fischer_action_pairs": 693 * 693,
    "seconds": time.monotonic() - t0,
}
(P / "diagonal_outer_lift_input.json").write_text(json.dumps(out, indent=2) + "\n")
square = [int(sigma[i - 1]) + 1 for i in images]
with (P / "diagonal_images.g").open("w") as f:
    print("standard :=", model["standard_root_indices"], ";;", file=f)
    print("firstImages :=", images, ";;", file=f)
    print("secondImages :=", square, ";;", file=f)
print("Diagonal action on the eight generators", images)
