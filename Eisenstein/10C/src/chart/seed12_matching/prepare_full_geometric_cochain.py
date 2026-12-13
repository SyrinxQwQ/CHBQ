#!/usr/bin/env python3
"""Bind all248 source and16 applicable local geometric defects to TC marks."""

from pathlib import Path
import json, struct
import numpy as np

D = Path(__file__).resolve().parent
Q = D.parents[1]
R = Q / "roots"
P = Q / "relations"
N = 177144
paths = [
    R / "normal_center_pair_full_refined.npz",
    R / "normal_geometry_all_triangles.npz",
    R / "normal_center_local_power_full.npz",
    P / "normal_geometry_all18_cocycle_tables.npy",
]


def A(x):
    return (x & 3) ^ ((x >> 2) * 3)


co = np.full((296, N), 255, dtype=np.uint8)
co[:120] = A(np.load(paths[0])["normal_bits"])
co[120:230] = np.load(paths[1])["central_codes"]
f = np.load(paths[3])
assert f.shape == (18, N)
f = f.copy()
f[:, [0, 27050]] = f[:, [27050, 0]]
co[230:248] = f
p = np.load(paths[2])
power = p["valid_power"]
normal = A(p["normal_bits"])
for g in range(16):
    for k in range(1, 4):
        mask = power[g] == k
        co[248 + 3 * g + k - 1, mask] = normal[g, mask]
assert np.count_nonzero(co != 255) == 264 * N
assert np.all(normal[power != 1] == 0)
output = D / "full_geometric_cochain.bin"
with output.open("wb") as o:
    o.write(struct.pack("<4Q", 0x5147454F434F4348, 296, N, 2))
    o.write(co.tobytes())
info = {
    "verified": True,
    "shape": list(co.shape),
    "applicable_cells": 264 * N,
    "nonzero_A_cells": int(np.count_nonzero((co != 255) & (co != 0))),
    "A_histogram": {str(i): int(np.count_nonzero(co == i)) for i in range(4)},
    "invalid_kind_mark_sentinel": 255,
    "all_tables_in_TC_mark_order": True,
    "global18_old0_old27050_swap_applied": True,
}
(D / "full_geometric_cochain.json").write_text(json.dumps(info, indent=2) + "\n")
print(json.dumps(info, indent=2))
