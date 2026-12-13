#!/usr/bin/env python3
from pathlib import Path
import sys, json
import numpy as np

D = Path(__file__).resolve().parent
F = D.parents[1] / "finite"
sys.path.insert(0, str(F))
import e6_finite_model as m

x = np.load(F / "exterior_1702_intertwiner.npz")
record = np.dtype([("matrix", "<u4", (54,)), ("raw_X", "<u8"), ("features", "<u8", (3, 2, 46))])
assert record.itemsize == 2432
out = np.zeros(12, dtype=record)
g = x["seed12_generators27"]
v = x["seed12_glue_lifts"].copy()
perm = x["H3_permutation"]
v[:, :, 2] = m.BAR[v[:, perm, 2]]
for i in range(12):
    out[i]["matrix"][:27] = ((g[i] & 1).astype(np.uint32) << np.arange(27, dtype=np.uint32)).sum(
        axis=1, dtype=np.uint32
    )
    out[i]["matrix"][27:] = ((g[i] >> 1).astype(np.uint32) << np.arange(27, dtype=np.uint32)).sum(
        axis=1, dtype=np.uint32
    )
    out[i]["raw_X"] = int(x["seed12_X_corners"][i, 0, 0]) + 2 * int(x["seed12_X_corners"][i, 0, 1])
    for j in range(3):
        for p in range(2):
            b = np.packbits((v[i, :, j] >> p) & 1, bitorder="little")
            out[i]["features"][j, p].view(np.uint8)[: len(b)] = b
h = np.array([0x51455854434F5631, 12, 27, 2925, 46, 3, 2432, 0], dtype="<u8")
p = np.zeros(32, dtype="<i4")
p[:27] = np.argmax(m.H, axis=1)
assert np.array_equal(m.H, np.eye(27, dtype=np.uint8)[p[:27]])
fn = D / "exterior_cover_seeds.bin"
with fn.open("wb") as f:
    f.write(h.tobytes())
    f.write(p.tobytes())
    f.write(out.tobytes())
print(
    "Prepared",
    fn,
    "bytes",
    fn.stat().st_size,
)
