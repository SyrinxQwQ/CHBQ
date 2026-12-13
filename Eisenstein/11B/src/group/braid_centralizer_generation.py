"""Finite verification: <K,e2> is the entire centralizer of <f1,e1>.

Uses the already checked K order and H_f2 centralizer interfaces.
The geometric assertion that these loops generate a source is separate.
"""

from pathlib import Path
from collections import deque
import json
import numpy as np

P = Path(__file__).resolve().parent
d = np.load(P / "reused/y442_generators.npz")
g, t, u = d["generators"], d["f213"], d["f123"]
v = g[4]
indices = [1, 2, 3, 6, 7, 8, 10, 11]
kgens = [g[i - 1] for i in indices] + [t]
lgens = kgens + [g[8]]
assert all(np.array_equal(x[u], u[x]) and np.array_equal(x[v], v[x]) for x in lgens)
assert all(x[0] == 0 for x in kgens)
seen = {0}
queue = deque([0])
while queue:
    point = queue.popleft()
    for x in lgens:
        target = int(x[point])
        if target not in seen:
            seen.add(target)
            queue.append(target)
known_k_order = 9170703360
known_braid_centralizer_order = 9904359628800
assert len(seen) == 1080
assert known_k_order * len(seen) == known_braid_centralizer_order
result = {
    "verified": True,
    "fixed_braid_normals": ["f1", "e1"],
    "K_generator_indices_one_based": indices,
    "retained_normal": "f2",
    "extra_generator": "e2",
    "all_generators_centralize_f1_and_e1": True,
    "basepoint_stabilizer": "K = C_G(f2,f1,e1)",
    "basepoint_orbit_length": len(seen),
    "known_K_order": known_k_order,
    "generated_order": known_k_order * len(seen),
    "full_braid_centralizer_order": known_braid_centralizer_order,
    "equality": True,
    "scope": "Finite subgroup generation, separate from geometric source generation.",
}
(P / "braid_centralizer_generation.json").write_text(json.dumps(result, indent=2) + "\n")
print("PASS: orbit 1080; <K,e2> = C_G(<f1,e1>), order", known_braid_centralizer_order)
