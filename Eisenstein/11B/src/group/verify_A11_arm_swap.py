from pathlib import Path
import json
import numpy as np

P = Path(__file__).resolve().parent
g = np.load(P / "reused/y442_generators.npz")["generators"]
n = g.shape[1]
ii = np.arange(n, dtype=np.int32)
tw = [1, 6, 7, 8, 2, 3, 10] * 9
uw = [1, 2, 3, 4, 6, 7, 10] * 9
chain = [tw, [9], [8], [7], [6], [1], [2], [3], [4], [5], uw]
w = [a for end in range(11, 0, -1) for r in chain[:end] for a in r]
gamma = ii.copy()
for a in w:
    gamma = g[a - 1][gamma]
sig = [1, 6, 7, 8, 9, 2, 3, 4, 5, 10, 11]
assert np.array_equal(gamma[gamma], ii)
for i, j in enumerate(sig):
    assert np.array_equal(gamma[g[i][gamma]], g[j - 1])
z = np.load(P / "reused/y442_triple_blocks.npz")["z"]
assert np.array_equal(gamma[z], z[gamma])
target = np.load(P / "arm_swap_conjugator.npz")["gamma"]
assert np.array_equal(gamma, target)
res = {
    "degree": n,
    "expanded_word_length": len(w),
    "A11_longest_implements_arm_swap": True,
    "is_involution": True,
    "commutes_with_z": True,
    "equals_independent_BFS": True,
    "all_generator_checks_on_all_points": True,
    "fixed_points": int(np.sum(gamma == ii)),
    "base_image_one_based": int(gamma[0]) + 1,
    "expanded_word": w,
}
(P / "A11_longest_arm_swap_test.json").write_text(json.dumps(res, indent=2) + "\n")
print(json.dumps({k: v for k, v in res.items() if k != "expanded_word"}, indent=2))
