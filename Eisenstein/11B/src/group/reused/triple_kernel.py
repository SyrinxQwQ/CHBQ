"""Exact nonidentity order-three kernel witness in the computed action."""

from pathlib import Path
import numpy as np, json

P = Path(__file__).resolve().parent
d = np.load(P / "y442_generators.npz")
g = d["generators"]
n = g.shape[1]
I = np.arange(n, dtype=np.int32)


def word(w):
    p = I.copy()
    for i in w:
        p = g[i - 1][p]
    return p


w = json.loads((P / "antipode_word.json").read_text())
tw = [1, 6, 7, 8, 2, 3, 10] * 9
t = word(tw)
zw = tw + list(reversed(w)) + tw + w
z = word(zw)
z2 = z[z]
assert not np.array_equal(z, I)
assert np.array_equal(z[z2], I)
assert np.all(z != I)
for x in g:
    assert np.array_equal(x[z[x]], z2)
# The C3 orbits give a block system, and every generator normalizes it.
labels = np.minimum(np.minimum(I, z), z2)
representatives = np.flatnonzero(labels == I)
assert len(representatives) == 306936
block = np.searchsorted(representatives, labels).astype(np.int32)
q = np.asarray([block[x[representatives]] for x in g], dtype=np.int32)
for x, y in zip(g, q):
    assert np.array_equal(block[x], y[block])
np.savez_compressed(
    P / "y442_triple_blocks.npz",
    z=z,
    block=block,
    representatives=representatives,
    quotient_generators=q,
)
r = {
    "coset_path_w_one_based": w,
    "path_length": len(w),
    "t_word_one_based": tw,
    "z_word_one_based": zw,
    "z_length_unreduced": len(zw),
    "z_order": 3,
    "z_fixed_points": 0,
    "z_cycles_of_length_3": 306936,
    "all_11_generators_invert_z": True,
    "block_count": 306936,
    "first_z_images_one_based": (z[:12] + 1).tolist(),
    "base_block_one_based": (np.flatnonzero(block == 0) + 1).tolist(),
}
(P / "triple_kernel_certificate.json").write_text(json.dumps(r, indent=2) + "\n")
print(json.dumps({k: v for k, v in r.items() if "word" not in k}, indent=2))
