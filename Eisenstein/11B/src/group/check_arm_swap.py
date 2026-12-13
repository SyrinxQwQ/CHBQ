from pathlib import Path
import json
import numpy as np

P = Path(__file__).resolve().parent
g = np.load(P / "reused/y442_generators.npz")["generators"]
ii = np.arange(g.shape[1], dtype=np.int32)


def word(w):
    out = ii.copy()
    for a in w:
        out = g[a - 1][out]
    return out


def conj(x, y):
    yi = np.empty_like(y)
    yi[y] = ii
    return y[x[yi]]


sig = [1, 6, 7, 8, 9, 2, 3, 4, 5, 10, 11]


def sw(w):
    return [sig[i - 1] for i in w]


tw = [1, 6, 7, 8, 2, 3, 10] * 9
uw = [1, 2, 3, 4, 6, 7, 10] * 9
assert np.array_equal(word(sw(tw)), word(uw))
sword = [1, 2, 3, 1, 6, 7, 1, 10, 11]
qword = [3, 7, 11, 1]
A3word = [1, 10, 11]
s = word(sword)
sinv = np.empty_like(s)
sinv[s] = ii
assert np.array_equal(word(sw(sword)), conj(sinv, word(qword + A3word)))
zword = json.loads((P / "reused/triple_kernel_certificate.json").read_text())["z_word_one_based"]
z = word(zword)
sz = word(sw(zword))
assert np.array_equal(sz, z) or np.array_equal(sz, z[z])
res = {
    "degree": len(ii),
    "arm_swap_generator_indices": sig,
    "normal_long_words_swapped": True,
    "spider_mapped_to_conjugate_inverse": True,
    "kernel_z_action": "fixed" if np.array_equal(sz, z) else "inverted",
    "implementing_unique_involution_parity": "even" if np.array_equal(sz, z) else "odd",
    "all_checks_on_all_points": True,
}
(P / "arm_swap_certificate.json").write_text(json.dumps(res, indent=2) + "\n")
print(json.dumps(res, indent=2))
