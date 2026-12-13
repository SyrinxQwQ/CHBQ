"""Independently verify the finite words used to reduce braid double centralizers.

Every comparison below is equality of permutations on all 920808 points.
No geometric relation or geometric covering assertion is made by this script.
"""

from pathlib import Path
import json
import numpy as np

P = Path(__file__).resolve().parent
g = np.load(P / "reused/y442_generators.npz")["generators"]
n = g.shape[1]
ident = np.arange(n, dtype=np.int32)


def word(w):
    out = ident.copy()
    for a in w:
        out = g[a - 1][out]
    return out


def conj(x, by):
    inv = np.empty_like(by)
    inv[by] = ident
    return by[x[inv]]


tw = [1, 6, 7, 8, 2, 3, 10] * 9
uw = [1, 2, 3, 4, 6, 7, 10] * 9
t, u = word(tw), word(uw)
hword = [5] + uw + [4, 5, 3, 4, 2, 3, 1, 2, 6, 1, 7, 6, 8, 7]
h = word(hword)
assert np.array_equal(conj(u, h), g[7])
assert np.array_equal(conj(t, h), t)

chainwords = [tw, [9], [8], [7], [6], [1]]
longestword = []
for end in range(6, 0, -1):
    for w in chainwords[:end]:
        longestword.extend(w)
longest = word(longestword)
assert np.array_equal(longest[longest], ident)
chain = [t, g[8], g[7], g[6], g[5], g[0]]
assert all(np.array_equal(conj(x, longest), y) for x, y in zip(chain, reversed(chain)))

b1 = g[1]
assert all(np.array_equal(b1[x], x[b1]) for x in chain[:3])
assert not np.array_equal(b1[g[0]], g[0][b1])

res = {
    "degree": n,
    "t_word": tw,
    "u_word": uw,
    "u_to_d2_word": hword,
    "u_to_d2_conjugacy": True,
    "u_to_d2_fixes_t": True,
    "A6_longest_expanded_word": longestword,
    "A6_longest_order": 2,
    "A6_longest_reverses_chain": ["t", "e2", "d2", "c2", "b2", "a"],
    "b1_centralizes_t_e2_d2": True,
    "b1_does_not_centralize_a": True,
    "e2_label_one_based": int(word([9] + tw)[0]) + 1,
    "conjugated_e2_label_one_based": int(word([9] + tw + list(reversed(hword)))[0]) + 1,
    "all_checks_on_all_points": True,
}
(P / "local_double_bridge.json").write_text(json.dumps(res, indent=2) + "\n")
print(json.dumps({k: v for k, v in res.items() if "word" not in k}, indent=2))
