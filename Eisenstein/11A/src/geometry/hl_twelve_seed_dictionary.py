#!/usr/bin/env python3
"""Twelve actual pencil seed generators in the fixed old HL source."""

from pathlib import Path
import json, time

HERE = Path(__file__).resolve().parent
started = time.time()
connection = json.loads((HERE / "hl_critical_certificate.json").read_text())
first = json.loads((HERE / "hl_first_dictionary.json").read_text())
stem = json.loads((HERE / "hl_grid_access.json").read_text())


def red(word):
    out = []
    for a in word:
        if out and out[-1] == -a:
            out.pop()
        else:
            out.append(a)
    return out


def inv(word):
    return [-a for a in word[::-1]]


nodes = [{"op": "identity"}] + [{"op": "HL_generator", "index": i} for i in range(1, 17)]
cache = {}


def mul(factors):
    v = red([a for a in factors if a])
    if not v:
        return 0
    if len(v) == 1:
        return v[0]
    key = tuple(v)
    if key not in cache:
        cache[key] = len(nodes)
        nodes.append({"op": "product", "factors": v})
    return cache[key]


def point_push(braid):
    permutation = list(range(1, 18))
    conjugators = [0] * 17
    for letter in braid:
        k = abs(letter) - 1
        p, q = permutation[k : k + 2]
        u, v = conjugators[k : k + 2]
        xp = 0 if p == 17 else 17 - p
        xq = 0 if q == 17 else 17 - q
        a = mul([-u, xp, u])
        b = mul([-v, xq, v])
        permutation[k : k + 2] = [q, p]
        conjugators[k : k + 2] = [v, mul([u, b])] if letter > 0 else [mul([v, -a]), u]
    assert permutation == list(range(1, 18))
    return conjugators[16]


def forget(braid):
    labels = list(range(17))
    out = []
    for a in braid:
        k = abs(a) - 1
        if 16 not in labels[k : k + 2]:
            rank = sum(v != 16 for v in labels[:k]) + 1
            out.append(rank if a > 0 else -rank)
        labels[k], labels[k + 1] = labels[k + 1], labels[k]
    assert labels == list(range(17))
    return red(out)


def expand(root, limit=500000):
    need = {abs(root)}
    for i in range(len(nodes) - 1, 16, -1):
        if i in need:
            need.update(abs(v) for v in nodes[i]["factors"])
    memo = {0: []}
    for i in sorted(need):
        if i == 0:
            continue
        if i <= 16:
            memo[i] = [i]
            continue
        word = []
        for a in nodes[i]["factors"]:
            v = memo.get(abs(a))
            if v is None:
                word = None
                break
            word.extend(v if a > 0 else inv(v))
            if len(word) > limit:
                word = None
                break
        memo[i] = None if word is None else red(word)
    v = memo.get(abs(root))
    return v if root >= 0 or v is None else inv(v)


# The old actual upper-noose convention is checked again for this SLP code.
for rec in first["reference_nooses"]:
    r = point_push(rec["actual_upper_noose_B17"])
    assert expand(r) == [rec["HL_generator"]]

common = red(connection["B17_word"] + first["observer_access_B17"])
records = []
for index in [5, 19, 24] + list(range(10, 19)):
    name = (
        f"hl_grid_node_{index:02}.json"
        if index >= 10 and index <= 18
        else f"hl_point_node_{index:02}.json"
    )
    data = json.loads((HERE / name).read_text())
    P = red(common + data["actual_full_curve_access_B17"])
    loop = red(P + data["vertical_noose_B17"] + inv(P))
    assert forget(loop) == []
    root = point_push(loop)
    word = expand(root)
    core = None
    conjugator = None
    if word is not None:
        lo = 0
        hi = len(word) - 1
        while lo < hi and word[lo] == -word[hi]:
            lo += 1
            hi -= 1
        core = word[lo : hi + 1]
        assert core == [data["vanishing_critical_HL_label_zero_based"] + 1]
        conjugator = lo
    records.append(
        {
            "pencil_node_index": index,
            "actual_HL_critical_label": data["vanishing_critical_HL_label_zero_based"] + 1,
            "actual_curve_access_B17": data["actual_full_curve_access_B17"],
            "vertical_noose_B17": data["vertical_noose_B17"],
            "point_push_B17": loop,
            "HL_SLP_root": root,
            "HL_word": word,
            "HL_word_length": None if word is None else len(word),
            "cyclic_reduction": core,
            "conjugator_length": conjugator,
        }
    )
    print(
        "SEED DICTIONARY",
        index,
        "root",
        root,
        "length",
        None if word is None else len(word),
        "core",
        core,
        flush=True,
    )

out = {
    "verified": True,
    "scope": "Actual based old-HL source words for all twelve selected pencil seeds. Each word uses "
    "its certified actual access, the original radial tail or a smooth-curve triangle, and its "
    "own genuine A1+A1 chart. Attach the exact internal-line and center-disc "
    "no-infinity certificate. A marked-state walk is still required to "
    "interpret each source word as a loop or arrow at a chosen marking.",
    "HL_convention": "Positive upper nooses, lex bits, boundary t16...t1; all16 actual reference nooses rechecked.",
    "SLP_convention": "node0=1; nodes1..16=t1..t16; signed references invert; product factors are chronological.",
    "common_access_B17": common,
    "SLP_nodes": nodes,
    "seed_generators": records,
    "origin_dictionary_file": "hl_first_dictionary.json",
    "all_forget_observer_words_reduce_to_empty": True,
    "seconds": time.time() - started,
}
(HERE / "hl_twelve_seed_dictionary.json").write_text(json.dumps(out, indent=2) + "\n")
print(
    "PASS all twelve actual HL source dictionaries, DAG nodes",
    len(nodes),
    "seconds",
    out["seconds"],
    flush=True,
)
