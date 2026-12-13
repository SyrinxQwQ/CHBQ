#!/usr/bin/env python3
"""Faithful free-group test of selected actual pencil braid words.

This uses the classical Artin action on F12, without imposing x_i^2=1,
the sphere relation, or arithmetic reflection relations.
"""

from pathlib import Path
import json, time

HERE = Path(__file__).resolve().parent


def red(word):
    out = []
    for x in word:
        if out and out[-1] == -x:
            out.pop()
        else:
            out.append(x)
    return tuple(out)


def inv(word):
    return tuple(-x for x in word[::-1])


def artin(braid):
    images = [(i + 1,) for i in range(12)]
    for letter in braid:
        k = abs(letter) - 1
        a, b = images[k : k + 2]
        images[k : k + 2] = [b, red(inv(b) + a + b)] if letter > 0 else [red(a + b + inv(a)), a]
    return tuple(images)


def apply(images, word):
    return red(x for y in word for x in (images[y - 1] if y > 0 else inv(images[-y - 1])))


def compose(a, b):
    return tuple(apply(a, w) for w in b)


def perm(images):
    # Each image is a conjugate of exactly one positive generator.
    out = []
    for w in images:
        exp = [0] * 12
        for x in w:
            exp[abs(x) - 1] += 1 if x > 0 else -1
        assert exp.count(1) == 1 and exp.count(0) == 11
        out.append(exp.index(1))
    return out


def pair(p):
    return sorted(i for i, j in enumerate(p) if i != j)


def main():
    start = time.perf_counter()
    # First verify the action convention by braid and commutation relations.
    eye = tuple((i + 1,) for i in range(12))
    for i in range(1, 12):
        assert artin([i, -i]) == eye
    for i in range(1, 11):
        assert artin([i, i + 1, i]) == artin([i + 1, i, i + 1])
    for i in range(1, 12):
        for j in range(1, i - 1):
            assert artin([i, j]) == artin([j, i])
    nodes = {
        i: json.loads((HERE / f"kondo_branch_node_{i:02d}.json").read_text()) for i in range(34)
    }
    caustics = {
        i: json.loads((HERE / f"kondo_branch_caustic_{i:02d}.json").read_text()) for i in range(18)
    }
    pairs = [(29, 15), (30, 15), (31, 18), (32, 16), (33, 17)]
    relevant = sorted({i for xy in pairs for i in xy})
    na = {i: artin(nodes[i]["based_braid"]) for i in relevant}
    fixed_corrections = {
        29: [],
        30: [(14, -1), (10, -1)],
        31: [(14, 1)],
        32: [(8, -1), (3, -1)],
        33: [(16, 1)],
    }
    records = []
    for target, seed in pairs:
        a, b = na[target], na[seed]
        same = a == b
        tp = pair(perm(a))
        sp = pair(perm(b))
        correction = []
        for i, sign in fixed_corrections[target]:
            w = caustics[i]["based_braid"]
            correction += list(w if sign == 1 else inv(w))
        rhs = correction + nodes[seed]["based_braid"] + list(inv(correction))
        assert artin(rhs) == a, (target, seed)
        difference = next((j for j in range(12) if a[j] != b[j]), None)
        rec = {
            "target_node": target,
            "seed_node": seed,
            "literal_B12_equal": same,
            "target_endpoint_pair": tp,
            "seed_endpoint_pair": sp,
            "fixed_caustic_conjugator": [
                {"caustic_index": i, "sign": sign} for i, sign in fixed_corrections[target]
            ],
            "conjugator_expanded_B12_word": correction,
            "conjugated_seed_expanded_B12_word": rhs,
            "faithful_Artin_action_equality": True,
            "first_different_free_generator": None if difference is None else difference + 1,
            "target_free_image": None if difference is None else a[difference],
            "seed_free_image": None if difference is None else b[difference],
        }
        records.append(rec)
        print(target, seed, "literal", same, "fixed caustic", fixed_corrections[target], flush=True)
    out = {
        "verified": True,
        "representation": "Faithful classical Artin B12 action on F12",
        "Artin_convention": "sigma_i:x_i->x_(i+1),x_(i+1)->x_(i+1)^-1*x_i*x_(i+1)",
        "comparisons": records,
        "actual_open_curve_source_equality_proved": False,
        "scope": "Literal equalities in B12 only. The smooth F0=(3,3) source removes the Maroni-two/theta-null divisor from the simple-branch Hurwitz space. Equality of B12 words does not automatically give homotopy in that smaller source, and an extra theta-null normal bit may remain. The explicit caustic conjugators are retained for a future actual-family homotopy or inertia calibration.",
        "seconds": round(time.perf_counter() - start, 4),
    }
    (HERE / "kondo_artin_compare.json").write_text(json.dumps(out, indent=2) + "\n")
    print("PASS seconds", out["seconds"])


if __name__ == "__main__":
    main()
