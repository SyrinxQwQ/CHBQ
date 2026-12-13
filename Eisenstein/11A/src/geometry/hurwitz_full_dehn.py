#!/usr/bin/env python3
"""Monotone exact Dehn reduction of the frozen full-source short words.

All rules are consequences of an existing certified source relator.
An absolute-label-first signed alphabet orients positive and negative
aliases consistently.  No involution relation is added to the source.
This is bounded simplification, not a confluence/completion assertion.
"""

from pathlib import Path
from collections import Counter
import argparse, json, time
import numpy as np

HERE = Path(__file__).resolve().parent


def inverse(w):
    return tuple(-x for x in w[::-1])


def free(w):
    out = []
    for x in w:
        if out and out[-1] == -x:
            out.pop()
        else:
            out.append(x)
    return tuple(out)


def ranks(w):
    return tuple(2 * abs(x) + (x < 0) for x in w)


def word_order(w):
    return len(w), ranks(w)


def least_rotation(w):
    if not w:
        return w
    q = ranks(w)
    s = q + q
    n = len(w)
    i, j, k = 0, 1, 0
    while i < n and j < n and k < n:
        if s[i + k] == s[j + k]:
            k += 1
            continue
        if s[i + k] > s[j + k]:
            i = i + k + 1
            if i == j:
                i += 1
        else:
            j = j + k + 1
            if i == j:
                j += 1
        k = 0
    z = min(i, j)
    return w[z:] + w[:z]


def canonical(w):
    w = free(w)
    while len(w) > 1 and w[0] == -w[-1]:
        w = w[1:-1]
    a = least_rotation(w)
    b = least_rotation(inverse(w))
    return a if ranks(a) <= ranks(b) else b


class Reducer:
    def __init__(self, relations):
        self.relations = relations
        self.rules = []
        self.active = {}
        self.first = {}
        self.maxlen = 0

    def add(self, rid):
        w = free(self.relations[rid])
        for r in (w, inverse(w)):
            for j in range(len(r)):
                z = r[j:] + r[:j]
                for k in range((len(z) + 1) // 2, len(z) + 1):
                    lhs, rhs = z[:k], inverse(z[k:])
                    if word_order(rhs) >= word_order(lhs):
                        continue
                    old = self.active.get(lhs)
                    if old is not None and word_order(self.rules[old][1]) <= word_order(rhs):
                        continue
                    rule = len(self.rules)
                    self.rules.append((lhs, rhs, rid))
                    self.active[lhs] = rule
                    self.first.setdefault(lhs[0], set()).add(len(lhs))
                    self.maxlen = max(self.maxlen, len(lhs))
        self.lengths = {x: sorted(v, reverse=True) for x, v in self.first.items()}

    def reduce(self, word):
        w = list(word)
        trace = []
        z = canonical(w)
        if tuple(w) != z:
            trace.append(["canonical"])
            w = list(z)
        while True:
            before = tuple(w)
            i = 0
            while i < len(w):
                if i and w[i] == -w[i - 1]:
                    trace.append(["cancel", i - 1])
                    w[i - 1 : i + 1] = []
                    i = max(0, i - self.maxlen)
                    continue
                changed = False
                for size in self.lengths.get(w[i], []):
                    if i + size > len(w):
                        continue
                    key = tuple(w[i : i + size])
                    rule = self.active.get(key)
                    if rule is None:
                        continue
                    rhs = self.rules[rule][1]
                    trace.append(["rule", i, rule])
                    w[i : i + size] = rhs
                    i = max(0, i - self.maxlen)
                    changed = True
                    break
                if not changed:
                    i += 1
            z = canonical(w)
            if tuple(w) != z:
                trace.append(["canonical"])
                w = list(z)
            if tuple(w) == before:
                break
        return tuple(w), trace


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-rule", type=int, default=24)
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--suffix", default="abs24")
    args = ap.parse_args()
    assert args.suffix.replace("_", "").isalnum()
    start = time.monotonic()
    paths = [HERE / x for x in ("kondo_valid_relations.json", "kondo_extended_relations.json")]
    known = []
    for p in paths:
        known += json.loads(p.read_text())["relator_words"]
    source = HERE / "hurwitz_34_complete.short_relators.json"
    data = json.loads(source.read_text())
    words = data["relator_words"]
    roots = data["original_SLP_roots"]
    relations = [tuple(w) for w in known]
    knownkeys = {canonical(w) for w in known}
    reducer = Reducer(relations)
    for i, w in enumerate(relations):
        if len(w) <= 16:
            reducer.add(i)
    acts = np.load(HERE / "kondo_relative_actions.npz")["actions"].astype(np.int64) % 3
    eye = np.eye(10, dtype=np.int64)

    def verify_action(w):
        M = eye.copy()
        for x in w:
            a = acts[abs(x) - 1]
            M = (a if x > 0 else a @ a % 3) @ M % 3
        assert np.array_equal(M, eye)

    accepted = []
    rounds = []
    order = sorted(range(len(words)), key=lambda i: word_order(words[i]))
    for round in range(args.rounds):
        before = len(accepted)
        empty = 0
        remaining = Counter()
        for idx in order:
            w, trace = reducer.reduce(words[idx])
            if not w:
                empty += 1
                continue
            remaining[len(w)] += 1
            if len(w) > args.max_rule or w in knownkeys:
                continue
            verify_action(w)
            knownkeys.add(w)
            rid = len(relations)
            relations.append(w)
            accepted.append(
                {
                    "relation_id": rid,
                    "round": round,
                    "source_index": idx,
                    "original_SLP_root": roots[idx],
                    "word": list(w),
                    "trace": trace,
                }
            )
            reducer.add(rid)
        rr = {
            "round": round,
            "new": len(accepted) - before,
            "accepted_total": len(accepted),
            "freely_rewritten_empty": empty,
            "active_rules": len(reducer.active),
            "seconds": round_float(time.monotonic() - start),
        }
        rounds.append(rr)
        print(rr, flush=True)
        if len(accepted) == before:
            break
    # Independently replay every accepted derivation and every used rule.
    used = set()
    for pos, record in enumerate(accepted):
        w = tuple(words[record["source_index"]])
        for op in record["trace"]:
            if op[0] == "canonical":
                w = canonical(w)
            elif op[0] == "cancel":
                i = op[1]
                assert w[i] == -w[i + 1]
                w = w[:i] + w[i + 2 :]
            else:
                _, i, rid = op
                lhs, rhs, source_rel = reducer.rules[rid]
                assert source_rel < len(known) + pos
                assert w[i : i + len(lhs)] == lhs
                assert canonical(lhs + inverse(rhs)) == canonical(relations[source_rel])
                assert word_order(rhs) < word_order(lhs)
                used.add(rid)
                w = w[:i] + rhs + w[i + len(lhs) :]
        assert w == tuple(record["word"])
        verify_action(w)
    newwords = [r["word"] for r in accepted]
    out = {
        "verified": True,
        "scope": "Exact source relations derived from frozen complete-Hurwitz SLP witnesses by recorded monotone Dehn rewrites. The known theta/common-central comparison remains an external geometric input. No global square relations are imposed.",
        "alphabet_order": "1,-1,2,-2,...,34,-34; shortlex",
        "input_source_words": len(words),
        "initial_relations": len(known),
        "relator_words": newwords,
        "new_relations": len(newwords),
        "length_histogram": dict(sorted(Counter(map(len, newwords)).items())),
        "rounds": rounds,
        "rules_used": len(used),
        "seconds": round_float(time.monotonic() - start),
    }
    prefix = HERE / f"hurwitz_full_dehn_{args.suffix}"
    prefix.with_suffix(".json").write_text(json.dumps(out, indent=2) + "\n")
    compact_rules = {
        str(i): {
            "lhs": reducer.rules[i][0],
            "rhs": reducer.rules[i][1],
            "source_relation": reducer.rules[i][2],
        }
        for i in sorted(used)
    }
    Path(str(prefix) + ".witnesses.json").write_text(
        json.dumps({"accepted": accepted, "rules": compact_rules}, separators=(",", ":")) + "\n"
    )
    print(
        "PASS",
        len(newwords),
        "new exact relations; lengths",
        out["length_histogram"],
        "seconds",
        out["seconds"],
    )


def round_float(x):
    return round(x, 4)


if __name__ == "__main__":
    main()
