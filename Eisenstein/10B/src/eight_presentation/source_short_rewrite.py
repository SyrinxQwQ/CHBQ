#!/usr/bin/env python3
"""Incomplete, proof-recorded rewriting in a free product of involutions."""

from pathlib import Path
import json, time, itertools, collections
import numpy as np

P = Path(__file__).resolve().parent


def free(w):
    out = []
    for x in w:
        x = abs(x)
        if out and out[-1] == x:
            out.pop()
        else:
            out.append(x)
    return tuple(out)


def cyc(w):
    w = free(w)
    if not w:
        return ()
    cand = []
    for v in (w, w[::-1]):
        for k in range(len(v)):
            cand.append(free(v[k:] + v[:k]))
    return min(cand, key=lambda z: (len(z), z))


class Rules:
    def __init__(self, rels, maxlhs=30):
        self.rules = {}
        self.proof = {}
        for ri, r in enumerate(rels):
            r = free(r)
            if len(r) > 2 * maxlhs:
                continue
            for sign, v in [(1, r), (-1, r[::-1])]:
                for shift in range(len(v)):
                    z = free(v[shift:] + v[:shift])
                    n = len(z)
                    for k in range((n + 1) // 2, min(n, maxlhs) + 1):
                        a = z[:k]
                        b = z[k:][::-1]
                        if (len(b), b) >= (len(a), a):
                            continue
                        if a not in self.rules or (len(b), b) < (len(self.rules[a]), self.rules[a]):
                            self.rules[a] = b
                            self.proof[a] = [ri, sign, shift, k]
        self.lengths = sorted({len(a) for a in self.rules}, reverse=True)

    def reduce(self, w, maxsteps=10000):
        w = cyc(w)
        trace = []
        for _ in range(maxsteps):
            changed = False
            for k in self.lengths:
                if k > len(w):
                    continue
                for pos in range(len(w) - k + 1):
                    a = w[pos : pos + k]
                    if a in self.rules:
                        trace.append([pos, self.proof[a]])
                        w = cyc(w[:pos] + self.rules[a] + w[pos + k :])
                        changed = True
                        break
                if changed:
                    break
            if not changed:
                return w, trace
        return w, trace


def main():
    t = time.monotonic()
    d = json.loads((P / "preview_all249_short.json").read_text())
    rels = [list(map(abs, w)) for w in d["relators"]]
    n = d["generators"]
    model = json.loads((P / "u6_fischer_action.json").read_text())
    fit = json.loads((P / "d24_u6_fit.json").read_text())["solutions"][0]
    rp = np.asarray(model["root_permutations"], dtype=np.int32) - 1
    N = len(rp)
    ids = [fit[str(i)] - 1 for i in range(1, n + 1)]
    pg = rp[ids]
    known = {}
    proofs = []
    for iteration in range(3):
        R = Rules(rels, 30)
        new = []
        for i, j in itertools.combinations(range(1, n + 1), 2):
            if (i, j) in known:
                continue
            m = 2 if rp[ids[i - 1], ids[j - 1]] == ids[j - 1] else 3
            w = [i, j] * m
            rest, tr = R.reduce(w)
            if not rest:
                known[i, j] = m
                pr = {"op": "rewrite", "word": w, "trace": tr}
                proofs.append(pr)
                if w not in rels:
                    new.append(w)
        print("PAIRS", iteration, len(known), "new", len(new), flush=True)
        rels += new
        if not new:
            break
    for iteration in range(6):
        R = Rules(rels, 30)
        new = []
        for b, c in itertools.combinations(range(1, n + 1), 2):
            if (b, c) in known or rp[ids[b - 1], ids[c - 1]] == ids[c - 1]:
                continue
            for a in range(1, n + 1):
                if (
                    a in (b, c)
                    or known.get(tuple(sorted((a, b)))) != 3
                    or known.get(tuple(sorted((a, c)))) != 3
                ):
                    continue
                hypotheses = [[a, b] * 3, [a, c] * 3, [c, a, b, a] * 2]
                tests = [R.reduce(w) for w in hypotheses]
                if tests[-1][0]:
                    hypotheses[-1] = [c, b, a, b] * 2
                    tests[-1] = R.reduce(hypotheses[-1])
                if all(not r for r, tr in tests):
                    known[b, c] = 3
                    new.append([b, c] * 3)
                    proofs.append(
                        {
                            "op": "S4_lemma",
                            "a": a,
                            "b": b,
                            "c": c,
                            "hypotheses": hypotheses,
                            "traces": [tr for r, tr in tests],
                            "conclusion": [b, c] * 3,
                        }
                    )
                    break
        print("S4", iteration, len(known), "new", len(new), flush=True)
        rels += new
        if not new:
            break
    # All shortest model conjugates are only candidates: every centralizing
    # relation below is independently reduced from the actual source relators.
    a = 1
    root0 = ids[a - 1]
    rootwords = {ids[i]: tuple([i + 1]) for i in range(n)}
    queue = list(rootwords)
    for r in queue:
        for i in range(n):
            z = int(pg[i, r])
            w = free([i + 1] + list(rootwords[r]) + [i + 1])
            if z not in rootwords:
                rootwords[z] = w
                queue.append(z)
    assert len(rootwords) == N
    paths = rootwords
    R = Rules(rels, 30)
    proof_roots = []
    failed = []
    for r in sorted(paths, key=lambda z: (len(rootwords[z]), rootwords[z])):
        if rp[root0, r] != r:
            continue
        w = list(rootwords[r])
        rest, tr = R.reduce(([a] + w) * 2)
        if rest:
            failed.append({"root": r + 1, "word": w, "remainder": rest})
        else:
            proof_roots.append({"root": r + 1, "word": w, "trace": tr})
    print(
        "COMMUTERS",
        len(proof_roots),
        "FAILED",
        len(failed),
        "MAX ROOT LENGTH",
        max(map(len, rootwords.values())),
        flush=True,
    )
    out = {
        "verified_source_rewrites": True,
        "verified_geometric_source": False,
        "source": "preview_all249_short.json",
        "normal": a,
        "model_normal": root0 + 1,
        "proof_relators": rels,
        "pair_proofs": proofs,
        "pair_orders": [[i, j, m] for (i, j), m in known.items()],
        "root_words": {str(r + 1): list(w) for r, w in rootwords.items()},
        "commuting_roots": proof_roots,
        "failed_commuting_roots": failed,
        "seconds": time.monotonic() - t,
    }
    (P / "source_short_rewrite.json").write_text(json.dumps(out, indent=2) + "\n")
    print("DONE", out["seconds"], flush=True)


if __name__ == "__main__":
    main()
